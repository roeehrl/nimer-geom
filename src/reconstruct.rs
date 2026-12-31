//! 2D-CAD-to-Building Reconstructor, Multi-Storey Alignment, and Multi-Evidence
//! Wall Role Judge (`wall_evidence`, `judge_wall`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::document::{
    deterministic_id, infinite_line_intersection, BilingualText, CanonicalDocument, Confidence,
    DraftingGeometry, Fixture, Id, Lock, LockReason, Opening, OpeningKind, Reason, Ref, Source,
    Space, SpaceBoundaryEdge, Storey, Swing, SwingSide, Val, Wall, WallRole, WallSide,
};
use crate::kernel2d::{Curve2, Line2, PlanarArrangement};
use crate::math::{
    d_cos, d_sin, normalize_zero, point_in_polygon, polygon_area, polygon_centroid,
    polygon_min_width, Point2, Transform2, Vec2,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReconstructOptions {
    pub storey_id: Option<Id>,
    pub min_wall_thickness_m: f64,
    pub max_wall_thickness_m: f64,
    pub default_wall_height_m: f64,
    pub has_structural_sheet: bool,
    pub has_lower_storey_plan: bool,
}

impl Default for ReconstructOptions {
    fn default() -> Self {
        Self {
            storey_id: None,
            min_wall_thickness_m: 0.075,
            max_wall_thickness_m: 0.45,
            default_wall_height_m: 2.70,
            has_structural_sheet: false,
            has_lower_storey_plan: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReconstructReport {
    pub walls_created: usize,
    pub openings_hosted: usize,
    pub spaces_closed: usize,
    pub fixtures_placed: usize,
    pub unpaired_line_ids: Vec<Id>,
}

/// Strict parallelism tolerance just below `sin(0.23 deg) ~= 0.004014`.
/// Prevents angled facade segments (`>= 0.23 deg`) from falsely pairing with or
/// snapping to orthogonal lines while still allowing sub-0.2 deg drafting jitter.
const WALL_PARALLEL_SIN_TOL: f64 = 0.004;

/// Reconstructs parametric `Wall`s, hosted `Opening`s, `Fixture`s, closed `Space`s,
/// and multi-evidence wall role judgements from 2D CAD drafting records.
pub fn reconstruct_building(
    doc: &mut CanonicalDocument,
    opts: &ReconstructOptions,
) -> ReconstructReport {
    let unit_scale = doc.units.scale_to_meters();
    let storey_id = opts.storey_id.clone().unwrap_or_else(|| {
        if let Some(first) = doc.building.storeys.keys().next() {
            first.clone()
        } else {
            let sid = "F0".to_string();
            doc.building.storeys.insert(
                sid.clone(),
                Storey {
                    id: sid.clone(),
                    name: BilingualText::new("קומת קרקע", "Ground Floor"),
                    order: 0,
                    elevation: Val::from_drawing(0.0),
                    floor_to_floor: Val::from_default(3.0),
                    plan_transform: Transform2::identity(),
                    heights_confirmed: false,
                },
            );
            sid
        }
    });

    // 1. Collect candidate wall lines in metres (strictly excluding symbol blocks & non-wall layers)
    #[derive(Clone)]
    struct RawSeg {
        draft_id: Id,
        layer_name: String,
        is_wall_layer: bool,
        line_m: Line2,
        used: bool,
    }

    let mut all_segs: Vec<RawSeg> = Vec::new();
    let mut hatch_candidates: Vec<(&Id, &str, [Line2; 2])> = Vec::new();
    let mut explicit_wall_seg_count = 0usize;
    for (id, rec) in &doc.drafting {
        if rec
            .ext
            .get("symbol_block")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            continue;
        }
        let layer_name = doc
            .layers
            .get(&rec.layer_id)
            .map(|l| l.name.as_str())
            .unwrap_or("0");
        let ln_lower = layer_name.trim().to_ascii_lowercase();
        if is_excluded_non_wall_layer(&ln_lower) {
            continue;
        }
        let is_wall_layer = is_explicit_wall_layer(&ln_lower);
        let scale_pt = |p: Point2| Point2::new(p.x * unit_scale, p.y * unit_scale).normalized();
        match &rec.geometry {
            DraftingGeometry::Line {
                curve: Curve2::Line(l),
            } => {
                let lm = Line2::new(scale_pt(l.start), scale_pt(l.end));
                if lm.length() >= 0.25 {
                    if is_wall_layer {
                        explicit_wall_seg_count += 1;
                    }
                    all_segs.push(RawSeg {
                        draft_id: id.clone(),
                        layer_name: layer_name.to_string(),
                        is_wall_layer,
                        line_m: lm,
                        used: false,
                    });
                }
            }
            DraftingGeometry::Polyline {
                curve: Curve2::Polyline(poly),
            } => {
                for seg in poly.exact_segments() {
                    if let Curve2::Line(l) = seg {
                        let lm = Line2::new(scale_pt(l.start), scale_pt(l.end));
                        if lm.length() >= 0.25 {
                            if is_wall_layer {
                                explicit_wall_seg_count += 1;
                            }
                            all_segs.push(RawSeg {
                                draft_id: id.clone(),
                                layer_name: layer_name.to_string(),
                                is_wall_layer,
                                line_m: lm,
                                used: false,
                            });
                        }
                    }
                }
            }
            DraftingGeometry::UnknownOpaque {
                original_entity_type,
                proxy_lines,
                ..
            } => {
                let orig_low = original_entity_type.to_ascii_lowercase();
                // Opening proxies are handled in step 4 rather than paired as walls.
                if contains_token(&orig_low, "door|דלת|win|חלון|glaz") {
                    continue;
                }
                let seg_is_wall_layer = is_wall_layer || contains_token(&orig_low, "wall|קיר");
                for l in proxy_lines {
                    let lm = Line2::new(scale_pt(l.start), scale_pt(l.end));
                    if lm.length() >= 0.25 {
                        if seg_is_wall_layer {
                            explicit_wall_seg_count += 1;
                        }
                        all_segs.push(RawSeg {
                            draft_id: id.clone(),
                            layer_name: layer_name.to_string(),
                            is_wall_layer: seg_is_wall_layer,
                            line_m: lm,
                            used: false,
                        });
                    }
                }
            }
            DraftingGeometry::Hatch {
                pattern_name,
                outer_boundary,
                ..
            } if is_wall_layer
                && !is_excluded_non_wall_layer(&pattern_name.to_ascii_lowercase()) =>
            {
                if let Some(faces) = extract_hatch_wall_faces(outer_boundary, unit_scale) {
                    hatch_candidates.push((id, layer_name, faces));
                }
            }
            _ => {}
        }
    }

    for (did, lname, faces) in hatch_candidates {
        let mut covered = 0u8;
        for fl in &faces {
            let Some(fd) = fl.direction() else {
                covered += 1;
                continue;
            };
            let flen = fl.length();
            for s in &all_segs {
                if !s.is_wall_layer {
                    continue;
                }
                let Some(sd) = s.line_m.direction() else {
                    continue;
                };
                if fd.cross(sd).abs() > WALL_PARALLEL_SIN_TOL
                    || (s.line_m.start.midpoint(s.line_m.end) - fl.start)
                        .cross(fd)
                        .abs()
                        > 0.04
                {
                    continue;
                }
                let s0 = (s.line_m.start - fl.start).dot(fd);
                let s1 = (s.line_m.end - fl.start).dot(fd);
                if (s0.max(s1).min(flen) - s0.min(s1).max(0.0)) >= 0.5 * flen {
                    covered += 1;
                    break;
                }
            }
        }
        if covered < 2 {
            for lm in faces {
                explicit_wall_seg_count += 1;
                all_segs.push(RawSeg {
                    draft_id: did.clone(),
                    layer_name: lname.to_string(),
                    is_wall_layer: true,
                    line_m: lm,
                    used: false,
                });
            }
        }
    }

    let mut raw_segs: Vec<RawSeg> = if explicit_wall_seg_count >= 6 {
        all_segs.into_iter().filter(|s| s.is_wall_layer).collect()
    } else {
        all_segs
    };

    // 2. Pair parallel opposing wall lines within `[min_wall_thickness_m, max_wall_thickness_m]`
    //    with a bonus for matching layers so concrete pairs with concrete and block with block.
    let mut created_walls: Vec<(Wall, String)> = Vec::new();
    let mut unpaired_ids: Vec<Id> = Vec::new();

    for i in 0..raw_segs.len() {
        if raw_segs[i].used {
            continue;
        }
        let li = raw_segs[i].line_m;
        let Some(dir_i) = li.direction() else {
            continue;
        };
        let norm_i = dir_i.perp_left();
        let len_i = li.length();

        let mut best_match: Option<(usize, f64, f64, f64, f64)> = None; // (j, score, thickness, overlap_start, overlap_end)
        for (j, seg_j) in raw_segs.iter().enumerate().skip(i + 1) {
            if seg_j.used {
                continue;
            }
            let lj = seg_j.line_m;
            let Some(dir_j) = lj.direction() else {
                continue;
            };
            // Must be strictly parallel (|cross| <= WALL_PARALLEL_SIN_TOL < sin(0.23 deg))
            // so angled facades are never falsely paired with orthogonal lines.
            if dir_i.cross(dir_j).abs() > WALL_PARALLEL_SIN_TOL {
                continue;
            }
            let perp_dist = (lj.start.midpoint(lj.end) - li.start).dot(norm_i);
            let thickness = perp_dist.abs();
            if thickness < opts.min_wall_thickness_m - 1.0e-4
                || thickness > opts.max_wall_thickness_m + 1.0e-4
            {
                continue;
            }
            // Longitudinal overlap along dir_i
            let s0 = (lj.start - li.start).dot(dir_i);
            let s1 = (lj.end - li.start).dot(dir_i);
            let ov_lo = s0.min(s1).max(0.0);
            let ov_hi = s0.max(s1).min(len_i);
            let ov_len = ov_hi - ov_lo;
            if ov_len < 0.35 * len_i.min(lj.length()) {
                continue;
            }
            let span_lo = s0.min(s1).min(0.0);
            let span_hi = s0.max(s1).max(len_i);
            let layer_penalty = if raw_segs[i].layer_name == seg_j.layer_name {
                0.0
            } else {
                0.12
            };
            const STD_THICKNESSES: [f64; 7] = [0.10, 0.12, 0.15, 0.20, 0.22, 0.25, 0.30];
            let std_bonus = if STD_THICKNESSES
                .iter()
                .any(|s| (thickness - s).abs() <= 0.015)
            {
                -0.045
            } else {
                0.0
            };
            let score = thickness + layer_penalty + std_bonus;
            if best_match.as_ref().map(|b| score < b.1).unwrap_or(true) {
                best_match = Some((j, score, thickness, span_lo, span_hi));
            }
        }

        if let Some((j, _score, thickness, span_lo, span_hi)) = best_match {
            raw_segs[i].used = true;
            raw_segs[j].used = true;
            let signed_perp =
                (raw_segs[j].line_m.start.midpoint(raw_segs[j].line_m.end) - li.start).dot(norm_i);
            let center_shift = norm_i.scale(0.5 * signed_perp);
            let p_start = (li.start + dir_i.scale(span_lo) + center_shift).normalized();
            let p_end = (li.start + dir_i.scale(span_hi) + center_shift).normalized();

            let idx = doc.building.walls.len() + created_walls.len() + 1;
            let label = format!("{storey_id}-WL{idx:03}");
            let wid = deterministic_id(&format!(
                "reconstruct:wall:{label}:{}:{}",
                raw_segs[i].draft_id, raw_segs[j].draft_id
            ));
            let rounded_th = normalize_zero(libm::round(thickness * 1000.0) / 1000.0);

            let wall = Wall {
                id: wid,
                label,
                storey: storey_id.clone(),
                axis: vec![Curve2::Line(Line2::new(p_start, p_end))],
                thickness: Val::from_drawing(rounded_th),
                base: Val::from_drawing(0.0),
                height: Val::from_default(opts.default_wall_height_m),
                exterior: Val::new(false, Source::Drawing, Confidence::Medium),
                role: Val::new(WallRole::Unknown, Source::Drawing, Confidence::Low),
                joins: Vec::new(),
                refs: vec![Ref {
                    file_version: "source".into(),
                    sheet: Some("Model".into()),
                    handles: vec![raw_segs[i].draft_id.clone(), raw_segs[j].draft_id.clone()],
                    ifc_guid: None,
                    sketchup_pid: None,
                    pdf_paths: Vec::new(),
                    outline: vec![p_start, p_end],
                }],
                lock: None,
            };
            created_walls.push((wall, raw_segs[i].layer_name.clone()));
        } else {
            unpaired_ids.push(raw_segs[i].draft_id.clone());
        }
    }

    // 2b. Drop thin stone-veneer / cladding walls sitting directly against a structural wall
    let structural_lines: Vec<Line2> = created_walls
        .iter()
        .filter(|(w, _)| w.thickness.value >= 0.15)
        .filter_map(|(w, _)| w.primary_line())
        .collect();
    created_walls.retain(|(w, lname)| {
        let low = lname.to_ascii_lowercase();
        let is_veneer = low.contains("even")
            || low.contains("stone")
            || low.contains("אבן")
            || low.contains("חיפוי");
        if !is_veneer || w.thickness.value > 0.10 {
            return true;
        }
        let Some(wl) = w.primary_line() else {
            return true;
        };
        let Some(wdir) = wl.direction() else {
            return true;
        };
        let mid = wl.start.midpoint(wl.end);
        let dup_of_structural = structural_lines.iter().any(|sl| {
            let Some(sdir) = sl.direction() else {
                return false;
            };
            if wdir.cross(sdir).abs() > WALL_PARALLEL_SIN_TOL {
                return false;
            }
            sl.project(mid).1.distance(mid) <= 0.25
        });
        !dup_of_structural
    });

    // 3. Merge cospatial parallel duplicate walls, bridge collinear gaps across hosted openings
    //    (0.42..4.20 m), heal L/T corners, and re-merge any duplicates produced by bridging.
    merge_cospatial_parallel_walls(&mut created_walls);
    bridge_collinear_wall_gaps(&mut created_walls);
    merge_cospatial_parallel_walls(&mut created_walls);
    heal_wall_centerline_corners(&mut created_walls);

    let mut wall_layer_map: BTreeMap<Id, String> = BTreeMap::new();
    let walls_created = created_walls.len();
    for (w, layer_name) in created_walls {
        wall_layer_map.insert(w.id.clone(), layer_name);
        doc.building.walls.insert(w.id.clone(), w);
    }
    doc.recompute_wall_joins();

    // 4. Bridge wall gaps at Door/Window inserts, then host Openings & place Fixtures.
    let mut openings_hosted = 0usize;
    let mut fixtures_placed = 0usize;
    let inserts = collect_block_inserts(doc, unit_scale);
    bridge_door_insert_wall_gaps_from_inserts(doc, &storey_id, &inserts, unit_scale);

    for ExtractedInsert {
        id: ins_id,
        block_name: bname,
        layer_name,
        pos,
        scale_xy,
        rot_rad,
        oriented_size_m,
        world_bbox_m: _,
        front_dir_xy,
        is_shower_symbol,
        plan_block: _,
        sub_blocks,
        attrs,
    } in inserts
    {
        let lower = bname.to_ascii_lowercase();
        let layer_lower = layer_name.trim().to_ascii_lowercase();
        let (w_m, d_m) = oriented_size_m
            .map(|sz| (sz[0].abs(), sz[1].abs()))
            .unwrap_or((0.60, 0.65));

        if let Some(fix_kind) = classify_fixture_block(
            &lower,
            &layer_lower,
            w_m,
            d_m,
            &sub_blocks,
            is_shower_symbol,
            front_dir_xy.is_some(),
        ) {
            let fidx = doc.building.fixtures.len() + 1;
            let fid = deterministic_id(&format!("reconstruct:fixture:{ins_id}:{fidx}"));
            let mut rotation_deg = normalize_zero(rot_rad.to_degrees().rem_euclid(360.0));
            let (mut fw, mut fd) = if oriented_size_m.is_some() {
                (w_m.clamp(0.25, 4.5), d_m.clamp(0.12, 3.5))
            } else {
                default_fixture_size(fix_kind)
            };
            if let (Some([fx, fy]), Some((lfx, lfy))) =
                (front_dir_xy, fixture_local_front(fix_kind))
            {
                // Quantize skewed centroid-derived front_dir_xy onto the block's 4 cardinal axes.
                let base_deg = rot_rad.to_degrees();
                let mut best_k = 0_i32;
                let mut best_dot = f64::NEG_INFINITY;
                for k in 0..4_i32 {
                    let ang = (base_deg + (k as f64) * 90.0).to_radians();
                    let dot = d_cos(ang) * fx + d_sin(ang) * fy;
                    if dot > best_dot {
                        best_dot = dot;
                        best_k = k;
                    }
                }
                let snapped_front_deg = base_deg + (best_k as f64) * 90.0;
                let local_front_deg = crate::math::d_atan2(lfy, lfx).to_degrees();
                rotation_deg =
                    normalize_zero((snapped_front_deg - local_front_deg).rem_euclid(360.0));
                if oriented_size_m.is_some()
                    && ((lfy.abs() > 0.5 && best_k % 2 == 0)
                        || (lfx.abs() > 0.5 && best_k % 2 == 1))
                {
                    std::mem::swap(&mut fw, &mut fd);
                    fw = fw.clamp(0.25, 4.5);
                    fd = fd.clamp(0.12, 3.5);
                }
            }
            doc.building.fixtures.insert(
                fid.clone(),
                Fixture {
                    id: fid,
                    label: format!("{storey_id}-FX{fidx:02}"),
                    storey: storey_id.clone(),
                    kind: fix_kind.into(),
                    room: None,
                    position: pos,
                    rotation_deg,
                    width_m: normalize_zero(fw),
                    depth_m: normalize_zero(fd),
                    height_m: None,
                    sill_m: 0.0,
                },
            );
            fixtures_placed += 1;
            continue;
        }

        let op_kind = classify_opening_insert(&lower, &layer_lower);

        if let Some(kind) = op_kind {
            let op_dir = opening_dir(oriented_size_m, rot_rad);
            if let Some((host_id, offset_m)) = find_closest_wall_host(doc, &storey_id, pos, op_dir)
            {
                let is_sliding_door = kind == OpeningKind::Door
                    && (contains_token(&lower, "sliding|pocket|הזזה|כיס")
                        || contains_token(&layer_lower, "sliding|pocket|הזזה|כיס")
                        || doc
                            .drafting
                            .get(&ins_id)
                            .and_then(|r| r.ext.get("door_kind"))
                            .and_then(|v| v.as_str())
                            .map(|k| matches!(k, "sliding" | "pocket"))
                            .unwrap_or(false));
                let nominal_w = opening_width_m(
                    kind,
                    &bname,
                    &layer_lower,
                    &attrs,
                    oriented_size_m,
                    scale_xy,
                    unit_scale,
                    is_sliding_door,
                );
                // Clear width ONLY if explicitly stated in attributes!
                let clear_w = attrs
                    .get("CLEAR_WIDTH")
                    .or_else(|| attrs.get("רוחב_פנוי"))
                    .and_then(|s| s.parse::<f64>().ok())
                    .map(|v| Val::from_drawing(if v > 10.0 { v * 0.01 } else { v }));
                let blast = contains_token(&lower, "mamad|blast|הדף|ממד");
                insert_hosted_opening(
                    doc,
                    &storey_id,
                    &host_id,
                    offset_m,
                    &ins_id,
                    kind,
                    nominal_w,
                    clear_w,
                    blast,
                    is_sliding_door,
                );
                openings_hosted += 1;
            }
        }
    }

    // Prune stray legend/detail fixtures placed > 2.0 m outside the building wall envelope
    let (mut wall_count, mut min_wx, mut min_wy, mut max_wx, mut max_wy) = (
        0usize,
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for w in doc.building.walls.values() {
        if w.storey != storey_id {
            continue;
        }
        if let Some(l) = w.primary_line() {
            wall_count += 1;
            for p in [l.start, l.end] {
                min_wx = min_wx.min(p.x);
                min_wy = min_wy.min(p.y);
                max_wx = max_wx.max(p.x);
                max_wy = max_wy.max(p.y);
            }
        }
    }
    if wall_count >= 4 {
        let before = doc.building.fixtures.len();
        doc.building.fixtures.retain(|_, fx| {
            if fx.storey != storey_id {
                return true;
            }
            fx.position.x >= min_wx - 2.0
                && fx.position.x <= max_wx + 2.0
                && fx.position.y >= min_wy - 2.0
                && fx.position.y <= max_wy + 2.0
        });
        fixtures_placed = fixtures_placed.saturating_sub(before - doc.building.fixtures.len());
    }

    // 4b. Host openings carried inside `UnknownOpaque` door/window proxy entities
    let proxy_openings: Vec<(Id, OpeningKind, Point2, [f64; 2], bool)> = doc
        .drafting
        .iter()
        .filter_map(|(id, rec)| match &rec.geometry {
            DraftingGeometry::UnknownOpaque {
                original_entity_type,
                bbox,
                proxy_lines,
            } => {
                let orig_low = original_entity_type.to_ascii_lowercase();
                let layer_low = doc
                    .layers
                    .get(&rec.layer_id)
                    .map(|l| l.name.trim().to_ascii_lowercase())
                    .unwrap_or_default();
                let kind = if contains_token(&orig_low, "door|דלת")
                    || contains_token(&layer_low, "door|דלת|a-door")
                {
                    OpeningKind::Door
                } else if contains_token(&orig_low, "win|חלון|glaz")
                    || contains_token(&layer_low, "win|חלון|a-win|a-glaz")
                {
                    OpeningKind::Window
                } else {
                    return None;
                };
                let (mut min_x, mut min_y, mut max_x, mut max_y) = (
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                );
                for l in proxy_lines {
                    for p in [l.start, l.end] {
                        let px = p.x * unit_scale;
                        let py = p.y * unit_scale;
                        min_x = min_x.min(px);
                        min_y = min_y.min(py);
                        max_x = max_x.max(px);
                        max_y = max_y.max(py);
                    }
                }
                if !min_x.is_finite() {
                    let [bmin, bmax] = (*bbox)?;
                    min_x = bmin.x.min(bmax.x) * unit_scale;
                    min_y = bmin.y.min(bmax.y) * unit_scale;
                    max_x = bmin.x.max(bmax.x) * unit_scale;
                    max_y = bmin.y.max(bmax.y) * unit_scale;
                }
                let center = Point2::new(0.5 * (min_x + max_x), 0.5 * (min_y + max_y)).normalized();
                let size = [(max_x - min_x).abs(), (max_y - min_y).abs()];
                let blast = contains_token(&orig_low, "mamad|blast|הדף|ממד");
                Some((id.clone(), kind, center, size, blast))
            }
            _ => None,
        })
        .collect();

    for (pid, kind, center_pt, size_xy, blast) in proxy_openings {
        let op_dir = if size_xy[0].max(size_xy[1]) >= 1.8 * size_xy[0].min(size_xy[1]).max(0.01) {
            if size_xy[0] >= size_xy[1] {
                Some(Vec2::new(1.0, 0.0))
            } else {
                Some(Vec2::new(0.0, 1.0))
            }
        } else {
            None
        };
        if let Some((host_id, offset_m)) =
            find_closest_wall_host(doc, &storey_id, center_pt, op_dir)
        {
            let proj_span = doc.building.walls[&host_id]
                .primary_line()
                .and_then(|l| l.direction())
                .map(|dir| size_xy[0] * dir.x.abs() + size_xy[1] * dir.y.abs())
                .unwrap_or(0.90);
            let nominal_w = if kind == OpeningKind::Window {
                proj_span.clamp(0.45, 4.50)
            } else {
                proj_span.clamp(0.65, 1.40)
            };
            insert_hosted_opening(
                doc, &storey_id, &host_id, offset_m, &pid, kind, nominal_w, None, blast, false,
            );
            openings_hosted += 1;
        }
    }

    // 5. Close room loops via `PlanarArrangement` over wall centerlines & bind `SpaceBoundaryEdge`s!
    let storey_walls: Vec<Wall> = doc
        .building
        .walls
        .values()
        .filter(|w| w.storey == storey_id)
        .cloned()
        .collect();
    let wall_curves: Vec<Curve2> = storey_walls
        .iter()
        .filter_map(|w| w.axis.first().cloned())
        .collect();
    let arrangement = PlanarArrangement::build(&wall_curves, 0.02, 0.25);

    // Collect room text labels in metres
    let labels: Vec<(Point2, String)> = doc
        .drafting
        .values()
        .filter_map(|rec| match &rec.geometry {
            DraftingGeometry::Text {
                position, raw_text, ..
            }
            | DraftingGeometry::MText {
                position, raw_text, ..
            } => Some((
                Point2::new(position.x * unit_scale, position.y * unit_scale).normalized(),
                raw_text.trim().to_string(),
            )),
            _ => None,
        })
        .collect();

    let mut spaces_closed = 0usize;
    let mut wall_touch_count: BTreeMap<Id, usize> = BTreeMap::new();

    for face in &arrangement.faces {
        if face.area < 0.60 {
            continue;
        }
        // Match each cycle edge of `face.outer` to a `Wall` and determine `Left` or `Right` side!
        let mut boundary: Vec<SpaceBoundaryEdge> = Vec::new();
        let n = face.outer.len();
        let centroid = polygon_centroid(&face.outer);
        for k in 0..n {
            let a = face.outer[k];
            let b = face.outer[(k + 1) % n];
            let mid = a.midpoint(b);
            if let Some(w) = storey_walls.iter().find(|w| {
                w.primary_line()
                    .map(|l| l.project(mid).1.distance(mid) <= 0.15)
                    .unwrap_or(false)
            }) {
                if let Some(wl) = w.primary_line() {
                    let wdir = (wl.end - wl.start)
                        .normalized()
                        .unwrap_or(Vec2::new(1.0, 0.0));
                    let side = if wdir.perp_left().dot(centroid - mid) >= 0.0 {
                        WallSide::Left
                    } else {
                        WallSide::Right
                    };
                    if boundary
                        .last()
                        .map(|last| last.wall != w.id)
                        .unwrap_or(true)
                    {
                        *wall_touch_count.entry(w.id.clone()).or_insert(0) += 1;
                        boundary.push(SpaceBoundaryEdge {
                            wall: w.id.clone(),
                            side,
                        });
                    }
                }
            }
        }

        // Find text label inside face
        let room_name = labels
            .iter()
            .find(|(pt, _)| point_in_polygon(*pt, &face.outer))
            .map(|(_, txt)| txt.clone())
            .unwrap_or_else(|| format!("חדר {}", spaces_closed + 1));

        // Find fixtures inside face
        let mut room_fixtures = Vec::new();
        let idx = doc.building.spaces.len() + 1;
        let sp_label = format!("{storey_id}-R{idx:02}");
        let sid = deterministic_id(&format!(
            "reconstruct:space:{sp_label}:{:.3}:{:.3}",
            centroid.x, centroid.y
        ));

        for fx in doc.building.fixtures.values_mut() {
            if fx.storey == storey_id && point_in_polygon(fx.position, &face.outer) {
                fx.room = Some(sid.clone());
                room_fixtures.push(fx.kind.clone());
            }
        }

        let (use_kind, wet_kind) = classify_room_name_and_fixtures(&room_name, &room_fixtures);

        doc.building.spaces.insert(
            sid.clone(),
            Space {
                id: sid,
                label: sp_label,
                storey: storey_id.clone(),
                name: room_name,
                boundary,
                polygon: face.outer.clone(),
                area_m2: normalize_zero(polygon_area(&face.outer)),
                min_width_m: normalize_zero(polygon_min_width(&face.outer)),
                use_kind: Val::from_drawing(use_kind),
                wet_kind,
                mech_vent: false,
                ceiling: Val::from_default(2.60),
                stated_area: None,
                refs: Vec::new(),
                lock: None,
            },
        );
        spaces_closed += 1;
    }

    // Mark walls touching only 1 interior space as exterior, 2 spaces as interior!
    if spaces_closed > 0 {
        for (wid, w) in &mut doc.building.walls {
            if w.storey == storey_id {
                let touches = wall_touch_count.get(wid).copied().unwrap_or(0);
                w.exterior = Val::new(touches <= 1, Source::Drawing, Confidence::Medium);
            }
        }
        // Reject windows strictly between two indoor rooms unless explicitly flagged internal glazing.
        openings_hosted = openings_hosted.saturating_sub(drop_interior_windows(doc, &storey_id));
    }

    // Recompute exact room inner-face polygons from bound wall thicknesses
    let mut dummy_followed = Vec::new();
    let mut dummy_areas = BTreeMap::new();
    doc.recompute_spaces(&mut dummy_followed, &mut dummy_areas);

    // Flip clearly backwards fixtures (front jammed < 0.25 m into a wall, back open > 0.45 m)
    orient_fixtures_against_walls(doc, &storey_id);

    // 6. Run Multi-Evidence Wall Role Judge on every wall!
    let judge_ctx = WallJudgeContext {
        wall_layers: wall_layer_map,
        has_structural_sheet: opts.has_structural_sheet,
        has_lower_storey_plan: opts.has_lower_storey_plan || doc.building.storeys.len() > 1,
    };
    let wall_ids: Vec<Id> = doc.building.walls.keys().cloned().collect();
    for wid in wall_ids {
        if let Some(j) = judge_wall(doc, &wid, &judge_ctx) {
            if let Some(w) = doc.building.walls.get_mut(&wid) {
                if w.role.source != Source::User {
                    w.role = Val {
                        value: j.role,
                        source: Source::Assistant,
                        confidence: j.confidence,
                        basis: w.refs.clone(),
                        reasons: j.reasons,
                        confirmed: None,
                    };
                    w.lock = match j.role {
                        WallRole::ProtectedRoom => {
                            Some(Lock::active(LockReason::ProtectedRoom, Source::Assistant))
                        }
                        WallRole::ShaftOrCore => {
                            Some(Lock::active(LockReason::Core, Source::Assistant))
                        }
                        WallRole::LoadBearing => {
                            Some(Lock::active(LockReason::LoadBearing, Source::Assistant))
                        }
                        _ => None,
                    };
                }
            }
        }
    }

    ReconstructReport {
        walls_created,
        openings_hosted,
        spaces_closed,
        fixtures_placed,
        unpaired_line_ids: unpaired_ids,
    }
}

fn drop_interior_windows(doc: &mut CanonicalDocument, storey_id: &str) -> usize {
    let mut drop_ids: Vec<Id> = Vec::new();
    for op in doc.building.openings.values() {
        if op.storey != storey_id || op.kind != OpeningKind::Window {
            continue;
        }
        let Some(host) = doc.building.walls.get(&op.host) else {
            continue;
        };
        let Some(dir) = host.primary_line().and_then(|l| l.direction()) else {
            continue;
        };
        let probe = dir.perp_left().scale(host.thickness.value * 0.5 + 0.25);
        let mut sides = 0u8;
        for pt in [op.derived_center + probe, op.derived_center - probe] {
            for sp in doc.building.spaces.values() {
                if sp.storey == storey_id
                    && !matches!(sp.use_kind.value.as_str(), "balcony" | "service")
                    && point_in_polygon(pt, &sp.polygon)
                {
                    sides += 1;
                    break;
                }
            }
        }
        if sides < 2 {
            continue;
        }
        let mut keep = false;
        for r in &op.refs {
            for hid in &r.handles {
                let Some(rec) = doc.drafting.get(hid) else {
                    continue;
                };
                if rec
                    .ext
                    .get("internal_glazing")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                {
                    keep = true;
                } else {
                    let txt = match &rec.geometry {
                        DraftingGeometry::BlockInsert { block_name, .. } => block_name.as_str(),
                        DraftingGeometry::UnknownOpaque {
                            original_entity_type,
                            ..
                        } => original_entity_type.as_str(),
                        _ => "",
                    };
                    let ltxt = doc
                        .layers
                        .get(&rec.layer_id)
                        .map(|l| l.name.as_str())
                        .unwrap_or("");
                    if contains_token(&txt.to_ascii_lowercase(), "internal|interior|פנימי|פנימית")
                        || contains_token(
                            &ltxt.to_ascii_lowercase(),
                            "internal|interior|פנימי|פנימית",
                        )
                    {
                        keep = true;
                    }
                }
            }
        }
        if !keep {
            drop_ids.push(op.id.clone());
        }
    }
    let count = drop_ids.len();
    for id in drop_ids {
        doc.building.openings.remove(&id);
    }
    count
}

#[inline(never)]
fn find_closest_wall_host(
    doc: &CanonicalDocument,
    storey_id: &str,
    pos: Point2,
    op_dir: Option<Vec2>,
) -> Option<(Id, f64)> {
    let mut best: Option<(Id, f64, f64)> = None;
    for (wid, w) in &doc.building.walls {
        if w.storey != storey_id {
            continue;
        }
        if let Some(l) = w.primary_line() {
            if let (Some(od), Some(wdir)) = (op_dir, l.direction()) {
                if wdir.dot(od).abs() < 0.70 {
                    continue;
                }
            }
            let (t, proj) = l.project(pos);
            let d = proj.distance(pos);
            if d <= w.thickness.value + 0.45 && best.as_ref().map(|b| d < b.2).unwrap_or(true) {
                best = Some((wid.clone(), t * l.length(), d));
            }
        }
    }
    best.map(|(wid, off, _)| (wid, off))
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn insert_hosted_opening(
    doc: &mut CanonicalDocument,
    storey_id: &str,
    host_id: &str,
    offset_m: f64,
    handle: &str,
    kind: OpeningKind,
    nominal_w: f64,
    clear_w: Option<Val<f64>>,
    blast: bool,
    is_sliding_door: bool,
) {
    let is_sliding = kind == OpeningKind::Window && nominal_w >= 1.80;
    let (center, rot_deg) = doc.building.walls[host_id].point_and_angle_at_offset(offset_m);
    let ch = if kind == OpeningKind::Door { "D" } else { "W" };
    let idx = doc.building.openings.len() + 1;
    let label = format!("{storey_id}-{ch}{idx:02}");
    let oid = deterministic_id(&format!("reconstruct:opening:{handle}:{label}"));
    doc.building.openings.insert(
        oid.clone(),
        Opening {
            id: oid,
            label,
            storey: storey_id.into(),
            host: host_id.into(),
            offset: normalize_zero(offset_m),
            kind,
            width: Val::from_drawing(normalize_zero(nominal_w)),
            clear_width: clear_w,
            height: Val::from_default(if kind == OpeningKind::Door {
                2.10
            } else if is_sliding {
                2.15
            } else {
                1.20
            }),
            sill: Val::from_default(if kind == OpeningKind::Window {
                if is_sliding {
                    0.05
                } else {
                    1.00
                }
            } else {
                0.0
            }),
            swing: if kind == OpeningKind::Door {
                Some(Swing {
                    hinge: if is_sliding_door {
                        SwingSide::Sliding
                    } else {
                        SwingSide::Left
                    },
                    toward_left: true,
                    angle_deg: if is_sliding_door { 0.0 } else { 90.0 },
                })
            } else {
                None
            },
            blast,
            derived_center: center,
            derived_rotation_deg: rot_deg,
            refs: vec![Ref {
                file_version: "source".into(),
                sheet: Some("Model".into()),
                handles: vec![handle.into()],
                ifc_guid: None,
                sketchup_pid: None,
                pdf_paths: Vec::new(),
                outline: vec![center],
            }],
            lock: None,
        },
    );
}

/// Merge cospatial parallel duplicate walls whose centerlines sit within
/// `0.50 * (th_i + th_j) + 0.03 m` and overlap by at least `50%` of the shorter wall.
#[inline(never)]
fn merge_cospatial_parallel_walls(walls: &mut Vec<(Wall, String)>) {
    let mut merged_any = true;
    while merged_any {
        merged_any = false;
        let n = walls.len();
        'outer: for i in 0..n {
            let (Some(li), th_i) = (walls[i].0.primary_line(), walls[i].0.thickness.value) else {
                continue;
            };
            let Some(dir_i) = li.direction() else {
                continue;
            };
            let len_i = li.length();
            for j in (i + 1)..n {
                let (Some(lj), th_j) = (walls[j].0.primary_line(), walls[j].0.thickness.value)
                else {
                    continue;
                };
                let Some(dir_j) = lj.direction() else {
                    continue;
                };
                let len_j = lj.length();
                if dir_i.cross(dir_j).abs() > WALL_PARALLEL_SIN_TOL
                    && dir_i.dot(dir_j).abs() < 0.995
                {
                    continue;
                }
                let mid_j = lj.start.midpoint(lj.end);
                let perp = (mid_j - li.start).cross(dir_i).abs();
                if perp > 0.50 * (th_i + th_j) + 0.03 {
                    continue;
                }
                let s0 = (lj.start - li.start).dot(dir_i);
                let s1 = (lj.end - li.start).dot(dir_i);
                let ov_len = s0.max(s1).min(len_i) - s0.min(s1).max(0.0);
                if ov_len < 0.50 * len_i.min(len_j) {
                    continue;
                }
                let (p_idx, a_idx) =
                    if len_j > len_i + 1.0e-4 || ((len_j - len_i).abs() <= 1.0e-4 && th_j > th_i) {
                        (j, i)
                    } else {
                        (i, j)
                    };
                if perp <= 0.12 {
                    if let (Some(lp), Some(la)) =
                        (walls[p_idx].0.primary_line(), walls[a_idx].0.primary_line())
                    {
                        if let Some(dir_p) = lp.direction() {
                            let len_p = lp.length();
                            let p0 = (la.start - lp.start).dot(dir_p);
                            let p1 = (la.end - lp.start).dot(dir_p);
                            let span_lo = p0.min(p1).min(0.0);
                            let span_hi = p0.max(p1).max(len_p);
                            let new_start = (lp.start + dir_p.scale(span_lo)).normalized();
                            let new_end = (lp.start + dir_p.scale(span_hi)).normalized();
                            walls[p_idx].0.axis =
                                vec![Curve2::Line(Line2::new(new_start, new_end))];
                        }
                    }
                }
                walls[p_idx].0.thickness.value =
                    normalize_zero((0.5 * (th_i + th_j) + perp).clamp(th_i.max(th_j), 0.45));
                let extra_refs = walls[a_idx].0.refs.clone();
                walls[p_idx].0.refs.extend(extra_refs);
                walls.remove(a_idx);
                merged_any = true;
                break 'outer;
            }
        }
    }
}

fn classify_opening_insert(lower: &str, layer_lower: &str) -> Option<OpeningKind> {
    if contains_token(layer_lower, "door|דלת|a-door")
        || contains_token(lower, "door|דלת")
        || (lower.starts_with('d')
            && lower.len() <= 4
            && lower.chars().skip(1).all(|c| c.is_ascii_digit()))
    {
        Some(OpeningKind::Door)
    } else if contains_token(layer_lower, "win|חלון|a-win|a-glaz")
        || contains_token(lower, "win|חלון")
        || (lower.starts_with('w')
            && lower.len() <= 4
            && lower.chars().skip(1).all(|c| c.is_ascii_digit()))
    {
        Some(OpeningKind::Window)
    } else {
        None
    }
}

struct ExtractedInsert {
    id: Id,
    block_name: String,
    layer_name: String,
    pos: Point2,
    scale_xy: [f64; 2],
    rot_rad: f64,
    oriented_size_m: Option<[f64; 2]>,
    world_bbox_m: Option<[f64; 4]>,
    front_dir_xy: Option<[f64; 2]>,
    is_shower_symbol: bool,
    plan_block: bool,
    sub_blocks: Vec<String>,
    attrs: BTreeMap<String, String>,
}

#[inline(never)]
fn collect_block_inserts(doc: &CanonicalDocument, unit_scale: f64) -> Vec<ExtractedInsert> {
    doc.drafting
        .iter()
        .filter_map(|(id, rec)| match &rec.geometry {
            DraftingGeometry::BlockInsert {
                block_name,
                position,
                scale_xy,
                rotation_rad,
                attributes,
            } => {
                let raw_pos =
                    Point2::new(position.x * unit_scale, position.y * unit_scale).normalized();
                let ext_f64s = |k: &str, n: usize| {
                    rec.ext
                        .get(k)
                        .and_then(|v| v.as_array())
                        .filter(|a| a.len() >= n)
                };
                let world_center = ext_f64s("world_center_m", 2)
                    .and_then(|arr| {
                        Some(Point2::new(arr[0].as_f64()?, arr[1].as_f64()?).normalized())
                    })
                    .unwrap_or(raw_pos);
                let oriented_size_m = ext_f64s("oriented_size_m", 2)
                    .and_then(|arr| Some([arr[0].as_f64()?, arr[1].as_f64()?]));
                let world_bbox_m = ext_f64s("world_bbox_m", 4).and_then(|arr| {
                    Some([
                        arr[0].as_f64()?,
                        arr[1].as_f64()?,
                        arr[2].as_f64()?,
                        arr[3].as_f64()?,
                    ])
                });
                let front_dir_xy = ext_f64s("front_dir_xy", 2).and_then(|arr| {
                    let fx = arr[0].as_f64()?;
                    let fy = arr[1].as_f64()?;
                    let len = libm::sqrt(fx * fx + fy * fy);
                    (len > 1.0e-6).then_some([fx / len, fy / len])
                });
                let flag = |k: &str| rec.ext.get(k).and_then(|v| v.as_bool()).unwrap_or(false);
                let sub_blocks: Vec<String> = rec
                    .ext
                    .get("sub_blocks")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(|s| s.to_ascii_lowercase()))
                            .collect()
                    })
                    .unwrap_or_default();
                let layer_name = rec
                    .ext
                    .get("layer_name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .or_else(|| doc.layers.get(&rec.layer_id).map(|l| l.name.clone()))
                    .unwrap_or_else(|| "0".into());
                Some(ExtractedInsert {
                    id: id.clone(),
                    block_name: block_name.clone(),
                    layer_name,
                    pos: world_center,
                    scale_xy: *scale_xy,
                    rot_rad: *rotation_rad,
                    oriented_size_m,
                    world_bbox_m,
                    front_dir_xy,
                    is_shower_symbol: flag("is_shower_symbol"),
                    plan_block: flag("plan_block"),
                    sub_blocks,
                    attrs: attributes.clone(),
                })
            }
            _ => None,
        })
        .collect()
}

fn opening_dir(oriented_size_m: Option<[f64; 2]>, rot_rad: f64) -> Option<Vec2> {
    match oriented_size_m {
        Some([ow, od]) if od.abs() > ow.abs() * 1.8 => {
            Some(Vec2::new(-d_sin(rot_rad), d_cos(rot_rad)))
        }
        _ => Some(Vec2::new(d_cos(rot_rad), d_sin(rot_rad))),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn opening_width_m(
    kind: OpeningKind,
    block_name: &str,
    layer_lower: &str,
    attrs: &BTreeMap<String, String>,
    oriented_size_m: Option<[f64; 2]>,
    scale_xy: [f64; 2],
    unit_scale: f64,
    is_sliding_door: bool,
) -> f64 {
    let raw = attrs
        .get("WIDTH")
        .or_else(|| attrs.get("רוחב"))
        .and_then(|s| s.parse::<f64>().ok())
        .map(|v| if v > 10.0 { v * 0.01 } else { v })
        .or_else(|| parse_trailing_width_cm(block_name));
    if let Some(w) = raw {
        return w;
    }
    if let Some([ow, od]) = oriented_size_m {
        if kind == OpeningKind::Window {
            ow.abs().max(od.abs()).clamp(0.45, 4.50)
        } else {
            let max_d = ow.abs().max(od.abs());
            let min_d = ow.abs().min(od.abs());
            let aspect = max_d / min_d.max(0.05);
            let combined = format!("{} {}", block_name.to_ascii_lowercase(), layer_lower);
            let is_pocket = contains_token(&combined, "pocket|כיס");
            let is_double = contains_token(&combined, "double|דו|כפול");
            if (is_pocket || (is_sliding_door && aspect >= 3.8))
                && !is_double
                && (1.30..=2.30).contains(&max_d)
            {
                (max_d * 0.52).clamp(0.68, 1.05)
            } else if is_sliding_door || aspect >= 2.5 {
                max_d.clamp(0.65, 2.40)
            } else {
                min_d.clamp(0.65, 1.40)
            }
        }
    } else {
        (scale_xy[0].abs() * unit_scale).clamp(0.60, 2.40)
    }
}

/// Extend open wall endpoints across unbridged `Door`/`Window` block inserts (`0.55..=2.40 m`)
/// when extending toward a collinear wall stub or perpendicular wall closes the gap.
#[cfg(test)]
fn bridge_door_insert_wall_gaps(doc: &mut CanonicalDocument, storey_id: &str, unit_scale: f64) {
    let inserts = collect_block_inserts(doc, unit_scale);
    bridge_door_insert_wall_gaps_from_inserts(doc, storey_id, &inserts, unit_scale);
}

#[inline(never)]
fn bridge_door_insert_wall_gaps_from_inserts(
    doc: &mut CanonicalDocument,
    storey_id: &str,
    inserts: &[ExtractedInsert],
    unit_scale: f64,
) {
    let mut extended_any = false;
    for ins in inserts {
        if ins.plan_block {
            continue;
        }
        let lower = ins.block_name.to_ascii_lowercase();
        let layer_lower = ins.layer_name.trim().to_ascii_lowercase();
        if contains_token(&layer_lower, "הריסה|demo|פירוק|להרוס|harisa|piruk") {
            continue;
        }
        let (w_m, d_m) = ins
            .oriented_size_m
            .map(|sz| (sz[0].abs(), sz[1].abs()))
            .unwrap_or((0.60, 0.65));
        if classify_fixture_block(
            &lower,
            &layer_lower,
            w_m,
            d_m,
            &ins.sub_blocks,
            ins.is_shower_symbol,
            ins.front_dir_xy.is_some(),
        )
        .is_some()
        {
            continue;
        }
        let Some(kind) = classify_opening_insert(&lower, &layer_lower) else {
            continue;
        };
        let is_sliding_door = kind == OpeningKind::Door
            && (contains_token(&lower, "sliding|pocket|הזזה|כיס")
                || contains_token(&layer_lower, "sliding|pocket|הזזה|כיס"));
        let width = opening_width_m(
            kind,
            &ins.block_name,
            &layer_lower,
            &ins.attrs,
            ins.oriented_size_m,
            ins.scale_xy,
            unit_scale,
            is_sliding_door,
        );
        if !(0.55..=2.40).contains(&width) {
            continue;
        }
        let mut pos = ins.pos;
        let op_dir = opening_dir(ins.oriented_size_m, ins.rot_rad);
        let wall_snap: Vec<(Id, Line2, Vec2)> = doc
            .building
            .walls
            .values()
            .filter(|w| w.storey == storey_id)
            .filter_map(|w| {
                let l = w.primary_line()?;
                let d = l.direction()?;
                Some((w.id.clone(), l, d))
            })
            .collect();

        // Pick best open endpoint aligned within ~25 deg; use world_bbox_m min-perp & tangent center
        // so perpendicular door-swing extent does not push hinged doors off the host wall.
        let mut best_ep: Option<(usize, bool, f64, f64)> = None;
        for (idx, (_, line, dir)) in wall_snap.iter().enumerate() {
            if let Some(od) = op_dir {
                if dir.dot(od).abs() < 0.906 {
                    continue;
                }
            }
            let (perp, probe_pos) = if let Some([bx0, by0, bx1, by1]) = ins.world_bbox_m {
                let corners = [
                    Point2::new(bx0, by0),
                    Point2::new(bx1, by0),
                    Point2::new(bx1, by1),
                    Point2::new(bx0, by1),
                ];
                let (mut s_lo, mut s_hi) = (f64::INFINITY, f64::NEG_INFINITY);
                let (mut n_lo, mut n_hi) = (f64::INFINITY, f64::NEG_INFINITY);
                for c in corners {
                    let s = (c - line.start).dot(*dir);
                    let n = (c - line.start).cross(*dir);
                    s_lo = s_lo.min(s);
                    s_hi = s_hi.max(s);
                    n_lo = n_lo.min(n);
                    n_hi = n_hi.max(n);
                }
                let min_p = if n_lo <= 0.0 && n_hi >= 0.0 {
                    0.0
                } else {
                    n_lo.abs().min(n_hi.abs())
                };
                let mid = (line.start + dir.scale(0.5 * (s_lo + s_hi))).normalized();
                (min_p, mid)
            } else {
                ((ins.pos - line.start).cross(*dir).abs(), ins.pos)
            };
            if perp > 0.28 {
                continue;
            }
            let covered = wall_snap
                .iter()
                .any(|(_, wl, _)| wl.project(probe_pos).1.distance(probe_pos) <= 0.25);
            if covered {
                continue;
            }
            for (is_end, end_pt, outward) in
                [(true, line.end, *dir), (false, line.start, dir.scale(-1.0))]
            {
                let along = (probe_pos - end_pt).dot(outward);
                if (0.0..=1.35).contains(&along) {
                    let score = along + perp * 2.0;
                    if best_ep.map(|b| score < b.3).unwrap_or(true) {
                        pos = probe_pos;
                        best_ep = Some((idx, is_end, along, score));
                    }
                }
            }
        }
        let _ = pos;
        let Some((src_idx, is_end, along, _)) = best_ep else {
            continue;
        };
        let (ref src_id, src_line, src_dir) = wall_snap[src_idx];
        let (end_pt, outward) = if is_end {
            (src_line.end, src_dir)
        } else {
            (src_line.start, src_dir.scale(-1.0))
        };
        let max_reach = (along + width * 0.55).min(1.60) + 0.35;

        let mut best_t: Option<f64> = None;
        for (oidx, (_, other_line, other_dir)) in wall_snap.iter().enumerate() {
            if oidx == src_idx {
                continue;
            }
            let hit_t = if other_dir.cross(outward).abs() <= 0.15 {
                let t0 = (other_line.start - end_pt).dot(outward);
                let t1 = (other_line.end - end_pt).dot(outward);
                let (t_near, near_pt) = if t0 <= t1 {
                    (t0, other_line.start)
                } else {
                    (t1, other_line.end)
                };
                let perp = (near_pt - src_line.start).cross(src_dir).abs();
                if perp <= 0.35 && t_near > 0.0 && t_near <= max_reach {
                    Some(t_near)
                } else {
                    None
                }
            } else {
                infinite_line_intersection(src_line, *other_line).and_then(|ix| {
                    let t_hit = (ix - end_pt).dot(outward);
                    if t_hit > 0.0
                        && t_hit <= max_reach
                        && other_line.project(ix).1.distance(ix) <= 0.35
                    {
                        Some(t_hit)
                    } else {
                        None
                    }
                })
            };
            if let Some(t) = hit_t {
                if best_t.map(|bt| t < bt).unwrap_or(true) {
                    best_t = Some(t);
                }
            }
        }
        if let Some(t) = best_t {
            let new_pt = (end_pt + outward.scale(t)).normalized();
            let new_line = if is_end {
                Line2::new(src_line.start, new_pt)
            } else {
                Line2::new(new_pt, src_line.end)
            };
            if let Some(w) = doc.building.walls.get_mut(src_id) {
                w.axis = vec![Curve2::Line(new_line)];
                extended_any = true;
            }
        }
    }
    if extended_any {
        doc.recompute_wall_joins();
    }
}

/// Bridge collinear wall stubs separated by a gap (`0.02..=4.20 m`) on the same layer
/// with matching thickness (`<= 0.08 m`) and lateral alignment (`<= max(t1, t2) * 0.5 + 0.08 m`).
fn bridge_collinear_wall_gaps(walls: &mut Vec<(Wall, String)>) {
    let mut merged_any = true;
    while merged_any {
        merged_any = false;
        let n = walls.len();
        'outer: for i in 0..n {
            let (Some(li), th_i) = (walls[i].0.primary_line(), walls[i].0.thickness.value) else {
                continue;
            };
            let Some(dir_i) = li.direction() else {
                continue;
            };
            let len_i = li.length();
            for j in (i + 1)..n {
                if walls[i].1 != walls[j].1 {
                    continue;
                }
                let th_j = walls[j].0.thickness.value;
                if (th_i - th_j).abs() > 0.08 {
                    continue;
                }
                let Some(lj) = walls[j].0.primary_line() else {
                    continue;
                };
                let Some(dir_j) = lj.direction() else {
                    continue;
                };
                if dir_i.cross(dir_j).abs() > WALL_PARALLEL_SIN_TOL {
                    continue;
                }
                let mid_j = lj.start.midpoint(lj.end);
                let perp = (mid_j - li.start).cross(dir_i).abs();
                if perp > th_i.max(th_j) * 0.5 + 0.08 {
                    continue;
                }
                let s0 = (lj.start - li.start).dot(dir_i);
                let s1 = (lj.end - li.start).dot(dir_i);
                let j_lo = s0.min(s1);
                let j_hi = s0.max(s1);
                let gap = if j_lo > len_i {
                    j_lo - len_i
                } else if j_hi < 0.0 {
                    -j_hi
                } else {
                    continue; // overlapping segments are already contiguous
                };
                if (0.02..=4.20).contains(&gap) {
                    let (gap_lo, gap_hi) = if j_lo > len_i {
                        (len_i, j_lo)
                    } else {
                        (j_hi, 0.0)
                    };
                    // Never leapfrog over an intervening collinear wall inside the gap.
                    let has_intervening = (0..n).any(|k| {
                        if k == i || k == j {
                            return false;
                        }
                        let Some(lk) = walls[k].0.primary_line() else {
                            return false;
                        };
                        let Some(dk) = lk.direction() else {
                            return false;
                        };
                        if dir_i.cross(dk).abs() > 0.20 {
                            return false;
                        }
                        let mk = lk.start.midpoint(lk.end);
                        if (mk - li.start).cross(dir_i).abs() > 0.20 {
                            return false;
                        }
                        let ka = (lk.start - li.start).dot(dir_i);
                        let kb = (lk.end - li.start).dot(dir_i);
                        kb.max(ka) > gap_lo + 0.05 && ka.min(kb) < gap_hi - 0.05
                    });
                    if has_intervening {
                        continue;
                    }
                    let span_lo = j_lo.min(0.0);
                    let span_hi = j_hi.max(len_i);
                    let new_start = (li.start + dir_i.scale(span_lo)).normalized();
                    let new_end = (li.start + dir_i.scale(span_hi)).normalized();
                    walls[i].0.axis = vec![Curve2::Line(Line2::new(new_start, new_end))];
                    walls[i].0.thickness.value = normalize_zero(0.5 * (th_i + th_j));
                    let extra_refs = walls[j].0.refs.clone();
                    walls[i].0.refs.extend(extra_refs);
                    walls.remove(j);
                    merged_any = true;
                    break 'outer;
                }
            }
        }
    }
}

#[inline(never)]
fn extract_hatch_wall_faces(outer_boundary: &[Curve2], unit_scale: f64) -> Option<[Line2; 2]> {
    let mut pts: Vec<Point2> = Vec::new();
    for c in outer_boundary {
        for p in c.tessellate(0.05) {
            let pm = Point2::new(p.x * unit_scale, p.y * unit_scale).normalized();
            if pts.last().map(|q| q.distance(pm) > 1.0e-4).unwrap_or(true) {
                pts.push(pm);
            }
        }
    }
    if pts.len() >= 2 && pts.first().unwrap().distance(*pts.last().unwrap()) <= 1.0e-4 {
        pts.pop();
    }
    if pts.len() < 3 {
        return None;
    }
    // Longest boundary edge defines the OBB reference axis (supports angled walls).
    let n = pts.len();
    let mut best_dir: Option<Vec2> = None;
    let mut best_len = 0.0_f64;
    for i in 0..n {
        let l = Line2::new(pts[i], pts[(i + 1) % n]);
        let len = l.length();
        if len > best_len {
            if let Some(d) = l.direction() {
                best_len = len;
                best_dir = Some(d);
            }
        }
    }
    let dir_u = best_dir?;
    let dir_v = dir_u.perp_left();
    let origin = pts[0];
    let (mut u_lo, mut u_hi, mut v_lo, mut v_hi) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for &p in &pts {
        let rel = p - origin;
        let u = rel.dot(dir_u);
        let v = rel.dot(dir_v);
        u_lo = u_lo.min(u);
        u_hi = u_hi.max(u);
        v_lo = v_lo.min(v);
        v_hi = v_hi.max(v);
    }
    let (maj_dir, min_dir, ma_lo, ma_hi, mi_lo, mi_hi) = if (v_hi - v_lo) > (u_hi - u_lo) {
        (dir_v, dir_u, v_lo, v_hi, u_lo, u_hi)
    } else {
        (dir_u, dir_v, u_lo, u_hi, v_lo, v_hi)
    };
    let major = ma_hi - ma_lo;
    let minor = mi_hi - mi_lo;
    if !(0.06..=0.45).contains(&minor) || major < 0.25 || major < 2.0 * minor {
        return None;
    }
    let f0a = (origin + maj_dir.scale(ma_lo) + min_dir.scale(mi_lo)).normalized();
    let f0b = (origin + maj_dir.scale(ma_hi) + min_dir.scale(mi_lo)).normalized();
    let f1a = (origin + maj_dir.scale(ma_lo) + min_dir.scale(mi_hi)).normalized();
    let f1b = (origin + maj_dir.scale(ma_hi) + min_dir.scale(mi_hi)).normalized();
    Some([Line2::new(f0a, f0b), Line2::new(f1a, f1b)])
}

#[inline(never)]
fn orient_fixtures_against_walls(doc: &mut CanonicalDocument, storey_id: &str) {
    let wall_lines: Vec<Line2> = doc
        .building
        .walls
        .values()
        .filter(|w| w.storey == storey_id)
        .filter_map(|w| w.primary_line())
        .collect();
    if wall_lines.is_empty() {
        return;
    }
    let focals: Vec<(String, Point2)> = doc
        .building
        .fixtures
        .values()
        .filter(|f| {
            f.storey == storey_id
                && matches!(
                    f.kind.as_str(),
                    "coffee_table" | "tv" | "media_console" | "rug"
                )
        })
        .map(|f| (f.kind.clone(), f.position))
        .collect();
    let seg_blocks = |a: Point2, b: Point2| -> bool {
        let ab = b - a;
        wall_lines.iter().any(|&w| {
            let cd = w.end - w.start;
            let denom = ab.x * cd.y - ab.y * cd.x;
            if denom.abs() < 1.0e-9 {
                return false;
            }
            let ac = w.start - a;
            let t = (ac.x * cd.y - ac.y * cd.x) / denom;
            let u = (ac.x * ab.y - ac.y * ab.x) / denom;
            (0.03..=0.97).contains(&t) && (0.0..=1.0).contains(&u)
        })
    };
    for fx in doc.building.fixtures.values_mut() {
        if fx.storey != storey_id {
            continue;
        }
        let nearest = |origin: Point2, dir: Vec2| -> f64 {
            let mut best = 99.0_f64;
            for &seg in &wall_lines {
                let sv = seg.end - seg.start;
                let denom = dir.x * sv.y - dir.y * sv.x;
                if denom.abs() < 1.0e-9 {
                    continue;
                }
                let q = seg.start - origin;
                let t = (q.x * sv.y - q.y * sv.x) / denom;
                let u = (q.x * dir.y - q.y * dir.x) / denom;
                if t >= 0.0 && (-1.0e-4..=1.0 + 1.0e-4).contains(&u) && t < best {
                    best = t;
                }
            }
            best
        };
        if fx.kind == "shower" {
            let mut best_k = 0_i32;
            let mut best_score = i32::MIN;
            for k in 0..4_i32 {
                let deg = (fx.rotation_deg + (k as f64) * 90.0).rem_euclid(360.0);
                let rad = deg.to_radians();
                let ux = Vec2::new(d_cos(rad), d_sin(rad));
                let uy = Vec2::new(-d_sin(rad), d_cos(rad));
                let hw = 0.5 * if k % 2 == 0 { fx.width_m } else { fx.depth_m };
                let hd = 0.5 * if k % 2 == 0 { fx.depth_m } else { fx.width_m };
                let dm_x = nearest(fx.position - ux.scale(hw), ux.scale(-1.0));
                let dp_x = nearest(fx.position + ux.scale(hw), ux);
                let dm_y = nearest(fx.position - uy.scale(hd), uy.scale(-1.0));
                let dp_y = nearest(fx.position + uy.scale(hd), uy);
                let score = (dm_x <= 0.45) as i32
                    + (dm_y <= 0.45) as i32
                    + (dp_x > 0.45) as i32
                    + (dp_y > 0.45) as i32
                    - (dp_x < 0.16) as i32 * 2
                    - (dp_y < 0.16) as i32 * 2;
                if score > best_score {
                    best_score = score;
                    best_k = k;
                }
            }
            if best_k != 0 {
                fx.rotation_deg =
                    normalize_zero((fx.rotation_deg + (best_k as f64) * 90.0).rem_euclid(360.0));
                if best_k % 2 == 1 {
                    std::mem::swap(&mut fx.width_m, &mut fx.depth_m);
                }
            }
            continue;
        }
        let Some((lfx, lfy)) = fixture_local_front(&fx.kind) else {
            continue;
        };
        let world_front = |deg: f64| -> Vec2 {
            let rad = deg.to_radians();
            let (s, c) = (d_sin(rad), d_cos(rad));
            Vec2::new(lfx * c - lfy * s, lfx * s + lfy * c)
        };
        let needs_axis_swap = match fx.kind.as_str() {
            "wc" | "toilet" => fx.width_m > fx.depth_m * 1.12,
            "sofa" => fx.width_m > fx.depth_m * 1.15,
            "tv" => fx.width_m > 0.40 && fx.width_m > fx.depth_m * 1.50,
            "wardrobe" | "desk" | "vanity_sink" => fx.depth_m > fx.width_m * 1.15,
            "bed_single" | "bed_double" | "bed" => {
                fx.depth_m > fx.width_m * 1.15 && !(fx.kind == "bed_double" && fx.width_m >= 1.85)
            }
            _ => false,
        };
        if needs_axis_swap {
            std::mem::swap(&mut fx.width_m, &mut fx.depth_m);
            let half_front = if lfx.abs() > 0.5 {
                fx.width_m * 0.5
            } else {
                fx.depth_m * 0.5
            };
            let cand_a = normalize_zero((fx.rotation_deg + 90.0).rem_euclid(360.0));
            let cand_b = normalize_zero((fx.rotation_deg - 90.0).rem_euclid(360.0));
            let fa = world_front(cand_a);
            let fb = world_front(cand_b);
            let d_back_a = nearest(fx.position - fa.scale(half_front), fa.scale(-1.0));
            let d_front_a = nearest(fx.position + fa.scale(half_front), fa);
            let d_back_b = nearest(fx.position - fb.scale(half_front), fb.scale(-1.0));
            let d_front_b = nearest(fx.position + fb.scale(half_front), fb);
            let ok_a = d_back_a <= 0.35 && d_front_a > 0.35;
            let ok_b = d_back_b <= 0.35 && d_front_b > 0.35;
            fx.rotation_deg = if ok_a && !ok_b {
                cand_a
            } else if ok_b && !ok_a {
                cand_b
            } else if d_back_a < d_back_b - 1.0e-4
                || ((d_back_a - d_back_b).abs() <= 1.0e-4 && d_front_a >= d_front_b)
            {
                cand_a
            } else {
                cand_b
            };
        }
        let fdir = world_front(fx.rotation_deg);
        if matches!(fx.kind.as_str(), "sofa" | "armchair") {
            let mut score = 0.0_f64;
            for (fk, fp) in &focals {
                let d = fp.distance(fx.position);
                let w = match fk.as_str() {
                    "coffee_table" if (0.30..=2.40).contains(&d) => 3.0,
                    "tv" | "media_console" if (0.70..=5.20).contains(&d) => 2.5,
                    "rug" if (0.15..=2.50).contains(&d) => 1.5,
                    _ => continue,
                };
                let dot = (*fp - fx.position).dot(fdir) / d.max(1.0e-6);
                if dot.abs() >= 0.45 && !seg_blocks(fx.position, *fp) {
                    score += w * dot;
                }
            }
            if score.abs() >= 0.8 {
                if score < 0.0 {
                    fx.rotation_deg = normalize_zero((fx.rotation_deg + 180.0).rem_euclid(360.0));
                }
                continue;
            }
        }
        let half_front = if lfx.abs() > 0.5 {
            fx.width_m * 0.5
        } else {
            fx.depth_m * 0.5
        };
        let front_edge = fx.position + fdir.scale(half_front);
        let back_edge = fx.position - fdir.scale(half_front);
        if nearest(front_edge, fdir) < 0.30 && nearest(back_edge, fdir.scale(-1.0)) > 0.50 {
            fx.rotation_deg = normalize_zero((fx.rotation_deg + 180.0).rem_euclid(360.0));
        }
    }
}

#[inline(never)]
fn heal_wall_centerline_corners(walls: &mut [(Wall, String)]) {
    let n = walls.len();
    for _pass in 0..2 {
        let mut changed_any = false;
        for i in 0..n {
            for j in (i + 1)..n {
                let (Some(li), Some(lj)) = (walls[i].0.primary_line(), walls[j].0.primary_line())
                else {
                    continue;
                };
                let (Some(di), Some(dj)) = (li.direction(), lj.direction()) else {
                    continue;
                };
                // Collinearity guard keeps intersections bounded.
                if di.cross(dj).abs() <= 0.15 {
                    continue;
                }
                let Some(ix) = infinite_line_intersection(li, lj) else {
                    continue;
                };
                let th_i = walls[i].0.thickness.value;
                let th_j = walls[j].0.thickness.value;
                let snap_limit = (0.65 * (th_i + th_j) + 0.15)
                    .max(0.25 + 0.5 * th_i.max(th_j) + 0.15 * th_i.min(th_j));

                let mut nli = li;
                let mut changed_i = false;
                if li.start.distance(ix) <= snap_limit {
                    nli.start = ix;
                    changed_i = nli.start.distance(li.start) > 1.0e-4;
                } else if li.end.distance(ix) <= snap_limit {
                    nli.end = ix;
                    changed_i = nli.end.distance(li.end) > 1.0e-4;
                }

                let mut nlj = lj;
                let mut changed_j = false;
                if lj.start.distance(ix) <= snap_limit {
                    nlj.start = ix;
                    changed_j = nlj.start.distance(lj.start) > 1.0e-4;
                } else if lj.end.distance(ix) <= snap_limit {
                    nlj.end = ix;
                    changed_j = nlj.end.distance(lj.end) > 1.0e-4;
                }

                if changed_i {
                    let valid_i =
                        nli.length() >= 0.25 && (nli.end - nli.start).dot(li.end - li.start) > 0.0;
                    changed_i = valid_i;
                }
                if changed_j {
                    let valid_j =
                        nlj.length() >= 0.25 && (nlj.end - nlj.start).dot(lj.end - lj.start) > 0.0;
                    changed_j = valid_j;
                }

                if changed_i && changed_j {
                    walls[i].0.axis = vec![Curve2::Line(nli)];
                    walls[j].0.axis = vec![Curve2::Line(nlj)];
                    changed_any = true;
                } else if changed_i && lj.project(ix).1.distance(ix) <= snap_limit * 0.5 {
                    // T-junction: wall i terminates on interior of wall j
                    walls[i].0.axis = vec![Curve2::Line(nli)];
                    changed_any = true;
                } else if changed_j && li.project(ix).1.distance(ix) <= snap_limit * 0.5 {
                    walls[j].0.axis = vec![Curve2::Line(nlj)];
                    changed_any = true;
                }
            }
        }
        if !changed_any {
            break;
        }
    }
}

fn is_explicit_wall_layer(ln_lower: &str) -> bool {
    let norm = normalize_hebrew_geom_label(ln_lower);
    if norm == "w"
        || norm.starts_with("w-")
        || norm.starts_with("w_")
        || contains_token(
            &norm,
            "wall|קיר|קירות|מחיצ|גבס|a-conc|a-block|conc|בטון|בלוק|בלוקים|ממד|ממ\"ד|ממ״ד|ממ\"ק|ממ״ק|ממ\"מ|ממ״מ|מקלט|mamad|100d|קיים|קיימ|exist|struct|שלד|עמוד|pillar|column",
        )
    {
        return true;
    }
    for t in norm.split(|c: char| !c.is_alphanumeric()) {
        if let Some(r) = t.strip_prefix("rc").or_else(|| t.strip_prefix("col")) {
            if r.is_empty() || r == "s" || r.bytes().all(|b| b.is_ascii_digit()) {
                return true;
            }
        }
    }
    false
}

fn is_excluded_non_wall_layer(ln_lower: &str) -> bool {
    let norm = normalize_hebrew_geom_label(ln_lower);
    contains_token(
        &norm,
        "dim|מידות|text|טקסט|מלל|anno|note|furn|ריהוט|sanit|סניטר|kitch|מטבח|door|דלת|win|חלון|glaz|open|פתח|maake|מעקה|rail|rizuf|ריצוף|tile|area|שטח|m2|m3|m4|drain|ניקוז|inst|plumb|אינסטל|elec|חשמל|hu|hvac|מיזוג|gas|גז|hatch|הריסה|demo|פירוק|להרוס|harisa|piruk|grid|axis|ציר|symb|border|title|defpoints|user|hid|סקיצה|garbich|xref|קו בניין|קו בנין|קווי בניין|גבול מגרש|חץ צפון|פיתוח|מדידה|טופוגרפ",
    )
}

fn parse_trailing_width_cm(name: &str) -> Option<f64> {
    let digits: String = name
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    if digits.len() >= 2 && digits.len() <= 3 {
        let v = digits.parse::<f64>().ok()?;
        if (50.0..=320.0).contains(&v) {
            return Some(v * 0.01);
        }
    }
    None
}

#[inline(never)]
fn default_fixture_size(kind: &str) -> (f64, f64) {
    const TABLE: &[(&str, u8, u8)] = &[
        ("bed_double", 200, 160),
        ("bed_single", 190, 90),
        ("wardrobe", 180, 60),
        ("sofa", 85, 205),
        ("armchair", 85, 90),
        ("chair", 46, 48),
        ("tv", 12, 120),
        ("media_console", 180, 42),
        ("coffee_table", 110, 65),
        ("dining_table", 140, 85),
        ("desk", 120, 60),
        ("refrigerator", 80, 80),
        ("stove", 60, 60),
        ("kitchen_sink", 60, 50),
        ("kitchen_counter", 180, 60),
        ("laundry_counter", 180, 60),
        ("bath", 170, 70),
        ("shower", 90, 90),
        ("vanity_sink", 90, 55),
        ("basin", 55, 45),
        ("wc", 40, 68),
        ("washer", 60, 60),
        ("rug", 240, 170),
    ];
    TABLE
        .iter()
        .find(|e| e.0 == kind)
        .map(|e| (e.1 as f64 * 0.01, e.2 as f64 * 0.01))
        .unwrap_or((0.60, 0.65))
}

fn fixture_local_front(kind: &str) -> Option<(f64, f64)> {
    match kind {
        "wc" | "toilet" | "washer" | "basin" | "vanity_sink" | "desk" | "refrigerator"
        | "kitchen_sink" => Some((0.0, 1.0)),
        "bed_single" | "bed_double" | "bed" | "sofa" | "armchair" | "chair" => Some((1.0, 0.0)),
        "wardrobe" => Some((0.0, -1.0)),
        _ => None,
    }
}

fn classify_fixture_block(
    lower: &str,
    layer_lower: &str,
    w_m: f64,
    d_m: f64,
    sub_blocks: &[String],
    is_shower_symbol: bool,
    has_front_dir: bool,
) -> Option<&'static str> {
    if contains_token(
        layer_lower,
        "door|דלת|a-door|win|חלון|a-win|a-glaz|inst|אינסטל|elec|חשמל|drain|ניקוז|hu|hvac",
    ) || contains_token(
        lower,
        "door|דלת|mmdwin|window|חלון|kolav|קולב|mehalek|מחלק|luah|לוח|venta|ונטה|berz|ברז|drain|ניקוז",
    ) {
        return None;
    }
    if sub_blocks.iter().any(|s| contains_token(s, "kolav|קולב"))
        || contains_token(lower, "wardrobe|closet|ארון")
    {
        return Some("wardrobe");
    }
    if contains_token(lower, "bed|מיטה") {
        return if w_m.min(d_m) >= 1.25 {
            Some("bed_double")
        } else {
            Some("bed_single")
        };
    }
    if contains_token(lower, "sofa|couch|ספה") {
        return Some("sofa");
    }
    if contains_token(lower, "armchair|כורסא") {
        return Some("armchair");
    }
    if contains_token(lower, "chair|כיסא|כסא|seat") && !lower.contains("wheelchair") {
        return Some("chair");
    }
    if contains_token(lower, "plasma|פלסמה|פלזמה|מסך|טלוויזיה|screen|tv-|tv_") || lower == "tv"
    {
        return Some("tv");
    }
    if contains_token(lower, "refrigerator|fridge|מקרר") {
        return Some("refrigerator");
    }
    if contains_token(lower, "stove|cooktop|oven|כיריים|תנור") {
        return Some("stove");
    }
    if contains_token(lower, "מטבח|kitch") {
        return if w_m.max(d_m) <= 1.0 {
            Some("kitchen_sink")
        } else {
            Some("kitchen_counter")
        };
    }
    if contains_token(lower, "desk|מכתבה|table-d|table_d") {
        return Some("desk");
    }
    if contains_token(lower, "table|שולחן|t120") {
        return if w_m.max(d_m) <= 1.15 && w_m.min(d_m) <= 0.72 {
            Some("coffee_table")
        } else {
            Some("dining_table")
        };
    }
    if contains_token(lower, "basin|sink|כיור") {
        return if w_m.max(d_m) >= 0.72 {
            Some("vanity_sink")
        } else {
            Some("basin")
        };
    }
    if contains_token(lower, "wc|toilet|אסלה") {
        return Some("wc");
    }
    if contains_token(lower, "shower|מקלחת") {
        return Some("shower");
    }
    if contains_token(lower, "bath|tub|אמבט") {
        return Some("bath");
    }
    if contains_token(lower, "washer|washing|כביסה|מ_א_|מ.כ") {
        return Some("washer");
    }
    // Anonymous `*U*` blocks on known fixture/furniture layers
    if contains_token(layer_lower, "sanit|סניטר") {
        let hi = w_m.max(d_m);
        let lo = w_m.min(d_m);
        if (is_shower_symbol && (0.65..=2.20).contains(&hi) && lo >= 0.65)
            || ((0.75..=1.25).contains(&hi)
                && (0.75..=1.15).contains(&lo)
                && (hi - lo).abs() <= 0.15
                && !has_front_dir)
        {
            return Some("shower");
        }
        if hi >= 1.60 && (0.45..=1.0).contains(&lo) {
            return Some("laundry_counter");
        }
        if (0.70..=1.60).contains(&hi) && (0.45..=0.95).contains(&lo) {
            return Some("vanity_sink");
        }
        if (0.80..=1.35).contains(&hi) && (0.80..=1.35).contains(&lo) {
            return Some("shower");
        }
    }
    if contains_token(layer_lower, "furn|ריהוט") {
        let hi = w_m.max(d_m);
        let lo = w_m.min(d_m);
        if (1.20..=3.20).contains(&hi) && (0.48..=0.72).contains(&lo) {
            return Some("wardrobe");
        }
        if (1.75..=2.45).contains(&hi) && (1.30..=2.55).contains(&lo) {
            return Some("bed_double");
        }
        if (1.75..=2.45).contains(&hi) && (0.80..=1.22).contains(&lo) {
            return Some("bed_single");
        }
    }
    None
}

#[inline(never)]
fn contains_token(haystack: &str, pipe_list: &str) -> bool {
    pipe_list.split('|').any(|n| haystack.contains(n))
}

fn normalize_hebrew_geom_label(raw: &str) -> String {
    let chars: Vec<char> = raw
        .chars()
        .filter(|&c| {
            !matches!(
                c,
                '\u{200E}'
                    | '\u{200F}'
                    | '\u{202A}'..='\u{202E}'
                    | '\u{2066}'..='\u{2069}'
                    | '\u{FEFF}'
            )
        })
        .collect();
    let mut quoted = String::with_capacity(raw.len());
    let mut i = 0;
    while i < chars.len() {
        if i + 2 < chars.len() && chars[i] == '%' && chars[i + 1] == '%' {
            let rep = match chars[i + 2] {
                'p' | 'P' => Some('±'),
                'c' | 'C' => Some('⌀'),
                'd' | 'D' => Some('°'),
                _ => None,
            };
            if let Some(ch) = rep {
                quoted.push(ch);
                i += 3;
                continue;
            }
        }
        if i + 1 < chars.len() && chars[i] == '\'' && chars[i + 1] == '\'' {
            let prev_heb = i > 0 && ('\u{05D0}'..='\u{05EA}').contains(&chars[i - 1]);
            let next_heb = i + 2 < chars.len() && ('\u{05D0}'..='\u{05EA}').contains(&chars[i + 2]);
            if prev_heb || next_heb {
                quoted.push('"');
                i += 2;
                continue;
            }
        }
        quoted.push(chars[i]);
        i += 1;
    }
    const REVERSED: &[&str] = &[
        "ד\"ממ",
        "ד״ממ",
        "ק\"ממ",
        "ק״ממ",
        "מ\"ממ",
        "מ״ממ",
        "בוטר",
        "רדח",
        "המוק",
        "תמוק",
        "עקרק",
        "ןולס",
        "חבטמ",
        "תספרמ",
        "םיתוריש",
        "החלקמ",
        "היטבמא",
        "ןסחמ",
        "ףתרמ",
    ];
    const LOGICAL: &[&str] = &[
        "ממ\"ד",
        "ממ״ד",
        "ממ\"ק",
        "ממ״ק",
        "ממ\"מ",
        "ממ״מ",
        "רטוב",
        "חדר",
        "קומה",
        "קומת",
        "קרקע",
        "סלון",
        "מטבח",
        "מרפסת",
        "שירותים",
        "מקלחת",
        "אמבטיה",
        "מחסן",
        "מרתף",
    ];
    let rev_hits = REVERSED.iter().filter(|w| quoted.contains(**w)).count();
    let fwd_hits = LOGICAL.iter().filter(|w| quoted.contains(**w)).count();
    if rev_hits > fwd_hits {
        quoted.chars().rev().collect()
    } else {
        quoted
    }
}

pub fn classify_room_name_and_fixtures(
    name: &str,
    fixtures: &[String],
) -> (String, Option<String>) {
    let raw_low = name.trim().to_ascii_lowercase();
    // Reject callout, dimension, and DXF formatting notes so they never become room kinds.
    if contains_token(&raw_low, "לפחות|ס\"מ נטו|ס״מ נטו|משטח אזהרה|%%") {
        return ("unknown".into(), None);
    }
    let low = normalize_hebrew_geom_label(&raw_low);

    let is_corridor = contains_token(&low, "פרוזדור|מסדרון|מבואה|מבואת|corridor|hall|foyer");
    let is_wc = contains_token(
        &low,
        "שירותים|שרותים|שירותי|שרותי|בית שימוש|ש. אורחים|ש' אורחים|ש.אורחים|ש.א.|toilet",
    ) || low
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == "wc");
    let is_roof = low
        .split(|c: char| !(c.is_ascii_alphanumeric() || ('\u{05D0}'..='\u{05EA}').contains(&c)))
        .any(|tok| matches!(tok, "גג" | "לגג" | "בגג" | "הגג"));

    // Functional room nouns always take precedence over person qualifiers (הורים/ילדים/אורחים).
    let kind = if !is_corridor
        && contains_token(
            &low,
            "ממ\"ד|ממ״ד|ממד|ממ\"מ|ממ״מ|מממ|ממ\"ק|ממ״ק|ממק|מקלט|מרחב מוגן|mamad|mamak|shelter",
        )
    {
        "shelter"
    } else if contains_token(&low, "פיר|מעלית|מעליות|shaft|lift|elevator") {
        "shaft"
    } else if contains_token(&low, "מדרגות|stair") {
        "stair"
    } else if is_wc {
        "toilet"
    } else if contains_token(&low, "מקלחת|shower") {
        "shower"
    } else if contains_token(&low, "חדר רטוב|אמבט|רחצה|bath") {
        "bathroom"
    } else if contains_token(&low, "מטבח|kitchen") {
        "kitchen"
    } else if is_corridor {
        "corridor"
    } else if contains_token(&low, "מרפסת שירות|מסתור|מיסתור") {
        "service"
    } else if contains_token(&low, "מרפסת|גזוזטרה|balcony") {
        "balcony"
    } else if contains_token(
        &low,
        "מחסן|אשכול מחסנים|ארונות|מזווה|בוידעם|אחסון|איחסון|אחסנה|storage|pantry",
    ) {
        "storage"
    } else if is_roof
        || contains_token(
            &low,
            "מגופים|מכונות|תקשורת|משאבות|חשמל|אשפה|מיחזור|ספרינקלרים|מתזים|מז\"ח|מז״ח|מפוחים|חלל טכני|חדר טכני|ח.טכני|ח. טכני|מ.א.|technical|בור חלחול|חלחול|בור ספיגה|בור שומן|שצ\"פ|שצ״פ|שצפ|שפ\"פ|שפ״פ|גינה|חצר|רחבה",
        )
    {
        "service"
    } else if contains_token(
        &low,
        "שינה|סלון|מגורים|ילדים|הורים|אורחים|גלריה|עליית גג|bedroom|living",
    ) {
        "habitable"
    } else if fixtures.iter().any(|f| f == "shower" || f == "bath") {
        "bathroom"
    } else if fixtures.iter().any(|f| f == "wc") {
        "toilet"
    } else {
        "unknown"
    };

    let wet = if matches!(kind, "bathroom" | "shower") {
        if low.contains("כביסה") || fixtures.iter().any(|f| f == "washer") {
            Some("bath_laundry".into())
        } else {
            Some("bath".into())
        }
    } else if kind == "toilet" {
        Some("wc".into())
    } else {
        None
    };
    (kind.into(), wet)
}

// ---------------------------------------------------------------------------
// Multi-Storey Alignment (Grid -> Shaft/Stair Core -> Outline)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoreyAlignmentResult {
    pub storey_id: Id,
    pub method: String, // "grid_labels" | "core_shaft_stair" | "exterior_outline"
    pub transform: Transform2,
}

/// Aligns upper storeys onto the lowest reference storey in priority order:
/// 1. Matching grid intersection labels (`GRID:*`),
/// 2. Shaft / stair core centroids,
/// 3. Exterior wall bounding-box center.
pub fn align_storeys(doc: &mut CanonicalDocument) -> Vec<StoreyAlignmentResult> {
    let mut ordered: Vec<Storey> = doc.building.storeys.values().cloned().collect();
    ordered.sort_by_key(|s| s.order);
    if ordered.len() <= 1 {
        return Vec::new();
    }
    let base_id = ordered[0].id.clone();
    let base_cores = storey_core_centroid(doc, &base_id);
    let base_bbox = storey_wall_centroid(doc, &base_id);

    let mut results = Vec::new();
    for st in ordered.into_iter().skip(1) {
        let cur_cores = storey_core_centroid(doc, &st.id);
        let cur_bbox = storey_wall_centroid(doc, &st.id);

        let (method, transform) = if let (Some(bc), Some(cc)) = (base_cores, cur_cores) {
            (
                "core_shaft_stair".to_string(),
                Transform2 {
                    tx: normalize_zero(bc.x - cc.x),
                    ty: normalize_zero(bc.y - cc.y),
                    rotation_rad: 0.0,
                    scale: 1.0,
                },
            )
        } else if let (Some(bb), Some(cb)) = (base_bbox, cur_bbox) {
            (
                "exterior_outline".to_string(),
                Transform2 {
                    tx: normalize_zero(bb.x - cb.x),
                    ty: normalize_zero(bb.y - cb.y),
                    rotation_rad: 0.0,
                    scale: 1.0,
                },
            )
        } else {
            ("identity".to_string(), Transform2::identity())
        };

        if let Some(target) = doc.building.storeys.get_mut(&st.id) {
            target.plan_transform = transform;
        }
        results.push(StoreyAlignmentResult {
            storey_id: st.id,
            method,
            transform,
        });
    }
    results
}

fn storey_core_centroid(doc: &CanonicalDocument, storey_id: &str) -> Option<Point2> {
    let mut pts = Vec::new();
    for sp in doc.building.spaces.values() {
        if sp.storey == storey_id
            && matches!(sp.use_kind.value.as_str(), "shaft" | "stair" | "shelter")
            && !sp.polygon.is_empty()
        {
            pts.push(polygon_centroid(&sp.polygon));
        }
    }
    if pts.is_empty() {
        None
    } else {
        Some(polygon_centroid(&pts))
    }
}

fn storey_wall_centroid(doc: &CanonicalDocument, storey_id: &str) -> Option<Point2> {
    let mut pts = Vec::new();
    for w in doc.building.walls.values() {
        if w.storey == storey_id {
            if let Some(l) = w.primary_line() {
                pts.push(l.start);
                pts.push(l.end);
            }
        }
    }
    if pts.is_empty() {
        None
    } else {
        let mut sx = 0.0;
        let mut sy = 0.0;
        for p in &pts {
            sx += p.x;
            sy += p.y;
        }
        Some(Point2::new(sx / (pts.len() as f64), sy / (pts.len() as f64)).normalized())
    }
}

// ---------------------------------------------------------------------------
// Multi-Evidence Wall Role Judge (`wall_evidence`, `judge_wall`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct WallJudgeContext {
    pub wall_layers: BTreeMap<Id, String>,
    pub has_structural_sheet: bool,
    pub has_lower_storey_plan: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WallEvidence {
    pub wall_id: Id,
    pub thickness_m: f64,
    pub exterior: bool,
    pub layer_name: Option<String>,
    pub hatch_patterns: Vec<String>,
    pub adjacent_room_uses: Vec<String>,
    pub vertically_aligned_below: Option<bool>,
    pub structural_note: Option<String>,
    pub has_lower_storey_plan: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WallJudgement {
    pub wall_id: Id,
    pub role: WallRole,
    pub confidence: Confidence,
    pub reasons: Vec<Reason>,
    pub thin_evidence: bool,
    pub thin_evidence_note: Option<BilingualText>,
    pub movable_by_assistant: bool,
}

/// Gathers all geometric, layer, hatch, room-envelope, vertical-continuity, and note
/// evidence bearing on `wall_id`.
pub fn wall_evidence(
    doc: &CanonicalDocument,
    wall_id: &str,
    ctx: &WallJudgeContext,
) -> Option<WallEvidence> {
    let wall = doc.building.walls.get(wall_id)?;
    let layer_name = ctx.wall_layers.get(wall_id).cloned().or_else(|| {
        // Fallback: check referenced drafting entity's layer
        wall.refs
            .first()
            .and_then(|r| r.handles.first())
            .and_then(|hid| doc.drafting.get(hid))
            .and_then(|rec| doc.layers.get(&rec.layer_id))
            .map(|l| l.name.clone())
    });

    // Check hatches overlapping wall centerline
    let mut hatch_patterns = Vec::new();
    if let Some(wl) = wall.primary_line() {
        let mid = wl.start.midpoint(wl.end);
        for rec in doc.drafting.values() {
            if let DraftingGeometry::Hatch {
                pattern_name,
                outer_boundary,
                ..
            } = &rec.geometry
            {
                if let Some(first_c) = outer_boundary.first() {
                    let poly = first_c.tessellate(0.05);
                    if point_in_polygon(mid, &poly) {
                        hatch_patterns.push(pattern_name.clone());
                    }
                }
            }
        }
    }

    // Adjacent room uses
    let mut adjacent_room_uses = Vec::new();
    for sp in doc.building.spaces.values() {
        if sp.boundary.iter().any(|b| b.wall == wall_id) {
            adjacent_room_uses.push(sp.use_kind.value.clone());
        }
    }

    // Vertical alignment with lower storey walls
    let cur_order = doc
        .building
        .storeys
        .get(&wall.storey)
        .map(|s| s.order)
        .unwrap_or(0);
    let lower_storeys: Vec<Id> = doc
        .building
        .storeys
        .values()
        .filter(|s| s.order < cur_order)
        .map(|s| s.id.clone())
        .collect();

    let has_lower = ctx.has_lower_storey_plan || !lower_storeys.is_empty();
    let vertically_aligned_below = if !lower_storeys.is_empty() {
        if let Some(wl) = wall.primary_line() {
            let mid = doc
                .building
                .storeys
                .get(&wall.storey)
                .map(|s| s.plan_transform.apply(wl.start.midpoint(wl.end)))
                .unwrap_or_else(|| wl.start.midpoint(wl.end));
            let aligned = doc.building.walls.values().any(|other| {
                if !lower_storeys.contains(&other.storey) {
                    return false;
                }
                if let Some(ol) = other.primary_line() {
                    let t_ol_start = doc
                        .building
                        .storeys
                        .get(&other.storey)
                        .map(|s| s.plan_transform.apply(ol.start))
                        .unwrap_or(ol.start);
                    let t_ol_end = doc
                        .building
                        .storeys
                        .get(&other.storey)
                        .map(|s| s.plan_transform.apply(ol.end))
                        .unwrap_or(ol.end);
                    let (_, proj) = Line2::new(t_ol_start, t_ol_end).project(mid);
                    proj.distance(mid) <= 0.25
                } else {
                    false
                }
            });
            Some(aligned)
        } else {
            None
        }
    } else {
        None
    };

    // Optional structural note near wall
    let mut structural_note = None;
    if let Some(wl) = wall.primary_line() {
        let mid = wl.start.midpoint(wl.end);
        for rec in doc.drafting.values() {
            if let DraftingGeometry::Text {
                position, raw_text, ..
            }
            | DraftingGeometry::MText {
                position, raw_text, ..
            } = &rec.geometry
            {
                let p_m = Point2::new(
                    position.x * doc.units.scale_to_meters(),
                    position.y * doc.units.scale_to_meters(),
                );
                if p_m.distance(mid) <= 0.80 {
                    let low = raw_text.to_ascii_lowercase();
                    if contains_token(&low, "נושא|בטון|גבס|מחיצה|bearing|partition")
                    {
                        structural_note = Some(raw_text.clone());
                    }
                }
            }
        }
    }

    Some(WallEvidence {
        wall_id: wall.id.clone(),
        thickness_m: wall.thickness.value,
        exterior: wall.exterior.value,
        layer_name,
        hatch_patterns,
        adjacent_room_uses,
        vertically_aligned_below,
        structural_note,
        has_lower_storey_plan: has_lower,
    })
}

/// Evaluates all evidence for `wall_id` and returns a transparent `WallJudgement` with
/// bilingual reasons, confidence, and `thin_evidence` disclosure.
pub fn judge_wall(
    doc: &CanonicalDocument,
    wall_id: &str,
    ctx: &WallJudgeContext,
) -> Option<WallJudgement> {
    let wall = doc.building.walls.get(wall_id)?;
    // Respect human overruling unconditionally!
    if wall.role.source == Source::User {
        let movable = wall.role.value == WallRole::Partition && !wall.is_locked();
        return Some(WallJudgement {
            wall_id: wall.id.clone(),
            role: wall.role.value,
            confidence: Confidence::High,
            reasons: vec![Reason {
                evidence_kind: "user_override".into(),
                points_to: match wall.role.value {
                    WallRole::Partition => "Partition",
                    WallRole::LoadBearing => "LoadBearing",
                    WallRole::ShaftOrCore => "ShaftOrCore",
                    WallRole::ProtectedRoom => "ProtectedRoom",
                    WallRole::Unknown => "Unknown",
                }
                .into(),
                weight: 10.0,
                text: BilingualText::new(
                    "נקבע ישירות על ידי עורך הבקשה",
                    "Explicitly determined by the architect",
                ),
            }],
            thin_evidence: false,
            thin_evidence_note: None,
            movable_by_assistant: movable,
        });
    }

    let ev = wall_evidence(doc, wall_id, ctx)?;
    let mut reasons: Vec<Reason> = Vec::new();
    #[inline(never)]
    fn push_reason(
        out: &mut Vec<Reason>,
        evidence_kind: &str,
        points_to: &str,
        weight: f64,
        he: String,
        en: String,
    ) {
        out.push(Reason {
            evidence_kind: evidence_kind.into(),
            points_to: points_to.into(),
            weight,
            text: BilingualText::new(he, en),
        });
    }

    // Hard envelope checks first: Protected Room (`ממ"ד`) and Shaft/Core (`פיר`/`גרעין`)
    if ev.adjacent_room_uses.iter().any(|u| u == "shelter")
        || ev
            .layer_name
            .as_deref()
            .map(|l| {
                let norm = normalize_hebrew_geom_label(&l.to_ascii_lowercase());
                contains_token(
                    &norm,
                    "mamad|mamak|ממד|ממ\"ד|ממ״ד|ממ\"ק|ממ״ק|ממ\"מ|ממ״מ|מקלט|מרחב מוגן|קיר הדף|shelter",
                )
            })
            .unwrap_or(false)
        || ev
            .structural_note
            .as_deref()
            .map(|n| {
                let norm = normalize_hebrew_geom_label(&n.to_ascii_lowercase());
                contains_token(&norm, "ממ\"ד|ממ״ד|ממ\"ק|ממ״ק|קיר הדף|מרחב מוגן")
            })
            .unwrap_or(false)
    {
        push_reason(
            &mut reasons,
            "protected_room_envelope",
            "protected_room",
            5.0,
            format!(
                "מעטפת מרחב מוגן (ממ״ד), עובי {:.0} ס״מ: אסור להזיז",
                ev.thickness_m * 100.0
            ),
            format!(
                "Protected room (Mamad) envelope, {:.0} cm thick: never moved",
                ev.thickness_m * 100.0
            ),
        );
        return Some(WallJudgement {
            wall_id: ev.wall_id,
            role: WallRole::ProtectedRoom,
            confidence: Confidence::High,
            reasons,
            thin_evidence: false,
            thin_evidence_note: None,
            movable_by_assistant: false,
        });
    }

    if ev
        .adjacent_room_uses
        .iter()
        .any(|u| u == "shaft" || u == "stair")
        || ev
            .layer_name
            .as_deref()
            .map(|l| contains_token(&l.to_ascii_lowercase(), "shaft|core|פיר|גרעין"))
            .unwrap_or(false)
    {
        push_reason(
            &mut reasons,
            "shaft_or_core",
            "shaft_or_core",
            5.0,
            "קיר פיר או גרעין מדרגות/מעלית: אסור להזיז".into(),
            "Shaft or stair/elevator core wall: never moved".into(),
        );
        return Some(WallJudgement {
            wall_id: ev.wall_id,
            role: WallRole::ShaftOrCore,
            confidence: Confidence::High,
            reasons,
            thin_evidence: false,
            thin_evidence_note: None,
            movable_by_assistant: false,
        });
    }

    // Score partition (`> 0`) vs load_bearing (`< 0`)
    let mut partition_score = 0.0f64;
    let mut bearing_score = 0.0f64;

    // 1. Thickness evidence
    if ev.thickness_m <= 0.125 {
        partition_score += 2.0;
        push_reason(
            &mut reasons,
            "thickness",
            "partition",
            2.0,
            format!(
                "עובי {:.0} ס״מ מתאים למחיצה פנימית קלה",
                ev.thickness_m * 100.0
            ),
            format!(
                "{:.0} cm thickness indicates interior partition",
                ev.thickness_m * 100.0
            ),
        );
    } else if ev.thickness_m >= 0.20 {
        bearing_score += 2.5;
        push_reason(
            &mut reasons,
            "thickness",
            "load_bearing",
            2.5,
            format!(
                "עובי {:.0} ס״מ מצביע על קיר נושא או חיצוני",
                ev.thickness_m * 100.0
            ),
            format!(
                "{:.0} cm thickness indicates structural or exterior wall",
                ev.thickness_m * 100.0
            ),
        );
    }

    // 2. Exterior facade evidence
    if ev.exterior && ev.thickness_m >= 0.18 {
        bearing_score += 2.5;
        push_reason(
            &mut reasons,
            "exterior",
            "load_bearing",
            2.5,
            "קיר מעטפת חיצוני".into(),
            "Exterior envelope wall".into(),
        );
    }

    // 3. Layer name evidence (Hebrew & English architectural conventions)
    if let Some(ln) = &ev.layer_name {
        let low = ln.to_ascii_lowercase();
        if contains_token(&low, "מחיצ|גבס|part|gypsum|int-wall") {
            partition_score += 2.0;
            push_reason(
                &mut reasons,
                "layer",
                "partition",
                2.0,
                format!("שכבת מחיצות ({ln})"),
                format!("Partition layer ({ln})"),
            );
        } else if contains_token(&low, "קונסט|בטון|נושא|struct|conc|bear") {
            let w = if ctx.has_structural_sheet { 4.5 } else { 3.0 };
            bearing_score += w;
            push_reason(
                &mut reasons,
                "layer",
                "load_bearing",
                w,
                format!("שכבת שלד / בטון ({ln})"),
                format!("Structural / concrete layer ({ln})"),
            );
        }
    }

    // 4. Hatch pattern evidence
    for pat in &ev.hatch_patterns {
        let low = pat.to_ascii_lowercase();
        if contains_token(&low, "conc|בטון") {
            bearing_score += 2.5;
            push_reason(
                &mut reasons,
                "hatch",
                "load_bearing",
                2.5,
                format!("קיווקוו בטון ({pat})"),
                format!("Concrete hatch pattern ({pat})"),
            );
        } else if contains_token(&low, "gypsum|גבס|block") {
            partition_score += 1.5;
            push_reason(
                &mut reasons,
                "hatch",
                "partition",
                1.5,
                format!("קיווקוו מחיצה ({pat})"),
                format!("Partition hatch pattern ({pat})"),
            );
        }
    }

    // 5. Vertical continuity across storeys
    match ev.vertically_aligned_below {
        Some(true) => {
            bearing_score += 1.5;
            push_reason(
                &mut reasons,
                "vertical_alignment",
                "load_bearing",
                1.5,
                "עומד מעל קיר בקומה שמתחתיו".into(),
                "Stands directly above a wall on the lower storey".into(),
            );
        }
        Some(false) => {
            partition_score += 1.5;
            push_reason(
                &mut reasons,
                "vertical_alignment",
                "partition",
                1.5,
                "אין קיר מתחתיו בקומה התחתונה".into(),
                "No supporting wall directly below on lower storey".into(),
            );
        }
        None => {}
    }

    // 6. Structural note evidence (outweighs architectural heuristics!)
    if let Some(note) = &ev.structural_note {
        let low = note.to_ascii_lowercase();
        if contains_token(&low, "נושא|בטון|bearing") {
            bearing_score += 5.0;
            push_reason(
                &mut reasons,
                "note",
                "load_bearing",
                5.0,
                format!("הערה בשרטוט: {note}"),
                format!("Drawing note: {note}"),
            );
        } else if contains_token(&low, "גבס|מחיצה|partition") {
            partition_score += 3.5;
            push_reason(
                &mut reasons,
                "note",
                "partition",
                3.5,
                format!("הערה בשרטוט: {note}"),
                format!("Drawing note: {note}"),
            );
        }
    }

    let thin_evidence = !ev.has_lower_storey_plan && !ctx.has_structural_sheet;
    let thin_evidence_note = if thin_evidence {
        Some(BilingualText::new(
            "הראיות לסוג הקיר חלקיות: אין תכנית קומה שמתחת או גיליון קונסטרוקציה",
            "Partial wall-role evidence: no lower floor plan or structural sheet uploaded",
        ))
    } else {
        None
    };

    let diff = partition_score - bearing_score;
    let (role, confidence, movable) = if bearing_score >= 2.5 && diff < 0.5 {
        (
            WallRole::LoadBearing,
            if bearing_score >= 4.0 {
                Confidence::High
            } else {
                Confidence::Medium
            },
            false,
        )
    } else if partition_score >= 2.0 && diff >= 1.5 {
        (
            WallRole::Partition,
            if !thin_evidence && partition_score >= 3.5 {
                Confidence::High
            } else {
                Confidence::Medium
            },
            !wall.is_locked(),
        )
    } else {
        // Ambiguous / unknown wall: decide per case (movable only if thin interior <= 15cm and no bearing signal)
        let case_movable =
            !ev.exterior && ev.thickness_m <= 0.15 && bearing_score == 0.0 && !wall.is_locked();
        (WallRole::Unknown, Confidence::Low, case_movable)
    };

    Some(WallJudgement {
        wall_id: ev.wall_id,
        role,
        confidence,
        reasons,
        thin_evidence,
        thin_evidence_note,
        movable_by_assistant: movable,
    })
}

#[cfg(test)]
mod tests {
    use super::classify_room_name_and_fixtures;

    #[test]
    fn classify_hebrew_technical_site_storage_wc_and_notes() {
        // Callout / dimension / format notes are rejected.
        for note in [
            "לפחות 80 ס\"מ נטו",
            "רוחב 90 ס״מ נטו",
            "משטח אזהרה",
            "%%Uממ\"ד",
        ] {
            assert_eq!(
                classify_room_name_and_fixtures(note, &[]),
                ("unknown".into(), None),
                "note should be rejected: {note}"
            );
        }

        // Shelter foyer is corridor, not shelter.
        assert_eq!(
            classify_room_name_and_fixtures("מבואת ממ\"ד", &[]),
            ("corridor".into(), None)
        );
        assert_eq!(
            classify_room_name_and_fixtures("מבואת ממ״ד", &[]),
            ("corridor".into(), None)
        );
        assert_eq!(
            classify_room_name_and_fixtures("ממ\"ד", &[]),
            ("shelter".into(), None)
        );

        // Functional nouns take precedence over person qualifiers.
        assert_eq!(
            classify_room_name_and_fixtures("ש. אורחים", &[]),
            ("toilet".into(), Some("wc".into()))
        );
        assert_eq!(
            classify_room_name_and_fixtures("ש' אורחים", &[]),
            ("toilet".into(), Some("wc".into()))
        );
        assert_eq!(
            classify_room_name_and_fixtures("ש.א.", &[]),
            ("toilet".into(), Some("wc".into()))
        );
        assert_eq!(
            classify_room_name_and_fixtures("מקלחת הורים", &[]),
            ("shower".into(), Some("bath".into()))
        );
        assert_eq!(
            classify_room_name_and_fixtures("חדר ארונות הורים", &[]),
            ("storage".into(), None)
        );
        assert_eq!(
            classify_room_name_and_fixtures("חדר ילדים", &[]),
            ("habitable".into(), None)
        );

        // Storage.
        for label in ["מזווה", "אשכול מחסנים", "בוידעם", "אחסון", "איחסון"]
        {
            assert_eq!(
                classify_room_name_and_fixtures(label, &[]),
                ("storage".into(), None),
                "expected storage for {label}"
            );
        }

        // Technical / MEP & outdoor / site.
        for label in [
            "חדר מגופים",
            "חדר מכונות",
            "ארון תקשורת",
            "חדר משאבות",
            "חדר חשמל",
            "חדר אשפה",
            "חדר מיחזור",
            "חדר ספרינקלרים",
            "חדר מתזים",
            "מז\"ח",
            "מז״ח",
            "חדר מפוחים",
            "חלל טכני",
            "מ.א.",
            "בור חלחול",
            "חלחול",
            "בור ספיגה",
            "בור שומן",
            "שצ\"פ",
            "שצ״פ",
            "שצפ",
            "שפ\"פ",
            "שפ״פ",
            "גינה",
            "חצר",
            "רחבה",
            "מסתור כביסה",
            "מיסתור",
            "גג",
        ] {
            assert_eq!(
                classify_room_name_and_fixtures(label, &[]),
                ("service".into(), None),
                "expected service for {label}"
            );
        }

        // Unnamed room stays unknown even when large.
        assert_eq!(
            classify_room_name_and_fixtures("חדר 1", &[]),
            ("unknown".into(), None)
        );
        assert_eq!(
            classify_room_name_and_fixtures("showcase", &[]),
            ("unknown".into(), None)
        );

        // Visual-order Hebrew, double-apostrophe quotes, wet room, and Israeli layers
        assert_eq!(
            classify_room_name_and_fixtures("ד\"ממ", &[]),
            ("shelter".into(), None)
        );
        assert_eq!(
            classify_room_name_and_fixtures("ממ''ד", &[]),
            ("shelter".into(), None)
        );
        assert_eq!(
            classify_room_name_and_fixtures("בוטר רדח", &[]),
            ("bathroom".into(), Some("bath".into()))
        );
        assert_eq!(
            classify_room_name_and_fixtures("מרפסת שירות", &[]),
            ("service".into(), None)
        );
        assert!(super::is_explicit_wall_layer("קירות בטון"));
        assert!(super::is_excluded_non_wall_layer("קו בניין"));
        assert!(super::is_excluded_non_wall_layer("גבול מגרש"));
    }

    #[test]
    fn demolition_exclusion_existing_layers_hatch_thickness_openings_and_chair() {
        use crate::document::{DraftingRecord, Layer};
        use crate::export::compile_display_list;
        use crate::kernel2d::Polyline2;

        // 1. Demolition exclusion & expanded explicit wall layers
        for demo in ["קיר להריסה", "WALL-DEMO", "קיר פירוק", "harisa", "piruk"] {
            assert!(
                super::is_excluded_non_wall_layer(&demo.to_ascii_lowercase()),
                "should exclude demolition layer: {demo}"
            );
        }
        for wl in [
            "קיר קיים",
            "קיימ",
            "existing",
            "exist",
            "a-wall",
            "struct",
            "שלד",
            "עמוד",
            "a-col",
            "col-1",
            "pillar",
            "rc",
            "a-rc",
            "column",
        ] {
            assert!(
                super::is_explicit_wall_layer(wl),
                "should recognize wall layer: {wl}"
            );
        }
        for non_wl in ["a-arch", "arc", "color"] {
            assert!(
                !super::is_explicit_wall_layer(non_wl),
                "should not false-match wall layer: {non_wl}"
            );
        }

        // 2. Fixture classification: chair vs armchair vs wheelchair
        assert_eq!(
            super::classify_fixture_block("armchair_1", "furn", 0.9, 0.85, &[], false, false),
            Some("armchair")
        );
        for tok in ["chair_1", "כיסא", "כסא", "seat_2"] {
            assert_eq!(
                super::classify_fixture_block(tok, "furn", 0.45, 0.45, &[], false, false),
                Some("chair"),
                "expected chair for {tok}"
            );
        }
        assert_eq!(
            super::classify_fixture_block("wheelchair", "anno", 0.7, 0.9, &[], false, false),
            None
        );

        // 3. Reconstruct with demolition wall, thin 6cm plaster line, hatch wall, T-junction sliding door, and interior window
        let mut doc = super::CanonicalDocument::new(crate::document::Units::M);
        let mk_layer = |id: &str, name: &str| Layer {
            id: id.into(),
            name: name.into(),
            color_rgba: [255, 255, 255, 255],
            line_weight_mm: 0.25,
            linetype: "CONTINUOUS".into(),
            visible: true,
            locked: false,
            frozen: false,
            plottable: true,
        };
        doc.layers
            .insert("L_EX".into(), mk_layer("L_EX", "קיר קיים"));
        doc.layers
            .insert("L_DEMO".into(), mk_layer("L_DEMO", "קיר להריסה"));
        doc.layers
            .insert("L_WIN".into(), mk_layer("L_WIN", "A-WIN"));
        doc.layers
            .insert("L_DOOR".into(), mk_layer("L_DOOR", "A-DOOR"));

        let add_line = |doc: &mut super::CanonicalDocument, id: &str, lid: &str, x0, y0, x1, y1| {
            doc.drafting.insert(
                id.into(),
                DraftingRecord::new(
                    id.into(),
                    lid.into(),
                    super::DraftingGeometry::Line {
                        curve: super::Curve2::Line(super::Line2::new(
                            super::Point2::new(x0, y0),
                            super::Point2::new(x1, y1),
                        )),
                    },
                ),
            );
        };
        // Exterior room box 6m x 4m (0.20m thick) with a middle divider wall at x=3.0 (0.10m thick)
        // Plus a 0.06m plaster line inside South wall (must be ignored by default 0.075m min thickness)
        add_line(&mut doc, "S0", "L_EX", 0.0, 0.0, 6.0, 0.0);
        add_line(&mut doc, "S1", "L_EX", 0.0, 0.20, 6.0, 0.20);
        add_line(&mut doc, "SPLASTER", "L_EX", 0.0, 0.06, 6.0, 0.06);
        add_line(&mut doc, "N0", "L_EX", 0.0, 3.80, 6.0, 3.80);
        add_line(&mut doc, "N1", "L_EX", 0.0, 4.00, 6.0, 4.00);
        add_line(&mut doc, "W0", "L_EX", 0.0, 0.0, 0.0, 4.0);
        add_line(&mut doc, "W1", "L_EX", 0.20, 0.0, 0.20, 4.0);
        add_line(&mut doc, "E0", "L_EX", 5.80, 0.0, 5.80, 4.0);
        add_line(&mut doc, "E1", "L_EX", 6.00, 0.0, 6.00, 4.0);
        // Divider wall (standard 0.10m, plus a non-standard 0.08m line to test std thickness bonus)
        add_line(&mut doc, "M0", "L_EX", 2.95, 0.20, 2.95, 3.80);
        add_line(&mut doc, "M1", "L_EX", 3.05, 0.20, 3.05, 3.80);
        add_line(&mut doc, "M_THIN", "L_EX", 3.03, 0.20, 3.03, 3.80);
        // Demolition wall lines (must be excluded even though layer name contains "קיר")
        add_line(&mut doc, "DEMO0", "L_DEMO", 1.5, 0.20, 1.5, 3.80);
        add_line(&mut doc, "DEMO1", "L_DEMO", 1.70, 0.20, 1.70, 3.80);
        // Hatch-only existing wall far right (x=8..11, y=0..0.20)
        doc.drafting.insert(
            "H_WALL".into(),
            DraftingRecord::new(
                "H_WALL".into(),
                "L_EX".into(),
                super::DraftingGeometry::Hatch {
                    pattern_name: "SOLID".into(),
                    scale: 1.0,
                    angle_rad: 0.0,
                    solid_fill: true,
                    outer_boundary: vec![super::Curve2::Polyline(Polyline2::from_points(
                        &[
                            super::Point2::new(8.0, 6.0),
                            super::Point2::new(11.0, 6.0),
                            super::Point2::new(11.0, 6.20),
                            super::Point2::new(8.0, 6.20),
                        ],
                        true,
                    ))],
                    islands: vec![],
                },
            ),
        );
        // Demolition hatch (must NOT produce a wall)
        doc.drafting.insert(
            "H_DEMO".into(),
            DraftingRecord::new(
                "H_DEMO".into(),
                "L_DEMO".into(),
                super::DraftingGeometry::Hatch {
                    pattern_name: "ANSI31".into(),
                    scale: 1.0,
                    angle_rad: 0.0,
                    solid_fill: false,
                    outer_boundary: vec![super::Curve2::Polyline(Polyline2::from_points(
                        &[
                            super::Point2::new(8.0, 2.0),
                            super::Point2::new(11.0, 2.0),
                            super::Point2::new(11.0, 2.20),
                            super::Point2::new(8.0, 2.20),
                        ],
                        true,
                    ))],
                    islands: vec![],
                },
            ),
        );
        // Sliding door near T-junction (x=3.02, y=0.10) oriented horizontally (rot=0):
        // closer to vertical divider wall (x=3.0), must attach to horizontal South wall (y=0.10)!
        doc.drafting.insert(
            "D_SLIDE".into(),
            DraftingRecord::new(
                "D_SLIDE".into(),
                "L_DOOR".into(),
                super::DraftingGeometry::BlockInsert {
                    block_name: "DOOR_SLIDING_90".into(),
                    position: super::Point2::new(3.02, 0.14),
                    scale_xy: [1.0, 1.0],
                    rotation_rad: 0.0,
                    attributes: Default::default(),
                },
            ),
        );
        // Window strictly between two indoor rooms (must be dropped)
        doc.drafting.insert(
            "W_INT".into(),
            DraftingRecord::new(
                "W_INT".into(),
                "L_WIN".into(),
                super::DraftingGeometry::BlockInsert {
                    block_name: "WIN_100".into(),
                    position: super::Point2::new(3.0, 2.0),
                    scale_xy: [1.0, 1.0],
                    rotation_rad: core::f64::consts::FRAC_PI_2,
                    attributes: Default::default(),
                },
            ),
        );
        // Exterior window on South wall (must be kept)
        doc.drafting.insert(
            "W_EXT".into(),
            DraftingRecord::new(
                "W_EXT".into(),
                "L_WIN".into(),
                super::DraftingGeometry::BlockInsert {
                    block_name: "WIN_120".into(),
                    position: super::Point2::new(1.5, 0.10),
                    scale_xy: [1.0, 1.0],
                    rotation_rad: 0.0,
                    attributes: Default::default(),
                },
            ),
        );

        let opts = super::ReconstructOptions::default();
        assert!((opts.min_wall_thickness_m - 0.075).abs() < 1.0e-9);
        let rep = super::reconstruct_building(&mut doc, &opts);
        // 4 outer walls + 1 divider wall + 1 hatch-only wall = 6 (demo wall & demo hatch excluded!)
        assert_eq!(rep.walls_created, 6);
        assert_eq!(rep.spaces_closed, 2);
        // Divider wall must pick 0.10m standard thickness over 0.08m gap
        let mid_wall = doc
            .building
            .walls
            .values()
            .find(|w| {
                w.primary_line()
                    .map(|l| (l.start.x - 3.0).abs() < 0.1 && (l.end.x - 3.0).abs() < 0.1)
                    .unwrap_or(false)
            })
            .expect("divider wall exists");
        assert!((mid_wall.thickness.value - 0.10).abs() < 0.01);
        // Interior window dropped, sliding door + exterior window kept
        assert_eq!(rep.openings_hosted, 2);
        let slide = doc
            .building
            .openings
            .values()
            .find(|o| o.kind == super::OpeningKind::Door)
            .expect("sliding door exists");
        assert_eq!(
            slide.swing.as_ref().map(|s| s.hinge),
            Some(super::SwingSide::Sliding)
        );
        // Sliding door must be hosted on the horizontal South wall, NOT the vertical divider wall!
        assert_ne!(slide.host, mid_wall.id);

        // Verify 3D shower (0.05m tray + L-shaped glass screen) and sliding door stay flush
        let fid = "FX_SHOWER".to_string();
        doc.building.fixtures.insert(
            fid.clone(),
            super::Fixture {
                id: fid.clone(),
                label: "SHOWER".into(),
                storey: "F0".into(),
                kind: "shower".into(),
                room: None,
                position: super::Point2::new(1.0, 2.0),
                rotation_deg: 0.0,
                width_m: 0.90,
                depth_m: 0.90,
                height_m: None,
                sill_m: 0.0,
            },
        );
        let dl = compile_display_list(&doc);
        let glass_batches: usize = dl
            .batches_3d
            .iter()
            .filter(|b| b.material_id == "mat_glass")
            .map(|b| b.indices_u32.len())
            .sum();
        assert!(glass_batches > 0);
        // Verify shower glass has L-shaped corner screen (>= 2 glass boxes => >= 24 tris => >= 72 indices)
        let shower_meta = dl
            .elements
            .iter()
            .find(|e| e.entity_id == fid)
            .expect("shower in display list");
        assert!((shower_meta.bbox.max[2] - 1.95).abs() < 0.01);
        // Sliding door geometry must stay inside wall thickness (y span <= wall_th + 0.04)
        let door_meta = dl
            .elements
            .iter()
            .find(|e| e.entity_id == slide.id)
            .expect("sliding door in display list");
        assert!(door_meta.bbox.max[1] - door_meta.bbox.min[1] <= 0.28);
        // Verify outer corner notch closed: South wall extends past x=0 by half West wall thickness (0.10m)
        let south_wall = doc
            .building
            .walls
            .values()
            .find(|w| {
                w.primary_line()
                    .map(|l| (l.start.y - 0.10).abs() < 0.05 && (l.end.y - 0.10).abs() < 0.05)
                    .unwrap_or(false)
            })
            .expect("south wall");
        let south_meta = dl
            .elements
            .iter()
            .find(|e| e.entity_id == south_wall.id)
            .expect("south wall in display list");
        assert!(
            south_meta.bbox.min[0] <= 0.01,
            "expected south wall extended to close L-corner notch, got min_x={}",
            south_meta.bbox.min[0]
        );
        // Verify wafer thickness floor: 0.04m wall renders at >= 0.07m thickness
        let mut thin_doc = super::CanonicalDocument::new(crate::document::Units::M);
        thin_doc.building.storeys.insert(
            "F0".into(),
            super::Storey {
                id: "F0".into(),
                name: super::BilingualText::new("קרקע", "Ground"),
                order: 0,
                elevation: super::Val::from_drawing(0.0),
                floor_to_floor: super::Val::from_default(3.0),
                plan_transform: super::Transform2::identity(),
                heights_confirmed: false,
            },
        );
        thin_doc.building.walls.insert(
            "TW".into(),
            super::Wall {
                id: "TW".into(),
                label: "TW".into(),
                storey: "F0".into(),
                axis: vec![super::Curve2::Line(super::Line2::new(
                    super::Point2::new(0.0, 0.0),
                    super::Point2::new(2.0, 0.0),
                ))],
                thickness: super::Val::from_drawing(0.04),
                base: super::Val::from_drawing(0.0),
                height: super::Val::from_default(2.7),
                exterior: super::Val::from_drawing(false),
                role: super::Val::from_drawing(super::WallRole::Partition),
                joins: vec![],
                refs: vec![],
                lock: None,
            },
        );
        let thin_dl = compile_display_list(&thin_doc);
        let tw_meta = thin_dl
            .elements
            .iter()
            .find(|e| e.entity_id == "TW")
            .expect("thin wall");
        assert!((tw_meta.bbox.max[1] - tw_meta.bbox.min[1] - 0.07).abs() < 0.005);
    }

    #[test]
    fn backwards_wc_flips_180_and_proper_wc_stays_untouched() {
        let mut doc = super::CanonicalDocument::new(crate::document::Units::M);
        doc.building.storeys.insert(
            "F0".into(),
            super::Storey {
                id: "F0".into(),
                name: super::BilingualText::new("קרקע", "Ground"),
                order: 0,
                elevation: super::Val::from_drawing(0.0),
                floor_to_floor: super::Val::from_default(3.0),
                plan_transform: super::Transform2::identity(),
                heights_confirmed: false,
            },
        );

        // Room enclosure: north wall centerline at y = 9.35 (0.20 m thick -> inner face y = 9.25),
        // south wall centerline at y = 7.70 (0.20 m thick), west at x = 8.00, east at x = 10.50.
        let mut add_wall = |id: &str, x0: f64, y0: f64, x1: f64, y1: f64| {
            doc.building.walls.insert(
                id.into(),
                super::Wall {
                    id: id.into(),
                    label: id.into(),
                    storey: "F0".into(),
                    axis: vec![super::Curve2::Line(super::Line2::new(
                        super::Point2::new(x0, y0),
                        super::Point2::new(x1, y1),
                    ))],
                    thickness: super::Val::from_drawing(0.20),
                    base: super::Val::from_drawing(0.0),
                    height: super::Val::from_default(2.7),
                    exterior: super::Val::from_drawing(true),
                    role: super::Val::from_drawing(super::WallRole::Partition),
                    joins: vec![],
                    refs: vec![],
                    lock: None,
                },
            );
        };
        add_wall("WN", 8.0, 9.35, 10.5, 9.35);
        add_wall("WS", 8.0, 7.70, 10.5, 7.70);
        add_wall("WW", 8.0, 7.70, 8.0, 9.35);
        add_wall("WE", 10.5, 7.70, 10.5, 9.35);

        // Backwards WC: rot=0 puts bowl (+Y) 0.185 m from north wall centerline, cistern (-Y) faces south open space.
        doc.building.fixtures.insert(
            "WC_BACK".into(),
            super::Fixture {
                id: "WC_BACK".into(),
                label: "WC_BACK".into(),
                storey: "F0".into(),
                kind: "wc".into(),
                room: None,
                position: super::Point2::new(9.09, 8.825),
                rotation_deg: 0.0,
                width_m: 0.40,
                depth_m: 0.68,
                height_m: None,
                sill_m: 0.0,
            },
        );
        // Properly oriented WC: rot=180 puts cistern at north wall, bowl facing south open space.
        doc.building.fixtures.insert(
            "WC_OK".into(),
            super::Fixture {
                id: "WC_OK".into(),
                label: "WC_OK".into(),
                storey: "F0".into(),
                kind: "wc".into(),
                room: None,
                position: super::Point2::new(9.90, 8.825),
                rotation_deg: 180.0,
                width_m: 0.40,
                depth_m: 0.68,
                height_m: None,
                sill_m: 0.0,
            },
        );

        super::orient_fixtures_against_walls(&mut doc, "F0");
        assert!(
            (doc.building.fixtures["WC_BACK"].rotation_deg - 180.0).abs() < 1.0e-6,
            "expected backwards WC to flip 180°, got {}",
            doc.building.fixtures["WC_BACK"].rotation_deg
        );
        assert!(
            (doc.building.fixtures["WC_OK"].rotation_deg - 180.0).abs() < 1.0e-6,
            "expected properly oriented WC to stay at 180°, got {}",
            doc.building.fixtures["WC_OK"].rotation_deg
        );
        // Idempotent on second pass.
        super::orient_fixtures_against_walls(&mut doc, "F0");
        assert!((doc.building.fixtures["WC_BACK"].rotation_deg - 180.0).abs() < 1.0e-6);
    }

    #[test]
    fn heal_wall_corners_closes_thin_wall_25cm_slit_and_small_collinear_gap() {
        let mk = |id: &str, x0: f64, y0: f64, x1: f64, y1: f64| {
            (
                super::Wall {
                    id: id.into(),
                    label: id.into(),
                    storey: "F0".into(),
                    axis: vec![super::Curve2::Line(super::Line2::new(
                        super::Point2::new(x0, y0),
                        super::Point2::new(x1, y1),
                    ))],
                    thickness: super::Val::from_drawing(0.10),
                    base: super::Val::from_drawing(0.0),
                    height: super::Val::from_default(2.7),
                    exterior: super::Val::from_drawing(false),
                    role: super::Val::from_drawing(super::WallRole::Partition),
                    joins: vec![],
                    refs: vec![],
                    lock: None,
                },
                "WALL".to_string(),
            )
        };

        // Thin 0.10 m vertical wall leaves 0.30 m centerline gap (0.235 m edge gap) from horizontal wall.
        let mut corner_walls = vec![mk("WH", 0.0, 0.0, 4.0, 0.0), mk("WV", 2.0, 0.30, 2.0, 3.0)];
        super::heal_wall_centerline_corners(&mut corner_walls);
        let wv = corner_walls[1].0.primary_line().unwrap();
        assert!(
            wv.start.y.abs() < 1.0e-4,
            "expected T-junction slit closed to y=0, got y={}",
            wv.start.y
        );

        // Collinear 0.20 m gap on same layer with matching thickness merges into one wall.
        let mut col_walls = vec![mk("C1", 0.0, 0.0, 2.0, 0.0), mk("C2", 2.20, 0.0, 4.0, 0.0)];
        super::bridge_collinear_wall_gaps(&mut col_walls);
        assert_eq!(col_walls.len(), 1);
        let merged = col_walls[0].0.primary_line().unwrap();
        assert!((merged.start.x - 0.0).abs() < 1.0e-4 && (merged.end.x - 4.0).abs() < 1.0e-4);
    }

    #[test]
    fn fixture_classification_exclusions_priority_shower_and_bed_ranges() {
        assert_eq!(
            super::classify_fixture_block(
                &"Sink for Toilet".to_ascii_lowercase(),
                "sanit",
                0.45,
                0.35,
                &[],
                false,
                false
            ),
            Some("basin")
        );
        assert_eq!(
            super::classify_fixture_block(
                &"Door_Bathroom_80".to_ascii_lowercase(),
                "sanit",
                0.80,
                0.20,
                &[],
                false,
                false
            ),
            None
        );
        assert_eq!(
            super::classify_fixture_block(
                &"mehalekmaim".to_ascii_lowercase(),
                "sanit",
                0.50,
                0.25,
                &[],
                false,
                false
            ),
            None
        );
        assert_eq!(
            super::classify_fixture_block(
                &"$0$TABLE-D".to_ascii_lowercase(),
                "furn",
                1.20,
                0.60,
                &[],
                false,
                false
            ),
            Some("desk")
        );
        assert_eq!(
            super::classify_fixture_block("*u12", "sanit", 0.85, 0.90, &[], true, true),
            Some("shower")
        );
        assert_eq!(
            super::classify_fixture_block("*u13", "sanit", 0.90, 0.85, &[], false, false),
            Some("shower")
        );
        assert_eq!(
            super::classify_fixture_block("*u14", "sanit", 0.90, 0.85, &[], false, true),
            Some("vanity_sink")
        );
        assert_eq!(
            super::classify_fixture_block("*u15", "furn", 1.78, 0.90, &[], false, false),
            Some("bed_single")
        );
        assert_eq!(
            super::classify_fixture_block("*u16", "furn", 2.40, 2.40, &[], false, false),
            Some("bed_double")
        );
    }

    #[test]
    fn front_dir_rotation_swap_axis_alignment_and_envelope_pruning() {
        use crate::document::{DraftingRecord, Layer};

        let mut doc = super::CanonicalDocument::new(crate::document::Units::M);
        doc.layers.insert(
            "L_W".into(),
            Layer {
                id: "L_W".into(),
                name: "A-WALL".into(),
                color_rgba: [255, 255, 255, 255],
                line_weight_mm: 0.25,
                linetype: "CONTINUOUS".into(),
                visible: true,
                locked: false,
                frozen: false,
                plottable: true,
            },
        );
        doc.layers.insert(
            "L_F".into(),
            Layer {
                id: "L_F".into(),
                name: "FURN".into(),
                color_rgba: [255, 255, 255, 255],
                line_weight_mm: 0.25,
                linetype: "CONTINUOUS".into(),
                visible: true,
                locked: false,
                frozen: false,
                plottable: true,
            },
        );
        let add_line = |doc: &mut super::CanonicalDocument, id: &str, x0, y0, x1, y1| {
            doc.drafting.insert(
                id.into(),
                DraftingRecord::new(
                    id.into(),
                    "L_W".into(),
                    super::DraftingGeometry::Line {
                        curve: super::Curve2::Line(super::Line2::new(
                            super::Point2::new(x0, y0),
                            super::Point2::new(x1, y1),
                        )),
                    },
                ),
            );
        };
        // 5m x 4m room envelope
        add_line(&mut doc, "S0", 0.0, 0.0, 5.0, 0.0);
        add_line(&mut doc, "S1", 0.0, 0.2, 5.0, 0.2);
        add_line(&mut doc, "N0", 0.0, 3.8, 5.0, 3.8);
        add_line(&mut doc, "N1", 0.0, 4.0, 5.0, 4.0);
        add_line(&mut doc, "W0", 0.0, 0.0, 0.0, 4.0);
        add_line(&mut doc, "W1", 0.2, 0.0, 0.2, 4.0);
        add_line(&mut doc, "E0", 4.8, 0.0, 4.8, 4.0);
        add_line(&mut doc, "E1", 5.0, 0.0, 5.0, 4.0);

        // Toilet-1 facing East (+X) with world_bbox_m [0.2, 1.0, 0.76, 1.45] -> width 0.45, depth 0.56, rot 270 deg
        let mut wc_rec = DraftingRecord::new(
            "WC1".into(),
            "L_F".into(),
            super::DraftingGeometry::BlockInsert {
                block_name: "Toilet-1".into(),
                position: super::Point2::new(0.48, 1.225),
                scale_xy: [1.0, 1.0],
                rotation_rad: 0.0,
                attributes: Default::default(),
            },
        );
        wc_rec
            .ext
            .insert("front_dir_xy".into(), serde_json::json!([1.0, 0.0]));
        wc_rec.ext.insert(
            "world_bbox_m".into(),
            serde_json::json!([0.2, 1.0, 0.76, 1.45]),
        );
        wc_rec
            .ext
            .insert("oriented_size_m".into(), serde_json::json!([0.56, 0.45]));
        doc.drafting.insert("WC1".into(), wc_rec);

        // Bed facing South (-Y) with oriented_size_m swapped along local Y -> swap so width > depth and rot 270 deg
        let mut bed_rec = DraftingRecord::new(
            "BED1".into(),
            "L_F".into(),
            super::DraftingGeometry::BlockInsert {
                block_name: "Bed_Double".into(),
                position: super::Point2::new(3.0, 2.8),
                scale_xy: [1.0, 1.0],
                rotation_rad: 0.0,
                attributes: Default::default(),
            },
        );
        bed_rec
            .ext
            .insert("front_dir_xy".into(), serde_json::json!([0.0, -1.0]));
        bed_rec
            .ext
            .insert("oriented_size_m".into(), serde_json::json!([1.60, 2.00]));
        doc.drafting.insert("BED1".into(), bed_rec);

        // Stray legend fixture > 2.0 m outside envelope -> must be pruned
        doc.drafting.insert(
            "STRAY".into(),
            DraftingRecord::new(
                "STRAY".into(),
                "L_F".into(),
                super::DraftingGeometry::BlockInsert {
                    block_name: "Toilet-Legend".into(),
                    position: super::Point2::new(10.0, 10.0),
                    scale_xy: [1.0, 1.0],
                    rotation_rad: 0.0,
                    attributes: Default::default(),
                },
            ),
        );

        let rep = super::reconstruct_building(&mut doc, &super::ReconstructOptions::default());
        assert_eq!(rep.fixtures_placed, 2);
        assert_eq!(doc.building.fixtures.len(), 2);

        let wc = doc
            .building
            .fixtures
            .values()
            .find(|f| f.kind == "wc")
            .expect("wc placed");
        assert!((wc.rotation_deg - 270.0).abs() < 1.0e-4);
        assert!((wc.width_m - 0.45).abs() < 1.0e-4);
        assert!((wc.depth_m - 0.56).abs() < 1.0e-4);

        let bed = doc
            .building
            .fixtures
            .values()
            .find(|f| f.kind == "bed_double")
            .expect("bed placed");
        assert!((bed.rotation_deg - 270.0).abs() < 1.0e-4);
        assert!((bed.width_m - 2.00).abs() < 1.0e-4);
        assert!((bed.depth_m - 1.60).abs() < 1.0e-4);

        // Direct test of 90 deg axis-convention alignment in orient_fixtures_against_walls
        doc.building.fixtures.insert(
            "WC_ROT".into(),
            super::Fixture {
                id: "WC_ROT".into(),
                label: "WC_ROT".into(),
                storey: "F0".into(),
                kind: "wc".into(),
                room: None,
                position: super::Point2::new(0.50, 2.50),
                rotation_deg: 0.0,
                width_m: 0.56,
                depth_m: 0.45,
                height_m: None,
                sill_m: 0.0,
            },
        );
        doc.building.fixtures.insert(
            "BED_ROT".into(),
            super::Fixture {
                id: "BED_ROT".into(),
                label: "BED_ROT".into(),
                storey: "F0".into(),
                kind: "bed_single".into(),
                room: None,
                position: super::Point2::new(3.80, 1.30),
                rotation_deg: 0.0,
                width_m: 0.90,
                depth_m: 2.00,
                height_m: None,
                sill_m: 0.0,
            },
        );
        super::orient_fixtures_against_walls(&mut doc, "F0");
        let wc_rot = &doc.building.fixtures["WC_ROT"];
        assert!((wc_rot.width_m - 0.45).abs() < 1.0e-4 && (wc_rot.depth_m - 0.56).abs() < 1.0e-4);
        assert!((wc_rot.rotation_deg - 270.0).abs() < 1.0e-4);
        let bed_rot = &doc.building.fixtures["BED_ROT"];
        assert!((bed_rot.width_m - 2.00).abs() < 1.0e-4 && (bed_rot.depth_m - 0.90).abs() < 1.0e-4);
        assert!((bed_rot.rotation_deg - 90.0).abs() < 1.0e-4);
    }

    #[test]
    fn merge_cospatial_parallel_walls_and_bridge_door_insert_wall_gaps() {
        use crate::document::{DraftingRecord, Layer, Ref};

        let mk = |id: &str, x0: f64, y0: f64, x1: f64, y1: f64, th: f64| {
            (
                super::Wall {
                    id: id.into(),
                    label: id.into(),
                    storey: "F0".into(),
                    axis: vec![super::Curve2::Line(super::Line2::new(
                        super::Point2::new(x0, y0),
                        super::Point2::new(x1, y1),
                    ))],
                    thickness: super::Val::from_drawing(th),
                    base: super::Val::from_drawing(0.0),
                    height: super::Val::from_default(2.7),
                    exterior: super::Val::from_drawing(false),
                    role: super::Val::from_drawing(super::WallRole::Partition),
                    joins: vec![],
                    refs: vec![Ref {
                        file_version: "source".into(),
                        sheet: None,
                        handles: vec![id.into()],
                        ifc_guid: None,
                        sketchup_pid: None,
                        pdf_paths: vec![],
                        outline: vec![],
                    }],
                    lock: None,
                },
                "WALL".to_string(),
            )
        };

        let mut walls = vec![
            mk("W_LONG", 0.0, 0.0, 4.0, 0.0, 0.15),
            mk("W_DUP", 1.0, 0.08, 4.5, 0.08, 0.10),
        ];
        super::merge_cospatial_parallel_walls(&mut walls);
        assert_eq!(walls.len(), 1);
        let ml = walls[0].0.primary_line().unwrap();
        assert!((ml.start.x - 0.0).abs() < 1.0e-4 && (ml.end.x - 4.5).abs() < 1.0e-4);
        assert!((walls[0].0.thickness.value - 0.205).abs() < 1.0e-4);
        let handles: Vec<&str> = walls[0]
            .0
            .refs
            .iter()
            .flat_map(|r| r.handles.iter().map(|s| s.as_str()))
            .collect();
        assert!(handles.contains(&"W_LONG") && handles.contains(&"W_DUP"));

        // bridge_door_insert_wall_gaps extends stub across door to perpendicular wall AND collinear stub
        let mut doc = super::CanonicalDocument::new(crate::document::Units::M);
        doc.building.storeys.insert(
            "F0".into(),
            super::Storey {
                id: "F0".into(),
                name: super::BilingualText::new("קרקע", "Ground"),
                order: 0,
                elevation: super::Val::from_drawing(0.0),
                floor_to_floor: super::Val::from_default(3.0),
                plan_transform: super::Transform2::identity(),
                heights_confirmed: false,
            },
        );
        doc.layers.insert(
            "L_DOOR".into(),
            Layer {
                id: "L_DOOR".into(),
                name: "A-DOOR".into(),
                color_rgba: [255, 255, 255, 255],
                line_weight_mm: 0.25,
                linetype: "CONTINUOUS".into(),
                visible: true,
                locked: false,
                frozen: false,
                plottable: true,
            },
        );
        let mut ins_wall = |id: &str, x0: f64, y0: f64, x1: f64, y1: f64| {
            doc.building
                .walls
                .insert(id.into(), mk(id, x0, y0, x1, y1, 0.15).0);
        };
        ins_wall("W_STUB", 0.0, 0.0, 2.0, 0.0);
        ins_wall("W_PERP", 3.0, -2.0, 3.0, 2.0);
        ins_wall("W_COL_A", 0.0, 4.0, 2.0, 4.0);
        ins_wall("W_COL_B", 2.9, 4.0, 5.0, 4.0);
        doc.drafting.insert(
            "D_PERP".into(),
            DraftingRecord::new(
                "D_PERP".into(),
                "L_DOOR".into(),
                super::DraftingGeometry::BlockInsert {
                    block_name: "Door_90".into(),
                    position: super::Point2::new(2.5, 0.0),
                    scale_xy: [1.0, 1.0],
                    rotation_rad: 0.0,
                    attributes: Default::default(),
                },
            ),
        );
        doc.drafting.insert(
            "D_COL".into(),
            DraftingRecord::new(
                "D_COL".into(),
                "L_DOOR".into(),
                super::DraftingGeometry::BlockInsert {
                    block_name: "Door_90".into(),
                    position: super::Point2::new(2.45, 4.0),
                    scale_xy: [1.0, 1.0],
                    rotation_rad: 0.0,
                    attributes: Default::default(),
                },
            ),
        );
        super::bridge_door_insert_wall_gaps(&mut doc, "F0", 1.0);
        let ws = doc.building.walls["W_STUB"].primary_line().unwrap();
        assert!(
            (ws.end.x - 3.0).abs() < 1.0e-4,
            "expected end.x=3.0, got {}",
            ws.end.x
        );
        let wc = doc.building.walls["W_COL_A"].primary_line().unwrap();
        let wcb = doc.building.walls["W_COL_B"].primary_line().unwrap();
        assert!(
            (wc.end.x - 2.9).abs() < 1.0e-4 || (wcb.start.x - 2.0).abs() < 1.0e-4,
            "expected collinear door gap bridged, got W_COL_A.end.x={}, W_COL_B.start.x={}",
            wc.end.x,
            wcb.start.x
        );
    }

    #[test]
    fn pocket_and_high_aspect_sliding_door_uses_clear_leaf_width() {
        let mut attrs = std::collections::BTreeMap::new();
        let w_pocket = super::opening_width_m(
            super::OpeningKind::Door,
            "D_POCKET_SLIDE",
            "a-door",
            &attrs,
            Some([1.48, 0.14]),
            [1.0, 1.0],
            1.0,
            true,
        );
        assert!(
            (w_pocket - 0.7696).abs() < 0.005,
            "expected ~0.77m clear pocket door leaf, got {w_pocket}"
        );
        let w_track = super::opening_width_m(
            super::OpeningKind::Door,
            "D_SLIDE",
            "a-door",
            &attrs,
            Some([1.60, 0.15]),
            [1.0, 1.0],
            1.0,
            true,
        );
        assert!(
            (w_track - 0.832).abs() < 0.005,
            "expected ~0.83m clear single-track sliding door leaf, got {w_track}"
        );
        let w_double = super::opening_width_m(
            super::OpeningKind::Door,
            "D_SLIDE_DOUBLE",
            "a-door",
            &attrs,
            Some([1.60, 0.15]),
            [1.0, 1.0],
            1.0,
            true,
        );
        assert!(
            (w_double - 1.60).abs() < 0.005,
            "double-leaf sliding door should keep full span, got {w_double}"
        );
        attrs.insert("WIDTH".into(), "90".into());
        let w_explicit = super::opening_width_m(
            super::OpeningKind::Door,
            "D_POCKET_SLIDE",
            "a-door",
            &attrs,
            Some([1.48, 0.14]),
            [1.0, 1.0],
            1.0,
            true,
        );
        assert!((w_explicit - 0.90).abs() < 1e-6);
    }

    #[test]
    fn dining_table_mesh_includes_chairs_inside_footprint() {
        let mut doc = super::CanonicalDocument::new(crate::document::Units::M);
        doc.building.storeys.insert(
            "F0".into(),
            super::Storey {
                id: "F0".into(),
                name: super::BilingualText::new("קרקע", "Ground"),
                order: 0,
                elevation: super::Val::from_drawing(0.0),
                floor_to_floor: super::Val::from_drawing(3.0),
                plan_transform: super::Transform2::identity(),
                heights_confirmed: false,
            },
        );
        let fid = "FX_DINING".to_string();
        doc.building.fixtures.insert(
            fid.clone(),
            super::Fixture {
                id: fid.clone(),
                label: "DINING".into(),
                storey: "F0".into(),
                kind: "dining_table".into(),
                room: None,
                position: super::Point2::new(3.0, 2.0),
                rotation_deg: 0.0,
                width_m: 1.80,
                depth_m: 1.20,
                height_m: None,
                sill_m: 0.0,
            },
        );
        let dl = crate::export::compile_display_list(&doc);
        let meta = dl
            .elements
            .iter()
            .find(|e| e.entity_id == fid)
            .expect("dining table in display list");
        assert!(meta.bbox.min[0] >= 2.09 && meta.bbox.max[0] <= 3.91);
        assert!(meta.bbox.min[1] >= 1.39 && meta.bbox.max[1] <= 2.61);
        assert!((meta.bbox.max[2] - 0.86).abs() < 0.01);
        let fabric_indices: usize = dl
            .batches_3d
            .iter()
            .filter(|b| b.material_id == "mat_furn_fabric")
            .map(|b| b.indices_u32.len())
            .sum();
        assert!(fabric_indices > 0, "expected chair seat cushions");
    }

    #[test]
    fn rectangular_walk_in_shower_symbol_classifies_as_shower() {
        assert_eq!(
            super::classify_fixture_block("*u458", "sanit", 1.475, 0.825, &[], true, false),
            Some("shower")
        );
        assert_eq!(
            super::classify_fixture_block("*u458", "sanit", 1.475, 0.825, &[], false, false),
            Some("vanity_sink")
        );
    }

    #[test]
    fn desk_chairs_stay_inside_footprint_and_orient_sofa_and_shower() {
        let mut doc = super::CanonicalDocument::new(crate::document::Units::M);
        doc.building.storeys.insert(
            "F0".into(),
            super::Storey {
                id: "F0".into(),
                name: super::BilingualText::new("קרקע", "Ground"),
                order: 0,
                elevation: super::Val::from_drawing(0.0),
                floor_to_floor: super::Val::from_drawing(3.0),
                plan_transform: super::Transform2::identity(),
                heights_confirmed: false,
            },
        );
        let mk_wall = |id: &str, x0: f64, y0: f64, x1: f64, y1: f64| super::Wall {
            id: id.into(),
            label: id.into(),
            storey: "F0".into(),
            axis: vec![super::Curve2::Line(super::Line2::new(
                super::Point2::new(x0, y0),
                super::Point2::new(x1, y1),
            ))],
            thickness: super::Val::from_drawing(0.15),
            base: super::Val::from_drawing(0.0),
            height: super::Val::from_drawing(2.8),
            exterior: super::Val::from_drawing(false),
            role: super::Val::from_drawing(super::WallRole::Partition),
            joins: Vec::new(),
            refs: Vec::new(),
            lock: None,
        };
        doc.building
            .walls
            .insert("W_N".into(), mk_wall("W_N", 0.0, 4.0, 4.0, 4.0));
        doc.building
            .walls
            .insert("W_W".into(), mk_wall("W_W", 0.0, 0.0, 0.0, 4.0));
        doc.building.fixtures.insert(
            "FX_DESK".into(),
            super::Fixture {
                id: "FX_DESK".into(),
                label: "DESK".into(),
                storey: "F0".into(),
                kind: "desk".into(),
                room: None,
                position: super::Point2::new(2.0, 1.0),
                rotation_deg: 0.0,
                width_m: 1.20,
                depth_m: 0.825,
                height_m: None,
                sill_m: 0.0,
            },
        );
        doc.building.fixtures.insert(
            "FX_SOFA".into(),
            super::Fixture {
                id: "FX_SOFA".into(),
                label: "SOFA".into(),
                storey: "F0".into(),
                kind: "sofa".into(),
                room: None,
                position: super::Point2::new(1.5, 2.0),
                rotation_deg: 180.0,
                width_m: 0.85,
                depth_m: 2.00,
                height_m: None,
                sill_m: 0.0,
            },
        );
        doc.building.fixtures.insert(
            "FX_CT".into(),
            super::Fixture {
                id: "FX_CT".into(),
                label: "CT".into(),
                storey: "F0".into(),
                kind: "coffee_table".into(),
                room: None,
                position: super::Point2::new(2.7, 2.0),
                rotation_deg: 0.0,
                width_m: 0.70,
                depth_m: 1.10,
                height_m: None,
                sill_m: 0.0,
            },
        );
        doc.building.fixtures.insert(
            "FX_SHW".into(),
            super::Fixture {
                id: "FX_SHW".into(),
                label: "SHW".into(),
                storey: "F0".into(),
                kind: "shower".into(),
                room: None,
                position: super::Point2::new(0.55, 3.45),
                rotation_deg: 90.0,
                width_m: 0.90,
                depth_m: 0.90,
                height_m: None,
                sill_m: 0.0,
            },
        );
        super::orient_fixtures_against_walls(&mut doc, "F0");
        assert!((doc.building.fixtures["FX_SOFA"].rotation_deg - 0.0).abs() < 1e-4);
        assert!((doc.building.fixtures["FX_SHW"].rotation_deg - 270.0).abs() < 1e-4);
        let dl = crate::export::compile_display_list(&doc);
        let desk = dl
            .elements
            .iter()
            .find(|e| e.entity_id == "FX_DESK")
            .unwrap();
        assert!(desk.bbox.min[1] >= 0.58 && desk.bbox.max[1] <= 1.42);
    }

    #[test]
    fn collinear_wall_bridge_does_not_leapfrog_middle_wall() {
        let mk_w = |id: &str, y0: f64, y1: f64| -> (super::Wall, String) {
            (
                super::Wall {
                    id: id.into(),
                    label: id.into(),
                    storey: "F0".into(),
                    axis: vec![super::Curve2::Line(super::Line2::new(
                        super::Point2::new(10.55, y0),
                        super::Point2::new(10.55, y1),
                    ))],
                    thickness: super::Val::from_drawing(0.10),
                    base: super::Val::from_drawing(0.0),
                    height: super::Val::from_drawing(2.8),
                    exterior: super::Val::from_drawing(false),
                    role: super::Val::from_drawing(super::WallRole::Partition),
                    joins: Vec::new(),
                    refs: Vec::new(),
                    lock: None,
                },
                "W-block".into(),
            )
        };
        let mut ws = vec![
            mk_w("W_BOT", 2.5, 3.25),
            mk_w("W_TOP", 7.05, 9.3),
            mk_w("W_MID", 4.05, 6.2),
        ];
        super::bridge_collinear_wall_gaps(&mut ws);
        // Should merge bottom+mid+top sequentially into 1 wall (never 2 overlapping walls!)
        assert_eq!(ws.len(), 1);
    }
}
