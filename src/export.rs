//! Display-List Buffer Compiler (`ENGINE_SPEC.md` §3.3), Binary GLB (`glTF 2.0`
//! with Z-up -> Y-up transform in the exporter per `DESIGN.md` §4!), Wavefront
//! OBJ, Binary STL, and MrFix `measure.Model` JSON Projector.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::document::{CanonicalDocument, DraftingGeometry, Id, OpeningKind, Wall, WallRole};
use crate::kernel2d::Curve2;
use crate::math::{
    d_cos, d_sin, normalize_zero, point_in_polygon, BBox3, Point2, Point3, Vec2, Vec3,
};
use crate::radial3d::FaceSet;

// ---------------------------------------------------------------------------
// 1. DisplayList Compiler (`ENGINE_SPEC.md` §3.3)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArcDraw2D {
    pub center: [f32; 2],
    pub radius: f32,
    pub start_angle: f32,
    pub end_angle: f32,
    pub ccw: bool,
    pub pick_id: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlyphRun2D {
    pub position: [f32; 2],
    pub height: f32,
    pub rotation_rad: f32,
    pub text: String,
    pub pick_id: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Batch2D {
    pub layer_id: Id,
    pub style: String,
    /// Flat `[x0, y0, x1, y1, ...]` segment buffer.
    pub lines_xy: Vec<f32>,
    pub line_colors: Vec<[u8; 4]>,
    pub line_widths: Vec<f32>,
    pub dash_params: [f32; 2],
    pub arcs: Vec<ArcDraw2D>,
    pub triangles_xy: Vec<f32>,
    pub triangle_colors: Vec<[u8; 4]>,
    pub glyphs: Vec<GlyphRun2D>,
    pub pick_ids: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Batch3D {
    pub storey_id: Option<Id>,
    pub material_id: String,
    pub positions_f32: Vec<f32>,
    pub normals_f32: Vec<f32>,
    pub uvs_f32: Vec<f32>,
    pub indices_u32: Vec<u32>,
    pub edge_indices_u32: Vec<u32>,
    pub pick_ids_u32: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElementIndexEntry {
    pub pick_id: u32,
    pub entity_id: Id,
    pub label: String,
    pub kind: String,
    pub storey_id: Option<Id>,
    pub bbox: BBox3,
    pub source: String,
    pub locked: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayList {
    pub version_hash: String,
    pub bounds: BBox3,
    pub batches_2d: Vec<Batch2D>,
    pub batches_3d: Vec<Batch3D>,
    pub elements: Vec<ElementIndexEntry>,
}

/// Synthesizes parametric 3D `FaceSet` bodies for all building elements (`Wall` with hosted
/// `Opening` cutouts!, `Slab` with holes, `Roof`, `Stair`) alongside user `FreeShape`s and
/// `ComponentInstance`s, and compiles both 2D and 3D GPU batches into a `DisplayList`.
pub fn compile_display_list(doc: &CanonicalDocument) -> DisplayList {
    let mut elements: Vec<ElementIndexEntry> = Vec::new();
    let mut batches_2d_map: BTreeMap<(Id, String), Batch2D> = BTreeMap::new();
    let mut batches_3d_map: BTreeMap<(Option<Id>, String), Batch3D> = BTreeMap::new();
    let mut global_bounds = BBox3::empty();
    let mut next_pick_id: u32 = 1;

    // --- 2D Drafting Batches ---
    for (did, rec) in &doc.drafting {
        let pick_id = next_pick_id;
        next_pick_id += 1;
        let layer = doc.layers.get(&rec.layer_id);
        if let Some(l) = layer {
            if !l.visible || l.frozen {
                continue;
            }
        }
        let color = layer.map(|l| l.color_rgba).unwrap_or([255, 255, 255, 255]);
        let width = layer.map(|l| l.line_weight_mm as f32).unwrap_or(0.25);
        let style = layer
            .map(|l| l.linetype.clone())
            .unwrap_or_else(|| "CONTINUOUS".into());

        let batch = batches_2d_map
            .entry((rec.layer_id.clone(), style.clone()))
            .or_insert_with(|| Batch2D {
                layer_id: rec.layer_id.clone(),
                style,
                lines_xy: Vec::new(),
                line_colors: Vec::new(),
                line_widths: Vec::new(),
                dash_params: [0.0, 0.0],
                arcs: Vec::new(),
                triangles_xy: Vec::new(),
                triangle_colors: Vec::new(),
                glyphs: Vec::new(),
                pick_ids: Vec::new(),
            });

        let mut e_bounds = BBox3::empty();
        let push_curve = |c: &Curve2, b: &mut Batch2D, eb: &mut BBox3| match c {
            Curve2::Arc(a) => {
                let bb = a.bbox();
                eb.include_point(Point3::new(bb.min.x, bb.min.y, 0.0));
                eb.include_point(Point3::new(bb.max.x, bb.max.y, 0.0));
                b.arcs.push(ArcDraw2D {
                    center: [a.center.x as f32, a.center.y as f32],
                    radius: a.radius as f32,
                    start_angle: a.start_angle as f32,
                    end_angle: a.end_angle as f32,
                    ccw: a.ccw,
                    pick_id,
                });
            }
            Curve2::Circle(ci) => {
                let bb = ci.bbox();
                eb.include_point(Point3::new(bb.min.x, bb.min.y, 0.0));
                eb.include_point(Point3::new(bb.max.x, bb.max.y, 0.0));
                b.arcs.push(ArcDraw2D {
                    center: [ci.center.x as f32, ci.center.y as f32],
                    radius: ci.radius as f32,
                    start_angle: 0.0,
                    end_angle: core::f32::consts::TAU,
                    ccw: true,
                    pick_id,
                });
            }
            _ => {
                let pts = c.tessellate(0.01);
                for w in pts.windows(2) {
                    eb.include_point(Point3::new(w[0].x, w[0].y, 0.0));
                    eb.include_point(Point3::new(w[1].x, w[1].y, 0.0));
                    b.lines_xy.extend_from_slice(&[
                        w[0].x as f32,
                        w[0].y as f32,
                        w[1].x as f32,
                        w[1].y as f32,
                    ]);
                    b.line_colors.push(color);
                    b.line_widths.push(width);
                    b.pick_ids.push(pick_id);
                }
            }
        };

        match &rec.geometry {
            DraftingGeometry::Line { curve }
            | DraftingGeometry::Polyline { curve }
            | DraftingGeometry::Arc { curve }
            | DraftingGeometry::Circle { curve }
            | DraftingGeometry::Ellipse { curve }
            | DraftingGeometry::NurbsSpline { curve } => {
                push_curve(curve, batch, &mut e_bounds);
            }
            DraftingGeometry::Text {
                position,
                height,
                rotation_rad,
                raw_text,
                ..
            }
            | DraftingGeometry::MText {
                position,
                height,
                rotation_rad,
                raw_text,
                ..
            } => {
                e_bounds.include_point(Point3::new(position.x, position.y, 0.0));
                batch.glyphs.push(GlyphRun2D {
                    position: [position.x as f32, position.y as f32],
                    height: *height as f32,
                    rotation_rad: *rotation_rad as f32,
                    text: raw_text.clone(),
                    pick_id,
                });
            }
            DraftingGeometry::Dimension { p1, p2, .. } => {
                e_bounds.include_point(Point3::new(p1.x, p1.y, 0.0));
                e_bounds.include_point(Point3::new(p2.x, p2.y, 0.0));
                batch.lines_xy.extend_from_slice(&[
                    p1.x as f32,
                    p1.y as f32,
                    p2.x as f32,
                    p2.y as f32,
                ]);
                batch.line_colors.push(color);
                batch.line_widths.push(width);
                batch.pick_ids.push(pick_id);
            }
            DraftingGeometry::UnknownOpaque {
                proxy_lines, bbox, ..
            } => {
                if let Some([bmin, bmax]) = bbox {
                    e_bounds.include_point(*bmin);
                    e_bounds.include_point(*bmax);
                }
                for l in proxy_lines {
                    e_bounds.include_point(Point3::new(l.start.x, l.start.y, 0.0));
                    e_bounds.include_point(Point3::new(l.end.x, l.end.y, 0.0));
                    batch.lines_xy.extend_from_slice(&[
                        l.start.x as f32,
                        l.start.y as f32,
                        l.end.x as f32,
                        l.end.y as f32,
                    ]);
                    batch.line_colors.push([180, 180, 180, 255]);
                    batch.line_widths.push(width);
                    batch.pick_ids.push(pick_id);
                }
            }
            _ => {}
        }

        let fin_box = e_bounds.finalize_or_zero();
        if e_bounds.is_valid() {
            global_bounds.include_point(Point3::new(
                fin_box.min[0],
                fin_box.min[1],
                fin_box.min[2],
            ));
            global_bounds.include_point(Point3::new(
                fin_box.max[0],
                fin_box.max[1],
                fin_box.max[2],
            ));
        }
        elements.push(ElementIndexEntry {
            pick_id,
            entity_id: did.clone(),
            label: did.clone(),
            kind: "drafting".into(),
            storey_id: None,
            bbox: fin_box,
            source: "drawing".into(),
            locked: rec.is_locked(),
        });
    }

    // --- 3D Free Shapes & Parametric Building Solids ---
    let bodies = collect_3d_bodies(doc, None);
    for body in bodies {
        let pick_id = next_pick_id;
        next_pick_id += 1;
        let b3 = body.faces.bbox();
        if body.faces.vertices.len() >= 3 {
            global_bounds.include_point(Point3::new(b3.min[0], b3.min[1], b3.min[2]));
            global_bounds.include_point(Point3::new(b3.max[0], b3.max[1], b3.max[2]));
        }
        append_faceset_to_batches_3d(
            &body.faces,
            body.storey_id.clone(),
            &body.default_material,
            pick_id,
            &mut batches_3d_map,
        );
        elements.push(ElementIndexEntry {
            pick_id,
            entity_id: body.entity_id,
            label: body.label,
            kind: body.kind,
            storey_id: body.storey_id,
            bbox: b3,
            source: body.source,
            locked: body.locked,
        });
    }

    DisplayList {
        version_hash: doc.version_hash(),
        bounds: global_bounds.finalize_or_zero(),
        batches_2d: batches_2d_map.into_values().collect(),
        batches_3d: batches_3d_map.into_values().collect(),
        elements,
    }
}

struct GeneratedBody {
    entity_id: Id,
    label: String,
    kind: String,
    storey_id: Option<Id>,
    default_material: String,
    source: String,
    locked: bool,
    faces: FaceSet,
}

fn collect_3d_bodies(doc: &CanonicalDocument, storey_filter: Option<&str>) -> Vec<GeneratedBody> {
    let mut out = Vec::new();

    // 1. Free 3D shapes
    for shape in doc.shapes.values() {
        if let Some(sf) = storey_filter {
            if shape.storey.as_deref() != Some(sf) {
                continue;
            }
        }
        out.push(GeneratedBody {
            entity_id: shape.id.clone(),
            label: shape.label.clone(),
            kind: "free_shape".into(),
            storey_id: shape.storey.clone(),
            default_material: "mat_default".into(),
            source: "user".into(),
            locked: shape.lock.as_ref().map(|l| l.is_locked()).unwrap_or(false),
            faces: shape.faces.clone(),
        });
    }

    // 2. Parametric Walls (extruded in Z-up building space, with hosted door/window voids cut!)
    for wall in doc.building.walls.values() {
        if let Some(sf) = storey_filter {
            if wall.storey != sf {
                continue;
            }
        }
        let elev = doc
            .building
            .storeys
            .get(&wall.storey)
            .map(|s| s.elevation.value)
            .unwrap_or(0.0);
        if let Some(fs) = synthesize_wall_faceset(doc, wall, elev) {
            let mat = match wall.role.value {
                WallRole::ProtectedRoom => "mat_concrete_mamad",
                WallRole::LoadBearing => "mat_wall_structural",
                _ => "mat_wall_partition",
            };
            out.push(GeneratedBody {
                entity_id: wall.id.clone(),
                label: wall.label.clone(),
                kind: "wall".into(),
                storey_id: Some(wall.storey.clone()),
                default_material: mat.into(),
                source: format!("{:?}", wall.thickness.source).to_lowercase(),
                locked: wall.is_locked(),
                faces: fs,
            });
        }
    }

    // 3. Parametric Slabs (with holes!)
    for slab in doc.building.slabs.values() {
        if let Some(sf) = storey_filter {
            if slab.storey != sf {
                continue;
            }
        }
        let elev = doc
            .building
            .storeys
            .get(&slab.storey)
            .map(|s| s.elevation.value)
            .unwrap_or(0.0);
        if let Some(first) = slab.outline.first() {
            let outer_pts = strip_closing_duplicate(first.tessellate(0.02));
            let hole_pts: Vec<Vec<Point2>> = slab
                .holes
                .iter()
                .filter_map(|h| {
                    h.first()
                        .map(|c| strip_closing_duplicate(c.tessellate(0.02)))
                })
                .collect();
            if let Some((fs, _)) = FaceSet::make_extruded_polygon(
                &outer_pts,
                &hole_pts,
                elev - slab.thickness.value,
                slab.thickness.value,
                Some("mat_slab".into()),
            ) {
                out.push(GeneratedBody {
                    entity_id: slab.id.clone(),
                    label: slab.label.clone(),
                    kind: "slab".into(),
                    storey_id: Some(slab.storey.clone()),
                    default_material: "mat_slab".into(),
                    source: format!("{:?}", slab.thickness.source).to_lowercase(),
                    locked: slab.lock.as_ref().map(|l| l.is_locked()).unwrap_or(false),
                    faces: fs,
                });
            }
        }
    }

    // 4. Parametric Stairs
    for stair in doc.building.stairs.values() {
        if let Some(sf) = storey_filter {
            if stair.storey != sf {
                continue;
            }
        }
        let elev = doc
            .building
            .storeys
            .get(&stair.storey)
            .map(|s| s.elevation.value)
            .unwrap_or(0.0);
        if let Some(flight) = stair.flights.first() {
            if let Some(dir) = (flight.end - flight.start).normalized() {
                let perp = dir.perp_left().scale(0.5 * flight.width_m);
                let mut fs = FaceSet::new();
                let n_steps = flight.risers.max(1);
                let step_run = flight.start.distance(flight.end) / (n_steps as f64);
                for s in 0..n_steps {
                    let s0 = flight.start + dir.scale((s as f64) * step_run);
                    let s1 = flight.start + dir.scale(((s + 1) as f64) * step_run);
                    let profile = [s0 - perp, s1 - perp, s1 + perp, s0 + perp];
                    if let Some((step_fs, _)) = FaceSet::make_extruded_polygon(
                        &profile,
                        &[],
                        elev,
                        ((s + 1) as f64) * stair.riser.value,
                        Some("mat_stair".into()),
                    ) {
                        for face in step_fs.faces.values() {
                            let pts: Vec<Point3> = face
                                .outer_loop
                                .iter()
                                .map(|v| step_fs.vertices[v])
                                .collect();
                            fs.add_face_from_points(&pts, &[], face.front_material.clone(), 1.0e-5);
                        }
                    }
                }
                out.push(GeneratedBody {
                    entity_id: stair.id.clone(),
                    label: stair.label.clone(),
                    kind: "stair".into(),
                    storey_id: Some(stair.storey.clone()),
                    default_material: "mat_stair".into(),
                    source: format!("{:?}", stair.riser.source).to_lowercase(),
                    locked: stair.lock.as_ref().map(|l| l.is_locked()).unwrap_or(false),
                    faces: fs,
                });
            }
        }
    }

    out
}

fn strip_closing_duplicate(mut pts: Vec<Point2>) -> Vec<Point2> {
    while pts.len() >= 2 && pts.first().unwrap().distance(*pts.last().unwrap()) <= 1.0e-6 {
        pts.pop();
    }
    pts
}

fn synthesize_wall_faceset(
    doc: &CanonicalDocument,
    wall: &Wall,
    storey_elev: f64,
) -> Option<FaceSet> {
    let line = wall.primary_line()?;
    let dir = line.direction()?;
    let half_n = dir.perp_left().scale(0.5 * wall.thickness.value);
    let z0 = storey_elev + wall.base.value;
    let h = wall.height.value.max(0.1);
    let footprint = [
        line.start - half_n,
        line.end - half_n,
        line.end + half_n,
        line.start + half_n,
    ];
    let (mut wall_fs, _) = FaceSet::make_extruded_polygon(&footprint, &[], z0, h, None)?;

    // Subtract hosted opening void boxes via clean-room BSP boolean subtraction!
    for op in doc.building.openings.values() {
        if op.host != wall.id {
            continue;
        }
        let wlen = line.length();
        let c = line.start + dir.scale(op.offset.clamp(0.0, wlen));
        let half_ow = dir.scale(0.5 * op.width.value);
        // Overshoot thickness slightly so BSP subtraction cuts cleanly through both wall faces
        let cut_n = dir.perp_left().scale(0.5 * wall.thickness.value + 0.05);
        let cut_footprint = [
            c - half_ow - cut_n,
            c + half_ow - cut_n,
            c + half_ow + cut_n,
            c - half_ow + cut_n,
        ];
        let sill_z = z0 + op.sill.value.max(0.0);
        let cut_h = op.height.value.min(h - op.sill.value.max(0.0)).max(0.1);
        if let Some((cutter_fs, _)) =
            FaceSet::make_extruded_polygon(&cut_footprint, &[], sill_z, cut_h, None)
        {
            wall_fs = wall_fs.boolean_subtract(&cutter_fs, 1.0e-4);
        }
    }
    Some(wall_fs)
}

fn append_faceset_to_batches_3d(
    fs: &FaceSet,
    storey_id: Option<Id>,
    default_material: &str,
    pick_id: u32,
    batches: &mut BTreeMap<(Option<Id>, String), Batch3D>,
) {
    for (&fid, face) in &fs.faces {
        let mat = face
            .front_material
            .clone()
            .unwrap_or_else(|| default_material.to_string());
        let batch = batches
            .entry((storey_id.clone(), mat.clone()))
            .or_insert_with(|| Batch3D {
                storey_id: storey_id.clone(),
                material_id: mat,
                positions_f32: Vec::new(),
                normals_f32: Vec::new(),
                uvs_f32: Vec::new(),
                indices_u32: Vec::new(),
                edge_indices_u32: Vec::new(),
                pick_ids_u32: Vec::new(),
            });

        let n = face.plane.normal;
        let tris = fs.triangulate_face(fid);
        let mut local_vmap: BTreeMap<u32, u32> = BTreeMap::new();

        for tri in tris {
            for &vid in &tri {
                let idx = *local_vmap.entry(vid).or_insert_with(|| {
                    let base_idx = (batch.positions_f32.len() / 3) as u32;
                    let p = fs.vertices[&vid];
                    let uv = face.uv_projection.project_uv(p);
                    batch
                        .positions_f32
                        .extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32]);
                    batch
                        .normals_f32
                        .extend_from_slice(&[n.x as f32, n.y as f32, n.z as f32]);
                    batch.uvs_f32.extend_from_slice(&uv);
                    batch.pick_ids_u32.push(pick_id);
                    base_idx
                });
                batch.indices_u32.push(idx);
            }
        }

        // Hard crease edges (`!edge.soft`)
        let loop_len = face.outer_loop.len();
        for i in 0..loop_len {
            let va = face.outer_loop[i];
            let vb = face.outer_loop[(i + 1) % loop_len];
            if let (Some(&ia), Some(&ib)) = (local_vmap.get(&va), local_vmap.get(&vb)) {
                batch.edge_indices_u32.extend_from_slice(&[ia, ib]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Binary GLB (`glTF 2.0`) Exporter — Z-up Building -> Y-up glTF (`DESIGN.md` §4)
// ---------------------------------------------------------------------------

/// Converts right-handed Z-up building coordinates `(x, y, z)` to right-handed
/// Y-up glTF 2.0 coordinates `(x, z, -y)` (`DESIGN.md` §4: *"Building elements in
/// metres, Z up... glTF is Y-up: it is turned in one place, the exporter"*).
#[inline]
pub fn z_up_to_gltf_y_up(p: Point3) -> [f32; 3] {
    [
        normalize_zero(p.x) as f32,
        normalize_zero(p.z) as f32,
        normalize_zero(-p.y) as f32,
    ]
}

#[inline]
pub fn z_up_normal_to_gltf_y_up(n: Vec3) -> [f32; 3] {
    [
        normalize_zero(n.x) as f32,
        normalize_zero(n.z) as f32,
        normalize_zero(-n.y) as f32,
    ]
}

/// Exports the 3D scene (all storeys, or a single `storey_filter` per `DESIGN.md` §8)
/// as a standards-compliant binary **glTF 2.0 (`.glb`)** byte buffer.
pub fn export_glb(doc: &CanonicalDocument, storey_filter: Option<&str>) -> Vec<u8> {
    let bodies = collect_3d_bodies(doc, storey_filter);

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    for body in &bodies {
        for (&fid, face) in &body.faces.faces {
            let n_yup = z_up_normal_to_gltf_y_up(face.plane.normal);
            for tri in body.faces.triangulate_face(fid) {
                // Note: (x, y, z) -> (x, z, -y) has determinant +1 (pure -90 deg rotation around +X),
                // so CCW triangle winding `[0, 1, 2]` stays right-handed CCW in glTF!
                for &vid in &tri {
                    let p = body.faces.vertices[&vid];
                    let base = positions.len() as u32;
                    positions.push(z_up_to_gltf_y_up(p));
                    normals.push(n_yup);
                    uvs.push(face.uv_projection.project_uv(p));
                    indices.push(base);
                }
            }
        }
    }

    // Ensure valid non-empty glTF buffer even on an empty document
    let has_geometry = !positions.is_empty();
    let mut bin_data: Vec<u8> = Vec::new();

    let mut min_pos = [f32::INFINITY; 3];
    let mut max_pos = [f32::NEG_INFINITY; 3];
    for p in &positions {
        for k in 0..3 {
            min_pos[k] = min_pos[k].min(p[k]);
            max_pos[k] = max_pos[k].max(p[k]);
        }
    }
    if !has_geometry {
        min_pos = [0.0, 0.0, 0.0];
        max_pos = [0.0, 0.0, 0.0];
    }

    // Pack POSITIONS, NORMALS, TEXCOORD_0, INDICES into 4-byte-aligned binary chunk
    let pos_offset = bin_data.len();
    for p in &positions {
        for &c in p {
            bin_data.extend_from_slice(&c.to_le_bytes());
        }
    }
    let pos_len = bin_data.len() - pos_offset;

    let norm_offset = bin_data.len();
    for n in &normals {
        for &c in n {
            bin_data.extend_from_slice(&c.to_le_bytes());
        }
    }
    let norm_len = bin_data.len() - norm_offset;

    let uv_offset = bin_data.len();
    for uv in &uvs {
        for &c in uv {
            bin_data.extend_from_slice(&c.to_le_bytes());
        }
    }
    let uv_len = bin_data.len() - uv_offset;

    let idx_offset = bin_data.len();
    for &idx in &indices {
        bin_data.extend_from_slice(&idx.to_le_bytes());
    }
    let idx_len = bin_data.len() - idx_offset;

    while bin_data.len() % 4 != 0 {
        bin_data.push(0);
    }

    let gltf_json = if has_geometry {
        json!({
            "asset": {
                "version": "2.0",
                "generator": format!("nimer-geom {}", doc.engine_version),
                "extras": {
                    "coordinate_system": "Y_UP_FROM_NIMER_Z_UP",
                    "document_hash": doc.version_hash(),
                    "storey_filter": storey_filter,
                }
            },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": storey_filter.unwrap_or("Building"), "mesh": 0 }],
            "materials": [{
                "name": "NimerArchitectural",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.92, 0.91, 0.88, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.85
                },
                "doubleSided": true
            }],
            "meshes": [{
                "name": "StoreyGeometry",
                "primitives": [{
                    "attributes": {
                        "POSITION": 0,
                        "NORMAL": 1,
                        "TEXCOORD_0": 2
                    },
                    "indices": 3,
                    "material": 0,
                    "mode": 4
                }]
            }],
            "buffers": [{ "byteLength": bin_data.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos_offset, "byteLength": pos_len, "target": 34962 },
                { "buffer": 0, "byteOffset": norm_offset, "byteLength": norm_len, "target": 34962 },
                { "buffer": 0, "byteOffset": uv_offset, "byteLength": uv_len, "target": 34962 },
                { "buffer": 0, "byteOffset": idx_offset, "byteLength": idx_len, "target": 34963 }
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": positions.len(),
                    "type": "VEC3",
                    "min": min_pos,
                    "max": max_pos
                },
                {
                    "bufferView": 1,
                    "componentType": 5126,
                    "count": normals.len(),
                    "type": "VEC3"
                },
                {
                    "bufferView": 2,
                    "componentType": 5126,
                    "count": uvs.len(),
                    "type": "VEC2"
                },
                {
                    "bufferView": 3,
                    "componentType": 5125,
                    "count": indices.len(),
                    "type": "SCALAR"
                }
            ]
        })
    } else {
        json!({
            "asset": {
                "version": "2.0",
                "generator": format!("nimer-geom {}", doc.engine_version)
            },
            "scene": 0,
            "scenes": [{ "nodes": [] }],
            "nodes": []
        })
    };

    let mut json_bytes = serde_json::to_vec(&gltf_json).unwrap_or_default();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_length = 12
        + 8
        + json_bytes.len()
        + if bin_data.is_empty() {
            0
        } else {
            8 + bin_data.len()
        };

    let mut glb = Vec::with_capacity(total_length);
    glb.extend_from_slice(&0x46546C67u32.to_le_bytes()); // "glTF" magic
    glb.extend_from_slice(&2u32.to_le_bytes()); // version 2
    glb.extend_from_slice(&(total_length as u32).to_le_bytes());

    // Chunk 0: JSON (`0x4E4F534A`)
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);

    // Chunk 1: BIN (`0x004E4942`)
    if !bin_data.is_empty() {
        glb.extend_from_slice(&(bin_data.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
        glb.extend_from_slice(&bin_data);
    }

    glb
}

// ---------------------------------------------------------------------------
// 3. Wavefront OBJ & Binary STL Exporters
// ---------------------------------------------------------------------------

pub fn export_obj(doc: &CanonicalDocument, storey_filter: Option<&str>) -> String {
    use core::fmt::Write;
    let bodies = collect_3d_bodies(doc, storey_filter);
    let mut out = String::from("# Generated by nimer-geom (Z-up metres)\n");
    let mut v_offset = 1u32;

    for body in &bodies {
        let _ = writeln!(&mut out, "o {}", body.label);
        let mut vid_map: BTreeMap<u32, u32> = BTreeMap::new();
        for (&vid, &p) in &body.faces.vertices {
            let _ = writeln!(
                &mut out,
                "v {:.6} {:.6} {:.6}",
                normalize_zero(p.x),
                normalize_zero(p.y),
                normalize_zero(p.z)
            );
            vid_map.insert(vid, v_offset);
            v_offset += 1;
        }
        for &fid in body.faces.faces.keys() {
            for tri in body.faces.triangulate_face(fid) {
                let _ = writeln!(
                    &mut out,
                    "f {} {} {}",
                    vid_map[&tri[0]], vid_map[&tri[1]], vid_map[&tri[2]]
                );
            }
        }
    }
    out
}

pub fn export_stl(doc: &CanonicalDocument, storey_filter: Option<&str>) -> Vec<u8> {
    let bodies = collect_3d_bodies(doc, storey_filter);
    let mut tris: Vec<(Vec3, [Point3; 3])> = Vec::new();
    for body in &bodies {
        for (&fid, face) in &body.faces.faces {
            for tri in body.faces.triangulate_face(fid) {
                tris.push((
                    face.plane.normal,
                    [
                        body.faces.vertices[&tri[0]],
                        body.faces.vertices[&tri[1]],
                        body.faces.vertices[&tri[2]],
                    ],
                ));
            }
        }
    }

    let mut buf = Vec::with_capacity(84 + tris.len() * 50);
    let mut header = [0u8; 80];
    let title = b"nimer-geom binary STL (Z-up metres)";
    header[..title.len()].copy_from_slice(title);
    buf.extend_from_slice(&header);
    buf.extend_from_slice(&(tris.len() as u32).to_le_bytes());

    for (n, pts) in tris {
        for val in [n.x as f32, n.y as f32, n.z as f32] {
            buf.extend_from_slice(&val.to_le_bytes());
        }
        for p in pts {
            for val in [p.x as f32, p.y as f32, p.z as f32] {
                buf.extend_from_slice(&val.to_le_bytes());
            }
        }
        buf.extend_from_slice(&0u16.to_le_bytes()); // attribute byte count
    }
    buf
}

// ---------------------------------------------------------------------------
// 4. MrFix `measure.Model` Projector (`project_to_measure_model`, DESIGN.md §2)
// ---------------------------------------------------------------------------

/// Projects `CanonicalDocument` into the exact JSON dictionary shape consumed by
/// `mrfix.review.measure.from_dict()` so all deterministic MrFix regulatory checks
/// run identically on reconstructed or edited 3D documents!
pub fn project_to_measure_model(doc: &CanonicalDocument) -> serde_json::Value {
    let floors: Vec<serde_json::Value> = if doc.building.storeys.is_empty() {
        vec![json!({
            "id": "F0",
            "name_he": "קומת קרקע",
            "name_en": "Ground Floor",
            "level_m": 0.0,
            "level_text": "+0.00",
            "bbox": [0.0, 0.0, 0.0, 0.0],
            "source": "single",
            "storey_height_m": null,
            "file": "",
            "height": null,
            "missing_xrefs": [],
            "apartments": []
        })]
    } else {
        doc.building
            .storeys
            .values()
            .map(|st| {
                let storey_h = if st.floor_to_floor.may_support_finding() {
                    Some(st.floor_to_floor.value)
                } else {
                    None
                };
                json!({
                    "id": st.id,
                    "name_he": st.name.he,
                    "name_en": st.name.en,
                    "level_m": st.elevation.value,
                    "level_text": format!("{:+.2}", st.elevation.value),
                    "bbox": storey_bbox_2d(doc, &st.id),
                    "source": format!("{:?}", st.elevation.source).to_lowercase(),
                    "storey_height_m": storey_h,
                    "file": "",
                    "height": {
                        "value": st.floor_to_floor.value,
                        "source": format!("{:?}", st.floor_to_floor.source).to_lowercase(),
                        "confidence": format!("{:?}", st.floor_to_floor.confidence).to_lowercase(),
                        "confirmed": st.heights_confirmed
                    },
                    "missing_xrefs": [],
                    "apart": ""
                })
            })
            .collect()
    };

    let space_list: Vec<_> = doc.building.spaces.values().collect();
    let rooms: Vec<serde_json::Value> = space_list
        .iter()
        .map(|sp| {
            let fixtures: Vec<String> = doc
                .building
                .fixtures
                .values()
                .filter(|fx| fx.room.as_deref() == Some(sp.id.as_str()))
                .map(|fx| fx.kind.clone())
                .collect();
            let height_m = if sp.ceiling.may_support_finding() {
                Some(sp.ceiling.value)
            } else {
                None
            };
            json!({
                "id": sp.id,
                "key": sp.label,
                "floor": sp.storey,
                "name": sp.name,
                "kind": sp.use_kind.value,
                "area_m2": sp.area_m2,
                "width_m": sp.min_width_m,
                "height_m": height_m,
                "height_source": if height_m.is_some() { Some(format!("{:?}", sp.ceiling.source).to_lowercase()) } else { None },
                "outline": sp.polygon.iter().map(|p| p.to_array()).collect::<Vec<_>>(),
                "stated_area_m2": sp.stated_area.as_ref().map(|v| v.value),
                "source": format!("{:?}", sp.use_kind.source).to_lowercase(),
                "confidence": format!("{:?}", sp.use_kind.confidence).to_lowercase(),
                "use": null,
                "mech_vent": sp.mech_vent,
                "label_at": null,
                "corrected": sp.use_kind.source == crate::document::Source::User,
                "wet_kind": sp.wet_kind,
                "fixtures": fixtures,
                "apartment": null,
                "open_m": 0.0,
                "layer": ""
            })
        })
        .collect();

    let walls: Vec<serde_json::Value> = doc
        .building
        .walls
        .values()
        .filter_map(|w| {
            let l = w.primary_line()?;
            let kind = if w.role.value == WallRole::ProtectedRoom {
                "protected"
            } else if w.exterior.value {
                "exterior"
            } else {
                "interior"
            };
            let adj_rooms: Vec<String> = space_list
                .iter()
                .filter(|sp| sp.boundary.iter().any(|b| b.wall == w.id))
                .map(|sp| sp.label.clone())
                .collect();
            Some(json!({
                "key": w.label,
                "floor": w.storey,
                "a": l.start.to_array(),
                "b": l.end.to_array(),
                "thickness_m": w.thickness.value,
                "kind": kind,
                "rooms": adj_rooms,
                "layer": ""
            }))
        })
        .collect();

    let openings: Vec<serde_json::Value> = doc
        .building
        .openings
        .values()
        .map(|op| {
            let kind_str = match op.kind {
                OpeningKind::Door => "door",
                OpeningKind::Window => "window",
                OpeningKind::Void => "void",
            };
            // Determine adjacent rooms across the host wall
            let mut joined_rooms: Vec<String> = Vec::new();
            let rad = op.derived_rotation_deg.to_radians();
            let dir = Vec2::new(d_cos(rad), d_sin(rad));
            let perp = dir.perp_left();
            for probe_d in [0.40, -0.40] {
                let probe = op.derived_center + perp.scale(probe_d);
                for sp in &space_list {
                    if sp.storey == op.storey
                        && point_in_polygon(probe, &sp.polygon)
                        && !joined_rooms.contains(&sp.label)
                    {
                        joined_rooms.push(sp.label.clone());
                    }
                }
            }
            let room_index = joined_rooms
                .first()
                .and_then(|rk| space_list.iter().position(|s| &s.label == rk));
            // Use clear_width when evidenced; otherwise nominal width for `measure.Opening.width_m`
            let effective_w = op
                .clear_width
                .as_ref()
                .map(|cw| cw.value)
                .unwrap_or(op.width.value);
            let half = dir.scale(0.5 * effective_w);
            let outline = vec![
                (op.derived_center - half).to_array(),
                (op.derived_center + half).to_array(),
            ];
            json!({
                "id": op.id,
                "key": op.label,
                "floor": op.storey,
                "kind": kind_str,
                "room_index": room_index,
                "rooms": joined_rooms,
                "width_m": effective_w,
                "nominal_width_m": op.width.value,
                "clear_width_known": op.clear_width.is_some(),
                "height_m": Some(op.height.value),
                "sill_m": Some(op.sill.value),
                "at": op.derived_center.to_array(),
                "rotation": op.derived_rotation_deg,
                "outline": outline,
                "tag": op.label,
                "block": "",
                "blast": op.blast,
                "source": format!("{:?}", op.width.source).to_lowercase()
            })
        })
        .collect();

    let stairs: Vec<serde_json::Value> = doc
        .building
        .stairs
        .values()
        .map(|st| {
            let risers: u32 = st.flights.iter().map(|f| f.risers).sum();
            let poly = st
                .flights
                .first()
                .and_then(|f| {
                    let d = (f.end - f.start).normalized()?;
                    let n = d.perp_left().scale(0.5 * f.width_m);
                    Some(vec![
                        (f.start - n).to_array(),
                        (f.end - n).to_array(),
                        (f.end + n).to_array(),
                        (f.start + n).to_array(),
                    ])
                })
                .unwrap_or_default();
            json!({
                "key": st.label,
                "floor": st.storey,
                "to_floor": st.to_storey,
                "polygon": poly,
                "risers": risers,
                "riser_m": st.riser.value,
                "tread_m": st.tread.value,
                "width_m": st.width.value,
                "flights": [],
                "rise_total_m": normalize_zero((risers as f64) * st.riser.value),
                "source": format!("{:?}", st.riser.source).to_lowercase(),
                "tread_drawn_m": st.tread.value,
                "railing_id": null,
                "railings": [],
                "confidence": format!("{:?}", st.riser.confidence).to_lowercase()
            })
        })
        .collect();

    let railings: Vec<serde_json::Value> = doc
        .building
        .railings
        .values()
        .map(|r| {
            json!({
                "key": r.label,
                "floor": r.storey,
                "points": r.points.iter().map(|p| p.to_array()).collect::<Vec<_>>(),
                "height_m": r.height.value,
                "at": r.at,
                "room": r.room,
                "layer": ""
            })
        })
        .collect();

    let mut dimensions = Vec::new();
    let mut mismatches = Vec::new();
    for (did, rec) in &doc.drafting {
        if let DraftingGeometry::Dimension {
            p1,
            p2,
            drawn_value,
            written_override,
            flagged_manual_override,
            ..
        } = &rec.geometry
        {
            let scale = doc.units.scale_to_meters();
            let drawn_m = normalize_zero(drawn_value * scale);
            let written_m = written_override
                .trim()
                .parse::<f64>()
                .ok()
                .map(|v| normalize_zero(if v > 20.0 { v * 0.01 } else { v }));
            let mismatch = *flagged_manual_override
                || written_m
                    .map(|wm| (wm - drawn_m).abs() > (0.02 * drawn_m).max(0.02))
                    .unwrap_or(false);
            if mismatch {
                if let Some(wm) = written_m {
                    mismatches.push(json!({
                        "key": did,
                        "floor": "F0",
                        "drawn_m": drawn_m,
                        "written_m": wm,
                        "written": written_override,
                        "a": [p1.x * scale, p1.y * scale],
                        "b": [p2.x * scale, p2.y * scale]
                    }));
                }
            }
            dimensions.push(json!({
                "key": did,
                "floor": "F0",
                "a": [p1.x * scale, p1.y * scale],
                "b": [p2.x * scale, p2.y * scale],
                "drawn_m": drawn_m,
                "written": written_override,
                "written_m": written_m,
                "mismatch": mismatch
            }));
        }
    }

    let hidden_layers: Vec<String> = doc
        .layers
        .values()
        .filter(|l| !l.visible || l.frozen)
        .map(|l| l.name.clone())
        .collect();

    json!({
        "units": doc.units.as_str(),
        "scale_to_m": doc.units.scale_to_meters(),
        "units_source": "canonical_document",
        "floors": floors,
        "rooms": rooms,
        "openings": openings,
        "walls": walls,
        "stairs": stairs,
        "railings": railings,
        "levels": [],
        "dimensions": dimensions,
        "mismatches": mismatches,
        "notes": [],
        "area_statements": [],
        "confidence": {},
        "section_levels": [],
        "section_guards": [],
        "section_headroom": [],
        "apartments": [],
        "hidden_layers": hidden_layers
    })
}

fn storey_bbox_2d(doc: &CanonicalDocument, storey_id: &str) -> [f64; 4] {
    let mut b = crate::math::BBox2::empty();
    for w in doc.building.walls.values() {
        if w.storey == storey_id {
            for c in &w.axis {
                b = b.union(&c.bbox());
            }
        }
    }
    for sp in doc.building.spaces.values() {
        if sp.storey == storey_id {
            for &pt in &sp.polygon {
                b.include_point(pt);
            }
        }
    }
    for sl in doc.building.slabs.values() {
        if sl.storey == storey_id {
            for c in &sl.outline {
                b = b.union(&c.bbox());
            }
        }
    }
    if b.is_valid() {
        [
            normalize_zero(b.min.x),
            normalize_zero(b.min.y),
            normalize_zero(b.max.x),
            normalize_zero(b.max.y),
        ]
    } else {
        [0.0, 0.0, 0.0, 0.0]
    }
}
