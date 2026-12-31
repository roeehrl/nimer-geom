//! Display-List Buffer Compiler, Binary GLB (`glTF 2.0` with Z-up -> Y-up
//! transform in the exporter), Wavefront OBJ, Binary STL, and `measure.Model`
//! JSON Projector.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::document::{
    CanonicalDocument, Confidence, DraftingGeometry, Fixture, Id, JoinKind, OpeningKind, Source,
    SwingSide, Wall, WallEnd, WallRole,
};

fn source_str(s: Source) -> &'static str {
    match s {
        Source::Drawing => "drawing",
        Source::Section => "section",
        Source::Note => "note",
        Source::Import => "import",
        Source::Default => "default",
        Source::User => "user",
        Source::Assistant => "assistant",
    }
}

fn confidence_str(c: Confidence) -> &'static str {
    match c {
        Confidence::Low => "low",
        Confidence::Medium => "medium",
        Confidence::High => "high",
    }
}
use crate::kernel2d::Curve2;
use crate::math::{
    d_cos, d_sin, normalize_zero, point_in_polygon, BBox3, Point2, Point3, Transform2, Vec2, Vec3,
};
use crate::radial3d::FaceSet;

// ---------------------------------------------------------------------------
// 1. DisplayList Compiler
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub footprint: Vec<[f64; 2]>,
    #[serde(default)]
    pub base_z: f64,
    #[serde(default)]
    pub height_m: f64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub material_id: String,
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
    let mut batches_2d: Vec<Batch2D> = Vec::new();
    let mut batches_3d: Vec<Batch3D> = Vec::new();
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

        let mut b2_idx = 0usize;
        let mut found_2d = false;
        while b2_idx < batches_2d.len() {
            match batches_2d[b2_idx]
                .layer_id
                .as_str()
                .cmp(rec.layer_id.as_str())
                .then_with(|| batches_2d[b2_idx].style.as_str().cmp(style.as_str()))
            {
                core::cmp::Ordering::Equal => {
                    found_2d = true;
                    break;
                }
                core::cmp::Ordering::Greater => break,
                core::cmp::Ordering::Less => b2_idx += 1,
            }
        }
        if !found_2d {
            batches_2d.insert(
                b2_idx,
                Batch2D {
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
                },
            );
        }
        let batch = &mut batches_2d[b2_idx];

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
            footprint: Vec::new(),
            base_z: 0.0,
            height_m: 0.0,
            material_id: String::new(),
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
            &mut batches_3d,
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
            footprint: body
                .footprint
                .into_iter()
                .map(|p| [normalize_zero(p.x), normalize_zero(p.y)])
                .collect(),
            base_z: normalize_zero(body.base_z),
            height_m: normalize_zero(body.height_m),
            material_id: body.default_material,
        });
    }

    DisplayList {
        version_hash: doc.version_hash(),
        bounds: global_bounds.finalize_or_zero(),
        batches_2d,
        batches_3d,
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
    footprint: Vec<Point2>,
    base_z: f64,
    height_m: f64,
    faces: FaceSet,
}

fn collect_curve_loop_points(curves: &[Curve2]) -> Vec<Point2> {
    let mut pts: Vec<Point2> = Vec::new();
    for c in curves {
        for p in c.tessellate(0.02) {
            if pts
                .last()
                .map(|prev| prev.distance(p) > 1.0e-5)
                .unwrap_or(true)
            {
                pts.push(p);
            }
        }
    }
    strip_closing_duplicate(pts)
}

fn oriented_rect_points(
    center: Point2,
    rot_deg: f64,
    lx0: f64,
    lx1: f64,
    ly0: f64,
    ly1: f64,
) -> Vec<Point2> {
    let rad = rot_deg.to_radians();
    let (s, c) = (d_sin(rad), d_cos(rad));
    let ux = Vec2::new(c, s);
    let uy = Vec2::new(-s, c);
    vec![
        center + ux.scale(lx0) + uy.scale(ly0),
        center + ux.scale(lx1) + uy.scale(ly0),
        center + ux.scale(lx1) + uy.scale(ly1),
        center + ux.scale(lx0) + uy.scale(ly1),
    ]
}

#[inline(never)]
fn add_hex_faces(fs: &mut FaceSet, b: [Point3; 4], t: [Point3; 4], mat: &str) {
    let m = Some(mat.to_string());
    let tol = 1.0e-5;
    for quad in [
        [t[0], t[1], t[2], t[3]],
        [b[0], b[3], b[2], b[1]],
        [b[0], b[1], t[1], t[0]],
        [b[2], b[3], t[3], t[2]],
        [b[1], b[2], t[2], t[1]],
        [b[3], b[0], t[0], t[3]],
    ] {
        fs.add_face_from_points(&quad, &[], m.clone(), tol);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn add_oriented_box(
    fs: &mut FaceSet,
    center: Point2,
    rot_deg: f64,
    lx0: f64,
    lx1: f64,
    ly0: f64,
    ly1: f64,
    z0: f64,
    z1: f64,
    mat: &str,
) {
    if (lx1 - lx0).abs() < 1.0e-4 || (ly1 - ly0).abs() < 1.0e-4 || (z1 - z0).abs() < 1.0e-4 {
        return;
    }
    let pts = oriented_rect_points(center, rot_deg, lx0, lx1, ly0, ly1);
    let b = [0, 1, 2, 3].map(|i| Point3::new(pts[i].x, pts[i].y, z0));
    let t = [0, 1, 2, 3].map(|i| Point3::new(pts[i].x, pts[i].y, z1));
    add_hex_faces(fs, b, t, mat);
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn add_four_legs(
    fs: &mut FaceSet,
    center: Point2,
    rot_deg: f64,
    px: f64,
    py: f64,
    leg: f64,
    z0: f64,
    z1: f64,
    mat: &str,
) {
    for (lx0, lx1) in [(-px, -px + leg), (px - leg, px)] {
        for (ly0, ly1) in [(-py, -py + leg), (py - leg, py)] {
            add_oriented_box(fs, center, rot_deg, lx0, lx1, ly0, ly1, z0, z1, mat);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_sloped_beam(fs: &mut FaceSet, p0: Point3, p1: Point3, half_w: f64, half_h: f64, mat: &str) {
    let dxy = Vec2::new(p1.x - p0.x, p1.y - p0.y);
    let Some(dir) = dxy.normalized() else {
        return;
    };
    let n = dir.perp_left().scale(half_w);
    let b = [
        p0 + Vec3::new(-n.x, -n.y, -half_h),
        p1 + Vec3::new(-n.x, -n.y, -half_h),
        p1 + Vec3::new(n.x, n.y, -half_h),
        p0 + Vec3::new(n.x, n.y, -half_h),
    ];
    let t = [
        p0 + Vec3::new(-n.x, -n.y, half_h),
        p1 + Vec3::new(-n.x, -n.y, half_h),
        p1 + Vec3::new(n.x, n.y, half_h),
        p0 + Vec3::new(n.x, n.y, half_h),
    ];
    add_hex_faces(fs, b, t, mat);
}

#[inline(never)]
fn fixture_primary_material_and_height(kind: &str) -> (&'static str, f64) {
    const TABLE: &[(&str, &str, u16)] = &[
        ("bed_double", "mat_furn_bed", 980),
        ("bed_single", "mat_furn_bed", 980),
        ("bed", "mat_furn_bed", 980),
        ("sofa", "mat_furn_fabric", 820),
        ("armchair", "mat_furn_fabric", 820),
        ("chair", "mat_furn_fabric", 860),
        ("tv", "mat_tv_screen", 1180),
        ("media_console", "mat_furn_wood", 460),
        ("coffee_table", "mat_furn_wood", 420),
        ("coffee_table_round", "mat_furn_wood", 420),
        ("rug", "mat_furn_rug", 15),
        ("wardrobe", "mat_furn_wood", 2150),
        ("cabinet", "mat_furn_wood", 2150),
        ("kitchen_counter", "mat_kitchen_cabinet", 900),
        ("laundry_counter", "mat_kitchen_cabinet", 900),
        ("kitchen_sink", "mat_appliance_steel", 910),
        ("stove", "mat_tv_screen", 920),
        ("refrigerator", "mat_appliance_steel", 1820),
        ("wc", "mat_sanitary_porcelain", 780),
        ("toilet", "mat_sanitary_porcelain", 780),
        ("bath", "mat_sanitary_porcelain", 550),
        ("basin", "mat_sanitary_porcelain", 880),
        ("vanity_sink", "mat_sanitary_porcelain", 880),
        ("sink", "mat_sanitary_porcelain", 880),
        ("washer", "mat_sanitary_porcelain", 850),
        ("shower", "mat_glass", 1950),
        ("tank", "mat_appliance_steel", 1800),
        ("equipment", "mat_appliance_steel", 1200),
        ("column", "mat_wall_structural", 3000),
        ("beam", "mat_wall_structural", 3000),
        ("facade_panel", "mat_facade_dark", 1200),
        ("mullion", "mat_facade_dark", 1200),
    ];
    TABLE
        .iter()
        .find(|e| e.0 == kind)
        .map(|e| (e.1, e.2 as f64 / 1000.0))
        .unwrap_or(("mat_furn_wood", 0.75))
}

fn synthesize_fixture_faceset(fx: &Fixture, elev: f64) -> FaceSet {
    let mut fs = FaceSet::new();
    let c = fx.position;
    let rot = fx.rotation_deg;
    let hw = (fx.width_m * 0.5).max(0.06);
    let hd = (fx.depth_m * 0.5).max(0.06);
    let fz0 = elev + fx.sill_m;

    match fx.kind.as_str() {
        "column" | "beam" => {
            let h = fx.height_m.unwrap_or(3.0).max(0.25);
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                hw,
                -hd,
                hd,
                fz0,
                fz0 + h,
                "mat_wall_structural",
            );
        }
        "facade_panel" | "mullion" => {
            let h = fx.height_m.unwrap_or(1.20).max(0.15);
            let mat = if fx.kind == "mullion" {
                "mat_window_frame"
            } else {
                "mat_facade_dark"
            };
            add_oriented_box(&mut fs, c, rot, -hw, hw, -hd, hd, fz0, fz0 + h, mat);
        }
        "coffee_table_round" => {
            let r = hw.min(hd).max(0.22);
            let h = fx.height_m.unwrap_or(0.38).clamp(0.28, 0.55);
            let segs = 16usize;
            let ring: Vec<Point2> = (0..segs)
                .map(|i| {
                    let ang = (i as f64) * (core::f64::consts::TAU / segs as f64);
                    Point2::new(c.x + r * d_cos(ang), c.y + r * d_sin(ang))
                })
                .collect();
            if let Some((top_fs, _)) = FaceSet::make_extruded_polygon(
                &ring,
                &[],
                fz0 + h - 0.04,
                0.04,
                Some("mat_furn_wood".into()),
            ) {
                for face in top_fs.faces.values() {
                    let pts: Vec<Point3> =
                        face.outer_loop.iter().map(|v| top_fs.vertices[v]).collect();
                    fs.add_face_from_points(&pts, &[], Some("mat_furn_wood".into()), 1.0e-5);
                }
            }
            let lo = r * 0.55;
            for sx in [-lo, lo] {
                for sy in [-lo, lo] {
                    add_oriented_box(
                        &mut fs,
                        c,
                        rot,
                        sx - 0.025,
                        sx + 0.025,
                        sy - 0.025,
                        sy + 0.025,
                        fz0,
                        fz0 + h - 0.04,
                        "mat_furn_wood",
                    );
                }
            }
        }
        "chair" => {
            let seat_z = fz0 + 0.45;
            let back_h = fx.height_m.unwrap_or(0.86).clamp(0.72, 1.05);
            for (x1, z0, z1) in [
                (hw, seat_z - 0.05, seat_z),
                (-hw + 0.06, seat_z, fz0 + back_h),
            ] {
                add_oriented_box(&mut fs, c, rot, -hw, x1, -hd, hd, z0, z1, "mat_furn_fabric");
            }
            add_four_legs(
                &mut fs,
                c,
                rot,
                hw - 0.02,
                hd - 0.02,
                0.04,
                fz0,
                seat_z - 0.05,
                "mat_furn_wood",
            );
        }
        "bed_double" | "bed_single" | "bed" => {
            // Wooden base frame, headboard at -X, white mattress, and 1 or 2 pillows
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                hw,
                -hd,
                hd,
                elev,
                elev + 0.28,
                "mat_furn_wood",
            );
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                -hw + 0.09,
                -hd,
                hd,
                elev + 0.28,
                elev + 0.98,
                "mat_furn_wood",
            );
            let mx0 = (-hw + 0.10).min(hw - 0.05);
            let mx1 = hw - 0.04;
            let my0 = -hd + 0.04;
            let my1 = hd - 0.04;
            add_oriented_box(
                &mut fs,
                c,
                rot,
                mx0,
                mx1,
                my0,
                my1,
                elev + 0.28,
                elev + 0.52,
                "mat_furn_bed",
            );
            let px1 = (mx0 + 0.42).min(mx1 - 0.05);
            if fx.kind == "bed_double" && fx.depth_m >= 1.25 {
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    mx0 + 0.04,
                    px1,
                    my0 + 0.08,
                    -0.06,
                    elev + 0.52,
                    elev + 0.62,
                    "mat_furn_pillow",
                );
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    mx0 + 0.04,
                    px1,
                    0.06,
                    my1 - 0.08,
                    elev + 0.52,
                    elev + 0.62,
                    "mat_furn_pillow",
                );
            } else {
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    mx0 + 0.04,
                    px1,
                    my0 + 0.08,
                    my1 - 0.08,
                    elev + 0.52,
                    elev + 0.62,
                    "mat_furn_pillow",
                );
            }
        }
        "sofa" | "armchair" => {
            let arm = 0.16_f64.min(hd * 0.28);
            let back = 0.18_f64.min(hw * 0.30);
            for (x0, x1, y0, y1, z0, z1) in [
                (-hw, hw, -hd, hd, elev + 0.06, elev + 0.42),
                (-hw, -hw + back, -hd, hd, elev + 0.42, elev + 0.82),
                (-hw + back, hw, -hd, -hd + arm, elev + 0.42, elev + 0.62),
                (-hw + back, hw, hd - arm, hd, elev + 0.42, elev + 0.62),
            ] {
                add_oriented_box(&mut fs, c, rot, x0, x1, y0, y1, z0, z1, "mat_furn_fabric");
            }
        }
        "tv" => {
            let screen_w = hd.max(0.45);
            let sill = fx.sill_m;
            if sill >= 0.55 {
                let scr_h = fx.height_m.unwrap_or(0.68).clamp(0.40, 1.25);
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    -0.06,
                    -0.03,
                    -0.18,
                    0.18,
                    elev + sill + 0.18,
                    elev + sill + 0.44,
                    "mat_window_frame",
                );
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    -0.03,
                    0.03,
                    -screen_w,
                    screen_w,
                    elev + sill,
                    elev + sill + scr_h,
                    "mat_tv_screen",
                );
            } else {
                let stand_d = hw.min(0.14);
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    -stand_d,
                    stand_d,
                    -0.18,
                    0.18,
                    elev + 0.46,
                    elev + 0.485,
                    "mat_window_frame",
                );
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    -0.025,
                    0.025,
                    -0.05,
                    0.05,
                    elev + 0.485,
                    elev + 0.54,
                    "mat_window_frame",
                );
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    -0.03,
                    0.03,
                    -screen_w,
                    screen_w,
                    elev + 0.53,
                    elev + 1.20,
                    "mat_tv_screen",
                );
            }
        }
        "media_console" => {
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                hw,
                -hd,
                hd,
                elev,
                elev + 0.46,
                "mat_furn_wood",
            );
        }
        "coffee_table" => {
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                hw,
                -hd,
                hd,
                elev + 0.38,
                elev + 0.42,
                "mat_furn_wood",
            );
            add_four_legs(
                &mut fs,
                c,
                rot,
                hw - 0.03,
                hd - 0.03,
                0.055,
                elev,
                elev + 0.38,
                "mat_furn_wood",
            );
        }
        "dining_table" => {
            let h = 0.75;
            if hw.max(hd) >= 0.65 && hw.min(hd) >= 0.52 {
                // Chair-inclusive CAD dining block (2*hw × 2*hd): inset the tabletop and
                // place contrasting fabric-back chairs strictly inside the footprint.
                let (long_h, short_h, table_rot) = if hw >= hd {
                    (hw, hd, rot)
                } else {
                    (hd, hw, rot + 90.0)
                };
                let chair_band = (short_h - 0.40).clamp(0.20, 0.28);
                let table_hd = (short_h - chair_band).max(0.32);
                add_oriented_box(
                    &mut fs,
                    c,
                    table_rot,
                    -long_h,
                    long_h,
                    -table_hd,
                    table_hd,
                    elev + h - 0.04,
                    elev + h,
                    "mat_furn_wood",
                );
                add_four_legs(
                    &mut fs,
                    c,
                    table_rot,
                    long_h - 0.03,
                    table_hd - 0.03,
                    0.055,
                    elev,
                    elev + h - 0.04,
                    "mat_furn_wood",
                );
                let n_chairs = ((2.0 * long_h / 0.58).floor() as usize).clamp(1, 4);
                let step = (2.0 * long_h) / n_chairs as f64;
                let seat_hw = 0.20_f64.min(step * 0.42);
                let seat_d = 0.36_f64.min(short_h * 0.60);
                for i in 0..n_chairs {
                    let lx = -long_h + step * (i as f64 + 0.5);
                    for sign in [-1.0_f64, 1.0_f64] {
                        let outer = sign * (short_h - 0.01);
                        let back_in = sign * (short_h - 0.06);
                        let seat_in = sign * (short_h - 0.06 - seat_d);
                        let (by0, by1) = (outer.min(back_in), outer.max(back_in));
                        let (sy0, sy1) = (back_in.min(seat_in), back_in.max(seat_in));
                        let cy_ch = 0.5 * (outer + seat_in);
                        let rad = table_rot.to_radians();
                        let ch_c = c
                            + Vec2::new(-d_sin(rad), d_cos(rad)).scale(cy_ch)
                            + Vec2::new(d_cos(rad), d_sin(rad)).scale(lx);
                        add_oriented_box(
                            &mut fs,
                            c,
                            table_rot,
                            lx - seat_hw,
                            lx + seat_hw,
                            sy0,
                            sy1,
                            elev + 0.43,
                            elev + 0.47,
                            "mat_furn_fabric",
                        );
                        add_oriented_box(
                            &mut fs,
                            c,
                            table_rot,
                            lx - seat_hw,
                            lx + seat_hw,
                            by0,
                            by1,
                            elev + 0.47,
                            elev + 0.86,
                            "mat_furn_fabric",
                        );
                        add_four_legs(
                            &mut fs,
                            ch_c,
                            table_rot,
                            (seat_hw - 0.01).max(0.06),
                            (0.5 * (outer - seat_in).abs() - 0.01).max(0.06),
                            0.035,
                            elev,
                            elev + 0.43,
                            "mat_furn_wood",
                        );
                    }
                }
            } else {
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    -hw,
                    hw,
                    -hd,
                    hd,
                    elev + h - 0.04,
                    elev + h,
                    "mat_furn_wood",
                );
                add_four_legs(
                    &mut fs,
                    c,
                    rot,
                    hw - 0.03,
                    hd - 0.03,
                    0.055,
                    elev,
                    elev + h - 0.04,
                    "mat_furn_wood",
                );
            }
        }
        "desk" => {
            if fx.depth_m >= 0.74 {
                // Chair-inclusive CAD desk block (e.g. 1.20 × 0.825 m): desk flush to -Y, chair tucked inside +Y.
                let desk_d = 0.60_f64.min(fx.depth_m - 0.18);
                let dy1 = -hd + desk_d;
                for (x0, x1, z0, z1) in [
                    (-hw, hw, elev + 0.71, elev + 0.75),
                    (-hw, -hw + 0.04, elev, elev + 0.71),
                    (hw - 0.04, hw, elev, elev + 0.71),
                ] {
                    add_oriented_box(&mut fs, c, rot, x0, x1, -hd, dy1, z0, z1, "mat_furn_wood");
                }
                let sy0 = (dy1 - 0.14).max(-hd + 0.08);
                let back_y0 = (hd - 0.05).max(sy0 + 0.04);
                let chw = 0.21_f64.min(hw - 0.06);
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    -chw,
                    chw,
                    sy0,
                    hd,
                    elev + 0.43,
                    elev + 0.47,
                    "mat_furn_fabric",
                );
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    -chw,
                    chw,
                    back_y0,
                    hd,
                    elev + 0.47,
                    elev + 0.85,
                    "mat_furn_fabric",
                );
                let rad = rot.to_radians();
                let ch_c = c + Vec2::new(-d_sin(rad), d_cos(rad)).scale(0.5 * (sy0 + hd));
                add_four_legs(
                    &mut fs,
                    ch_c,
                    rot,
                    (chw - 0.01).max(0.06),
                    (0.5 * (hd - sy0) - 0.01).max(0.06),
                    0.035,
                    elev,
                    elev + 0.43,
                    "mat_furn_wood",
                );
            } else {
                for (x0, x1, z0, z1) in [
                    (-hw, hw, elev + 0.71, elev + 0.75),
                    (-hw, -hw + 0.04, elev, elev + 0.71),
                    (hw - 0.04, hw, elev, elev + 0.71),
                ] {
                    add_oriented_box(&mut fs, c, rot, x0, x1, -hd, hd, z0, z1, "mat_furn_wood");
                }
            }
        }
        "rug" => {
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                hw,
                -hd,
                hd,
                elev + 0.002,
                elev + 0.016,
                "mat_furn_rug",
            );
        }
        "wardrobe" => {
            // Doors face -Y.
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                hw,
                -hd,
                hd,
                elev,
                elev + 2.15,
                "mat_furn_wood",
            );
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -0.015,
                0.015,
                -hd - 0.008,
                -hd + 0.01,
                elev + 0.04,
                elev + 2.10,
                "mat_window_frame",
            );
        }
        "kitchen_counter" | "laundry_counter" => {
            if fx.width_m > 1.35 && fx.depth_m > 1.35 {
                let d_wing = 0.62_f64.min(fx.width_m * 0.45).min(fx.depth_m * 0.45);
                // L-shaped kitchen: rear wing along -Y and side wing along -X.
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    -hw,
                    hw,
                    -hd,
                    -hd + d_wing,
                    fz0,
                    fz0 + 0.86,
                    "mat_kitchen_cabinet",
                );
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    -hw - 0.01,
                    hw + 0.01,
                    -hd - 0.01,
                    -hd + d_wing + 0.01,
                    fz0 + 0.86,
                    fz0 + 0.90,
                    "mat_kitchen_counter",
                );
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    -hw,
                    -hw + d_wing,
                    -hd + d_wing,
                    hd,
                    fz0,
                    fz0 + 0.86,
                    "mat_kitchen_cabinet",
                );
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    -hw - 0.01,
                    -hw + d_wing + 0.01,
                    -hd + d_wing,
                    hd + 0.01,
                    fz0 + 0.86,
                    fz0 + 0.90,
                    "mat_kitchen_counter",
                );
            } else {
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    -hw,
                    hw,
                    -hd,
                    hd,
                    fz0,
                    fz0 + 0.86,
                    "mat_kitchen_cabinet",
                );
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    -hw - 0.01,
                    hw + 0.01,
                    -hd - 0.01,
                    hd + 0.01,
                    fz0 + 0.86,
                    fz0 + 0.90,
                    "mat_kitchen_counter",
                );
            }
        }
        "kitchen_sink" => {
            let rim = 0.045_f64.min(hw * 0.25).min(hd * 0.25);
            let deck = 0.09_f64.min(hd * 0.42);
            let z_top = elev + 0.90;
            // Stainless rim around recessed dark basin + rear faucet deck at -Y
            for (x0, x1, y0, y1) in [
                (-hw, hw, -hd, -hd + deck),
                (-hw, hw, hd - rim, hd),
                (-hw, -hw + rim, -hd + deck, hd - rim),
                (hw - rim, hw, -hd + deck, hd - rim),
            ] {
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    x0,
                    x1,
                    y0,
                    y1,
                    z_top,
                    z_top + 0.035,
                    "mat_appliance_steel",
                );
            }
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw + rim,
                hw - rim,
                -hd + deck,
                hd - rim,
                z_top + 0.002,
                z_top + 0.008,
                "mat_window_frame",
            );
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -0.015,
                0.015,
                -hd + 0.03,
                -hd + 0.06,
                z_top + 0.035,
                z_top + 0.22,
                "mat_railing",
            );
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -0.012,
                0.012,
                -hd + 0.03,
                (-hd + 0.20).min(hd - 0.04),
                z_top + 0.19,
                z_top + 0.22,
                "mat_railing",
            );
        }
        "stove" => {
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                hw,
                -hd,
                hd,
                elev + 0.87,
                elev + 0.915,
                "mat_tv_screen",
            );
            let bx = hw * 0.45;
            let by = hd * 0.45;
            for sx in [-bx, bx] {
                for sy in [-by, by] {
                    add_oriented_box(
                        &mut fs,
                        c,
                        rot,
                        sx - 0.08,
                        sx + 0.08,
                        sy - 0.08,
                        sy + 0.08,
                        elev + 0.915,
                        elev + 0.935,
                        "mat_railing",
                    );
                }
            }
        }
        "refrigerator" => {
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                hw,
                -hd,
                hd,
                elev,
                elev + 1.82,
                "mat_appliance_steel",
            );
            add_oriented_box(
                &mut fs,
                c,
                rot,
                hw * 0.62,
                hw * 0.72,
                hd,
                hd + 0.025,
                elev + 0.92,
                elev + 1.55,
                "mat_window_frame",
            );
        }
        "wc" | "toilet" => {
            // Cistern at -Y, bowl extending toward +Y.
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                hw,
                -hd,
                -hd + 0.22,
                elev,
                elev + 0.78,
                "mat_sanitary_porcelain",
            );
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw * 0.88,
                hw * 0.88,
                -hd + 0.22,
                hd,
                elev,
                elev + 0.41,
                "mat_sanitary_porcelain",
            );
        }
        "bath" => {
            let t = 0.08;
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                hw,
                -hd,
                hd,
                elev,
                elev + 0.12,
                "mat_sanitary_porcelain",
            );
            for (lx0, lx1, ly0, ly1) in [
                (-hw, hw, -hd, -hd + t),
                (-hw, hw, hd - t, hd),
                (-hw, -hw + t, -hd + t, hd - t),
                (hw - t, hw, -hd + t, hd - t),
            ] {
                add_oriented_box(
                    &mut fs,
                    c,
                    rot,
                    lx0,
                    lx1,
                    ly0,
                    ly1,
                    elev + 0.12,
                    elev + 0.55,
                    "mat_sanitary_porcelain",
                );
            }
        }
        "basin" | "vanity_sink" | "sink" => {
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                hw,
                -hd,
                hd,
                elev,
                elev + 0.82,
                "mat_kitchen_cabinet",
            );
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw * 0.8,
                hw * 0.8,
                -hd * 0.8,
                hd * 0.8,
                elev + 0.82,
                elev + 0.88,
                "mat_sanitary_porcelain",
            );
        }
        "washer" => {
            // Drum door faces +Y.
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                hw,
                -hd,
                hd,
                elev,
                elev + 0.85,
                "mat_sanitary_porcelain",
            );
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw * 0.55,
                hw * 0.55,
                hd - 0.01,
                hd + 0.025,
                elev + 0.22,
                elev + 0.64,
                "mat_appliance_steel",
            );
        }
        "shower" => {
            // 0.05 m porcelain tray + clear glass screen (L-shaped at +X/+Y corner when wide enough).
            let has_side = hw >= 0.35 && hd >= 0.35;
            for (x0, x1, y0, y1, z0, z1, mat) in [
                (
                    -hw,
                    hw,
                    -hd,
                    hd,
                    elev,
                    elev + 0.05,
                    "mat_sanitary_porcelain",
                ),
                (
                    -hw,
                    hw,
                    hd - 0.018,
                    hd,
                    elev + 0.05,
                    elev + 1.95,
                    "mat_glass",
                ),
                (
                    hw - 0.018,
                    hw,
                    -hd,
                    if has_side { hd - 0.018 } else { -hd },
                    elev + 0.05,
                    elev + 1.95,
                    "mat_glass",
                ),
            ] {
                add_oriented_box(&mut fs, c, rot, x0, x1, y0, y1, z0, z1, mat);
            }
        }
        "tank" | "equipment" => {
            let eh = fx.height_m.unwrap_or(1.40).clamp(0.45, 2.60);
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                hw,
                -hd,
                hd,
                elev,
                elev + eh,
                "mat_appliance_steel",
            );
        }
        "cabinet" => {
            let ch = fx.height_m.unwrap_or(0.85).clamp(0.35, 2.60);
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                hw,
                -hd,
                hd,
                elev,
                elev + ch,
                "mat_kitchen_cabinet",
            );
        }
        _ => {
            let fh = fx.height_m.unwrap_or(0.75).clamp(0.35, 2.40);
            add_oriented_box(
                &mut fs,
                c,
                rot,
                -hw,
                hw,
                -hd,
                hd,
                elev,
                elev + fh,
                "mat_furn_wood",
            );
        }
    }
    fs
}

fn collect_3d_bodies(doc: &CanonicalDocument, storey_filter: Option<&str>) -> Vec<GeneratedBody> {
    let mut out = Vec::new();

    // 1. Free 3D shapes (solid bodies, proxy shells, imported 3D meshes)
    for shape in doc.shapes.values() {
        if let Some(sf) = storey_filter {
            if shape.storey.as_deref() != Some(sf) {
                continue;
            }
        }
        let mut faces = shape.faces.clone();
        normalize_faceset_outward_normals(&mut faces);
        let default_material = faces
            .faces
            .values()
            .find_map(|f| f.front_material.clone())
            .unwrap_or_else(|| "mat_default".into());
        let b3 = faces.bbox();
        out.push(GeneratedBody {
            entity_id: shape.id.clone(),
            label: shape.label.clone(),
            kind: "free_shape".into(),
            storey_id: shape.storey.clone(),
            default_material,
            source: "user".into(),
            locked: shape.lock.as_ref().map(|l| l.is_locked()).unwrap_or(false),
            footprint: vec![
                Point2::new(b3.min[0], b3.min[1]),
                Point2::new(b3.max[0], b3.min[1]),
                Point2::new(b3.max[0], b3.max[1]),
                Point2::new(b3.min[0], b3.max[1]),
            ],
            base_z: b3.min[2],
            height_m: (b3.max[2] - b3.min[2]).max(0.05),
            faces,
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
            let fp = wall
                .primary_line()
                .and_then(|line| {
                    let dir = line.direction()?;
                    let half_n = dir.perp_left().scale(0.5 * wall.thickness.value);
                    Some(vec![
                        line.start - half_n,
                        line.end - half_n,
                        line.end + half_n,
                        line.start + half_n,
                    ])
                })
                .unwrap_or_default();
            out.push(GeneratedBody {
                entity_id: wall.id.clone(),
                label: wall.label.clone(),
                kind: "wall".into(),
                storey_id: Some(wall.storey.clone()),
                default_material: mat.into(),
                source: source_str(wall.thickness.source).into(),
                locked: wall.is_locked(),
                footprint: fp,
                base_z: elev + wall.base.value,
                height_m: wall.height.value.max(0.1),
                faces: fs,
            });
        }
    }

    // 3. Hosted Openings (Door frames + leaf; Window sill + frame + mullions + translucent glass!)
    for op in doc.building.openings.values() {
        if let Some(sf) = storey_filter {
            if op.storey != sf {
                continue;
            }
        }
        let Some(wall) = doc.building.walls.get(&op.host) else {
            continue;
        };
        let Some(line) = wall.primary_line() else {
            continue;
        };
        let Some(dir) = line.direction() else {
            continue;
        };
        let elev = doc
            .building
            .storeys
            .get(&op.storey)
            .map(|s| s.elevation.value)
            .unwrap_or(0.0);
        let wall_z0 = elev + wall.base.value;
        let wall_top = wall_z0 + wall.height.value.max(0.1);
        let z0 = (elev + op.sill.value.max(0.0)).max(wall_z0);
        if z0 >= wall_top - 0.05 {
            continue;
        }
        let op_h = op.height.value.min(wall_top - z0).max(0.1);
        let c = line.start + dir.scale(op.offset.clamp(0.0, line.length()));
        let rot_deg = crate::math::d_atan2(dir.y, dir.x).to_degrees();
        let hw = (op.width.value * 0.5).max(0.18);
        let half_th = (wall.thickness.value * 0.5 + 0.015).max(0.06);
        let mut fs = FaceSet::new();

        let (kind_str, default_mat) = match op.kind {
            OpeningKind::Door => {
                let mut is_sliding = op
                    .swing
                    .as_ref()
                    .map(|s| s.hinge == SwingSide::Sliding)
                    .unwrap_or(false);
                if !is_sliding {
                    'chk: for r in &op.refs {
                        for hid in &r.handles {
                            if let Some(rec) = doc.drafting.get(hid) {
                                if matches!(
                                    rec.ext.get("door_kind").and_then(|v| v.as_str()),
                                    Some("sliding" | "pocket")
                                ) {
                                    is_sliding = true;
                                    break 'chk;
                                }
                            }
                        }
                    }
                }
                // Slim recessed leaf + top track for sliding/pocket doors (no perpendicular fin).
                let (jamb, top_h, leaf_hy, h_y, h_z0, h_z1, top_mat, top_hy) = if is_sliding {
                    (
                        0.045,
                        0.055,
                        0.018,
                        0.026,
                        0.90,
                        1.12,
                        "mat_window_frame",
                        0.032,
                    )
                } else {
                    (
                        0.055,
                        0.055,
                        0.025,
                        0.045,
                        0.96,
                        1.04,
                        "mat_door_wood",
                        half_th,
                    )
                };
                for (lx0, lx1, ly, z_lo, z_hi, mat) in [
                    (-hw, -hw + jamb, half_th, z0, z0 + op_h, "mat_door_wood"),
                    (hw - jamb, hw, half_th, z0, z0 + op_h, "mat_door_wood"),
                    (-hw, hw, top_hy, z0 + op_h - top_h, z0 + op_h, top_mat),
                    (
                        -hw + jamb,
                        hw - jamb,
                        leaf_hy,
                        z0 + 0.01,
                        z0 + op_h - top_h,
                        "mat_door_wood",
                    ),
                    (
                        hw - jamb - 0.13,
                        hw - jamb - 0.06,
                        h_y,
                        z0 + h_z0,
                        z0 + h_z1,
                        "mat_railing",
                    ),
                ] {
                    add_oriented_box(&mut fs, c, rot_deg, lx0, lx1, -ly, ly, z_lo, z_hi, mat);
                }
                ("door", "mat_door_wood")
            }
            OpeningKind::Window => {
                let fr = 0.055;
                let fd = 0.045_f64.min(half_th);
                // Stone/aluminum sill projecting slightly
                if op.sill.value > 0.15 {
                    add_oriented_box(
                        &mut fs,
                        c,
                        rot_deg,
                        -hw - 0.04,
                        hw + 0.04,
                        -half_th - 0.02,
                        half_th + 0.02,
                        z0 - 0.04,
                        z0 + 0.01,
                        "mat_stone",
                    );
                }
                for (lx0, lx1, z_lo, z_hi) in [
                    (-hw, -hw + fr, z0, z0 + op_h),
                    (hw - fr, hw, z0, z0 + op_h),
                    (-hw + fr, hw - fr, z0, z0 + fr),
                    (-hw + fr, hw - fr, z0 + op_h - fr, z0 + op_h),
                ] {
                    add_oriented_box(
                        &mut fs,
                        c,
                        rot_deg,
                        lx0,
                        lx1,
                        -fd,
                        fd,
                        z_lo,
                        z_hi,
                        "mat_window_frame",
                    );
                }
                if op.width.value >= 1.60 {
                    add_oriented_box(
                        &mut fs,
                        c,
                        rot_deg,
                        -0.025,
                        0.025,
                        -fd,
                        fd,
                        z0 + fr,
                        z0 + op_h - fr,
                        "mat_window_frame",
                    );
                }
                add_oriented_box(
                    &mut fs,
                    c,
                    rot_deg,
                    -hw + fr,
                    hw - fr,
                    -0.012,
                    0.012,
                    z0 + fr,
                    z0 + op_h - fr,
                    "mat_glass",
                );
                ("window", "mat_glass")
            }
            OpeningKind::Void => continue,
        };

        out.push(GeneratedBody {
            entity_id: op.id.clone(),
            label: op.label.clone(),
            kind: kind_str.into(),
            storey_id: Some(op.storey.clone()),
            default_material: default_mat.into(),
            source: source_str(op.width.source).into(),
            locked: op.lock.as_ref().map(|l| l.is_locked()).unwrap_or(false),
            footprint: oriented_rect_points(c, rot_deg, -hw, hw, -half_th, half_th),
            base_z: z0,
            height_m: op_h,
            faces: fs,
        });
    }

    // 4. Parametric Slabs (supports both single-polyline and multi-segment curve loops, with holes!)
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
        let outer_pts = collect_curve_loop_points(&slab.outline);
        if outer_pts.len() >= 3 {
            let hole_pts: Vec<Vec<Point2>> = slab
                .holes
                .iter()
                .map(|h| collect_curve_loop_points(h))
                .filter(|pts| pts.len() >= 3)
                .collect();
            let lab_up = slab.label.to_ascii_uppercase();
            let mat = if lab_up.contains("GRASS")
                || lab_up.contains("EARTH")
                || slab.label.contains("דשא")
                || slab.label.contains("גינה")
            {
                "mat_landscape_green"
            } else if lab_up.contains("BALC") || lab_up.contains("RIZUF") {
                "mat_balcony_tile"
            } else {
                "mat_slab"
            };
            let z_bot = elev + slab.top_offset - slab.thickness.value;
            if let Some((fs, _)) = FaceSet::make_extruded_polygon(
                &outer_pts,
                &hole_pts,
                z_bot,
                slab.thickness.value,
                Some(mat.into()),
            ) {
                out.push(GeneratedBody {
                    entity_id: slab.id.clone(),
                    label: slab.label.clone(),
                    kind: "slab".into(),
                    storey_id: Some(slab.storey.clone()),
                    default_material: mat.into(),
                    source: source_str(slab.thickness.source).into(),
                    locked: slab.lock.as_ref().map(|l| l.is_locked()).unwrap_or(false),
                    footprint: outer_pts,
                    base_z: z_bot,
                    height_m: slab.thickness.value,
                    faces: fs,
                });
            }
        }
    }

    // 5. Parametric Roofs (seat flush at `elev` on Roof/parapet storeys, on wall tops when full walls exist, or at `elev + ftf - roof_th` otherwise)
    for roof in doc.building.roofs.values() {
        if let Some(sf) = storey_filter {
            if roof.storey != sf {
                continue;
            }
        }
        let (elev, ftf, is_roof_named) = doc
            .building
            .storeys
            .get(&roof.storey)
            .map(|s| {
                let rn = s.name.he.contains("גג")
                    || s.name.he.to_ascii_lowercase().contains("roof")
                    || s.name.en.to_ascii_lowercase().contains("roof");
                (s.elevation.value, s.floor_to_floor.value, rn)
            })
            .unwrap_or((0.0, 3.0, false));
        let outer_pts = collect_curve_loop_points(&roof.outline);
        if outer_pts.len() >= 3 {
            let roof_th = 0.22;
            let max_wall_h = doc
                .building
                .walls
                .values()
                .filter(|w| w.storey == roof.storey)
                .map(|w| w.height.value)
                .fold(0.0_f64, f64::max);
            // On a dedicated Roof parapet storey (walls <= 1.25 m or named Roof/גג with low/no walls),
            // avoid Z-fighting at `elev` by sitting on `elev` when parapets cover `roof_th`, else 1 cm proud below `elev`.
            let z_bot = if max_wall_h <= 1.25 && (is_roof_named || max_wall_h > 0.0) {
                if max_wall_h >= roof_th {
                    elev
                } else {
                    elev - roof_th + 0.01
                }
            } else if max_wall_h > 1.25 {
                elev + max_wall_h - roof_th
            } else {
                elev + ftf - roof_th
            };
            if let Some((fs, _)) = FaceSet::make_extruded_polygon(
                &outer_pts,
                &[],
                z_bot,
                roof_th,
                Some("mat_roof".into()),
            ) {
                out.push(GeneratedBody {
                    entity_id: roof.id.clone(),
                    label: roof.label.clone(),
                    kind: "roof".into(),
                    storey_id: Some(roof.storey.clone()),
                    default_material: "mat_roof".into(),
                    source: "drawing".into(),
                    locked: roof.lock.as_ref().map(|l| l.is_locked()).unwrap_or(false),
                    footprint: outer_pts,
                    base_z: z_bot,
                    height_m: roof_th,
                    faces: fs,
                });
            }
        }
    }

    // 6. Parametric Stairs (multi-flight, sloped waist soffit, intermediate landing, inner handrail)
    for stair in doc.building.stairs.values() {
        if let Some(sf) = storey_filter {
            if stair.storey != sf {
                continue;
            }
        }
        if stair.flights.is_empty() {
            continue;
        }
        let elev = doc
            .building
            .storeys
            .get(&stair.storey)
            .map(|s| s.elevation.value)
            .unwrap_or(0.0);
        let total_risers: u32 = stair.flights.iter().map(|f| f.risers.max(1)).sum();
        let target_rise = stair
            .to_storey
            .as_deref()
            .and_then(|sid| doc.building.storeys.get(sid))
            .map(|s| s.elevation.value - elev)
            .filter(|r| *r > 0.5)
            .unwrap_or((total_risers as f64) * stair.riser.value);
        let riser_h = (target_rise / (total_risers.max(1) as f64)).clamp(0.10, 0.25);
        let waist = 0.16_f64;

        let mut fs = FaceSet::new();
        let mut cur_z = elev;
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut push_fp = |p: Point2| {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        };

        let n_flights = stair.flights.len();
        let mut rendered_any = false;
        for (idx, flight) in stair.flights.iter().enumerate() {
            let run_len = flight.start.distance(flight.end);
            if run_len < 0.20 {
                continue;
            }
            let Some(dir) = (flight.end - flight.start).normalized() else {
                continue;
            };
            rendered_any = true;
            let fw = flight.width_m.clamp(0.60, 2.40);
            let hw = 0.5 * fw;
            let perp_unit = dir.perp_left();
            let perp = perp_unit.scale(hw);
            let rot_deg = crate::math::d_atan2(dir.y, dir.x).to_degrees();
            let n_steps = flight.risers.max(1);
            let step_run = run_len / (n_steps as f64);

            for p in [
                flight.start - perp,
                flight.end - perp,
                flight.end + perp,
                flight.start + perp,
            ] {
                push_fp(p);
            }

            // Stepped flight with sloped waist soffit (first step grounds at elev)
            for s in 0..n_steps {
                let f_s = s as f64;
                let s0 = flight.start + dir.scale(f_s * step_run);
                let s1 = flight.start + dir.scale((f_s + 1.0) * step_run);
                let mid = s0.midpoint(s1);
                let step_z_top = cur_z + (f_s + 1.0) * riser_h;
                let step_z_bot = if idx == 0 && s == 0 {
                    elev
                } else {
                    (cur_z + f_s * riser_h - waist).max(elev)
                };
                let lx0 = -0.5 * step_run - if s > 0 { 0.01 } else { 0.0 };
                let lx1 = 0.5 * step_run;
                add_oriented_box(
                    &mut fs,
                    mid,
                    rot_deg,
                    lx0,
                    lx1,
                    -hw,
                    hw,
                    step_z_bot,
                    step_z_top,
                    "mat_stair",
                );
            }

            let next_z = cur_z + (n_steps as f64) * riser_h;

            // Inner handrail and posts (0.92 m above step nosings)
            let inner_sign = if n_flights >= 2 {
                let other_idx = if idx + 1 < n_flights {
                    idx + 1
                } else {
                    idx - 1
                };
                let other = &stair.flights[other_idx];
                let to_other = other.start.midpoint(other.end) - flight.start.midpoint(flight.end);
                if perp_unit.dot(to_other) >= 0.0 {
                    1.0
                } else {
                    -1.0
                }
            } else {
                1.0
            };
            let rail_off = perp_unit.scale(inner_sign * (hw - 0.04));
            let rail_h = 0.92;
            let p_rail_a = flight.start + dir.scale(0.5 * step_run) + rail_off;
            let p_rail_m = flight.start.midpoint(flight.end) + rail_off;
            let p_rail_b = flight.end - dir.scale(0.5 * step_run) + rail_off;
            let z_rail_a = cur_z + riser_h;
            let z_rail_m = 0.5 * (cur_z + next_z);
            let z_rail_b = next_z;
            for (rp, rz) in [
                (p_rail_a, z_rail_a),
                (p_rail_m, z_rail_m),
                (p_rail_b, z_rail_b),
            ] {
                add_oriented_box(
                    &mut fs,
                    rp,
                    rot_deg,
                    -0.025,
                    0.025,
                    -0.025,
                    0.025,
                    rz,
                    rz + rail_h,
                    "mat_railing",
                );
            }
            add_sloped_beam(
                &mut fs,
                Point3::new(p_rail_a.x, p_rail_a.y, z_rail_a + rail_h),
                Point3::new(p_rail_b.x, p_rail_b.y, z_rail_b + rail_h),
                0.025,
                0.025,
                "mat_railing",
            );

            // Intermediate landing slab connecting this flight to the next flight
            if idx + 1 < n_flights {
                let next_fl = &stair.flights[idx + 1];
                let next_fw = next_fl.width_m.clamp(0.60, 2.40);
                let land_d = fw.max(next_fw).clamp(0.85, 1.30);
                let dir_b = (next_fl.end - next_fl.start).normalized().unwrap_or(dir);
                let perp_b = dir_b.perp_left().scale(0.5 * next_fw);
                let corner_pts = [
                    flight.end - perp,
                    flight.end + perp,
                    next_fl.start - perp_b,
                    next_fl.start + perp_b,
                ];
                let origin = flight.end;
                let mut u_min = 0.0_f64;
                let mut u_max = 0.0_f64;
                let mut v_min = f64::INFINITY;
                let mut v_max = f64::NEG_INFINITY;
                for cp in corner_pts {
                    let rel = cp - origin;
                    let u = rel.dot(dir);
                    let v = rel.dot(perp_unit);
                    u_min = u_min.min(u);
                    u_max = u_max.max(u);
                    v_min = v_min.min(v);
                    v_max = v_max.max(v);
                }
                if dir.dot(dir_b) < -0.5 {
                    // U-turn / dog-leg: extend landing slab forward along +dir
                    u_max = u_max.max(0.0) + land_d;
                } else {
                    if u_max - u_min < 0.85 {
                        u_max = u_min + 0.85;
                    }
                    if v_max - v_min < 0.85 {
                        let vc = 0.5 * (v_min + v_max);
                        v_min = vc - 0.425;
                        v_max = vc + 0.425;
                    }
                }
                let l_pts = [
                    origin + dir.scale(u_min) + perp_unit.scale(v_min),
                    origin + dir.scale(u_max) + perp_unit.scale(v_min),
                    origin + dir.scale(u_max) + perp_unit.scale(v_max),
                    origin + dir.scale(u_min) + perp_unit.scale(v_max),
                ];
                for lp in l_pts {
                    push_fp(lp);
                }
                add_oriented_box(
                    &mut fs,
                    origin,
                    rot_deg,
                    u_min,
                    u_max,
                    v_min,
                    v_max,
                    next_z - waist,
                    next_z,
                    "mat_stair",
                );
            }

            cur_z = next_z;
        }

        if rendered_any && min_x.is_finite() {
            let fp = vec![
                Point2::new(min_x, min_y),
                Point2::new(max_x, min_y),
                Point2::new(max_x, max_y),
                Point2::new(min_x, max_y),
            ];
            out.push(GeneratedBody {
                entity_id: stair.id.clone(),
                label: stair.label.clone(),
                kind: "stair".into(),
                storey_id: Some(stair.storey.clone()),
                default_material: "mat_stair".into(),
                source: source_str(stair.riser.source).into(),
                locked: stair.lock.as_ref().map(|l| l.is_locked()).unwrap_or(false),
                footprint: fp,
                base_z: elev,
                height_m: (cur_z - elev).max(0.2),
                faces: fs,
            });
        }
    }

    // 7. Balcony & Stair Railings (metal pickets by default; translucent glass panel when labeled)
    for rl in doc.building.railings.values() {
        if let Some(sf) = storey_filter {
            if rl.storey != sf {
                continue;
            }
        }
        if rl.points.len() < 2 {
            continue;
        }
        let elev = doc
            .building
            .storeys
            .get(&rl.storey)
            .map(|s| s.elevation.value)
            .unwrap_or(0.0);
        let h = rl.height.value.clamp(0.6, 1.5);
        let lbl_low = rl.label.to_ascii_lowercase();
        let is_glass =
            lbl_low.contains("glass") || lbl_low.contains("זכוכית") || lbl_low.contains("glaz");
        let mut fs = FaceSet::new();
        for seg in rl.points.windows(2) {
            let p0 = seg[0];
            let p1 = seg[1];
            let len = p0.distance(p1);
            if len < 0.08 {
                continue;
            }
            let dir = (p1 - p0).normalized().unwrap_or(Vec2::new(1.0, 0.0));
            let mid = p0.midpoint(p1);
            let rot_deg = crate::math::d_atan2(dir.y, dir.x).to_degrees();
            let hlen = len * 0.5;
            if is_glass {
                // Top handrail
                add_oriented_box(
                    &mut fs,
                    mid,
                    rot_deg,
                    -hlen,
                    hlen,
                    -0.03,
                    0.03,
                    elev + h - 0.05,
                    elev + h,
                    "mat_railing",
                );
                // Translucent glass balustrade infill
                add_oriented_box(
                    &mut fs,
                    mid,
                    rot_deg,
                    -hlen,
                    hlen,
                    -0.01,
                    0.01,
                    elev + 0.06,
                    elev + h - 0.06,
                    "mat_glass",
                );
                // Posts at start, end, and every ~1.25 m
                let n_posts = (len / 1.25).ceil().max(1.0) as usize;
                for k in 0..=n_posts {
                    let t = (k as f64) / (n_posts as f64);
                    let post_pt = p0 + dir.scale(t * len);
                    add_oriented_box(
                        &mut fs,
                        post_pt,
                        rot_deg,
                        -0.025,
                        0.025,
                        -0.025,
                        0.025,
                        elev,
                        elev + h,
                        "mat_railing",
                    );
                }
            } else {
                // Standard architectural metal railing: top handrail, bottom rail, main posts,
                // and slim vertical pickets with open air between bars.
                add_oriented_box(
                    &mut fs,
                    mid,
                    rot_deg,
                    -hlen,
                    hlen,
                    -0.028,
                    0.028,
                    elev + h - 0.045,
                    elev + h,
                    "mat_railing",
                );
                add_oriented_box(
                    &mut fs,
                    mid,
                    rot_deg,
                    -hlen,
                    hlen,
                    -0.022,
                    0.022,
                    elev + 0.07,
                    elev + 0.105,
                    "mat_railing",
                );
                let n_posts = (len / 1.35).ceil().max(1.0) as usize;
                for k in 0..=n_posts {
                    let t = (k as f64) / (n_posts as f64);
                    let post_pt = p0 + dir.scale(t * len);
                    add_oriented_box(
                        &mut fs,
                        post_pt,
                        rot_deg,
                        -0.0225,
                        0.0225,
                        -0.0225,
                        0.0225,
                        elev,
                        elev + h,
                        "mat_railing",
                    );
                }
                let n_pickets = (len / 0.28).floor() as usize;
                for k in 1..n_pickets {
                    let dist = (k as f64) * 0.28;
                    if dist >= len - 0.08 {
                        break;
                    }
                    let post_spacing = len / (n_posts as f64);
                    let rem = dist % post_spacing;
                    if rem < 0.055 || (post_spacing - rem) < 0.055 {
                        continue;
                    }
                    let picket_pt = p0 + dir.scale(dist);
                    add_oriented_box(
                        &mut fs,
                        picket_pt,
                        rot_deg,
                        -0.008,
                        0.008,
                        -0.008,
                        0.008,
                        elev + 0.09,
                        elev + h - 0.045,
                        "mat_railing",
                    );
                }
            }
        }
        out.push(GeneratedBody {
            entity_id: rl.id.clone(),
            label: rl.label.clone(),
            kind: "railing".into(),
            storey_id: Some(rl.storey.clone()),
            default_material: "mat_railing".into(),
            source: source_str(rl.height.source).into(),
            locked: rl.lock.as_ref().map(|l| l.is_locked()).unwrap_or(false),
            footprint: rl.points.clone(),
            base_z: elev,
            height_m: h,
            faces: fs,
        });
    }

    // 8. Furniture, Kitchen, Appliances & Sanitary Fixtures
    for fx in doc.building.fixtures.values() {
        if let Some(sf) = storey_filter {
            if fx.storey != sf {
                continue;
            }
        }
        let elev = doc
            .building
            .storeys
            .get(&fx.storey)
            .map(|s| s.elevation.value)
            .unwrap_or(0.0);
        let fs = synthesize_fixture_faceset(fx, elev);
        let (default_mat, default_h) = fixture_primary_material_and_height(&fx.kind);
        let h = fx.height_m.unwrap_or(default_h);
        let hw = (fx.width_m * 0.5).max(0.06);
        let hd = (fx.depth_m * 0.5).max(0.06);
        out.push(GeneratedBody {
            entity_id: fx.id.clone(),
            label: fx.label.clone(),
            kind: "fixture".into(),
            storey_id: Some(fx.storey.clone()),
            default_material: default_mat.into(),
            source: "drawing".into(),
            locked: false,
            footprint: oriented_rect_points(fx.position, fx.rotation_deg, -hw, hw, -hd, hd),
            base_z: elev + fx.sill_m,
            height_m: h,
            faces: fs,
        });
    }

    // Apply each storey's `plan_transform` once uniformly to all storey-scoped 3D bodies and footprints.
    for body in &mut out {
        if let Some(ref sid) = body.storey_id {
            if let Some(st) = doc.building.storeys.get(sid) {
                let xf = st.plan_transform;
                if !is_identity_transform(&xf) {
                    transform_faceset_2d(&mut body.faces, &xf);
                    for p in &mut body.footprint {
                        *p = xf.apply(*p);
                    }
                }
            }
        }
    }

    out
}

fn is_identity_transform(xf: &Transform2) -> bool {
    xf.tx.abs() < 1e-12
        && xf.ty.abs() < 1e-12
        && xf.rotation_rad.abs() < 1e-12
        && (xf.scale - 1.0).abs() < 1e-12
}

fn transform_faceset_2d(fs: &mut FaceSet, xf: &Transform2) {
    if is_identity_transform(xf) {
        return;
    }
    let scale_abs = xf.scale.abs().max(1e-9);
    let sgn = if xf.scale < 0.0 { -1.0 } else { 1.0 };
    let c = d_cos(xf.rotation_rad) * sgn;
    let s = d_sin(xf.rotation_rad) * sgn;
    for p in fs.vertices.values_mut() {
        let p2 = xf.apply(Point2::new(p.x, p.y));
        p.x = p2.x;
        p.y = p2.y;
    }
    for f in fs.faces.values_mut() {
        let old_n = f.plane.normal;
        let old_p0 = Point3::new(
            -f.plane.d * old_n.x,
            -f.plane.d * old_n.y,
            -f.plane.d * old_n.z,
        );
        let new_p0_xy = xf.apply(Point2::new(old_p0.x, old_p0.y));
        let new_p0 = Point3::new(new_p0_xy.x, new_p0_xy.y, old_p0.z);
        let rnx = (old_n.x * c - old_n.y * s) / scale_abs;
        let rny = (old_n.x * s + old_n.y * c) / scale_abs;
        let rnz = old_n.z;
        let rlen = libm::sqrt(rnx * rnx + rny * rny + rnz * rnz);
        if rlen > 1e-12 {
            let nn = Vec3::new(rnx / rlen, rny / rlen, rnz / rlen);
            f.plane.normal = nn;
            f.plane.d = normalize_zero(-(nn.x * new_p0.x + nn.y * new_p0.y + nn.z * new_p0.z));
        }
        let uvo = xf.apply(Point2::new(
            f.uv_projection.origin.x,
            f.uv_projection.origin.y,
        ));
        f.uv_projection.origin = Point3::new(uvo.x, uvo.y, f.uv_projection.origin.z);
        let ux = f.uv_projection.u_axis;
        let vx = f.uv_projection.v_axis;
        f.uv_projection.u_axis = Vec3::new(ux.x * c - ux.y * s, ux.x * s + ux.y * c, ux.z);
        f.uv_projection.v_axis = Vec3::new(vx.x * c - vx.y * s, vx.x * s + vx.y * c, vx.z);
    }
}

fn storey_point_world(doc: &CanonicalDocument, storey_id: &str, p: Point2) -> Point2 {
    doc.building
        .storeys
        .get(storey_id)
        .map(|s| s.plan_transform.apply(p))
        .unwrap_or(p)
}

fn strip_closing_duplicate(mut pts: Vec<Point2>) -> Vec<Point2> {
    while pts.len() >= 2 && pts.first().unwrap().distance(*pts.last().unwrap()) <= 1.0e-6 {
        pts.pop();
    }
    pts
}

#[inline(never)]
fn synthesize_wall_faceset(
    doc: &CanonicalDocument,
    wall: &Wall,
    storey_elev: f64,
) -> Option<FaceSet> {
    let line = wall.primary_line()?;
    let dir = line.direction()?;
    let wlen = line.length();
    if wlen < 1.0e-4 {
        return None;
    }
    let z0 = storey_elev + wall.base.value;
    let h = wall.height.value.max(0.1);
    let z_top = z0 + h;
    let eff_th = if wall.thickness.value < 0.06 {
        0.07
    } else {
        wall.thickness.value
    };
    let half_th = 0.5 * eff_th;
    // Extend end faces at L/T joins by half of the adjacent wall's thickness to close outer corner notches.
    let (mut ext_start, mut ext_end) = (0.0_f64, 0.0_f64);
    for j in &wall.joins {
        if !matches!(j.kind, JoinKind::L | JoinKind::T) {
            continue;
        }
        let Some(adj) = doc.building.walls.get(&j.wall) else {
            continue;
        };
        if adj.storey != wall.storey {
            continue;
        }
        if let Some(adj_dir) = adj.primary_line().and_then(|al| al.direction()) {
            if dir.cross(adj_dir).abs() <= 0.15 {
                continue;
            }
        }
        let pad = 0.5 * adj.thickness.value.max(0.0);
        match j.at {
            WallEnd::Start => ext_start = ext_start.max(pad),
            WallEnd::End => ext_end = ext_end.max(pad),
        }
    }
    let rot_deg = crate::math::d_atan2(dir.y, dir.x).to_degrees();
    let mat = match wall.role.value {
        WallRole::ProtectedRoom => "mat_concrete_mamad",
        WallRole::LoadBearing => "mat_wall_structural",
        _ => "mat_wall_partition",
    };

    // Collect exact hosted rectangular cutouts [t_lo, t_hi] x [oz_lo, oz_hi] in wall coords.
    // Includes both direct `op.host == wall.id` openings and parallel overlapping same-storey
    // openings within `wall.thickness * 0.65 + 0.14 m` and 12 deg.
    let mut holes: Vec<(f64, f64, f64, f64)> = Vec::new();
    let mut t_breaks: Vec<f64> = vec![-ext_start, wlen + ext_end];
    for op in doc.building.openings.values() {
        if op.storey != wall.storey {
            continue;
        }
        let hw = (0.5 * op.width.value).max(0.12);
        let (t_lo, t_hi) = if op.host == wall.id {
            let off = op.offset.clamp(0.0, wlen);
            ((off - hw).max(0.0), (off + hw).min(wlen))
        } else {
            let op_rad = op.derived_rotation_deg.to_radians();
            let op_dir = Vec2::new(d_cos(op_rad), d_sin(op_rad));
            // sin(12 deg) ~= 0.2079
            if dir.cross(op_dir).abs() > 0.2079 {
                continue;
            }
            let rel = op.derived_center - line.start;
            let perp_dist = rel.cross(dir).abs();
            if perp_dist > wall.thickness.value * 0.65 + 0.14 {
                continue;
            }
            let off = rel.dot(dir);
            if off + hw <= 0.04 || off - hw >= wlen - 0.04 {
                continue;
            }
            ((off - hw).max(0.0), (off + hw).min(wlen))
        };
        if t_hi - t_lo < 0.04 {
            continue;
        }
        let oz_lo = (storey_elev + op.sill.value.max(0.0)).max(z0);
        if oz_lo >= z_top - 0.04 {
            continue;
        }
        let oz_hi = (oz_lo + op.height.value.max(0.1)).min(z_top);
        if oz_hi - oz_lo < 0.04 {
            continue;
        }
        holes.push((t_lo, t_hi, oz_lo, oz_hi));
        t_breaks.push(t_lo);
        t_breaks.push(t_hi);
    }

    if holes.is_empty() {
        let half_n = dir.perp_left().scale(half_th);
        let p0 = line.start - dir.scale(ext_start);
        let p1 = line.end + dir.scale(ext_end);
        let footprint = [p0 - half_n, p1 - half_n, p1 + half_n, p0 + half_n];
        return FaceSet::make_extruded_polygon(&footprint, &[], z0, h, None).map(|(fs, _)| fs);
    }

    // Exact parametric slicing along wall axis avoids coplanar BSP boolean failures on
    // floor-to-ceiling sliding doors (`sill == 0`) and flush-top openings.
    t_breaks.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut uniq_t: Vec<f64> = Vec::with_capacity(t_breaks.len());
    for tv in t_breaks {
        if uniq_t.last().map(|&p| (tv - p) > 1.0e-3).unwrap_or(true) {
            uniq_t.push(tv);
        }
    }

    let mut wall_fs = FaceSet::new();
    for seg in uniq_t.windows(2) {
        let ta = seg[0];
        let tb = seg[1];
        if tb - ta < 1.0e-3 {
            continue;
        }
        let tm = 0.5 * (ta + tb);
        let mut z_cuts: Vec<(f64, f64)> = holes
            .iter()
            .filter(|(hl, hh, _, _)| tm > *hl + 1.0e-4 && tm < *hh - 1.0e-4)
            .map(|(_, _, zl, zh)| (*zl, *zh))
            .collect();
        z_cuts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        // Merge overlapping vertical cutout intervals and emit complementary solid wall spans.
        let mut cur_z = z0;
        let mid_pt = line.start + dir.scale(tm);
        let half_span = 0.5 * (tb - ta);
        for (cz0, cz1) in z_cuts {
            if cz0 > cur_z + 0.01 {
                add_oriented_box(
                    &mut wall_fs,
                    mid_pt,
                    rot_deg,
                    -half_span,
                    half_span,
                    -half_th,
                    half_th,
                    cur_z,
                    cz0,
                    mat,
                );
            }
            if cz1 > cur_z {
                cur_z = cz1;
            }
        }
        if z_top > cur_z + 0.01 {
            add_oriented_box(
                &mut wall_fs,
                mid_pt,
                rot_deg,
                -half_span,
                half_span,
                -half_th,
                half_th,
                cur_z,
                z_top,
                mat,
            );
        }
    }
    Some(wall_fs)
}

fn append_faceset_to_batches_3d(
    fs: &FaceSet,
    storey_id: Option<Id>,
    default_material: &str,
    pick_id: u32,
    batches: &mut Vec<Batch3D>,
) {
    // Collect undirected outer-loop edges using compact gap-sort + binary search
    // to avoid BTreeMap/driftsort monomorphization bloat in WASM.
    let mut raw_edges: Vec<(u32, u32, [f64; 3])> = Vec::new();
    for face in fs.faces.values() {
        let Some(nn) = face.plane.normal.normalized() else {
            continue;
        };
        let loop_len = face.outer_loop.len();
        for i in 0..loop_len {
            let va = face.outer_loop[i];
            let vb = face.outer_loop[(i + 1) % loop_len];
            raw_edges.push((va.min(vb), va.max(vb), [nn.x, nn.y, nn.z]));
        }
    }
    let mut gap = 1usize;
    while gap < raw_edges.len() / 3 {
        gap = gap * 3 + 1;
    }
    while gap >= 1 {
        for i in gap..raw_edges.len() {
            let item = raw_edges[i];
            let mut j = i;
            while j >= gap && (raw_edges[j - gap].0, raw_edges[j - gap].1) > (item.0, item.1) {
                raw_edges[j] = raw_edges[j - gap];
                j -= gap;
            }
            raw_edges[j] = item;
        }
        gap /= 3;
    }
    let mut pending_edges: Vec<(u32, u32, bool)> = Vec::new();
    let mut idx = 0;
    while idx < raw_edges.len() {
        let key = (raw_edges[idx].0, raw_edges[idx].1);
        let mut end = idx + 1;
        while end < raw_edges.len() && (raw_edges[end].0, raw_edges[end].1) == key {
            end += 1;
        }
        let run = &raw_edges[idx..end];
        let mut is_coplanar = false;
        'pair: for (a, ea) in run.iter().enumerate() {
            let n0 = ea.2;
            for eb in &run[a + 1..] {
                let n1 = eb.2;
                if n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2] >= 0.985 {
                    is_coplanar = true;
                    break 'pair;
                }
            }
        }
        if !is_coplanar {
            pending_edges.push((key.0, key.1, false));
        }
        idx = end;
    }

    for (&fid, face) in &fs.faces {
        let mat = face.front_material.as_deref().unwrap_or(default_material);
        let mut b_idx = 0usize;
        let mut found = false;
        while b_idx < batches.len() {
            match batches[b_idx]
                .storey_id
                .as_deref()
                .cmp(&storey_id.as_deref())
                .then_with(|| batches[b_idx].material_id.as_str().cmp(mat))
            {
                core::cmp::Ordering::Equal => {
                    found = true;
                    break;
                }
                core::cmp::Ordering::Greater => break,
                core::cmp::Ordering::Less => b_idx += 1,
            }
        }
        if !found {
            batches.insert(
                b_idx,
                Batch3D {
                    storey_id: storey_id.clone(),
                    material_id: mat.to_string(),
                    positions_f32: Vec::new(),
                    normals_f32: Vec::new(),
                    uvs_f32: Vec::new(),
                    indices_u32: Vec::new(),
                    edge_indices_u32: Vec::new(),
                    pick_ids_u32: Vec::new(),
                },
            );
        }
        let batch = &mut batches[b_idx];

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

        // Emit each kept undirected crease edge once
        let loop_len = face.outer_loop.len();
        for i in 0..loop_len {
            let va = face.outer_loop[i];
            let vb = face.outer_loop[(i + 1) % loop_len];
            let key = (va.min(vb), va.max(vb));
            let mut lo = 0usize;
            let mut hi = pending_edges.len();
            while lo < hi {
                let mid = (lo + hi) / 2;
                let mk = (pending_edges[mid].0, pending_edges[mid].1);
                match mk.cmp(&key) {
                    core::cmp::Ordering::Less => lo = mid + 1,
                    core::cmp::Ordering::Greater => hi = mid,
                    core::cmp::Ordering::Equal => {
                        if !pending_edges[mid].2 {
                            if let (Some(&ia), Some(&ib)) =
                                (local_vmap.get(&va), local_vmap.get(&vb))
                            {
                                batch.edge_indices_u32.extend_from_slice(&[ia, ib]);
                                pending_edges[mid].2 = true;
                            }
                        }
                        break;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Binary GLB (`glTF 2.0`) Exporter — Z-up Building -> Y-up glTF
// ---------------------------------------------------------------------------

/// Converts right-handed Z-up building coordinates `(x, y, z)` to right-handed
/// Y-up glTF 2.0 coordinates `(x, z, -y)` (building elements are stored in
/// metres Z-up and converted to Y-up solely at export time).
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

/// Ensures every face normal in `fs` is finite and unit length, and flips all
/// faces outward when a closed manifold shell has negative signed volume.
fn normalize_faceset_outward_normals(fs: &mut FaceSet) {
    let verts = &fs.vertices;
    for face in fs.faces.values_mut() {
        let loop_pts: Vec<Point3> = face
            .outer_loop
            .iter()
            .filter_map(|vid| verts.get(vid).copied())
            .collect();
        let len_sq = face.plane.normal.length_sq();
        if !len_sq.is_finite() || len_sq < 1.0e-12 {
            face.plane =
                crate::math::Plane3::from_polygon(&loop_pts).unwrap_or(crate::math::Plane3 {
                    normal: Vec3::new(0.0, 0.0, 1.0),
                    d: 0.0,
                });
        } else if (len_sq - 1.0).abs() > 1.0e-3 {
            if let Some(unit_n) = face.plane.normal.normalized() {
                face.plane.normal = unit_n;
                if let Some(&p0) = loop_pts.first() {
                    face.plane.d =
                        normalize_zero(-(unit_n.x * p0.x + unit_n.y * p0.y + unit_n.z * p0.z));
                }
            }
        }
    }

    if fs.is_closed_manifold() {
        let mut signed_vol6 = 0.0;
        for &fid in fs.faces.keys() {
            for tri in fs.triangulate_face(fid) {
                if let (Some(&p0), Some(&p1), Some(&p2)) = (
                    fs.vertices.get(&tri[0]),
                    fs.vertices.get(&tri[1]),
                    fs.vertices.get(&tri[2]),
                ) {
                    let v0 = Vec3::new(p0.x, p0.y, p0.z);
                    let v1 = Vec3::new(p1.x, p1.y, p1.z);
                    let v2 = Vec3::new(p2.x, p2.y, p2.z);
                    signed_vol6 += v0.dot(v1.cross(v2));
                }
            }
        }
        if signed_vol6 < -1.0e-6 {
            for face in fs.faces.values_mut() {
                face.plane.normal = Vec3::new(
                    normalize_zero(-face.plane.normal.x),
                    normalize_zero(-face.plane.normal.y),
                    normalize_zero(-face.plane.normal.z),
                );
                face.plane.d = normalize_zero(-face.plane.d);
                face.outer_loop.reverse();
                for h in &mut face.holes {
                    h.reverse();
                }
            }
        }
    }
}

#[inline(never)]
fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[inline(never)]
fn push_f32s(out: &mut Vec<u8>, src: &[f32]) -> (usize, usize) {
    let off = out.len();
    out.reserve(src.len() * 4);
    for &c in src {
        out.extend_from_slice(&c.to_le_bytes());
    }
    (off, out.len() - off)
}

#[inline(never)]
fn glb_material_props(mat_id: &str) -> ([f32; 4], f32, f32, bool) {
    // Compact `(id, rgb, metal%, rough%, alpha%)` lookup table for small WASM output.
    const TABLE: &[(&str, u32, u8, u8, u8)] = &[
        ("mat_concrete_mamad", 0x9ea3ab, 0, 90, 100),
        ("mat_wall_structural", 0xccc9c2, 0, 88, 100),
        ("mat_wall_partition", 0xedebe3, 0, 86, 100),
        ("mat_slab", 0xc7c4bd, 0, 88, 100),
        ("mat_stair", 0xc7c4bd, 0, 88, 100),
        ("mat_roof", 0x948f8a, 0, 90, 100),
        ("mat_glass", 0x9ec7e0, 10, 10, 35),
        ("mat_door_wood", 0x946945, 0, 72, 100),
        ("mat_furn_wood", 0x946945, 0, 72, 100),
        ("mat_window_frame", 0x3d424a, 65, 38, 100),
        ("mat_facade_dark", 0x3d424a, 65, 38, 100),
        ("mat_railing", 0x3d424a, 65, 38, 100),
        ("mat_appliance_steel", 0xb8bdc2, 80, 30, 100),
        ("mat_sanitary_porcelain", 0xf5f5f2, 0, 28, 100),
        ("mat_furn_pillow", 0xf5f5f2, 0, 28, 100),
        ("mat_furn_bed", 0xf5f5f2, 0, 28, 100),
        ("mat_kitchen_cabinet", 0xd6ccbd, 0, 60, 100),
        ("mat_kitchen_counter", 0xbdb8ad, 0, 55, 100),
        ("mat_stone", 0xbdb8ad, 0, 55, 100),
        ("mat_balcony_tile", 0xbdb8ad, 0, 55, 100),
        ("mat_landscape_green", 0x5c8a4f, 0, 95, 100),
        ("mat_furn_fabric", 0x8f949e, 0, 92, 100),
        ("mat_furn_rug", 0xad9e8c, 0, 96, 100),
        ("mat_tv_screen", 0x14171c, 20, 22, 100),
    ];
    let (rgb, m, r, a) = TABLE
        .iter()
        .find(|e| e.0 == mat_id)
        .map(|e| (e.1, e.2, e.3, e.4))
        .unwrap_or((0xebe8e0, 0, 85, 100));
    let c = [
        ((rgb >> 16) & 0xff) as f32 / 255.0,
        ((rgb >> 8) & 0xff) as f32 / 255.0,
        (rgb & 0xff) as f32 / 255.0,
        a as f32 / 100.0,
    ];
    (c, m as f32 / 100.0, r as f32 / 100.0, a < 100)
}

/// Exports the 3D scene (all storeys, or a single optional `storey_filter`)
/// as a standards-compliant binary **glTF 2.0 (`.glb`)** byte buffer,
/// preserving per-face architectural materials and outward normals.
#[inline(never)]
pub fn export_glb(doc: &CanonicalDocument, storey_filter: Option<&str>) -> Vec<u8> {
    #[derive(Default)]
    struct MatBucket {
        positions: Vec<f32>,
        normals: Vec<f32>,
        uvs: Vec<f32>,
        indices: Vec<u32>,
    }

    let bodies = collect_3d_bodies(doc, storey_filter);
    // Use a sorted Vec instead of BTreeMap to avoid extra generic monomorphization in WASM.
    let mut buckets: Vec<(String, MatBucket)> = Vec::new();

    for body in &bodies {
        for (&fid, face) in &body.faces.faces {
            let mat_name = face
                .front_material
                .as_deref()
                .unwrap_or(&body.default_material);
            let n_yup = z_up_normal_to_gltf_y_up(face.plane.normal);
            let mut b_idx = 0;
            let mut found = false;
            while b_idx < buckets.len() {
                match buckets[b_idx].0.as_str().cmp(mat_name) {
                    core::cmp::Ordering::Equal => {
                        found = true;
                        break;
                    }
                    core::cmp::Ordering::Greater => break,
                    core::cmp::Ordering::Less => b_idx += 1,
                }
            }
            if !found {
                buckets.insert(b_idx, (mat_name.to_string(), MatBucket::default()));
            }
            let bucket = &mut buckets[b_idx].1;
            for tri in body.faces.triangulate_face(fid) {
                let (Some(&p0), Some(&p1), Some(&p2)) = (
                    body.faces.vertices.get(&tri[0]),
                    body.faces.vertices.get(&tri[1]),
                    body.faces.vertices.get(&tri[2]),
                ) else {
                    continue;
                };
                // Note: (x, y, z) -> (x, z, -y) has determinant +1 (pure -90 deg rotation around +X),
                // so CCW triangle winding `[0, 1, 2]` stays right-handed CCW in glTF!
                let tri_n = (p1 - p0).cross(p2 - p0);
                let ordered = if tri_n.dot(face.plane.normal) < 0.0 {
                    [p0, p2, p1]
                } else {
                    [p0, p1, p2]
                };
                for p in ordered {
                    let base = (bucket.positions.len() / 3) as u32;
                    bucket.positions.extend_from_slice(&z_up_to_gltf_y_up(p));
                    bucket.normals.extend_from_slice(&n_yup);
                    bucket
                        .uvs
                        .extend_from_slice(&face.uv_projection.project_uv(p));
                    bucket.indices.push(base);
                }
            }
        }
    }

    buckets.retain(|(_, b)| !b.positions.is_empty());
    let has_geometry = !buckets.is_empty();
    let mut bin_data: Vec<u8> = Vec::new();
    let mut mats_s = String::new();
    let mut prims_s = String::new();
    let mut bvs_s = String::new();
    let mut accs_s = String::new();

    for (mat_idx, (mat_name, b)) in buckets.iter().enumerate() {
        use core::fmt::Write;
        let sep = if mat_idx > 0 { "," } else { "" };
        let mut min_pos = [f32::INFINITY; 3];
        let mut max_pos = [f32::NEG_INFINITY; 3];
        for p in b.positions.chunks_exact(3) {
            for k in 0..3 {
                min_pos[k] = min_pos[k].min(p[k]);
                max_pos[k] = max_pos[k].max(p[k]);
            }
        }
        let v_count = b.positions.len() / 3;

        let (pos_offset, pos_len) = push_f32s(&mut bin_data, &b.positions);
        let (norm_offset, norm_len) = push_f32s(&mut bin_data, &b.normals);
        let (uv_offset, uv_len) = push_f32s(&mut bin_data, &b.uvs);

        let idx_offset = bin_data.len();
        for &idx in &b.indices {
            bin_data.extend_from_slice(&idx.to_le_bytes());
        }
        let idx_len = bin_data.len() - idx_offset;

        let bv_base = mat_idx * 4;
        let _ = write!(
            bvs_s,
            "{sep}{{\"buffer\":0,\"byteOffset\":{pos_offset},\"byteLength\":{pos_len},\"target\":34962}},\
             {{\"buffer\":0,\"byteOffset\":{norm_offset},\"byteLength\":{norm_len},\"target\":34962}},\
             {{\"buffer\":0,\"byteOffset\":{uv_offset},\"byteLength\":{uv_len},\"target\":34962}},\
             {{\"buffer\":0,\"byteOffset\":{idx_offset},\"byteLength\":{idx_len},\"target\":34963}}"
        );
        let _ = write!(
            accs_s,
            "{sep}{{\"bufferView\":{},\"componentType\":5126,\"count\":{},\"type\":\"VEC3\",\"min\":[{},{},{}],\"max\":[{},{},{}]}},\
             {{\"bufferView\":{},\"componentType\":5126,\"count\":{},\"type\":\"VEC3\"}},\
             {{\"bufferView\":{},\"componentType\":5126,\"count\":{},\"type\":\"VEC2\"}},\
             {{\"bufferView\":{},\"componentType\":5125,\"count\":{},\"type\":\"SCALAR\"}}",
            bv_base,
            v_count,
            min_pos[0],
            min_pos[1],
            min_pos[2],
            max_pos[0],
            max_pos[1],
            max_pos[2],
            bv_base + 1,
            v_count,
            bv_base + 2,
            v_count,
            bv_base + 3,
            b.indices.len()
        );

        let (bc, metallic, roughness, blend) = glb_material_props(mat_name);
        let esc_mat = {
            let mut s = String::new();
            push_json_str(&mut s, mat_name);
            s
        };
        let alpha_mode = if blend {
            ",\"alphaMode\":\"BLEND\""
        } else {
            ""
        };
        let _ = write!(
            mats_s,
            "{sep}{{\"name\":{esc_mat},\"pbrMetallicRoughness\":{{\"baseColorFactor\":[{},{},{},{}],\"metallicFactor\":{metallic},\"roughnessFactor\":{roughness}}},\"doubleSided\":true{alpha_mode}}}",
            bc[0], bc[1], bc[2], bc[3]
        );
        let _ = write!(
            prims_s,
            "{sep}{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{}}},\"indices\":{},\"material\":{mat_idx},\"mode\":4}}",
            bv_base,
            bv_base + 1,
            bv_base + 2,
            bv_base + 3
        );
    }

    while bin_data.len() % 4 != 0 {
        bin_data.push(0);
    }

    let mut json_str = String::new();
    {
        use core::fmt::Write;
        let gen_v = &doc.engine_version;
        if has_geometry {
            let hash = doc.version_hash();
            let mut sf = String::new();
            match storey_filter {
                Some(s) => push_json_str(&mut sf, s),
                None => sf.push_str("null"),
            }
            let mut node_name = String::new();
            push_json_str(&mut node_name, storey_filter.unwrap_or("Building"));
            let _ = write!(
                json_str,
                "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"nimer-geom {gen_v}\",\"extras\":{{\"coordinate_system\":\"Y_UP_FROM_NIMER_Z_UP\",\"document_hash\":\"{hash}\",\"storey_filter\":{sf}}}}},\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"name\":{node_name},\"mesh\":0}}],\"materials\":[{mats_s}],\"meshes\":[{{\"name\":\"StoreyGeometry\",\"primitives\":[{prims_s}]}}],\"buffers\":[{{\"byteLength\":{}}}],\"bufferViews\":[{bvs_s}],\"accessors\":[{accs_s}]}}",
                bin_data.len()
            );
        } else {
            let _ = write!(
                json_str,
                "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"nimer-geom {gen_v}\"}},\"scene\":0,\"scenes\":[{{\"nodes\":[]}}],\"nodes\":[]}}"
            );
        }
    }
    let mut json_bytes = json_str.into_bytes();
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
// 4. `measure.Model` Projector (`project_to_measure_model`)
// ---------------------------------------------------------------------------

/// Projects `CanonicalDocument` into the `measure.Model` JSON dictionary shape so
/// downstream deterministic geometric constraint checks run identically on
/// reconstructed or edited 3D documents.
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
                    "source": source_str(st.elevation.source),
                    "storey_height_m": storey_h,
                    "file": "",
                    "height": {
                        "value": st.floor_to_floor.value,
                        "source": source_str(st.floor_to_floor.source),
                        "confidence": confidence_str(st.floor_to_floor.confidence),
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
                "height_source": if height_m.is_some() { Some(source_str(sp.ceiling.source)) } else { None },
                "outline": sp.polygon.iter().map(|&p| storey_point_world(doc, &sp.storey, p).to_array()).collect::<Vec<_>>(),
                "stated_area_m2": sp.stated_area.as_ref().map(|v| v.value),
                "source": source_str(sp.use_kind.source),
                "confidence": confidence_str(sp.use_kind.confidence),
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
                "a": storey_point_world(doc, &w.storey, l.start).to_array(),
                "b": storey_point_world(doc, &w.storey, l.end).to_array(),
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
            let xf_opt = doc
                .building
                .storeys
                .get(&op.storey)
                .map(|s| s.plan_transform);
            let op_center_w = storey_point_world(doc, &op.storey, op.derived_center);
            let op_rot_w = xf_opt
                .map(|xf| {
                    let sgn = if xf.scale < 0.0 { 180.0 } else { 0.0 };
                    normalize_zero(
                        (op.derived_rotation_deg + xf.rotation_rad.to_degrees() + sgn)
                            .rem_euclid(360.0),
                    )
                })
                .unwrap_or(op.derived_rotation_deg);
            let op_scale_w = xf_opt.map(|xf| xf.scale.abs()).unwrap_or(1.0);
            let effective_w = op
                .clear_width
                .as_ref()
                .map(|cw| cw.value)
                .unwrap_or(op.width.value)
                * op_scale_w;
            let rad_w = op_rot_w.to_radians();
            let dir_w = Vec2::new(d_cos(rad_w), d_sin(rad_w));
            let half = dir_w.scale(0.5 * effective_w);
            let outline = vec![
                (op_center_w - half).to_array(),
                (op_center_w + half).to_array(),
            ];
            json!({
                "id": op.id,
                "key": op.label,
                "floor": op.storey,
                "kind": kind_str,
                "room_index": room_index,
                "rooms": joined_rooms,
                "width_m": effective_w,
                "nominal_width_m": op.width.value * op_scale_w,
                "clear_width_known": op.clear_width.is_some(),
                "height_m": Some(op.height.value),
                "sill_m": Some(op.sill.value),
                "at": op_center_w.to_array(),
                "rotation": op_rot_w,
                "outline": outline,
                "tag": op.label,
                "block": "",
                "blast": op.blast,
                "source": source_str(op.width.source)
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
                        storey_point_world(doc, &st.storey, f.start - n).to_array(),
                        storey_point_world(doc, &st.storey, f.end - n).to_array(),
                        storey_point_world(doc, &st.storey, f.end + n).to_array(),
                        storey_point_world(doc, &st.storey, f.start + n).to_array(),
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
                "source": source_str(st.riser.source),
                "tread_drawn_m": st.tread.value,
                "railing_id": null,
                "railings": [],
                "confidence": confidence_str(st.riser.confidence)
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
                "points": r.points.iter().map(|&p| storey_point_world(doc, &r.storey, p).to_array()).collect::<Vec<_>>(),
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
    let xf = doc
        .building
        .storeys
        .get(storey_id)
        .map(|s| s.plan_transform)
        .unwrap_or_else(Transform2::identity);
    for w in doc.building.walls.values() {
        if w.storey == storey_id {
            for c in &w.axis {
                let cb = c.bbox();
                b.include_point(xf.apply(cb.min));
                b.include_point(xf.apply(Point2::new(cb.max.x, cb.min.y)));
                b.include_point(xf.apply(cb.max));
                b.include_point(xf.apply(Point2::new(cb.min.x, cb.max.y)));
            }
        }
    }
    for sp in doc.building.spaces.values() {
        if sp.storey == storey_id {
            for &pt in &sp.polygon {
                b.include_point(xf.apply(pt));
            }
        }
    }
    for sl in doc.building.slabs.values() {
        if sl.storey == storey_id {
            for c in &sl.outline {
                let cb = c.bbox();
                b.include_point(xf.apply(cb.min));
                b.include_point(xf.apply(Point2::new(cb.max.x, cb.min.y)));
                b.include_point(xf.apply(cb.max));
                b.include_point(xf.apply(Point2::new(cb.min.x, cb.max.y)));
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
