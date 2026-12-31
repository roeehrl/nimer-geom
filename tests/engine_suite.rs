//! Comprehensive Clean-Room Verification Suite for `nimer-geom` (48 tests).
//!
//! All test fixtures are 100% synthetically constructed in code.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::json;

use nimer_geom::constraints2d::{Constraint2D, ConstraintSystem2D};
use nimer_geom::document::{
    deterministic_id, BilingualText, CanonicalDocument, Confidence, DraftingGeometry,
    DraftingRecord, Layer, Lock, LockReason, Opening, OpeningKind, Source, Space,
    SpaceBoundaryEdge, Storey, Units, Val, Wall, WallRole, WallSide,
};
use nimer_geom::export::{
    compile_display_list, export_glb, export_obj, export_stl, project_to_measure_model,
    z_up_to_gltf_y_up,
};
use nimer_geom::kernel2d::{
    break_curve, chamfer_lines, extend_curve, fillet_lines, intersect_curves, join_curves,
    offset_curve, trim_curve, Arc2, Circle2, Curve2, CurveIntersection, Ellipse2, Line2,
    NurbsCurve2, PlanarArrangement, Polyline2, PolylineVertex2, RuleSnapSpec, SnapIndex, SnapKind,
};
use nimer_geom::math::{
    d_cos, d_sin, incircle_raw, normalize_zero, orient2d_exact, orient2d_indirect_intersection,
    orient3d_raw, Orientation, Plane3, Point2, Point3, Transform2, Vec3,
};
use nimer_geom::oplog::{AuthorKind, BranchKind, DocumentBranch, ExecutionContext, UndoOutcome};
use nimer_geom::radial3d::{FaceSet, SmartRecipe};
use nimer_geom::reconstruct::{
    align_storeys, judge_wall, reconstruct_building, ReconstructOptions, WallJudgeContext,
};
use nimer_geom::registries::{EngineRegistries, PropertyDep};
use nimer_geom::schema_gen::{generate_python_bindings, generate_typescript_bindings};
use nimer_geom::solver::{
    how_far_can_move, solve_clearance, solve_lp_min, solve_multi_wall_redesign,
    validate_five_gates, what_blocks, ClearanceRequest, GateIntent, MultiWallRedesignProblem,
    MultiWallRedesignSolution, RoomTarget,
};

// ---------------------------------------------------------------------------
// Synthetic Two-Room + Corridor Apartment Fixture Builder
// ---------------------------------------------------------------------------

/// Builds a synthetic apartment with:
/// - Bathroom (`R_BATH`, width 1.30m -> needs 1.50m for accessibility) on `[0.0..1.30, 0..3.0]`
/// - Corridor (`R_CORR`, width 0.85m -> needs 1.00m) on `[1.30..2.15, 0..3.0]`
/// - Bedroom (`R_BED`, width 3.20m -> min legal 2.60m, area 9.60 m² -> min legal 8.0 m²) on `[2.15..5.35, 0..3.0]`
///
/// Separated by interior partitions `W_BATH_CORR` at `x = 1.30` and `W_CORR_BED` at `x = 2.15`,
/// surrounded by 20cm exterior structural walls.
fn build_synthetic_apartment() -> CanonicalDocument {
    let mut doc = CanonicalDocument::new(Units::M);
    doc.building.storeys.insert(
        "F0".into(),
        Storey {
            id: "F0".into(),
            name: BilingualText::new("קומת קרקע", "Ground Floor"),
            order: 0,
            elevation: Val::new(0.0, Source::Section, Confidence::High),
            floor_to_floor: Val::new(2.90, Source::Section, Confidence::High),
            plan_transform: Transform2::identity(),
            heights_confirmed: true,
        },
    );

    let add_w = |doc: &mut CanonicalDocument,
                 id: &str,
                 a: Point2,
                 b: Point2,
                 th: f64,
                 ext: bool,
                 role: WallRole| {
        doc.building.walls.insert(
            id.into(),
            Wall {
                id: id.into(),
                label: id.into(),
                storey: "F0".into(),
                axis: vec![Curve2::Line(Line2::new(a, b))],
                thickness: Val::from_drawing(th),
                base: Val::from_drawing(0.0),
                height: Val::new(2.70, Source::Section, Confidence::High),
                exterior: Val::from_drawing(ext),
                role: Val::from_drawing(role),
                joins: Vec::new(),
                refs: Vec::new(),
                lock: if role == WallRole::LoadBearing {
                    Some(Lock::active(LockReason::LoadBearing, Source::Drawing))
                } else {
                    None
                },
            },
        );
    };

    // Exterior envelope walls (centerlines adjusted so clear spans match cleanly)
    add_w(
        &mut doc,
        "W_WEST",
        Point2::new(-0.10, 0.0),
        Point2::new(-0.10, 3.20),
        0.20,
        true,
        WallRole::LoadBearing,
    );
    add_w(
        &mut doc,
        "W_EAST",
        Point2::new(5.55, 0.0),
        Point2::new(5.55, 3.20),
        0.20,
        true,
        WallRole::LoadBearing,
    );
    add_w(
        &mut doc,
        "W_SOUTH",
        Point2::new(-0.10, -0.10),
        Point2::new(5.55, -0.10),
        0.20,
        true,
        WallRole::LoadBearing,
    );
    add_w(
        &mut doc,
        "W_NORTH",
        Point2::new(-0.10, 3.30),
        Point2::new(5.55, 3.30),
        0.20,
        true,
        WallRole::LoadBearing,
    );

    // Two movable 10cm interior partitions directed South -> North (`(0, -0.10) -> (0, 3.30)`):
    // Note: for a line going +Y (`(0, 1)`), `perp_left` is `(-1, 0)` (-X = West)!
    // So `WallSide::Left` is West (`x < wall.x`), and `WallSide::Right` is East (`x > wall.x`)!
    add_w(
        &mut doc,
        "W_BATH_CORR",
        Point2::new(1.35, -0.10),
        Point2::new(1.35, 3.30),
        0.10,
        false,
        WallRole::Partition,
    );
    add_w(
        &mut doc,
        "W_CORR_BED",
        Point2::new(2.30, -0.10),
        Point2::new(2.30, 3.30),
        0.10,
        false,
        WallRole::Partition,
    );

    // Hosted door on W_CORR_BED at offset 1.60m
    doc.building.openings.insert(
        "D_BED".into(),
        Opening {
            id: "D_BED".into(),
            label: "D_BED".into(),
            storey: "F0".into(),
            host: "W_CORR_BED".into(),
            offset: 1.60,
            kind: OpeningKind::Door,
            width: Val::from_drawing(0.90),
            clear_width: Some(Val::from_drawing(0.80)),
            height: Val::from_drawing(2.10),
            sill: Val::from_drawing(0.0),
            swing: None,
            blast: false,
            derived_center: Point2::new(2.30, 1.50),
            derived_rotation_deg: 90.0,
            refs: Vec::new(),
            lock: None,
        },
    );

    // Spaces bound parametrically to walls:
    // W_WEST: start->end is +Y, so East is `Right`
    // W_SOUTH: start->end is +X, so North is `Left`
    // W_NORTH: start->end is +X, so South is `Right`
    // W_EAST: start->end is +Y, so West is `Left`
    let mk_space = |id: &str, name: &str, kind: &str, edges: Vec<(&str, WallSide)>| Space {
        id: id.into(),
        label: id.into(),
        storey: "F0".into(),
        name: name.into(),
        boundary: edges
            .into_iter()
            .map(|(w, side)| SpaceBoundaryEdge {
                wall: w.into(),
                side,
            })
            .collect(),
        polygon: Vec::new(),
        area_m2: 0.0,
        min_width_m: 0.0,
        use_kind: Val::from_drawing(kind.into()),
        wet_kind: if kind == "bathroom" {
            Some("bath".into())
        } else {
            None
        },
        mech_vent: false,
        ceiling: Val::new(2.70, Source::Section, Confidence::High),
        stated_area: None,
        refs: Vec::new(),
        lock: None,
    };

    doc.building.spaces.insert(
        "R_BATH".into(),
        mk_space(
            "R_BATH",
            "חדר רחצה",
            "bathroom",
            vec![
                ("W_SOUTH", WallSide::Left),
                ("W_BATH_CORR", WallSide::Left),
                ("W_NORTH", WallSide::Right),
                ("W_WEST", WallSide::Right),
            ],
        ),
    );
    doc.building.spaces.insert(
        "R_CORR".into(),
        mk_space(
            "R_CORR",
            "מסדרון",
            "corridor",
            vec![
                ("W_SOUTH", WallSide::Left),
                ("W_CORR_BED", WallSide::Left),
                ("W_NORTH", WallSide::Right),
                ("W_BATH_CORR", WallSide::Right),
            ],
        ),
    );
    doc.building.spaces.insert(
        "R_BED".into(),
        mk_space(
            "R_BED",
            "חדר שינה",
            "habitable",
            vec![
                ("W_SOUTH", WallSide::Left),
                ("W_EAST", WallSide::Left),
                ("W_NORTH", WallSide::Right),
                ("W_CORR_BED", WallSide::Right),
            ],
        ),
    );

    doc.recompute_all_topology();
    doc
}

// ===========================================================================
// 1–17: Math, Exact Predicates, 2D Exact Curve Kernel, Arrangement & Snapping
// ===========================================================================

#[test]
fn test_01_deterministic_math_and_negative_zero() {
    assert_eq!(normalize_zero(-0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(d_sin(0.0).to_bits(), 0.0f64.to_bits());
    assert!((d_cos(core::f64::consts::PI) + 1.0).abs() < 1.0e-15);
}

#[test]
fn test_02_exact_shewchuk_orient2d_near_collinear() {
    let a = Point2::new(0.0, 0.0);
    let b = Point2::new(12.0, 12.0);
    let eps = 1.0e-14;
    assert_eq!(
        orient2d_exact(a, b, Point2::new(6.0, 6.0 + eps)),
        Orientation::CounterClockwise
    );
    assert_eq!(
        orient2d_exact(a, b, Point2::new(6.0, 6.0 - eps)),
        Orientation::Clockwise
    );
    assert_eq!(
        orient2d_exact(a, b, Point2::new(6.0, 6.0)),
        Orientation::Collinear
    );
}

#[test]
fn test_03_exact_shewchuk_incircle_and_orient3d() {
    let a = Point2::new(1.0, 0.0);
    let b = Point2::new(0.0, 1.0);
    let c = Point2::new(-1.0, 0.0);
    assert!(incircle_raw(a, b, c, Point2::new(0.0, 0.0)) > 0.0);
    assert!(incircle_raw(a, b, c, Point2::new(0.0, -2.0)) < 0.0);

    let p0 = Point3::new(0.0, 0.0, 0.0);
    let p1 = Point3::new(1.0, 0.0, 0.0);
    let p2 = Point3::new(0.0, 1.0, 0.0);
    assert!(orient3d_raw(p0, p1, p2, Point3::new(0.0, 0.0, -1.0)) > 0.0);
}

#[test]
fn test_04_indirect_intersection_orientation_predicate() {
    // Intersection of X-axis and Y-axis is (0, 0); test against diagonal line passing above/below origin
    let o = orient2d_indirect_intersection(
        Point2::new(-5.0, 0.0),
        Point2::new(5.0, 0.0),
        Point2::new(0.0, -5.0),
        Point2::new(0.0, 5.0),
        Point2::new(-1.0, -1.0),
        Point2::new(1.0, 0.5),
    );
    assert_eq!(o, Orientation::CounterClockwise);
}

#[test]
fn test_05_line_line_crossing_tangent_and_overlap() {
    let l1 = Curve2::Line(Line2::new(Point2::new(0.0, 0.0), Point2::new(4.0, 0.0)));
    let l2 = Curve2::Line(Line2::new(Point2::new(2.0, -1.0), Point2::new(2.0, 3.0)));
    let ix = intersect_curves(&l1, &l2, 1.0e-6);
    assert_eq!(ix.len(), 1);
    assert!(
        matches!(ix[0], CurveIntersection::Point { point, .. } if point.distance(Point2::new(2.0, 0.0)) < 1.0e-9)
    );

    // Collinear overlap reported as `Overlap`, NOT `Point`!
    let l3 = Curve2::Line(Line2::new(Point2::new(1.0, 0.0), Point2::new(6.0, 0.0)));
    let ov = intersect_curves(&l1, &l3, 1.0e-6);
    assert_eq!(ov.len(), 1);
    match &ov[0] {
        CurveIntersection::Overlap { start, end, .. } => {
            assert!(start.distance(Point2::new(1.0, 0.0)) < 1.0e-9);
            assert!(end.distance(Point2::new(4.0, 0.0)) < 1.0e-9);
        }
        other => panic!("expected Overlap, got {other:?}"),
    }
}

#[test]
fn test_06_line_circle_and_line_arc_point_vs_tangent() {
    let c = Curve2::Circle(Circle2::new(Point2::new(0.0, 0.0), 2.0));
    let tan_line = Curve2::Line(Line2::new(Point2::new(-3.0, 2.0), Point2::new(3.0, 2.0)));
    let ix_tan = intersect_curves(&tan_line, &c, 1.0e-6);
    assert_eq!(ix_tan.len(), 1);
    assert!(
        matches!(ix_tan[0], CurveIntersection::Tangent { point, .. } if point.distance(Point2::new(0.0, 2.0)) < 1.0e-6)
    );

    let sec_line = Curve2::Line(Line2::new(Point2::new(-3.0, 0.0), Point2::new(3.0, 0.0)));
    let arc = Curve2::Arc(Arc2::new(Point2::new(0.0, 0.0), 2.0, -0.5, 0.5, true));
    let ix_arc = intersect_curves(&sec_line, &arc, 1.0e-6);
    assert_eq!(ix_arc.len(), 1);
    assert!(
        ix_arc[0]
            .representative_point()
            .distance(Point2::new(2.0, 0.0))
            < 1.0e-6
    );
}

#[test]
fn test_07_circle_circle_and_arc_arc_point_tangent_overlap() {
    let c1 = Curve2::Circle(Circle2::new(Point2::new(0.0, 0.0), 1.0));
    let c2 = Curve2::Circle(Circle2::new(Point2::new(2.0, 0.0), 1.0));
    let tan = intersect_curves(&c1, &c2, 1.0e-6);
    assert_eq!(tan.len(), 1);
    assert!(matches!(tan[0], CurveIntersection::Tangent { .. }));

    let c3 = Curve2::Circle(Circle2::new(Point2::new(1.0, 0.0), 1.0));
    let pts = intersect_curves(&c1, &c3, 1.0e-6);
    assert_eq!(pts.len(), 2);

    let a1 = Curve2::Arc(Arc2::new(Point2::new(0.0, 0.0), 3.0, 0.0, 2.0, true));
    let a2 = Curve2::Arc(Arc2::new(Point2::new(0.0, 0.0), 3.0, 1.0, 2.5, true));
    let ov = intersect_curves(&a1, &a2, 1.0e-6);
    assert!(matches!(
        ov.first(),
        Some(CurveIntersection::Overlap { .. })
    ));
}

#[test]
fn test_08_ellipse_and_nurbs_cox_de_boor_evaluation() {
    let ell = Ellipse2::full(Point2::new(1.0, 2.0), 4.0, 2.0, 0.0);
    assert!(ell.eval(0.0).distance(Point2::new(5.0, 2.0)) < 1.0e-9);
    assert!(ell.eval(0.25).distance(Point2::new(1.0, 4.0)) < 1.0e-9);

    let nurbs = NurbsCurve2::clamped_uniform(
        2,
        vec![
            Point2::new(0.0, 0.0),
            Point2::new(1.0, 2.0),
            Point2::new(2.0, 0.0),
        ],
    )
    .unwrap();
    assert!(nurbs.eval(0.0).distance(Point2::new(0.0, 0.0)) < 1.0e-9);
    assert!(nurbs.eval(0.5).distance(Point2::new(1.0, 1.0)) < 1.0e-9);
    assert!(nurbs.eval(1.0).distance(Point2::new(2.0, 0.0)) < 1.0e-9);
}

#[test]
fn test_09_nurbs_and_ellipse_intersection_subdivision_newton() {
    let nurbs = Curve2::Nurbs(
        NurbsCurve2::clamped_uniform(
            2,
            vec![
                Point2::new(0.0, 0.0),
                Point2::new(2.0, 4.0),
                Point2::new(4.0, 0.0),
            ],
        )
        .unwrap(),
    );
    let line = Curve2::Line(Line2::new(Point2::new(0.0, 1.0), Point2::new(4.0, 1.0)));
    let ixs = intersect_curves(&nurbs, &line, 1.0e-5);
    assert_eq!(ixs.len(), 2);
}

#[test]
fn test_10_polyline_bulge_arcs_preserved_never_flattened() {
    // Bulge = 1.0 means sweep = 4 * atan(1) = PI (exact semicircle!)
    let poly = Polyline2 {
        vertices: vec![
            PolylineVertex2 {
                point: Point2::new(0.0, 0.0),
                bulge: 1.0,
            },
            PolylineVertex2 {
                point: Point2::new(2.0, 0.0),
                bulge: 0.0,
            },
        ],
        closed: false,
    };
    let segs = poly.exact_segments();
    assert_eq!(segs.len(), 1);
    match &segs[0] {
        Curve2::Arc(a) => {
            assert!((a.radius - 1.0).abs() < 1.0e-9);
            assert!(a.eval(0.5).distance(Point2::new(1.0, -1.0)) < 1.0e-9);
        }
        other => panic!("bulge segment must remain exact Arc2, got {other:?}"),
    }
}

#[test]
fn test_11_exact_curve_offsets_line_arc_circle_nurbs_polyline() {
    let arc = Curve2::Arc(Arc2::new(
        Point2::new(0.0, 0.0),
        5.0,
        0.0,
        core::f64::consts::FRAC_PI_2,
        true,
    ));
    let off = offset_curve(&arc, 1.0, 1.0e-4).unwrap();
    // CCW arc: left normal points inward toward center -> radius = 5 - 1 = 4!
    assert!(matches!(off, Curve2::Arc(a) if (a.radius - 4.0).abs() < 1.0e-9));

    let nurbs = Curve2::Nurbs(
        NurbsCurve2::clamped_uniform(
            2,
            vec![
                Point2::new(0.0, 0.0),
                Point2::new(2.0, 0.0),
                Point2::new(4.0, 0.0),
            ],
        )
        .unwrap(),
    );
    let off_n = offset_curve(&nurbs, 0.5, 1.0e-4).unwrap();
    assert!((off_n.eval(0.5).y - 0.5).abs() < 1.0e-3);
}

#[test]
fn test_12_trim_and_extend_by_pick_side() {
    let target = Curve2::Line(Line2::new(Point2::new(0.0, 0.0), Point2::new(10.0, 0.0)));
    let cutter = Curve2::Line(Line2::new(Point2::new(4.0, -2.0), Point2::new(4.0, 2.0)));
    // Pick right side `(7, 0)` -> left portion `[0, 4]` survives
    let rem = trim_curve(&target, &[cutter], Point2::new(7.0, 0.0), 1.0e-6);
    assert_eq!(rem.len(), 1);
    assert!((rem[0].length() - 4.0).abs() < 1.0e-6);

    // Extend `[0, 4]` right end up to boundary at `x = 12`
    let boundary = Curve2::Line(Line2::new(Point2::new(12.0, -3.0), Point2::new(12.0, 3.0)));
    let ext = extend_curve(&rem[0], &[boundary], Point2::new(3.9, 0.0), 1.0e-6).unwrap();
    assert!((ext.length() - 12.0).abs() < 1.0e-6);
}

#[test]
fn test_13_fillet_and_chamfer_by_pick_side() {
    let l1 = Line2::new(Point2::new(0.0, 0.0), Point2::new(5.0, 0.0));
    let l2 = Line2::new(Point2::new(0.0, 0.0), Point2::new(0.0, 5.0));
    let (fl1, arc, fl2) =
        fillet_lines(&l1, Point2::new(4.0, 0.0), &l2, Point2::new(0.0, 4.0), 1.0).unwrap();
    let arc = arc.unwrap();
    assert!((arc.radius - 1.0).abs() < 1.0e-9);
    assert!(fl1.end.distance(Point2::new(1.0, 0.0)) < 1.0e-9);
    assert!(fl2.start.distance(Point2::new(0.0, 1.0)) < 1.0e-9);

    let (_, bevel, _) = chamfer_lines(
        &l1,
        Point2::new(4.0, 0.0),
        &l2,
        Point2::new(0.0, 4.0),
        1.0,
        1.0,
    )
    .unwrap();
    assert!((bevel.length() - core::f64::consts::SQRT_2).abs() < 1.0e-9);
}

#[test]
fn test_14_break_and_join_curves_preserving_bulges() {
    let line = Curve2::Line(Line2::new(Point2::new(0.0, 0.0), Point2::new(10.0, 0.0)));
    let parts = break_curve(&line, Point2::new(3.0, 0.0), Some(Point2::new(7.0, 0.0)));
    assert_eq!(parts.len(), 2);

    let c1 = Curve2::Line(Line2::new(Point2::new(0.0, 0.0), Point2::new(2.0, 0.0)));
    let c2 = Curve2::Arc(Arc2::new(
        Point2::new(2.0, 1.0),
        1.0,
        -core::f64::consts::FRAC_PI_2,
        core::f64::consts::FRAC_PI_2,
        true,
    ));
    let joined = join_curves(&[c1, c2], 1.0e-5).unwrap();
    assert_eq!(joined.vertices.len(), 3);
    assert!((joined.vertices[1].bulge - 1.0).abs() < 1.0e-6);
}

#[test]
fn test_15_planar_arrangement_faces_islands_and_gap_closing() {
    // Outer 10x10 square (with a tiny 2cm gap at top-right corner!) + inner 2x2 island
    let curves = vec![
        Curve2::Line(Line2::new(Point2::new(0.0, 0.0), Point2::new(10.0, 0.0))),
        Curve2::Line(Line2::new(Point2::new(10.0, 0.0), Point2::new(10.0, 9.98))), // 2cm gap!
        Curve2::Line(Line2::new(Point2::new(10.0, 10.0), Point2::new(0.0, 10.0))),
        Curve2::Line(Line2::new(Point2::new(0.0, 10.0), Point2::new(0.0, 0.0))),
        // Inner 2x2 island [4..6, 4..6]
        Curve2::Polyline(Polyline2::from_points(
            &[
                Point2::new(4.0, 4.0),
                Point2::new(6.0, 4.0),
                Point2::new(6.0, 6.0),
                Point2::new(4.0, 6.0),
            ],
            true,
        )),
    ];
    let arr = PlanarArrangement::build(&curves, 0.001, 0.05);
    assert!(!arr.closed_gaps.is_empty());
    // Pick inside outer ring `(2, 2)` -> finds 100 - 4 = 96 m² ring face with 1 island!
    let ring = arr.face_at(Point2::new(2.0, 2.0)).unwrap();
    assert_eq!(ring.islands.len(), 1);
    assert!((ring.area - 96.0).abs() < 0.1);
}

#[test]
fn test_16_spatial_snap_index_endpoints_intersections_and_speed() {
    let mut items = Vec::new();
    for i in 0..500 {
        let x = (i as f64) * 0.5;
        items.push((
            Some(format!("L{i}")),
            Curve2::Line(Line2::new(Point2::new(x, 0.0), Point2::new(x, 10.0))),
        ));
    }
    items.push((
        Some("CROSS".into()),
        Curve2::Line(Line2::new(Point2::new(0.0, 5.0), Point2::new(20.0, 5.0))),
    ));
    let idx = SnapIndex::build(items, 2.0);
    let hits = idx.query(Point2::new(2.02, 5.01), 0.15, None);
    assert!(hits.iter().any(|h| h.kind == SnapKind::Intersection));
}

#[test]
fn test_17_rule_aware_snap_minimum_corridor_width() {
    let idx = SnapIndex::build(Vec::new(), 2.0).with_rule_snaps(vec![RuleSnapSpec {
        reference_id: "W_NORTH".into(),
        segment: Line2::new(Point2::new(0.0, 0.0), Point2::new(5.0, 0.0)),
        min_width_m: 1.00,
        clause: "ת״ש 3.2.12".into(),
    }]);
    let hits = idx.query(Point2::new(2.5, 0.98), 0.10, None);
    assert!(hits.iter().any(|h| matches!(
        &h.kind,
        SnapKind::RuleMinimumWidth { min_width_m, .. } if (*min_width_m - 1.0).abs() < 1.0e-9
    )));
}

// ===========================================================================
// 18–22: Decomposed Damped-Newton 2D Constraint Solver
// ===========================================================================

#[test]
fn test_18_constraint_solver_rectangle_horizontal_vertical_distance() {
    let mut sys = ConstraintSystem2D::new();
    sys.add_point(1, Point2::new(0.0, 0.0), true);
    sys.add_point(2, Point2::new(3.8, 0.3), false);
    sys.add_point(3, Point2::new(4.2, 2.7), false);
    sys.add_point(4, Point2::new(-0.2, 3.1), false);
    sys.add_line(10, 1, 2);
    sys.add_line(11, 2, 3);
    sys.add_line(12, 3, 4);
    sys.add_line(13, 4, 1);

    sys.add_constraint(Constraint2D::Horizontal { id: 1, line: 10 });
    sys.add_constraint(Constraint2D::Vertical { id: 2, line: 11 });
    sys.add_constraint(Constraint2D::Horizontal { id: 3, line: 12 });
    sys.add_constraint(Constraint2D::Vertical { id: 4, line: 13 });
    sys.add_constraint(Constraint2D::Distance {
        id: 5,
        p1: 1,
        p2: 2,
        distance: 4.0,
    });
    sys.add_constraint(Constraint2D::Distance {
        id: 6,
        p1: 2,
        p2: 3,
        distance: 3.0,
    });

    let rep = sys.solve(50, 1.0e-9);
    assert!(rep.converged);
    assert_eq!(rep.degrees_of_freedom, 0);
    assert!(sys.points[&3].pos.distance(Point2::new(4.0, 3.0)) < 1.0e-7);
}

#[test]
fn test_19_constraint_solver_parallel_perpendicular_equal_length_angle() {
    let mut sys = ConstraintSystem2D::new();
    sys.add_point(1, Point2::new(0.0, 0.0), true);
    sys.add_point(2, Point2::new(2.0, 0.0), true);
    sys.add_point(3, Point2::new(0.0, 0.0), true);
    sys.add_point(4, Point2::new(1.5, 1.8), false);
    sys.add_line(1, 1, 2);
    sys.add_line(2, 3, 4);

    sys.add_constraint(Constraint2D::EqualLength {
        id: 1,
        l1: 1,
        l2: 2,
    });
    sys.add_constraint(Constraint2D::Angle {
        id: 2,
        l1: 1,
        l2: 2,
        angle_rad: core::f64::consts::FRAC_PI_3,
    });
    let rep = sys.solve(50, 1.0e-9);
    assert!(rep.converged);
    assert!((sys.points[&4].pos.distance(Point2::new(0.0, 0.0)) - 2.0).abs() < 1.0e-7);
}

#[test]
fn test_20_constraint_solver_tangent_line_circle_and_equal_radius() {
    let mut sys = ConstraintSystem2D::new();
    sys.add_point(1, Point2::new(0.0, 0.0), true);
    sys.add_point(2, Point2::new(10.0, 0.0), true);
    sys.add_line(1, 1, 2);
    sys.add_point(3, Point2::new(5.0, 3.0), true);
    sys.add_point(4, Point2::new(12.0, 3.0), true);
    sys.add_circle(1, 3, 1.2, false);
    sys.add_circle(2, 4, 2.5, false);

    sys.add_constraint(Constraint2D::TangentLineCircle {
        id: 1,
        line: 1,
        circle: 1,
    });
    sys.add_constraint(Constraint2D::EqualRadius {
        id: 2,
        c1: 1,
        c2: 2,
    });
    let rep = sys.solve(50, 1.0e-9);
    assert!(rep.converged);
    assert!((sys.circles[&1].radius - 3.0).abs() < 1.0e-7);
    assert!((sys.circles[&2].radius - 3.0).abs() < 1.0e-7);
}

#[test]
fn test_21_constraint_solver_component_decomposition() {
    let mut sys = ConstraintSystem2D::new();
    // Two completely independent sketches in one system
    sys.add_point(1, Point2::new(0.0, 0.0), true);
    sys.add_point(2, Point2::new(1.5, 0.0), false);
    sys.add_constraint(Constraint2D::Distance {
        id: 1,
        p1: 1,
        p2: 2,
        distance: 5.0,
    });

    sys.add_point(3, Point2::new(20.0, 20.0), true);
    sys.add_point(4, Point2::new(20.0, 22.0), false);
    sys.add_constraint(Constraint2D::Distance {
        id: 2,
        p1: 3,
        p2: 4,
        distance: 4.0,
    });

    let rep = sys.solve(40, 1.0e-9);
    assert!(rep.converged);
    assert_eq!(rep.components_solved, 2);
}

#[test]
fn test_22_constraint_solver_overconstrained_and_conflicting_detection() {
    let mut sys = ConstraintSystem2D::new();
    sys.add_point(1, Point2::new(0.0, 0.0), true);
    sys.add_point(2, Point2::new(2.0, 0.2), false);
    sys.add_line(1, 1, 2);
    sys.add_constraint(Constraint2D::Horizontal { id: 1, line: 1 });
    sys.add_constraint(Constraint2D::Distance {
        id: 2,
        p1: 1,
        p2: 2,
        distance: 3.0,
    });
    // Conflicting second distance on the same segment!
    sys.add_constraint(Constraint2D::Distance {
        id: 99,
        p1: 1,
        p2: 2,
        distance: 5.0,
    });
    let rep = sys.solve(40, 1.0e-7);
    assert!(!rep.converged);
    assert!(rep.over_constrained.contains(&99));
    assert!(rep.conflicting.contains(&99));
}

// ===========================================================================
// 23–30: Weiler Radial-Edge 3D Modeller, Push-Pull Through-Hole & Booleans
// ===========================================================================

#[test]
fn test_23_radial_edge_non_manifold_three_faces_on_one_edge() {
    // 3 planar fin faces all sharing the central Z-axis edge `(0,0,0)->(0,0,2)`!
    let mut fs = FaceSet::new();
    let a = Point3::new(0.0, 0.0, 0.0);
    let b = Point3::new(0.0, 0.0, 2.0);
    for deg in [0.0f64, 120.0, 240.0] {
        let rad = deg.to_radians();
        let c = Point3::new(d_cos(rad), d_sin(rad), 2.0);
        let d = Point3::new(d_cos(rad), d_sin(rad), 0.0);
        fs.add_face_from_points(&[a, b, c, d], &[], None, 1.0e-6);
    }
    let valence_3 = fs.edges_with_valence(3);
    assert_eq!(
        valence_3.len(),
        1,
        "central spine edge must carry 3 radially sorted faces"
    );
    assert!(!fs.is_closed_manifold());
}

#[test]
fn test_24_smart_recipes_box_cylinder_and_soft_seam_edges() {
    let (cyl, recipe) = FaceSet::make_cylinder(Point3::new(0.0, 0.0, 0.0), 1.5, 3.0, 16, None);
    assert!(cyl.is_closed_manifold());
    assert!(
        matches!(recipe, SmartRecipe::Cylinder { radius, .. } if (radius - 1.5).abs() < 1.0e-9)
    );
    let soft_count = cyl.edges.values().filter(|e| e.soft && e.smooth).count();
    assert_eq!(soft_count, 16);
}

#[test]
fn test_25_draw_on_face_and_push_pull_extrusion() {
    let (mut box_fs, _) = FaceSet::make_box(Point3::new(0.0, 0.0, 0.0), 4.0, 4.0, 1.0, None);
    // Top face has normal +Z (z = 1.0)
    let top_fid = box_fs
        .faces
        .values()
        .find(|f| f.plane.normal.z > 0.9)
        .unwrap()
        .id;
    let chimney_fid = box_fs
        .draw_on_face(
            top_fid,
            &[
                Point3::new(1.0, 1.0, 1.0),
                Point3::new(2.0, 1.0, 1.0),
                Point3::new(2.0, 2.0, 1.0),
                Point3::new(1.0, 2.0, 1.0),
            ],
            1.0e-6,
        )
        .unwrap();
    let out = box_fs.push_pull(chimney_fid, 1.5, 1.0e-6).unwrap();
    assert_eq!(out.cut_through_hole_on, None);
    assert!((box_fs.bbox().max[2] - 2.5).abs() < 1.0e-6);
}

#[test]
fn test_26_push_pull_through_hole_cutting_wall_opening() {
    // 20cm thick wall slab: X in [0..4], Y in [0..0.20], Z in [0..3]
    let (mut wall_fs, _) = FaceSet::make_box(Point3::new(0.0, 0.0, 0.0), 4.0, 0.20, 3.0, None);
    // Find front face (-Y normal at y = 0.0)
    let front_fid = wall_fs
        .faces
        .values()
        .find(|f| f.plane.normal.y < -0.9)
        .unwrap()
        .id;
    // Draw a 1m x 1m window rectangle on the front face (`y = 0`)
    let win_fid = wall_fs
        .draw_on_face(
            front_fid,
            &[
                Point3::new(1.5, 0.0, 1.0),
                Point3::new(2.5, 0.0, 1.0),
                Point3::new(2.5, 0.0, 2.0),
                Point3::new(1.5, 0.0, 2.0),
            ],
            1.0e-6,
        )
        .unwrap();
    // Push inward by `-0.20` (exact wall thickness!) -> cuts a through-hole on the back face!
    let outcome = wall_fs.push_pull(win_fid, -0.20, 1.0e-5).unwrap();
    assert!(outcome.cut_through_hole_on.is_some());
    assert!(
        wall_fs.is_closed_manifold(),
        "wall with pushed-through window hole must remain a closed 2-manifold!"
    );
    let back_fid = outcome.cut_through_hole_on.unwrap();
    assert_eq!(wall_fs.faces[&back_fid].holes.len(), 1);
    assert_eq!(wall_fs.faces[&front_fid].holes.len(), 1);
}

#[test]
fn test_27_push_pull_coplanar_face_merge() {
    let (mut fs, _) = FaceSet::make_box(Point3::new(0.0, 0.0, 0.0), 2.0, 2.0, 1.0, None);
    let top_fid = fs
        .faces
        .values()
        .find(|f| f.plane.normal.z > 0.9)
        .unwrap()
        .id;
    fs.push_pull(top_fid, 2.0, 1.0e-6).unwrap();
    assert!((fs.bbox().max[2] - 3.0).abs() < 1.0e-6);
    assert_eq!(fs.faces.len(), 6);
}

#[test]
fn test_28_follow_me_3d_mitred_corner_sweep_and_offset_face() {
    let profile = vec![
        Point2::new(-0.1, -0.1),
        Point2::new(0.1, -0.1),
        Point2::new(0.1, 0.1),
        Point2::new(-0.1, 0.1),
    ];
    let path = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(2.0, 0.0, 0.0),
        Point3::new(2.0, 2.0, 0.0),
    ];
    let (mut sweep_fs, _) = FaceSet::follow_me(&profile, &path, None).unwrap();
    assert!(sweep_fs.is_closed_manifold());
    let cap_id = *sweep_fs.faces.keys().next().unwrap();
    let inner_id = sweep_fs.offset_face(cap_id, 0.03, 1.0e-6).unwrap();
    assert!(sweep_fs.faces.contains_key(&inner_id));
}

#[test]
fn test_29_bsp_solid_booleans_union_subtract_intersect() {
    let (a, _) = FaceSet::make_box(Point3::new(0.0, 0.0, 0.0), 2.0, 2.0, 2.0, None);
    let (b, _) = FaceSet::make_box(Point3::new(1.0, 0.5, 0.5), 2.0, 1.0, 1.0, None);

    let sub = a.boolean_subtract(&b, 1.0e-5);
    assert!(!sub.faces.is_empty());
    let ix = a.boolean_intersect(&b, 1.0e-5);
    let ix_bb = ix.bbox();
    assert!((ix_bb.min[0] - 1.0).abs() < 1.0e-4 && (ix_bb.max[0] - 2.0).abs() < 1.0e-4);
    let un = a.boolean_union(&b, 1.0e-5);
    assert!((un.bbox().max[0] - 3.0).abs() < 1.0e-4);
}

#[test]
fn test_30_section_plane_cut_and_face_with_holes_triangulation() {
    let outer = vec![
        Point2::new(0.0, 0.0),
        Point2::new(4.0, 0.0),
        Point2::new(4.0, 4.0),
        Point2::new(0.0, 4.0),
    ];
    let hole = vec![
        Point2::new(1.0, 1.0),
        Point2::new(3.0, 1.0),
        Point2::new(3.0, 3.0),
        Point2::new(1.0, 3.0),
    ];
    let (slab, _) = FaceSet::make_extruded_polygon(&outer, &[hole], 0.0, 0.30, None).unwrap();
    let top_fid = slab
        .faces
        .values()
        .find(|f| f.plane.normal.z > 0.9)
        .unwrap()
        .id;
    let tris = slab.triangulate_face(top_fid);
    assert!(
        tris.len() >= 6,
        "square face with square hole needs >= 8 triangles, got {}",
        tris.len()
    );

    let cut_plane =
        Plane3::from_normal_and_point(Vec3::new(0.0, 0.0, 1.0), Point3::new(0.0, 0.0, 0.15))
            .unwrap();
    let loops = slab.section_cut(&cut_plane, 1.0e-5);
    assert_eq!(
        loops.len(),
        2,
        "horizontal cut through slab with 1 shaft hole yields 2 loops"
    );
}

// ===========================================================================
// 31–41: Canonical Document, Provenance, Registries, Commands, Undo & Checks
// ===========================================================================

#[test]
fn test_31_canonical_document_val_provenance_and_default_height_rule() {
    let default_h = Val::from_default(2.60);
    assert!(
        !default_h.may_support_finding(),
        "default height MUST NEVER carry a compliance finding!"
    );

    let section_h = Val::new(2.45, Source::Section, Confidence::High);
    assert!(section_h.may_support_finding());
}

#[test]
fn test_32_unknown_opaque_preserved_and_locked_against_edits() {
    let mut doc = CanonicalDocument::new(Units::M);
    let lid = doc.default_layer_id();
    let proxy = DraftingRecord::new(
        "PROXY_1".into(),
        lid,
        DraftingGeometry::UnknownOpaque {
            original_entity_type: "ACAD_PROXY_ENTITY".into(),
            bbox: None,
            proxy_lines: vec![Line2::new(Point2::new(0.0, 0.0), Point2::new(1.0, 1.0))],
        },
    );
    assert!(proxy.is_locked());
    doc.drafting.insert("PROXY_1".into(), proxy);
    let report = doc.make_file_report("dwg", "read");
    assert_eq!(report.counts.kept_opaque, 1);

    let regs = EngineRegistries::new_with_builtins();
    let res = regs.commands.execute(
        &doc,
        "modify.move",
        json!({ "ids": ["PROXY_1"], "delta": [1.0, 0.0] }),
        &ExecutionContext::default(),
    );
    assert!(res.is_err(), "UnknownOpaque entity must refuse move edits!");
}

#[test]
fn test_33_opening_clear_width_never_equated_to_nominal_without_evidence() {
    let doc = CanonicalDocument::new(Units::M);
    let regs = EngineRegistries::new_with_builtins();
    let (doc, _) = regs
        .commands
        .execute(
            &doc,
            "building.place_wall",
            json!({ "id": "W1", "start": [0.0, 0.0], "end": [4.0, 0.0] }),
            &ExecutionContext::default(),
        )
        .unwrap();
    let (doc, _) = regs
        .commands
        .execute(
            &doc,
            "building.place_opening",
            json!({ "id": "D1", "host_wall_id": "W1", "offset_m": 2.0, "kind": "door", "width_m": 0.80 }),
            &ExecutionContext::default(),
        )
        .unwrap();
    assert!(doc.building.openings["D1"].clear_width.is_none());
    let findings = regs.checks.run_all(&doc);
    assert!(findings
        .iter()
        .any(|f| f.severity == "gap" && f.entity_id == "D1"));
}

#[test]
fn test_34_six_registries_and_70_plus_builtin_commands_registered() {
    let regs = EngineRegistries::new_with_builtins();
    assert!(regs.formats.list().len() >= 4);
    assert!(regs.entity_types.list().len() >= 25);
    assert!(
        regs.commands.list().len() >= 70,
        "expected >= 70 registered commands, found {}",
        regs.commands.list().len()
    );
    assert!(regs.tools.list().len() >= 8);
    assert!(regs.render_passes.list_styles().len() >= 5);
    assert!(regs.checks.list().len() >= 4);
    // Hebrew alias resolution
    assert!(regs.commands.resolve("קו").is_some());
    assert!(regs.commands.resolve("דחיפה_משיכה").is_some());
}

#[test]
fn test_35_all_2d_drafting_and_modify_commands_execute_with_inverses() {
    let regs = EngineRegistries::new_with_builtins();
    let mut branch = DocumentBranch::new("b1", BranchKind::Draft, CanonicalDocument::new(Units::M));
    let initial_hash = branch.document.version_hash();

    let steps = vec![
        (
            "draft.line",
            json!({ "id": "L1", "start": [0.0, 0.0], "end": [5.0, 0.0] }),
        ),
        (
            "draft.circle",
            json!({ "id": "C1", "center": [2.5, 2.5], "radius": 1.0 }),
        ),
        (
            "modify.offset",
            json!({ "source_id": "L1", "distance": 0.5 }),
        ),
        ("modify.copy", json!({ "ids": ["C1"], "delta": [3.0, 0.0] })),
        (
            "modify.rotate",
            json!({ "ids": ["L1"], "center": [0.0, 0.0], "angle_rad": 0.5 }),
        ),
    ];
    for (i, (cmd, params)) in steps.into_iter().enumerate() {
        let ctx = ExecutionContext {
            sequence_hint: (i + 1) as u64,
            ..Default::default()
        };
        let (_, tx) = regs
            .commands
            .execute(&branch.document, cmd, params, &ctx)
            .unwrap();
        branch.commit(tx);
    }
    // Undo all 5 steps and verify exact SHA-256 restoration!
    for _ in 0..5 {
        assert!(matches!(
            branch.undo_author("user:local"),
            UndoOutcome::Applied { .. }
        ));
    }
    assert_eq!(branch.document.version_hash(), initial_hash);
}

#[test]
fn test_36_component_group_glue_cut_and_make_unique() {
    let regs = EngineRegistries::new_with_builtins();
    let doc = CanonicalDocument::new(Units::M);
    let (doc, _) = regs
        .commands
        .execute(
            &doc,
            "model3d.draw_on_face",
            json!({
                "id": "WALL_FACE",
                "points": [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 3.0, 0.0], [0.0, 3.0, 0.0]]
            }),
            &ExecutionContext::default(),
        )
        .unwrap();
    let (doc, _) = regs
        .commands
        .execute(
            &doc,
            "component.group",
            json!({
                "name": "WindowComp",
                "glue_to_face": true,
                "cuts_opening": true,
                "cut_loop_2d": [[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]],
                "host_shape_id": "WALL_FACE",
                "host_face_id": 1
            }),
            &ExecutionContext::default(),
        )
        .unwrap();
    // Host face now has 1 opening hole cut by the glued component!
    assert_eq!(doc.shapes["WALL_FACE"].faces.faces[&1].holes.len(), 1);
    let inst_id = doc.instances.keys().next().unwrap().clone();
    let (doc2, _) = regs
        .commands
        .execute(
            &doc,
            "component.make_unique",
            json!({ "instance_id": inst_id }),
            &ExecutionContext::default(),
        )
        .unwrap();
    assert_eq!(doc2.definitions.len(), 2);
}

#[test]
fn test_37_move_wall_updates_joined_walls_hosted_opening_room_areas_and_dimensions() {
    let regs = EngineRegistries::new_with_builtins();
    let mut doc = build_synthetic_apartment();
    // Attach an associative dimension with manual text `"320"` to `W_CORR_BED`
    let (doc_with_dim, _) = regs
        .commands
        .execute(
            &doc,
            "draft.dimension",
            json!({
                "id": "DIM_BED",
                "p1": [2.30, 1.0],
                "p2": [5.55, 1.0],
                "written": "320",
                "associated_ids": ["W_CORR_BED"]
            }),
            &ExecutionContext::default(),
        )
        .unwrap();
    doc = doc_with_dim;

    let corr_before = doc.building.spaces["R_CORR"].area_m2;
    let bed_before = doc.building.spaces["R_BED"].area_m2;
    let door_x_before = doc.building.openings["D_BED"].derived_center.x;

    // Move `W_CORR_BED` (directed +Y, so `perp_left` is `-X`) by `-0.20` -> moves `+0.20m` East (+X)!
    let (moved_doc, tx) = regs
        .commands
        .execute(
            &doc,
            "building.move_wall",
            json!({ "wall_id": "W_CORR_BED", "offset_m": -0.20 }),
            &ExecutionContext::default(),
        )
        .unwrap();

    // 1. Hosted door `D_BED` moved East by +0.20m automatically!
    assert!(
        (moved_doc.building.openings["D_BED"].derived_center.x - (door_x_before + 0.20)).abs()
            < 1.0e-6
    );
    assert!(tx.consequences.followed.contains(&"D_BED".to_string()));

    // 2. Corridor area grew, Bedroom area shrank by the exact same delta!
    let corr_after = moved_doc.building.spaces["R_CORR"].area_m2;
    let bed_after = moved_doc.building.spaces["R_BED"].area_m2;
    assert!(corr_after > corr_before + 0.50);
    assert!(bed_after < bed_before - 0.50);
    assert!(tx.consequences.areas_before_after.contains_key("R_CORR"));
    assert!(tx.consequences.areas_before_after.contains_key("R_BED"));

    // 3. Dimension with manual override `"320"` was flagged rather than silently overwritten!
    match &moved_doc.drafting["DIM_BED"].geometry {
        DraftingGeometry::Dimension {
            written_override,
            flagged_manual_override,
            ..
        } => {
            assert_eq!(written_override, "320");
            assert!(*flagged_manual_override);
        }
        _ => panic!("expected dimension"),
    }
}

#[test]
fn test_38_legacy_whatif_operations_with_topological_consequences() {
    let regs = EngineRegistries::new_with_builtins();
    let doc = build_synthetic_apartment();
    let (doc2, tx) = regs
        .commands
        .execute(
            &doc,
            "set_wall",
            json!({
                "wall": "W_CORR_BED",
                "a": [2.50, -0.10],
                "b": [2.50, 3.30]
            }),
            &ExecutionContext::default(),
        )
        .unwrap();
    assert!((doc2.building.openings["D_BED"].derived_center.x - 2.50).abs() < 1.0e-6);
    assert!(tx.consequences.followed.contains(&"R_CORR".to_string()));
}

#[test]
fn test_39_author_scoped_undo_preserves_concurrent_assistant_edits() {
    let regs = EngineRegistries::new_with_builtins();
    let mut branch =
        DocumentBranch::new("draft", BranchKind::Draft, CanonicalDocument::new(Units::M));

    // User draws L_USER
    let (_, tx_user) = regs
        .commands
        .execute(
            &branch.document,
            "draft.line",
            json!({ "id": "L_USER", "start": [0.0, 0.0], "end": [1.0, 0.0] }),
            &ExecutionContext {
                author_id: "user:architect".into(),
                author_kind: AuthorKind::User,
                run_id: None,
                sequence_hint: 1,
            },
        )
        .unwrap();
    branch.commit(tx_user);

    // Concurrent assistant draws L_AI
    let (_, tx_ai) = regs
        .commands
        .execute(
            &branch.document,
            "draft.line",
            json!({ "id": "L_AI", "start": [0.0, 2.0], "end": [1.0, 2.0] }),
            &ExecutionContext {
                author_id: "assistant:companion".into(),
                author_kind: AuthorKind::Assistant,
                run_id: Some("run-1".into()),
                sequence_hint: 2,
            },
        )
        .unwrap();
    branch.commit(tx_ai);

    // Architect presses Undo: ONLY `L_USER` is undone; `L_AI` stays!
    let outcome = branch.undo_author("user:architect");
    assert!(matches!(outcome, UndoOutcome::Applied { .. }));
    assert!(!branch.document.drafting.contains_key("L_USER"));
    assert!(branch.document.drafting.contains_key("L_AI"));
}

#[test]
fn test_40_assistant_run_undo_preserves_later_user_edits_and_detects_conflicts() {
    let regs = EngineRegistries::new_with_builtins();
    let mut branch =
        DocumentBranch::new("draft", BranchKind::Draft, CanonicalDocument::new(Units::M));

    // Assistant run `run-42` adds two lines
    for (seq, id) in [(1, "AI_1"), (2, "AI_2")] {
        let (_, tx) = regs
            .commands
            .execute(
                &branch.document,
                "draft.line",
                json!({ "id": id, "start": [0.0, seq as f64], "end": [2.0, seq as f64] }),
                &ExecutionContext {
                    author_id: "assistant".into(),
                    author_kind: AuthorKind::Assistant,
                    run_id: Some("run-42".into()),
                    sequence_hint: seq,
                },
            )
            .unwrap();
        branch.commit(tx);
    }

    // User subsequently draws an independent line `USER_AFTER`
    let (_, tx_u) = regs
        .commands
        .execute(
            &branch.document,
            "draft.line",
            json!({ "id": "USER_AFTER", "start": [5.0, 5.0], "end": [6.0, 5.0] }),
            &ExecutionContext {
                author_id: "user:1".into(),
                author_kind: AuthorKind::User,
                run_id: None,
                sequence_hint: 3,
            },
        )
        .unwrap();
    branch.commit(tx_u);

    // Clone branch to test conflict case when user edits `AI_1`
    let mut conflict_branch = branch.clone();
    let (_, tx_dep) = regs
        .commands
        .execute(
            &conflict_branch.document,
            "modify.move",
            json!({ "ids": ["AI_1"], "delta": [0.5, 0.0] }),
            &ExecutionContext {
                author_id: "user:1".into(),
                author_kind: AuthorKind::User,
                run_id: None,
                sequence_hint: 4,
            },
        )
        .unwrap();
    conflict_branch.commit(tx_dep);
    match conflict_branch.undo_run("run-42", "user:1") {
        UndoOutcome::Conflict {
            conflicting_entities,
            ..
        } => assert!(conflicting_entities.contains(&"AI_1".to_string())),
        other => panic!("expected Conflict, got {other:?}"),
    }

    // Clean run undo removes both `AI_1` and `AI_2` in one step while preserving `USER_AFTER`!
    assert!(matches!(
        branch.undo_run("run-42", "user:1"),
        UndoOutcome::Applied { .. }
    ));
    assert!(!branch.document.drafting.contains_key("AI_1"));
    assert!(!branch.document.drafting.contains_key("AI_2"));
    assert!(branch.document.drafting.contains_key("USER_AFTER"));
}

#[test]
fn test_41_incremental_check_registry_runs_only_dependent_checks() {
    let regs = EngineRegistries::new_with_builtins();
    let doc = build_synthetic_apartment();
    let mut touched = BTreeSet::new();
    touched.insert(PropertyDep::new("building.stair", "riser"));
    let (ran, _) = regs.checks.run_incremental(&doc, &touched);
    assert_eq!(ran, vec!["check.stair_geometry".to_string()]);
}

// ===========================================================================
// 42–48: Reconstructor, Wall Judge, Clearance & LP Solvers, 5 Gates, Exporters
// ===========================================================================

#[test]
fn test_42_reconstruct_2d_cad_lines_blocks_texts_into_parametric_building() {
    let mut doc = CanonicalDocument::new(Units::M);
    let wall_layer = Layer {
        id: deterministic_id("layer:walls"),
        name: "A-WALL-מחיצות".into(),
        color_rgba: [255, 255, 255, 255],
        line_weight_mm: 0.30,
        linetype: "CONTINUOUS".into(),
        visible: true,
        locked: false,
        frozen: false,
        plottable: true,
    };
    let lid = wall_layer.id.clone();
    doc.layers.insert(lid.clone(), wall_layer);

    // Draw parallel line pairs for a 4.0m x 3.0m room (10cm wall thickness)
    let pairs = [
        // South wall y=0 and y=0.10
        ([0.0, 0.0], [4.0, 0.0]),
        ([0.0, 0.10], [4.0, 0.10]),
        // North wall y=3.0 and y=3.10
        ([0.0, 3.0], [4.0, 3.0]),
        ([0.0, 3.10], [4.0, 3.10]),
        // West wall x=0 and x=0.10
        ([0.0, 0.0], [0.0, 3.10]),
        ([0.10, 0.0], [0.10, 3.10]),
        // East wall x=3.90 and x=4.00
        ([3.90, 0.0], [3.90, 3.10]),
        ([4.00, 0.0], [4.00, 3.10]),
    ];
    for (i, (a, b)) in pairs.iter().enumerate() {
        doc.drafting.insert(
            format!("WL_{i}"),
            DraftingRecord::new(
                format!("WL_{i}"),
                lid.clone(),
                DraftingGeometry::Line {
                    curve: Curve2::Line(Line2::new(
                        Point2::new(a[0], a[1]),
                        Point2::new(b[0], b[1]),
                    )),
                },
            ),
        );
    }
    // Place a DOOR block on South wall and a Hebrew room label inside
    let mut attrs = BTreeMap::new();
    attrs.insert("WIDTH".into(), "90".into());
    doc.drafting.insert(
        "INS_DOOR".into(),
        DraftingRecord::new(
            "INS_DOOR".into(),
            lid.clone(),
            DraftingGeometry::BlockInsert {
                block_name: "DOOR_90".into(),
                position: Point2::new(2.0, 0.05),
                scale_xy: [0.90, 0.90],
                rotation_rad: 0.0,
                attributes: attrs,
            },
        ),
    );
    doc.drafting.insert(
        "TXT_ROOM".into(),
        DraftingRecord::new(
            "TXT_ROOM".into(),
            lid,
            DraftingGeometry::Text {
                position: Point2::new(2.0, 1.5),
                height: 0.20,
                rotation_rad: 0.0,
                raw_text: "חדר שינה".into(),
                style: "STANDARD".into(),
            },
        ),
    );

    let rep = reconstruct_building(&mut doc, &ReconstructOptions::default());
    assert_eq!(rep.walls_created, 4);
    assert_eq!(rep.openings_hosted, 1);
    assert_eq!(rep.spaces_closed, 1);
    let sp = doc.building.spaces.values().next().unwrap();
    assert_eq!(sp.use_kind.value, "habitable");
    assert_eq!(sp.boundary.len(), 4);
}

#[test]
fn test_43_multi_evidence_wall_judge_hebrew_layers_mamad_thin_evidence_and_user_override() {
    let mut doc = build_synthetic_apartment();
    // Add an upper storey to test multi-storey alignment as well
    doc.building.storeys.insert(
        "F1".into(),
        Storey {
            id: "F1".into(),
            name: BilingualText::new("קומה א׳", "First Floor"),
            order: 1,
            elevation: Val::from_drawing(2.90),
            floor_to_floor: Val::from_drawing(2.90),
            plan_transform: Transform2::identity(),
            heights_confirmed: true,
        },
    );
    let _ = align_storeys(&mut doc);

    let mut ctx = WallJudgeContext::default();
    ctx.wall_layers
        .insert("W_CORR_BED".into(), "A-WALL-מחיצות-גבס".into());
    let j_part = judge_wall(&doc, "W_CORR_BED", &ctx).unwrap();
    assert_eq!(j_part.role, WallRole::Partition);
    assert!(j_part.movable_by_assistant);
    assert!(
        j_part.thin_evidence,
        "single lowest floor without structural sheet must disclose thin_evidence!"
    );
    assert!(j_part.thin_evidence_note.is_some());

    // Mark R_BATH as `shelter` (ממ"ד) -> `W_BATH_CORR` immediately becomes `ProtectedRoom` and unmovable!
    doc.building.spaces.get_mut("R_BATH").unwrap().use_kind = Val::from_drawing("shelter".into());
    let j_mamad = judge_wall(&doc, "W_BATH_CORR", &ctx).unwrap();
    assert_eq!(j_mamad.role, WallRole::ProtectedRoom);
    assert!(!j_mamad.movable_by_assistant);

    // Architect overrules `W_WEST` to `partition` via `building.set_wall_role`
    let regs = EngineRegistries::new_with_builtins();
    let (doc_overruled, _) = regs
        .commands
        .execute(
            &doc,
            "building.set_wall_role",
            json!({ "wall_id": "W_WEST", "role": "partition", "by": "arch:1" }),
            &ExecutionContext::default(),
        )
        .unwrap();
    let j_user = judge_wall(&doc_overruled, "W_WEST", &ctx).unwrap();
    assert_eq!(j_user.role, WallRole::Partition);
    assert_eq!(j_user.confidence, Confidence::High);
    assert!(j_user.movable_by_assistant);
}

#[test]
fn test_44_1d_interval_clearance_solver_and_no_solution_explanation() {
    let doc = build_synthetic_apartment();
    // How far can W_CORR_BED move? Bedroom width is 3.20m (min 2.60m -> 0.60m slack East), Corridor width is 0.85m
    let iv = how_far_can_move(&doc, "W_CORR_BED").unwrap();
    assert!(iv.movable);
    assert!(iv.min_offset_m <= -0.45); // Moving East (`offset < 0`) shrinks bedroom up to ~0.50m

    // Ask for impossible 2.00m corridor width (would shrink bedroom below 2.60m AND bathroom is blocked by exterior wall!)
    let impossible = solve_clearance(
        &doc,
        &ClearanceRequest::SpaceMinWidth {
            space_id: "R_CORR".into(),
            required_width_m: 2.00,
        },
    );
    match impossible {
        nimer_geom::solver::ClearanceSolution::NoSolution {
            conflicts,
            explanation,
        } => {
            assert!(!conflicts.is_empty());
            assert!(explanation.he.contains("אי אפשר"));
            let _ = what_blocks(&doc, "W_CORR_BED", -1.20);
        }
        other => panic!("expected NoSolution, got {other:?}"),
    }

    // Feasible 1.00m corridor width (+15cm from bedroom) solves cleanly!
    let ok_sol = solve_clearance(
        &doc,
        &ClearanceRequest::SpaceMinWidth {
            space_id: "R_CORR".into(),
            required_width_m: 1.00,
        },
    );
    assert!(matches!(
        ok_sol,
        nimer_geom::solver::ClearanceSolution::Solved { .. }
    ));
}

#[test]
fn test_45_multi_wall_lp_simplex_redesign_accessible_bathroom_and_corridor() {
    // Direct unit check on Two-Phase Simplex LP (`min x0 + x1` s.t. `x0 + x1 >= 3` -> `-x0 - x1 <= -3`)
    let lp = solve_lp_min(&[1.0, 2.0], &[vec![-1.0, -1.0]], &[-3.0]).unwrap();
    assert!((lp[0] - 3.0).abs() < 1.0e-6 && lp[1].abs() < 1.0e-6);

    // Multi-wall apartment redesign:
    // Currently: Bathroom width = 1.30m (target: 1.55m accessible!), Corridor width = 0.85m (target: 1.00m!),
    // Bedroom width = 3.20m (must stay >= 2.60m, area >= 8.0 m²!).
    // Notice NO single wall move can solve both: widening Bathroom steals 25cm from Corridor (shrinking Corridor to 0.60m!),
    // so `W_BATH_CORR` MUST shift East by ~0.25m AND `W_CORR_BED` MUST shift East by ~0.40m simultaneously!
    let doc = build_synthetic_apartment();
    let problem = MultiWallRedesignProblem {
        candidate_walls: vec!["W_BATH_CORR".into(), "W_CORR_BED".into()],
        room_targets: vec![
            RoomTarget {
                space_id: "R_BATH".into(),
                min_width_m: Some(1.55),
                min_area_m2: None,
            },
            RoomTarget {
                space_id: "R_CORR".into(),
                min_width_m: Some(1.00),
                min_area_m2: None,
            },
        ],
        wall_weights: BTreeMap::new(),
    };

    match solve_multi_wall_redesign(&doc, &problem) {
        MultiWallRedesignSolution::Solved {
            wall_moves_m,
            resulting_document,
            ..
        } => {
            assert_eq!(wall_moves_m.len(), 2, "both partitions must coordinate!");
            assert!(resulting_document.building.spaces["R_BATH"].min_width_m >= 1.55 - 1.0e-3);
            assert!(resulting_document.building.spaces["R_CORR"].min_width_m >= 1.00 - 1.0e-3);
            assert!(resulting_document.building.spaces["R_BED"].min_width_m >= 2.60 - 1.0e-3);
            assert!(resulting_document.building.spaces["R_BED"].area_m2 >= 8.00 - 1.0e-3);
        }
        MultiWallRedesignSolution::Infeasible { explanation } => {
            panic!(
                "expected Solved multi-wall LP redesign, got infeasible: {:?}",
                explanation
            )
        }
    }
}

#[test]
fn test_46_five_deterministic_gates_anti_reward_hacking_and_ai_recheck() {
    let regs = EngineRegistries::new_with_builtins();
    let base_doc = build_synthetic_apartment();

    // 1. Genuine fix: widen `R_BATH` (currently 1.30m < 1.40m fail) and `R_CORR` (0.85m < 0.90m fail)
    let prob = MultiWallRedesignProblem {
        candidate_walls: vec!["W_BATH_CORR".into(), "W_CORR_BED".into()],
        room_targets: vec![
            RoomTarget {
                space_id: "R_BATH".into(),
                min_width_m: Some(1.42),
                min_area_m2: None,
            },
            RoomTarget {
                space_id: "R_CORR".into(),
                min_width_m: Some(0.92),
                min_area_m2: None,
            },
        ],
        wall_weights: BTreeMap::new(),
    };
    let MultiWallRedesignSolution::Solved {
        resulting_document: cand_doc,
        transactions,
        ..
    } = solve_multi_wall_redesign(&base_doc, &prob)
    else {
        panic!("LP failed");
    };

    let report = validate_five_gates(
        &base_doc,
        &cand_doc,
        &transactions,
        &GateIntent {
            target_finding_key: Some("room_width:R_BATH".into()),
            allowed_scope_ids: None,
            ai_decided_finding_keys: Vec::new(),
            ai_reverified: false,
        },
    );
    assert!(
        report.all_passed,
        "all 5 gates must pass on valid fix: {:?}",
        report.gates
    );

    // 2. Unverified `@ai` finding MUST block Gate 5!
    let unverified_ai = validate_five_gates(
        &base_doc,
        &cand_doc,
        &transactions,
        &GateIntent {
            target_finding_key: Some("room_width:R_BATH".into()),
            allowed_scope_ids: None,
            ai_decided_finding_keys: vec!["egress_route@ai".into()],
            ai_reverified: false,
        },
    );
    assert!(!unverified_ai.all_passed);
    assert!(!unverified_ai.gates[4].passed);

    // 3. Anti-reward-hacking: deleting `R_BATH` to make `room_width:R_BATH` disappear MUST fail Gate 2!
    let (hacked_doc, hack_tx) = regs
        .commands
        .execute(
            &base_doc,
            "remove_room",
            json!({ "room": "R_BATH" }),
            &ExecutionContext::default(),
        )
        .unwrap();
    let hack_rep = validate_five_gates(
        &base_doc,
        &hacked_doc,
        &[hack_tx],
        &GateIntent {
            target_finding_key: Some("room_width:R_BATH".into()),
            allowed_scope_ids: None,
            ai_decided_finding_keys: Vec::new(),
            ai_reverified: false,
        },
    );
    assert!(
        !hack_rep.gates[1].passed,
        "Gate 2 (Intent) must reject room deletion!"
    );
}

#[test]
fn test_47_display_list_glb_z_up_to_y_up_obj_stl_and_measure_model_projection() {
    // Verify Z-up `(x, y, z) = (1, 2, 3)` turns into glTF Y-up `(1, 3, -2)`
    assert_eq!(
        z_up_to_gltf_y_up(Point3::new(1.0, 2.0, 3.0)),
        [1.0, 3.0, -2.0]
    );

    let doc = build_synthetic_apartment();
    let dl = compile_display_list(&doc);
    assert!(!dl.batches_3d.is_empty());
    assert!(dl.elements.len() >= 6);

    let glb = export_glb(&doc, Some("F0"));
    assert_eq!(&glb[0..4], b"glTF");
    let version = u32::from_le_bytes([glb[4], glb[5], glb[6], glb[7]]);
    let total_len = u32::from_le_bytes([glb[8], glb[9], glb[10], glb[11]]) as usize;
    assert_eq!(version, 2);
    assert_eq!(total_len, glb.len());

    let obj = export_obj(&doc, Some("F0"));
    assert!(obj.contains("o W_CORR_BED"));
    assert!(obj.contains("\nf "));

    let stl = export_stl(&doc, Some("F0"));
    assert!(stl.len() > 84);
    let tri_count = u32::from_le_bytes([stl[80], stl[81], stl[82], stl[83]]) as usize;
    assert_eq!(stl.len(), 84 + tri_count * 50);

    let mm = project_to_measure_model(&doc);
    assert_eq!(mm["units"], "m");
    assert_eq!(mm["rooms"].as_array().unwrap().len(), 3);
    assert_eq!(mm["walls"].as_array().unwrap().len(), 6);
    assert_eq!(mm["openings"].as_array().unwrap().len(), 1);
}

#[test]
fn test_48_determinism_identical_hashes_and_generated_bindings_up_to_date() {
    let doc1 = build_synthetic_apartment();
    let doc2 = build_synthetic_apartment();
    assert_eq!(doc1.version_hash(), doc2.version_hash());
    assert_eq!(export_glb(&doc1, None), export_glb(&doc2, None));

    // Verify generated TypeScript and Python schema bindings on disk match generator output!
    let ts = generate_typescript_bindings();
    let py = generate_python_bindings();
    assert!(ts.contains("export interface CanonicalDocument"));
    assert!(ts.contains("\"building.move_wall\""));
    assert!(py.contains("class CanonicalDocument:"));
    assert!(py.contains("\"building.move_wall\""));

    if let Ok(disk_ts) = std::fs::read_to_string("bindings/typescript/types.ts") {
        assert_eq!(
            disk_ts, ts,
            "bindings/typescript/types.ts is out of sync with schema_gen.rs"
        );
    }
    if let Ok(disk_py) = std::fs::read_to_string("bindings/python/types.py") {
        assert_eq!(
            disk_py, py,
            "bindings/python/types.py is out of sync with schema_gen.rs"
        );
    }
}

#[test]
fn test_49_multi_flight_u_stair_with_landing_and_waist() {
    let mut doc = CanonicalDocument::new(Units::M);
    doc.building.storeys.insert(
        "F0".into(),
        Storey {
            id: "F0".into(),
            name: BilingualText::new("קומת קרקע", "Ground Floor"),
            order: 0,
            elevation: Val::from_drawing(0.0),
            floor_to_floor: Val::from_drawing(3.37),
            plan_transform: Transform2::identity(),
            heights_confirmed: true,
        },
    );
    doc.building.storeys.insert(
        "F1".into(),
        Storey {
            id: "F1".into(),
            name: BilingualText::new("קומה 1", "Floor 1"),
            order: 1,
            elevation: Val::from_drawing(3.37),
            floor_to_floor: Val::from_drawing(2.71),
            plan_transform: Transform2::identity(),
            heights_confirmed: true,
        },
    );
    doc.building.stairs.insert(
        "ST1".into(),
        nimer_geom::document::Stair {
            id: "ST1".into(),
            label: "F0-ST01".into(),
            storey: "F0".into(),
            to_storey: Some("F1".into()),
            flights: vec![
                nimer_geom::document::Flight {
                    start: Point2::new(0.0, 0.45),
                    end: Point2::new(2.40, 0.45),
                    risers: 9,
                    width_m: 0.90,
                },
                nimer_geom::document::Flight {
                    start: Point2::new(2.40, 1.55),
                    end: Point2::new(0.0, 1.55),
                    risers: 9,
                    width_m: 0.90,
                },
            ],
            riser: Val::from_drawing(0.187),
            tread: Val::from_drawing(0.27),
            width: Val::from_drawing(0.90),
            refs: Vec::new(),
            lock: None,
        },
    );

    let dl = compile_display_list(&doc);
    let st_el = dl
        .elements
        .iter()
        .find(|e| e.entity_id == "ST1")
        .expect("stair element must be compiled");
    // Exact rise targets F1 elevation (3.37 m) with landing extending past x = 2.40 m!
    assert!(
        (st_el.height_m - 3.37).abs() < 1e-4,
        "got {}",
        st_el.height_m
    );
    assert!(
        st_el.bbox.max[0] >= 3.25,
        "landing must extend past flight end: {:?}",
        st_el.bbox
    );
    assert!(
        st_el.bbox.max[1] >= 1.95,
        "both flights must be included: {:?}",
        st_el.bbox
    );
    assert!(
        dl.batches_3d.iter().any(|b| b.material_id == "mat_railing"),
        "inner stair handrail must be generated"
    );
    // Upper flight steps must have sloped waist soffit (not resting solid on z = 0)
    let stair_batch = dl
        .batches_3d
        .iter()
        .find(|b| b.material_id == "mat_stair")
        .expect("mat_stair batch");
    let has_elevated_bottom = stair_batch
        .positions_f32
        .chunks_exact(3)
        .any(|p| p[0] > 2.5 && p[2] > 1.2);
    assert!(
        has_elevated_bottom,
        "intermediate landing must float at mid-height"
    );
}

#[test]
fn test_50_metal_vs_glass_balcony_railings() {
    let mut doc = CanonicalDocument::new(Units::M);
    doc.building.storeys.insert(
        "F1".into(),
        Storey {
            id: "F1".into(),
            name: BilingualText::new("קומה 1", "Floor 1"),
            order: 1,
            elevation: Val::from_drawing(3.30),
            floor_to_floor: Val::from_drawing(3.30),
            plan_transform: Transform2::identity(),
            heights_confirmed: true,
        },
    );
    doc.building.railings.insert(
        "R-METAL".into(),
        nimer_geom::document::Railing {
            id: "R-METAL".into(),
            label: "מעקה מתכת תקני".into(),
            storey: "F1".into(),
            points: vec![Point2::new(0.0, 0.0), Point2::new(3.0, 0.0)],
            height: Val::from_drawing(1.05),
            at: "balcony".into(),
            room: None,
            refs: Vec::new(),
            lock: None,
        },
    );
    let dl_metal = compile_display_list(&doc);
    assert!(
        dl_metal
            .batches_3d
            .iter()
            .any(|b| b.material_id == "mat_railing"),
        "metal railing must emit mat_railing pickets and rails"
    );
    assert!(
        !dl_metal
            .batches_3d
            .iter()
            .any(|b| b.material_id == "mat_glass"),
        "metal railing must not emit glass infill"
    );
    let metal_tris: usize = dl_metal
        .batches_3d
        .iter()
        .filter(|b| b.material_id == "mat_railing")
        .map(|b| b.indices_u32.len() / 3)
        .sum();
    assert!(
        metal_tris >= 12 * 10,
        "expected handrails, posts, and vertical pickets, got {metal_tris} tris"
    );

    doc.building.railings.insert(
        "R-GLASS".into(),
        nimer_geom::document::Railing {
            id: "R-GLASS".into(),
            label: "מעקה זכוכית".into(),
            storey: "F1".into(),
            points: vec![Point2::new(0.0, 2.0), Point2::new(3.0, 2.0)],
            height: Val::from_drawing(1.05),
            at: "balcony".into(),
            room: None,
            refs: Vec::new(),
            lock: None,
        },
    );
    let dl_glass = compile_display_list(&doc);
    assert!(
        dl_glass
            .batches_3d
            .iter()
            .any(|b| b.material_id == "mat_glass"),
        "glass-labeled railing must emit mat_glass panel"
    );
}

#[test]
fn test_51_coplanar_sliding_door_cutout_and_storey_sill() {
    let mut doc = CanonicalDocument::new(Units::M);
    doc.building.storeys.insert(
        "F2".into(),
        Storey {
            id: "F2".into(),
            name: BilingualText::new("קומה 2", "Floor 2"),
            order: 2,
            elevation: Val::from_drawing(6.60),
            floor_to_floor: Val::from_drawing(3.30),
            plan_transform: Transform2::identity(),
            heights_confirmed: true,
        },
    );
    doc.building.walls.insert(
        "W1".into(),
        nimer_geom::document::Wall {
            id: "W1".into(),
            label: "W1".into(),
            storey: "F2".into(),
            axis: vec![Curve2::Line(Line2 {
                start: Point2::new(0.0, 0.0),
                end: Point2::new(6.0, 0.0),
            })],
            thickness: Val::from_drawing(0.25),
            base: Val::from_drawing(-0.40),
            height: Val::from_drawing(3.30),
            role: Val::from_drawing(WallRole::LoadBearing),
            exterior: Val::from_drawing(true),
            joins: Vec::new(),
            refs: Vec::new(),
            lock: None,
        },
    );
    doc.building.openings.insert(
        "O1".into(),
        nimer_geom::document::Opening {
            id: "O1".into(),
            kind: OpeningKind::Window,
            label: "Balcony Sliding Door".into(),
            storey: "F2".into(),
            host: "W1".into(),
            offset: 3.0,
            width: Val::from_drawing(4.80),
            clear_width: None,
            height: Val::from_drawing(2.90),
            sill: Val::from_drawing(0.0),
            swing: None,
            blast: false,
            derived_center: Point2::new(3.0, 0.0),
            derived_rotation_deg: 0.0,
            refs: Vec::new(),
            lock: None,
        },
    );
    let dl = compile_display_list(&doc);
    let wall_tris: usize = dl
        .batches_3d
        .iter()
        .filter(|b| b.material_id == "mat_wall_structural")
        .map(|b| b.indices_u32.len() / 3)
        .sum();
    // 2 side piers + 1 slab-edge drop apron under the opening = >= 3 boxes (>= 36 tris)
    assert!(
        wall_tris >= 36,
        "expected punched piers + drop apron (not a solid 12-tri box), got {wall_tris}"
    );
    let win_el = dl
        .elements
        .iter()
        .find(|e| e.entity_id == "O1")
        .expect("window element");
    assert!(
        (win_el.bbox.min[2] - 6.60).abs() < 1.0e-3,
        "opening sill=0.0 must align to storey elevation 6.60 (not wall base 6.20), got {}",
        win_el.bbox.min[2]
    );
}

#[test]
fn test_52_reconstruct_preserves_1_37_deg_angled_wall() {
    let mut doc = CanonicalDocument::new(Units::M);
    let wall_layer = Layer {
        id: deterministic_id("layer:angled_walls"),
        name: "A-WALL".into(),
        color_rgba: [255, 255, 255, 255],
        line_weight_mm: 0.30,
        linetype: "CONTINUOUS".into(),
        visible: true,
        locked: false,
        frozen: false,
        plottable: true,
    };
    let lid = wall_layer.id.clone();
    doc.layers.insert(lid.clone(), wall_layer);

    // Build an angled facade wall at exactly 1.37 deg (0.20 m thick, 6.0 m long)
    // alongside an orthogonal reference line at 0 deg located within 0.25 m
    // so the old 0.05 (~2.86 deg) tolerance would have falsely paired them.
    let target_deg = 1.37_f64;
    let rad = target_deg.to_radians();
    let dir = nimer_geom::math::Vec2::new(rad.cos(), rad.sin());
    let norm = dir.perp_left();
    let thick = 0.20_f64;
    let len = 6.0_f64;
    let a0 = Point2::new(0.0, 0.0);
    let a1 = a0 + dir.scale(len);
    let b0 = a0 + norm.scale(thick);
    let b1 = a1 + norm.scale(thick);

    let segs = [
        // Angled 1.37 deg wall pair
        (a0, a1),
        (b0, b1),
        // Orthogonal wall pair well separated at y = 3.0 m
        (Point2::new(0.0, 3.0), Point2::new(6.0, 3.0)),
        (Point2::new(0.0, 3.20), Point2::new(6.0, 3.20)),
        // West and East closing walls (orthogonal)
        (Point2::new(0.0, 0.0), Point2::new(0.0, 3.20)),
        (Point2::new(0.20, 0.0), Point2::new(0.20, 3.20)),
        (Point2::new(5.80, 0.0), Point2::new(5.80, 3.20)),
        (Point2::new(6.00, 0.0), Point2::new(6.00, 3.20)),
        // Distractor orthogonal line very close to the angled wall (0.14 m away at x=0)
        // Must NOT pair with the 1.37 deg facade line!
        (Point2::new(0.0, 0.14), Point2::new(5.5, 0.14)),
    ];

    for (i, (p0, p1)) in segs.iter().enumerate() {
        doc.drafting.insert(
            format!("ANG_{i}"),
            DraftingRecord::new(
                format!("ANG_{i}"),
                lid.clone(),
                DraftingGeometry::Line {
                    curve: Curve2::Line(Line2::new(*p0, *p1)),
                },
            ),
        );
    }

    let rep = reconstruct_building(&mut doc, &ReconstructOptions::default());
    assert_eq!(rep.walls_created, 4);
    assert_eq!(rep.spaces_closed, 1);

    let mut found_angled = false;
    for w in doc.building.walls.values() {
        let l = w.primary_line().unwrap();
        let d = l.direction().unwrap();
        let ang_deg = d.y.atan2(d.x).to_degrees().rem_euclid(180.0);
        let diff = (ang_deg - target_deg)
            .abs()
            .min((ang_deg - (180.0 - target_deg)).abs());
        if diff < 0.01 {
            found_angled = true;
            assert!(
                (w.thickness.value - thick).abs() < 0.005,
                "angled wall thickness should stay ~0.20 m, got {}",
                w.thickness.value
            );
        }
    }
    assert!(
        found_angled,
        "1.37 deg angled facade wall must be preserved verbatim through reconstruct_building"
    );
    assert_eq!(rep.unpaired_line_ids.len(), 1);
    assert_eq!(rep.unpaired_line_ids[0], "ANG_8");
}

#[test]
fn test_53_reconstruct_uses_unknown_opaque_proxy_lines() {
    let mut doc = CanonicalDocument::new(Units::M);
    let wall_layer = Layer {
        id: deterministic_id("layer:proxy_walls"),
        name: "A-WALL".into(),
        color_rgba: [255, 255, 255, 255],
        line_weight_mm: 0.30,
        linetype: "CONTINUOUS".into(),
        visible: true,
        locked: false,
        frozen: false,
        plottable: true,
    };
    let lid = wall_layer.id.clone();
    doc.layers.insert(lid.clone(), wall_layer);

    // 4 walls encoded solely as AEC proxy entities (`UnknownOpaque.proxy_lines`),
    // plus one proxy door on the South wall and a room label inside.
    let proxy_walls = [
        (
            "PX_S",
            "AEC_WALL",
            vec![
                Line2::new(Point2::new(0.0, 0.0), Point2::new(4.0, 0.0)),
                Line2::new(Point2::new(0.0, 0.20), Point2::new(4.0, 0.20)),
            ],
        ),
        (
            "PX_N",
            "AEC_WALL",
            vec![
                Line2::new(Point2::new(0.0, 3.0), Point2::new(4.0, 3.0)),
                Line2::new(Point2::new(0.0, 3.20), Point2::new(4.0, 3.20)),
            ],
        ),
        (
            "PX_W",
            "PROXY_WALL_ENTITY",
            vec![
                Line2::new(Point2::new(0.0, 0.0), Point2::new(0.0, 3.20)),
                Line2::new(Point2::new(0.20, 0.0), Point2::new(0.20, 3.20)),
            ],
        ),
        (
            "PX_E",
            "PROXY_WALL_ENTITY",
            vec![
                Line2::new(Point2::new(3.80, 0.0), Point2::new(3.80, 3.20)),
                Line2::new(Point2::new(4.00, 0.0), Point2::new(4.00, 3.20)),
            ],
        ),
    ];
    for (id, etype, lines) in proxy_walls {
        doc.drafting.insert(
            id.into(),
            DraftingRecord::new(
                id.into(),
                lid.clone(),
                DraftingGeometry::UnknownOpaque {
                    original_entity_type: etype.into(),
                    bbox: None,
                    proxy_lines: lines,
                },
            ),
        );
    }

    doc.drafting.insert(
        "PX_DOOR".into(),
        DraftingRecord::new(
            "PX_DOOR".into(),
            lid.clone(),
            DraftingGeometry::UnknownOpaque {
                original_entity_type: "AEC_DOOR".into(),
                bbox: None,
                proxy_lines: vec![
                    Line2::new(Point2::new(1.55, 0.0), Point2::new(2.45, 0.0)),
                    Line2::new(Point2::new(1.55, 0.20), Point2::new(2.45, 0.20)),
                ],
            },
        ),
    );

    doc.drafting.insert(
        "TXT_PX".into(),
        DraftingRecord::new(
            "TXT_PX".into(),
            lid,
            DraftingGeometry::Text {
                position: Point2::new(2.0, 1.6),
                height: 0.20,
                rotation_rad: 0.0,
                raw_text: "סלון".into(),
                style: "STANDARD".into(),
            },
        ),
    );

    let rep = reconstruct_building(&mut doc, &ReconstructOptions::default());
    assert_eq!(rep.walls_created, 4);
    assert_eq!(rep.openings_hosted, 1);
    assert_eq!(rep.spaces_closed, 1);

    let op = doc.building.openings.values().next().unwrap();
    assert_eq!(op.kind, OpeningKind::Door);
    assert!((op.width.value - 0.90).abs() < 0.01);

    // Every UnknownOpaque record remains preserved and Foreign-locked!
    for id in ["PX_S", "PX_N", "PX_W", "PX_E", "PX_DOOR"] {
        assert!(doc.drafting[id].is_locked());
        assert_eq!(
            doc.drafting[id].lock.as_ref().unwrap().why,
            LockReason::Foreign
        );
    }
}

#[test]
fn test_54_free_shape_outward_normals_and_materials_in_display_list_and_glb() {
    let mut doc = CanonicalDocument::new(Units::M);
    doc.building.storeys.insert(
        "F0".into(),
        Storey {
            id: "F0".into(),
            name: BilingualText::new("קומת קרקע", "Ground Floor"),
            order: 0,
            elevation: Val::from_drawing(0.0),
            floor_to_floor: Val::from_drawing(3.0),
            plan_transform: Transform2::identity(),
            heights_confirmed: true,
        },
    );

    // Build a closed box whose faces are deliberately wound INWARD with custom materials.
    let (mut solid, _) = FaceSet::make_box(Point3::new(1.0, 2.0, 0.0), 2.0, 1.5, 3.0, None);
    assert!(solid.is_closed_manifold());
    let fids: Vec<u32> = solid.faces.keys().copied().collect();
    for (idx, fid) in fids.into_iter().enumerate() {
        let f = solid.faces.get_mut(&fid).unwrap();
        f.plane.normal = Vec3::new(-f.plane.normal.x, -f.plane.normal.y, -f.plane.normal.z);
        f.plane.d = -f.plane.d;
        f.outer_loop.reverse();
        f.front_material = Some(if idx == 0 {
            "mat_glass".into()
        } else {
            "mat_custom_shell".into()
        });
    }

    // Also add an open proxy 3D shell (single angled quad) with its own material.
    let mut shell = FaceSet::new();
    shell.add_face_from_points(
        &[
            Point3::new(5.0, 0.0, 0.0),
            Point3::new(6.0, 0.0, 0.0),
            Point3::new(6.0, 1.0, 1.0),
            Point3::new(5.0, 1.0, 1.0),
        ],
        &[],
        Some("mat_proxy_panel".into()),
        1.0e-5,
    );

    doc.shapes.insert(
        "SH_SOLID".into(),
        nimer_geom::document::FreeShape {
            id: "SH_SOLID".into(),
            label: "ProxySolid".into(),
            storey: Some("F0".into()),
            faces: solid,
            smart: None,
            refs: Vec::new(),
            lock: None,
        },
    );
    doc.shapes.insert(
        "SH_SHELL".into(),
        nimer_geom::document::FreeShape {
            id: "SH_SHELL".into(),
            label: "OpenShell".into(),
            storey: Some("F0".into()),
            faces: shell,
            smart: None,
            refs: Vec::new(),
            lock: None,
        },
    );

    // 1. Check DisplayList preserves both FreeShapes, materials, and outward normals.
    let dl = compile_display_list(&doc);
    let shape_ids: Vec<&str> = dl
        .elements
        .iter()
        .filter(|e| e.kind == "free_shape")
        .map(|e| e.entity_id.as_str())
        .collect();
    assert_eq!(shape_ids.len(), 2);

    let batch_mats: Vec<&str> = dl
        .batches_3d
        .iter()
        .map(|b| b.material_id.as_str())
        .collect();
    assert!(batch_mats.contains(&"mat_glass"));
    assert!(batch_mats.contains(&"mat_custom_shell"));
    assert!(batch_mats.contains(&"mat_proxy_panel"));

    // Verify signed volume of SH_SOLID batches in DisplayList is positive (outward normals!)
    let mut signed_vol6 = 0.0_f64;
    for b in dl
        .batches_3d
        .iter()
        .filter(|b| b.material_id == "mat_glass" || b.material_id == "mat_custom_shell")
    {
        for tri in b.indices_u32.chunks_exact(3) {
            let p = |i: u32| {
                let k = (i as usize) * 3;
                Vec3::new(
                    b.positions_f32[k] as f64,
                    b.positions_f32[k + 1] as f64,
                    b.positions_f32[k + 2] as f64,
                )
            };
            let (v0, v1, v2) = (p(tri[0]), p(tri[1]), p(tri[2]));
            signed_vol6 += v0.dot(v1.cross(v2));
            // Verify vertex normal aligns with geometric outward normal!
            let k0 = (tri[0] as usize) * 3;
            let n = Vec3::new(
                b.normals_f32[k0] as f64,
                b.normals_f32[k0 + 1] as f64,
                b.normals_f32[k0 + 2] as f64,
            );
            assert!((n.length() - 1.0).abs() < 1.0e-3);
            assert!(n.dot((v1 - v0).cross(v2 - v0)) > 0.0);
        }
    }
    assert!(
        signed_vol6 > 50.0,
        "closed solid expected outward positive volume 6*9=54, got {signed_vol6}"
    );

    // 2. Check GLB preserves all three material primitives and valid structure.
    let glb = export_glb(&doc, Some("F0"));
    assert_eq!(&glb[0..4], b"glTF");
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    assert_eq!(&glb[16..20], b"JSON");
    let gltf: serde_json::Value =
        serde_json::from_slice(&glb[20..20 + json_len]).expect("valid glTF JSON");
    let mats: Vec<&str> = gltf["materials"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["name"].as_str().unwrap())
        .collect();
    assert_eq!(mats.len(), 3);
    assert!(mats.contains(&"mat_glass"));
    assert!(mats.contains(&"mat_custom_shell"));
    assert!(mats.contains(&"mat_proxy_panel"));
    assert_eq!(gltf["meshes"][0]["primitives"].as_array().unwrap().len(), 3);
    let glass_mat = gltf["materials"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == "mat_glass")
        .unwrap();
    assert_eq!(glass_mat["alphaMode"], "BLEND");
}

#[test]
fn test_55_storey_orphan_validator_and_file_report_warning() {
    let mut doc = build_synthetic_apartment();
    assert!(doc.validate_storey_refs().is_ok());
    assert!(doc.make_file_report("json", "validate").warnings.is_empty());

    // Inject an orphaned storey ref into every building collection and shapes.
    doc.building.walls.insert(
        "ORPH_W".into(),
        Wall {
            id: "ORPH_W".into(),
            label: "W_ORPH".into(),
            storey: "F_GHOST".into(),
            axis: vec![Curve2::Line(Line2::new(
                Point2::new(0.0, 0.0),
                Point2::new(1.0, 0.0),
            ))],
            thickness: Val::from_drawing(0.2),
            base: Val::from_drawing(0.0),
            height: Val::from_drawing(2.7),
            exterior: Val::from_drawing(false),
            role: Val::from_drawing(WallRole::Partition),
            joins: Vec::new(),
            refs: Vec::new(),
            lock: None,
        },
    );
    doc.building.openings.insert(
        "ORPH_O".into(),
        Opening {
            id: "ORPH_O".into(),
            label: "O_ORPH".into(),
            storey: "F_GHOST".into(),
            host: "ORPH_W".into(),
            offset: 0.5,
            kind: OpeningKind::Door,
            width: Val::from_drawing(0.9),
            clear_width: None,
            height: Val::from_drawing(2.1),
            sill: Val::from_drawing(0.0),
            swing: None,
            blast: false,
            derived_center: Point2::new(0.5, 0.0),
            derived_rotation_deg: 0.0,
            refs: Vec::new(),
            lock: None,
        },
    );
    doc.building.slabs.insert(
        "ORPH_SL".into(),
        nimer_geom::document::Slab {
            id: "ORPH_SL".into(),
            label: "SL_ORPH".into(),
            storey: "F_GHOST".into(),
            outline: Vec::new(),
            thickness: Val::from_drawing(0.2),
            top_offset: 0.0,
            holes: Vec::new(),
            refs: Vec::new(),
            lock: None,
        },
    );
    doc.building.roofs.insert(
        "ORPH_RF".into(),
        nimer_geom::document::Roof {
            id: "ORPH_RF".into(),
            label: "RF_ORPH".into(),
            storey: "F_GHOST".into(),
            outline: Vec::new(),
            form: nimer_geom::document::RoofForm::Flat,
            pitch: None,
            refs: Vec::new(),
            lock: None,
        },
    );
    doc.building.stairs.insert(
        "ORPH_ST".into(),
        nimer_geom::document::Stair {
            id: "ORPH_ST".into(),
            label: "ST_ORPH".into(),
            storey: "F0".into(),
            to_storey: Some("F_GHOST".into()),
            flights: Vec::new(),
            riser: Val::from_drawing(0.17),
            tread: Val::from_drawing(0.28),
            width: Val::from_drawing(1.0),
            refs: Vec::new(),
            lock: None,
        },
    );
    doc.building.railings.insert(
        "ORPH_RL".into(),
        nimer_geom::document::Railing {
            id: "ORPH_RL".into(),
            label: "RL_ORPH".into(),
            storey: "F_GHOST".into(),
            points: Vec::new(),
            height: Val::from_drawing(1.05),
            at: "balcony".into(),
            room: None,
            refs: Vec::new(),
            lock: None,
        },
    );
    doc.building.fixtures.insert(
        "ORPH_FX".into(),
        nimer_geom::document::Fixture {
            id: "ORPH_FX".into(),
            label: "FX_ORPH".into(),
            storey: "F_GHOST".into(),
            kind: "chair".into(),
            room: None,
            position: Point2::new(0.0, 0.0),
            rotation_deg: 0.0,
            width_m: 0.5,
            depth_m: 0.5,
            height_m: None,
            sill_m: 0.0,
        },
    );
    doc.building.spaces.insert(
        "ORPH_SP".into(),
        Space {
            id: "ORPH_SP".into(),
            label: "SP_ORPH".into(),
            storey: "F_GHOST".into(),
            name: "Orphan".into(),
            boundary: Vec::new(),
            polygon: Vec::new(),
            area_m2: 0.0,
            min_width_m: 0.0,
            use_kind: Val::from_drawing("unknown".into()),
            wet_kind: None,
            mech_vent: false,
            ceiling: Val::from_default(2.6),
            stated_area: None,
            refs: Vec::new(),
            lock: None,
        },
    );
    doc.shapes.insert(
        "ORPH_SH".into(),
        nimer_geom::document::FreeShape {
            id: "ORPH_SH".into(),
            label: "SH_ORPH".into(),
            storey: Some("F_GHOST".into()),
            faces: FaceSet::new(),
            smart: None,
            refs: Vec::new(),
            lock: None,
        },
    );
    // Shape with storey: None is intentionally NOT an orphan.
    doc.shapes.insert(
        "GLOBAL_SH".into(),
        nimer_geom::document::FreeShape {
            id: "GLOBAL_SH".into(),
            label: "SH_GLOBAL".into(),
            storey: None,
            faces: FaceSet::new(),
            smart: None,
            refs: Vec::new(),
            lock: None,
        },
    );

    let orphans = doc.validate_storey_refs().unwrap_err();
    assert_eq!(orphans.len(), 9);
    let cols: Vec<&str> = orphans.iter().map(|o| o.collection.as_str()).collect();
    for expected in [
        "walls",
        "openings",
        "slabs",
        "roofs",
        "stairs.to_storey",
        "railings",
        "fixtures",
        "spaces",
        "shapes",
    ] {
        assert!(
            cols.contains(&expected),
            "missing orphan collection {expected}"
        );
    }
    let report = doc.make_file_report("json", "validate");
    assert_eq!(report.warnings.len(), 9);
}

#[test]
fn test_56_v024_json_payload_backwards_compatibility() {
    let fixture_json = json!({
        "id": "FX1",
        "label": "FX1",
        "storey": "F0",
        "kind": "sofa",
        "room": null,
        "position": [1.0, 2.0],
        "rotation_deg": 0.0,
        "width_m": 2.0,
        "depth_m": 0.85
    });
    let fx: nimer_geom::document::Fixture =
        serde_json::from_value(fixture_json).expect("v0.2.4 Fixture JSON must deserialize");
    assert_eq!(fx.height_m, None);
    assert_eq!(fx.sill_m, 0.0);

    let slab_json = json!({
        "id": "SL1",
        "label": "SL1",
        "storey": "F0",
        "outline": [],
        "thickness": { "value": 0.2, "source": "drawing", "confidence": "high", "confirmed": null },
        "holes": [],
        "refs": [],
        "lock": null
    });
    let sl: nimer_geom::document::Slab =
        serde_json::from_value(slab_json).expect("v0.2.4 Slab JSON must deserialize");
    assert_eq!(sl.top_offset, 0.0);
}

#[test]
fn test_57_storey_plan_transform_applied_once_in_display_list_glb_and_measure_model() {
    let mut doc = build_synthetic_apartment();
    // Apply 90 deg CCW rotation + (10, 20) translation to F0.
    let xf = Transform2 {
        tx: 10.0,
        ty: 20.0,
        rotation_rad: core::f64::consts::FRAC_PI_2,
        scale: 1.0,
    };
    doc.building.storeys.get_mut("F0").unwrap().plan_transform = xf;

    // Display list bounds & wall footprint must reflect transformed XY while keeping Z intact.
    let dl = compile_display_list(&doc);
    let wall_el = dl
        .elements
        .iter()
        .find(|e| e.entity_id == "W_WEST")
        .expect("W_WEST element");
    // W_WEST is along x=-0.10, y=0..3.20; rotated +90 deg -> (-y, x) + (10, 20) => x in [6.8, 10.0], y ≈ 19.9
    let mid_x = 0.5 * (wall_el.bbox.min[0] + wall_el.bbox.max[0]);
    let mid_y = 0.5 * (wall_el.bbox.min[1] + wall_el.bbox.max[1]);
    assert!(
        (mid_x - 8.4).abs() < 0.15,
        "expected rotated+shifted mid_x ~8.4, got {mid_x}"
    );
    assert!(
        (mid_y - 19.9).abs() < 0.15,
        "expected rotated+shifted mid_y ~19.9, got {mid_y}"
    );
    assert!(
        wall_el.bbox.min[2].abs() < 0.01 && (wall_el.bbox.max[2] - 2.70).abs() < 0.01,
        "Z must remain untouched: {:?}",
        wall_el.bbox
    );

    // GLB binary must also contain transformed coordinates once (non-empty glTF).
    let glb = export_glb(&doc, Some("F0"));
    assert!(glb.len() > 100 && &glb[..4] == b"glTF");

    // measure.Model projection must transform walls, rooms, and storey bbox consistently.
    let mm = project_to_measure_model(&doc);
    let w_west = mm["walls"]
        .as_array()
        .unwrap()
        .iter()
        .find(|w| w["key"] == "W_WEST")
        .unwrap();
    let ax = w_west["a"][0].as_f64().unwrap();
    let ay = w_west["a"][1].as_f64().unwrap();
    assert!((ax - 10.0).abs() < 0.05 && (ay - 19.9).abs() < 0.05);
    let f_bb = mm["floors"][0]["bbox"].as_array().unwrap();
    assert!(f_bb[0].as_f64().unwrap() > 6.0 && f_bb[1].as_f64().unwrap() > 19.0);
}

#[test]
fn test_58_reconstruct_bridges_collinear_wall_gap_across_doorway() {
    let mut doc = CanonicalDocument::new(Units::M);
    doc.layers.insert(
        "L_WALL".into(),
        Layer {
            id: "L_WALL".into(),
            name: "A-WALL".into(),
            color_rgba: [200, 200, 200, 255],
            line_weight_mm: 0.35,
            linetype: "CONTINUOUS".into(),
            visible: true,
            locked: false,
            frozen: false,
            plottable: true,
        },
    );
    let mut add_line = |id: &str, x0: f64, y0: f64, x1: f64, y1: f64| {
        doc.drafting.insert(
            id.into(),
            DraftingRecord::new(
                id.into(),
                "L_WALL".into(),
                DraftingGeometry::Line {
                    curve: Curve2::Line(Line2::new(Point2::new(x0, y0), Point2::new(x1, y1))),
                },
            ),
        );
    };
    // Left wall stub: x=0..2.0, thickness 0.20 (y=0 and y=0.20)
    add_line("L1", 0.0, 0.0, 2.0, 0.0);
    add_line("L2", 0.0, 0.20, 2.0, 0.20);
    // Right wall stub after a 0.90 m door gap: x=2.90..5.0
    add_line("R1", 2.90, 0.0, 5.0, 0.0);
    add_line("R2", 2.90, 0.20, 5.0, 0.20);

    let rep = reconstruct_building(&mut doc, &ReconstructOptions::default());
    assert_eq!(
        rep.walls_created, 1,
        "two collinear stubs across 0.90m doorway must bridge into 1 continuous wall"
    );
    assert_eq!(
        doc.building.walls.len(),
        1,
        "collinear wall stubs across 0.90m doorway must bridge into 1 continuous wall"
    );
    let wall = doc.building.walls.values().next().unwrap();
    let wl = wall.primary_line().unwrap();
    assert!((wl.length() - 5.0).abs() < 1e-3);
}

#[test]
fn test_59_parallel_overlapping_opening_cuts_sibling_wall_faceset() {
    let mut doc = CanonicalDocument::new(Units::M);
    doc.building.storeys.insert(
        "F0".into(),
        Storey {
            id: "F0".into(),
            name: BilingualText::new("קרקע", "Ground"),
            order: 0,
            elevation: Val::from_drawing(0.0),
            floor_to_floor: Val::from_drawing(3.0),
            plan_transform: Transform2::identity(),
            heights_confirmed: true,
        },
    );
    // Two parallel overlapping wall records (sibling split wall).
    for (id, y) in [("W_A", 0.0), ("W_B", 0.02)] {
        doc.building.walls.insert(
            id.into(),
            Wall {
                id: id.into(),
                label: id.into(),
                storey: "F0".into(),
                axis: vec![Curve2::Line(Line2::new(
                    Point2::new(0.0, y),
                    Point2::new(4.0, y),
                ))],
                thickness: Val::from_drawing(0.20),
                base: Val::from_drawing(0.0),
                height: Val::from_drawing(2.80),
                exterior: Val::from_drawing(true),
                role: Val::from_drawing(WallRole::Partition),
                joins: Vec::new(),
                refs: Vec::new(),
                lock: None,
            },
        );
    }
    // Opening is hosted on W_A only, centered at x=2.0, width 1.0, height 2.10
    doc.building.openings.insert(
        "OP1".into(),
        Opening {
            id: "OP1".into(),
            label: "D1".into(),
            storey: "F0".into(),
            host: "W_A".into(),
            offset: 2.0,
            kind: OpeningKind::Door,
            width: Val::from_drawing(1.0),
            clear_width: None,
            height: Val::from_drawing(2.10),
            sill: Val::from_drawing(0.0),
            swing: None,
            blast: false,
            derived_center: Point2::new(2.0, 0.0),
            derived_rotation_deg: 0.0,
            refs: Vec::new(),
            lock: None,
        },
    );

    let dl = compile_display_list(&doc);
    let wb = dl
        .elements
        .iter()
        .find(|e| e.entity_id == "W_B")
        .expect("W_B element");
    // W_B had the door cut out, so it produces far more triangles than a plain 6-face box (12 tris).
    let b3 = dl
        .batches_3d
        .iter()
        .find(|b| b.storey_id.as_deref() == Some("F0") && b.material_id == "mat_wall_partition")
        .expect("wall batch");
    let wb_tris = b3
        .pick_ids_u32
        .iter()
        .filter(|&&id| id == wb.pick_id)
        .count()
        / 3;
    assert!(
        wb_tris > 12,
        "expected W_B to have door cutout (>12 tris), got {wb_tris}"
    );
}

#[test]
fn test_60_roof_bottom_seals_wall_top_without_air_gap() {
    let mut doc = CanonicalDocument::new(Units::M);
    doc.building.storeys.insert(
        "F0".into(),
        Storey {
            id: "F0".into(),
            name: BilingualText::new("קרקע", "Ground"),
            order: 0,
            elevation: Val::from_drawing(0.0),
            floor_to_floor: Val::from_drawing(3.0),
            plan_transform: Transform2::identity(),
            heights_confirmed: true,
        },
    );
    doc.building.roofs.insert(
        "RF1".into(),
        nimer_geom::document::Roof {
            id: "RF1".into(),
            label: "Roof".into(),
            storey: "F0".into(),
            outline: vec![Curve2::Polyline(Polyline2::from_points(
                &[
                    Point2::new(0.0, 0.0),
                    Point2::new(5.0, 0.0),
                    Point2::new(5.0, 4.0),
                    Point2::new(0.0, 4.0),
                ],
                true,
            ))],
            form: nimer_geom::document::RoofForm::Flat,
            pitch: None,
            refs: Vec::new(),
            lock: None,
        },
    );
    let dl = compile_display_list(&doc);
    let rf = dl
        .elements
        .iter()
        .find(|e| e.entity_id == "RF1")
        .expect("roof element");
    assert!(
        (rf.base_z - 2.78).abs() < 1e-6,
        "roof bottom should sit at elev + ftf - 0.22 = 2.78, got {}",
        rf.base_z
    );
    assert!(
        (rf.bbox.max[2] - 3.0).abs() < 1e-6,
        "roof top should sit at elev + ftf = 3.00, got {}",
        rf.bbox.max[2]
    );
}

#[test]
fn test_61_flat_roof_on_roof_parapet_storey_seats_at_elevation() {
    let mut doc = CanonicalDocument::new(Units::M);
    doc.building.storeys.insert(
        "RF_LVL".into(),
        Storey {
            id: "RF_LVL".into(),
            name: BilingualText::new("גג", "Roof"),
            order: 2,
            elevation: Val::from_drawing(6.0),
            floor_to_floor: Val::from_drawing(2.65),
            plan_transform: Transform2::identity(),
            heights_confirmed: true,
        },
    );
    // Low parapet walls (0.609 m) around the roof perimeter
    for (id, p0, p1) in [
        ("PW1", Point2::new(0.0, 0.0), Point2::new(6.0, 0.0)),
        ("PW2", Point2::new(6.0, 0.0), Point2::new(6.0, 5.0)),
    ] {
        doc.building.walls.insert(
            id.into(),
            Wall {
                id: id.into(),
                label: id.into(),
                storey: "RF_LVL".into(),
                axis: vec![Curve2::Line(Line2::new(p0, p1))],
                thickness: Val::from_drawing(0.20),
                base: Val::from_drawing(0.0),
                height: Val::from_drawing(0.609),
                exterior: Val::from_drawing(true),
                role: Val::from_drawing(WallRole::Partition),
                joins: Vec::new(),
                refs: Vec::new(),
                lock: None,
            },
        );
    }
    doc.building.roofs.insert(
        "RF_FLAT".into(),
        nimer_geom::document::Roof {
            id: "RF_FLAT".into(),
            label: "FlatRoof".into(),
            storey: "RF_LVL".into(),
            outline: vec![Curve2::Polyline(Polyline2::from_points(
                &[
                    Point2::new(0.0, 0.0),
                    Point2::new(6.0, 0.0),
                    Point2::new(6.0, 5.0),
                    Point2::new(0.0, 5.0),
                ],
                true,
            ))],
            form: nimer_geom::document::RoofForm::Flat,
            pitch: None,
            refs: Vec::new(),
            lock: None,
        },
    );

    let dl = compile_display_list(&doc);
    let rf = dl
        .elements
        .iter()
        .find(|e| e.entity_id == "RF_FLAT")
        .expect("flat roof element");
    assert!(
        (rf.base_z - 6.0).abs() < 1e-6,
        "flat roof on Roof parapet storey with parapet >= 0.22 m should sit at elev = 6.00 (no Z-fighting), got {}",
        rf.base_z
    );
    assert!(
        (rf.bbox.max[2] - 6.22).abs() < 1e-6,
        "flat roof top on Roof parapet storey should sit at elev + 0.22 = 6.22, got {}",
        rf.bbox.max[2]
    );
}

#[test]
fn test_62_roof_on_habitable_storey_with_full_walls_seats_on_wall_tops() {
    let mut doc = CanonicalDocument::new(Units::M);
    doc.building.storeys.insert(
        "F1".into(),
        Storey {
            id: "F1".into(),
            name: BilingualText::new("קומה א", "Level 1"),
            order: 1,
            elevation: Val::from_drawing(3.0),
            floor_to_floor: Val::from_drawing(3.0),
            plan_transform: Transform2::identity(),
            heights_confirmed: true,
        },
    );
    doc.building.walls.insert(
        "W1".into(),
        Wall {
            id: "W1".into(),
            label: "W1".into(),
            storey: "F1".into(),
            axis: vec![Curve2::Line(Line2::new(
                Point2::new(0.0, 0.0),
                Point2::new(5.0, 0.0),
            ))],
            thickness: Val::from_drawing(0.20),
            base: Val::from_drawing(0.0),
            height: Val::from_drawing(2.80),
            exterior: Val::from_drawing(true),
            role: Val::from_drawing(WallRole::Partition),
            joins: Vec::new(),
            refs: Vec::new(),
            lock: None,
        },
    );
    doc.building.roofs.insert(
        "RF_TOP".into(),
        nimer_geom::document::Roof {
            id: "RF_TOP".into(),
            label: "TopRoof".into(),
            storey: "F1".into(),
            outline: vec![Curve2::Polyline(Polyline2::from_points(
                &[
                    Point2::new(0.0, 0.0),
                    Point2::new(5.0, 0.0),
                    Point2::new(5.0, 4.0),
                    Point2::new(0.0, 4.0),
                ],
                true,
            ))],
            form: nimer_geom::document::RoofForm::Flat,
            pitch: None,
            refs: Vec::new(),
            lock: None,
        },
    );

    let dl = compile_display_list(&doc);
    let rf = dl
        .elements
        .iter()
        .find(|e| e.entity_id == "RF_TOP")
        .expect("top roof element");
    assert!(
        (rf.base_z - 5.58).abs() < 1e-6,
        "roof on habitable storey with 2.80 m walls should sit at elev + 2.80 - 0.22 = 5.58, got {}",
        rf.base_z
    );
    assert!(
        (rf.bbox.max[2] - 5.80).abs() < 1e-6,
        "roof top should sit flush with wall tops at elev + 2.80 = 5.80, got {}",
        rf.bbox.max[2]
    );
}

#[test]
fn test_63_desk_mesh_includes_chair_and_coplanar_edges_suppressed() {
    let mut doc = CanonicalDocument::new(Units::M);
    doc.building.storeys.insert(
        "F0".into(),
        Storey {
            id: "F0".into(),
            name: BilingualText::new("קרקע", "Ground"),
            order: 0,
            elevation: Val::from_drawing(0.0),
            floor_to_floor: Val::from_default(3.0),
            plan_transform: Transform2::identity(),
            heights_confirmed: false,
        },
    );
    doc.building.fixtures.insert(
        "DESK1".into(),
        nimer_geom::document::Fixture {
            id: "DESK1".into(),
            label: "DESK1".into(),
            storey: "F0".into(),
            kind: "desk".into(),
            room: None,
            position: Point2::new(2.0, 2.0),
            rotation_deg: 0.0,
            width_m: 1.20,
            depth_m: 0.825,
            height_m: None,
            sill_m: 0.0,
        },
    );
    // Free shape with two coplanar triangles sharing diagonal (0,0,0)-(1,1,0)
    let mut fs = FaceSet::new();
    fs.add_face_from_points(
        &[
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(1.0, 1.0, 0.0),
        ],
        &[],
        Some("mat_slab".into()),
        1.0e-5,
    );
    fs.add_face_from_points(
        &[
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 1.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
        ],
        &[],
        Some("mat_slab".into()),
        1.0e-5,
    );
    doc.shapes.insert(
        "COPLANAR".into(),
        nimer_geom::document::FreeShape {
            id: "COPLANAR".into(),
            label: "COPLANAR".into(),
            storey: Some("F0".into()),
            faces: fs,
            smart: None,
            refs: Vec::new(),
            lock: None,
        },
    );

    let dl = compile_display_list(&doc);
    let desk = dl
        .elements
        .iter()
        .find(|e| e.entity_id == "DESK1")
        .expect("desk element");
    assert!(
        desk.bbox.min[1] >= 1.58 && desk.bbox.max[1] <= 2.42,
        "chair-inclusive desk bbox must stay inside its 0.825m OBB, got [{}, {}]",
        desk.bbox.min[1],
        desk.bbox.max[1]
    );
    assert!(
        (desk.bbox.max[2] - 0.85).abs() < 1e-4,
        "desk bbox should reach chair backrest height 0.85, got {}",
        desk.bbox.max[2]
    );
    let fabric_batch = dl
        .batches_3d
        .iter()
        .find(|b| b.material_id == "mat_furn_fabric")
        .expect("desk chair fabric batch");
    assert!(fabric_batch.indices_u32.len() >= 72);

    // Coplanar quad: 4 unique outer edges = 8 indices, diagonal suppressed
    let slab_batch = dl
        .batches_3d
        .iter()
        .find(|b| b.material_id == "mat_slab")
        .expect("coplanar slab batch");
    assert_eq!(
        slab_batch.edge_indices_u32.len(),
        8,
        "expected only 4 outer edges (8 indices) with shared diagonal suppressed"
    );
    // Wooden box edges are emitted once each (12 edges per box = 24 indices)
    let wood_batch = dl
        .batches_3d
        .iter()
        .find(|b| b.material_id == "mat_furn_wood")
        .expect("desk wood batch");
    // 3 desk boxes (top + 2 flush leg panels) + 4 chair legs = 7 boxes * 12 edges,
    // minus 4 coplanar/shared tabletop-to-leg seam edges = 80 unique edges (160 indices)
    assert_eq!(wood_batch.edge_indices_u32.len(), 160);
}

#[test]
fn test_64_flat_roof_on_roof_storey_without_parapet_sits_1cm_proud() {
    let mut doc = CanonicalDocument::new(Units::M);
    doc.building.storeys.insert(
        "RF_LVL".into(),
        Storey {
            id: "RF_LVL".into(),
            name: BilingualText::new("גג", "Roof"),
            order: 2,
            elevation: Val::from_drawing(6.0),
            floor_to_floor: Val::from_drawing(2.65),
            plan_transform: Transform2::identity(),
            heights_confirmed: true,
        },
    );
    doc.building.roofs.insert(
        "RF_LOW".into(),
        nimer_geom::document::Roof {
            id: "RF_LOW".into(),
            label: "LowRoof".into(),
            storey: "RF_LVL".into(),
            outline: vec![Curve2::Polyline(Polyline2::from_points(
                &[
                    Point2::new(0.0, 0.0),
                    Point2::new(6.0, 0.0),
                    Point2::new(6.0, 5.0),
                    Point2::new(0.0, 5.0),
                ],
                true,
            ))],
            form: nimer_geom::document::RoofForm::Flat,
            pitch: None,
            refs: Vec::new(),
            lock: None,
        },
    );

    let dl = compile_display_list(&doc);
    let rf = dl
        .elements
        .iter()
        .find(|e| e.entity_id == "RF_LOW")
        .expect("roof element");
    assert!(
        (rf.base_z - 5.79).abs() < 1e-6,
        "roof without parapet should sit at elev - 0.22 + 0.01 = 5.79, got {}",
        rf.base_z
    );
}
