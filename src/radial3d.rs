//! Weiler Radial-Edge 3D Modeller, Smart Analytic Provenance, Push/Pull with
//! Push-Through Hole Cutting & Coplanar Merge, Follow-Me Sweep, BSP Solid
//! Booleans, and Section Plane Slicer.
//!
//! Unlike half-edge meshes (restricted to <= 2 faces per edge), `FaceSet`
//! stores full radial face-use lists around every edge so free-form non-manifold
//! architectural sketches (1, 2, 3, or N faces meeting at an edge, open sheets,
//! internal partitions sharing a floor edge) are first-class citizens.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::kernel2d::{offset_polyline, Polyline2};
use crate::math::{
    d_atan2, d_cos, d_sin, normalize_zero, orient2d_raw, point_in_polygon, polygon_signed_area,
    BBox3, Plane3, Point2, Point3, Vec3,
};

pub type VertexId = u32;
pub type EdgeId = u32;
pub type FaceId = u32;

/// One face's incidence on a radial edge, ordered angularly around the edge axis `(v1 -> v2)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RadialFaceUse {
    pub face_id: FaceId,
    /// `true` if the face loop traverses `v1 -> v2`, `false` if `v2 -> v1`.
    pub forward: bool,
    /// Dihedral angle `[0, 2*PI)` around the edge axis relative to an arbitrary deterministic reference plane.
    pub radial_angle: f64,
    /// True if this incidence belongs to an inner hole loop rather than the outer boundary.
    pub is_hole: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RadialEdge {
    pub id: EdgeId,
    pub v1: VertexId,
    pub v2: VertexId,
    pub soft: bool,
    pub smooth: bool,
    /// 0, 1, 2, 3, or N faces incident on this edge, radially sorted!
    pub uses: Vec<RadialFaceUse>,
}

/// Per-face planar UV texture projection basis (`DESIGN.md` §6: stored per face so push/pull never smears textures).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UvProjection {
    pub origin: Point3,
    pub u_axis: Vec3,
    pub v_axis: Vec3,
    pub scale_u: f64,
    pub scale_v: f64,
}

impl UvProjection {
    pub fn from_plane(plane: &Plane3, anchor: Point3) -> Self {
        let (origin, u_axis, v_axis) = plane.orthonormal_basis(anchor);
        Self {
            origin,
            u_axis,
            v_axis,
            scale_u: 1.0,
            scale_v: 1.0,
        }
    }

    pub fn project_uv(&self, p: Point3) -> [f32; 2] {
        let d = p - self.origin;
        [
            (d.dot(self.u_axis) * self.scale_u) as f32,
            (d.dot(self.v_axis) * self.scale_v) as f32,
        ]
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanarFace {
    pub id: FaceId,
    pub outer_loop: Vec<VertexId>,
    pub holes: Vec<Vec<VertexId>>,
    pub plane: Plane3,
    pub front_material: Option<String>,
    pub back_material: Option<String>,
    pub uv_projection: UvProjection,
    pub provenance_tag: Option<String>,
}

/// Analytic provenance stored alongside facets (`DESIGN.md` §§4, 6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SmartRecipe {
    Box {
        origin: Point3,
        width: f64,
        depth: f64,
        height: f64,
    },
    Cylinder {
        base_center: Point3,
        radius: f64,
        height: f64,
        segments: u32,
    },
    ArcExtrusion {
        center: Point3,
        radius: f64,
        start_angle: f64,
        end_angle: f64,
        height: f64,
    },
    PolygonExtrusion {
        profile_xy: Vec<Point2>,
        base_z: f64,
        height: f64,
    },
    Sweep {
        profile_2d: Vec<Point2>,
        path_3d: Vec<Point3>,
    },
}

/// Serde helper for `BTreeMap<u32, V>` that also accepts stringified integer keys (`"1"`).
/// Needed because `serde`'s internally-tagged enum buffering (`Op::UpsertShape` / `Op::RemoveShape`)
/// hands JSON object keys to `BTreeMap`'s key deserializer via `visit_str` instead of a map-key
/// deserializer (`serde-rs/serde#1183`).
mod u32_btree_map {
    use core::fmt;
    use std::collections::BTreeMap;

    use serde::de::{self, Deserializer, MapAccess, Visitor};
    use serde::ser::Serializer;
    use serde::{Deserialize, Serialize};

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    struct U32Key(u32);

    impl<'de> Deserialize<'de> for U32Key {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct U32KeyVisitor;

            impl Visitor<'_> for U32KeyVisitor {
                type Value = U32Key;

                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a u32 integer or decimal u32 string key")
                }

                fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                    u32::try_from(v).map(U32Key).map_err(E::custom)
                }

                fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                    u32::try_from(v).map(U32Key).map_err(E::custom)
                }

                fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                    v.parse::<u32>().map(U32Key).map_err(E::custom)
                }
            }

            deserializer.deserialize_any(U32KeyVisitor)
        }
    }

    pub fn serialize<S: Serializer, V: Serialize>(
        map: &BTreeMap<u32, V>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        map.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>, V: Deserialize<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<u32, V>, D::Error> {
        struct MapVisitor<V>(core::marker::PhantomData<V>);

        impl<'de, V: Deserialize<'de>> Visitor<'de> for MapVisitor<V> {
            type Value = BTreeMap<u32, V>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map with u32 keys (numeric or decimal string)")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
                let mut out = BTreeMap::new();
                while let Some((k, v)) = access.next_entry::<U32Key, V>()? {
                    out.insert(k.0, v);
                }
                Ok(out)
            }
        }

        deserializer.deserialize_map(MapVisitor(core::marker::PhantomData))
    }
}

/// Weiler Radial-Edge 3D `FaceSet` supporting non-manifold edges, faces with holes,
/// per-face UV projections, and analytic provenance.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FaceSet {
    #[serde(with = "u32_btree_map")]
    pub vertices: BTreeMap<VertexId, Point3>,
    #[serde(with = "u32_btree_map")]
    pub edges: BTreeMap<EdgeId, RadialEdge>,
    #[serde(with = "u32_btree_map")]
    pub faces: BTreeMap<FaceId, PlanarFace>,
    next_vertex_id: VertexId,
    next_edge_id: EdgeId,
    next_face_id: FaceId,
}

impl FaceSet {
    pub fn new() -> Self {
        Self {
            vertices: BTreeMap::new(),
            edges: BTreeMap::new(),
            faces: BTreeMap::new(),
            next_vertex_id: 1,
            next_edge_id: 1,
            next_face_id: 1,
        }
    }

    /// Interns a vertex within `tol` or creates a new `VertexId`.
    pub fn intern_vertex(&mut self, pt: Point3, tol: f64) -> VertexId {
        let p = pt.normalized();
        let tol_sq = tol * tol;
        for (&vid, &existing) in &self.vertices {
            if existing.distance_sq(p) <= tol_sq {
                return vid;
            }
        }
        let id = self
            .next_vertex_id
            .max(self.vertices.keys().next_back().copied().unwrap_or(0) + 1);
        self.next_vertex_id = id + 1;
        self.vertices.insert(id, p);
        id
    }

    /// Adds a planar face from 3D outer points and optional 3D hole loops, rebuilding radial edges.
    pub fn add_face_from_points(
        &mut self,
        outer: &[Point3],
        holes: &[Vec<Point3>],
        material: Option<String>,
        tol: f64,
    ) -> Option<FaceId> {
        if outer.len() < 3 {
            return None;
        }
        let plane = Plane3::from_polygon(outer)?;
        let outer_ids: Vec<VertexId> = outer.iter().map(|&p| self.intern_vertex(p, tol)).collect();
        let mut clean_outer = dedup_cycle(&outer_ids);
        if clean_outer.len() < 3 {
            return None;
        }
        // Ensure outer loop normal aligns with computed plane normal
        let pts: Vec<Point3> = clean_outer.iter().map(|id| self.vertices[id]).collect();
        if let Some(check_p) = Plane3::from_polygon(&pts) {
            if check_p.normal.dot(plane.normal) < 0.0 {
                clean_outer.reverse();
            }
        }
        let mut hole_ids = Vec::new();
        for h in holes {
            let h_vids: Vec<VertexId> = h.iter().map(|&p| self.intern_vertex(p, tol)).collect();
            let clean_h = dedup_cycle(&h_vids);
            if clean_h.len() >= 3 {
                hole_ids.push(clean_h);
            }
        }

        let fid = self.alloc_face_id();
        let anchor = self.vertices[&clean_outer[0]];
        let uv = UvProjection::from_plane(&plane, anchor);
        self.faces.insert(
            fid,
            PlanarFace {
                id: fid,
                outer_loop: clean_outer,
                holes: hole_ids,
                plane,
                front_material: material,
                back_material: None,
                uv_projection: uv,
                provenance_tag: None,
            },
        );
        self.rebuild_radial_topology();
        Some(fid)
    }

    fn alloc_face_id(&mut self) -> FaceId {
        let id = self
            .next_face_id
            .max(self.faces.keys().next_back().copied().unwrap_or(0) + 1);
        self.next_face_id = id + 1;
        id
    }

    /// Recomputes the complete Weiler Radial-Edge incidence structure across all faces.
    /// Preserves existing edge `soft`/`smooth` attributes for unchanged `(v1, v2)` pairs.
    pub fn rebuild_radial_topology(&mut self) {
        let mut prev_flags: BTreeMap<(VertexId, VertexId), (EdgeId, bool, bool)> = BTreeMap::new();
        for (&eid, edge) in &self.edges {
            let key = canonical_pair(edge.v1, edge.v2);
            prev_flags.insert(key, (eid, edge.soft, edge.smooth));
        }

        let mut edge_uses: EdgeUseAccum = BTreeMap::new();
        for (&fid, face) in &self.faces {
            record_loop_edges(&face.outer_loop, fid, false, &mut edge_uses);
            for hole in &face.holes {
                record_loop_edges(hole, fid, true, &mut edge_uses);
            }
        }

        let mut new_edges = BTreeMap::new();
        for (pair, raw_uses) in edge_uses {
            let (v1, v2) = pair;
            let (eid, soft, smooth) = prev_flags.get(&pair).copied().unwrap_or_else(|| {
                let id = self.next_edge_id;
                self.next_edge_id += 1;
                (id, false, false)
            });

            let p1 = self
                .vertices
                .get(&v1)
                .copied()
                .unwrap_or(Point3::new(0.0, 0.0, 0.0));
            let p2 = self
                .vertices
                .get(&v2)
                .copied()
                .unwrap_or(Point3::new(1.0, 0.0, 0.0));
            let axis = (p2 - p1).normalized().unwrap_or(Vec3::new(1.0, 0.0, 0.0));
            let ref_up = if axis.z.abs() < 0.9 {
                Vec3::new(0.0, 0.0, 1.0)
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            };
            let basis_x = ref_up
                .cross(axis)
                .normalized()
                .unwrap_or(Vec3::new(0.0, 1.0, 0.0));
            let basis_y = axis
                .cross(basis_x)
                .normalized()
                .unwrap_or(Vec3::new(0.0, 0.0, 1.0));

            let mut uses: Vec<RadialFaceUse> = raw_uses
                .into_iter()
                .map(|(fid, forward, is_hole)| {
                    let radial_angle = if let Some(face) = self.faces.get(&fid) {
                        // Inward vector inside face plane perpendicular to edge
                        let edge_dir = if forward { axis } else { axis.scale(-1.0) };
                        let inward = face
                            .plane
                            .normal
                            .cross(edge_dir)
                            .normalized()
                            .unwrap_or(basis_x);
                        let mut a = d_atan2(inward.dot(basis_y), inward.dot(basis_x));
                        if a < 0.0 {
                            a += core::f64::consts::TAU;
                        }
                        normalize_zero(a)
                    } else {
                        0.0
                    };
                    RadialFaceUse {
                        face_id: fid,
                        forward,
                        radial_angle,
                        is_hole,
                    }
                })
                .collect();

            uses.sort_by(|a, b| {
                a.radial_angle
                    .partial_cmp(&b.radial_angle)
                    .unwrap_or(core::cmp::Ordering::Equal)
                    .then_with(|| a.face_id.cmp(&b.face_id))
            });

            new_edges.insert(
                eid,
                RadialEdge {
                    id: eid,
                    v1,
                    v2,
                    soft,
                    smooth,
                    uses,
                },
            );
        }

        // Remove orphaned vertices
        let mut active_verts = BTreeSet::new();
        for face in self.faces.values() {
            active_verts.extend(face.outer_loop.iter().copied());
            for h in &face.holes {
                active_verts.extend(h.iter().copied());
            }
        }
        self.vertices.retain(|vid, _| active_verts.contains(vid));
        self.edges = new_edges;
    }

    /// Returns edges whose incident face count equals `valence` (e.g. `1` = open border,
    /// `2` = manifold, `>= 3` = non-manifold T-junction / fin).
    pub fn edges_with_valence(&self, valence: usize) -> Vec<EdgeId> {
        self.edges
            .values()
            .filter(|e| e.uses.len() == valence)
            .map(|e| e.id)
            .collect()
    }

    /// True if every edge has strictly 2 opposing face uses (closed 2-manifold solid).
    pub fn is_closed_manifold(&self) -> bool {
        !self.faces.is_empty() && self.edges.values().all(|e| e.uses.len() == 2)
    }

    pub fn bbox(&self) -> BBox3 {
        let mut b = BBox3::empty();
        for &p in self.vertices.values() {
            b.include_point(p);
        }
        b.finalize_or_zero()
    }

    // -----------------------------------------------------------------------
    // Analytic Primitive Builders (with SmartRecipe)
    // -----------------------------------------------------------------------

    pub fn make_box(
        origin: Point3,
        width: f64,
        depth: f64,
        height: f64,
        material: Option<String>,
    ) -> (Self, SmartRecipe) {
        let x0 = origin.x;
        let y0 = origin.y;
        let z0 = origin.z;
        let x1 = x0 + width;
        let y1 = y0 + depth;
        let z1 = z0 + height;

        let p000 = Point3::new(x0, y0, z0);
        let p100 = Point3::new(x1, y0, z0);
        let p110 = Point3::new(x1, y1, z0);
        let p010 = Point3::new(x0, y1, z0);
        let p001 = Point3::new(x0, y0, z1);
        let p101 = Point3::new(x1, y0, z1);
        let p111 = Point3::new(x1, y1, z1);
        let p011 = Point3::new(x0, y1, z1);

        let mut fs = Self::new();
        let tol = 1.0e-6;
        // Outward-pointing CCW faces
        fs.add_face_from_points(&[p000, p010, p110, p100], &[], material.clone(), tol); // bottom (-Z)
        fs.add_face_from_points(&[p001, p101, p111, p011], &[], material.clone(), tol); // top (+Z)
        fs.add_face_from_points(&[p000, p100, p101, p001], &[], material.clone(), tol); // front (-Y)
        fs.add_face_from_points(&[p100, p110, p111, p101], &[], material.clone(), tol); // right (+X)
        fs.add_face_from_points(&[p110, p010, p011, p111], &[], material.clone(), tol); // back (+Y)
        fs.add_face_from_points(&[p010, p000, p001, p011], &[], material, tol); // left (-X)

        (
            fs,
            SmartRecipe::Box {
                origin: origin.normalized(),
                width,
                depth,
                height,
            },
        )
    }

    pub fn make_cylinder(
        base_center: Point3,
        radius: f64,
        height: f64,
        segments: u32,
        material: Option<String>,
    ) -> (Self, SmartRecipe) {
        let n = segments.clamp(8, 128) as usize;
        let mut bottom = Vec::with_capacity(n);
        let mut top = Vec::with_capacity(n);
        for i in 0..n {
            let a = (i as f64) * core::f64::consts::TAU / (n as f64);
            let x = base_center.x + radius * d_cos(a);
            let y = base_center.y + radius * d_sin(a);
            bottom.push(Point3::new(x, y, base_center.z));
            top.push(Point3::new(x, y, base_center.z + height));
        }

        let mut fs = Self::new();
        let tol = 1.0e-6;
        let mut bot_rev = bottom.clone();
        bot_rev.reverse();
        fs.add_face_from_points(&bot_rev, &[], material.clone(), tol);
        fs.add_face_from_points(&top, &[], material.clone(), tol);
        for i in 0..n {
            let j = (i + 1) % n;
            fs.add_face_from_points(
                &[bottom[i], bottom[j], top[j], top[i]],
                &[],
                material.clone(),
                tol,
            );
        }
        // Mark vertical cylinder seam edges as soft & smooth!
        for edge in fs.edges.values_mut() {
            let p1 = fs.vertices[&edge.v1];
            let p2 = fs.vertices[&edge.v2];
            if (p1.x - p2.x).abs() <= 1.0e-6 && (p1.y - p2.y).abs() <= 1.0e-6 {
                edge.soft = true;
                edge.smooth = true;
            }
        }
        (
            fs,
            SmartRecipe::Cylinder {
                base_center: base_center.normalized(),
                radius,
                height,
                segments: n as u32,
            },
        )
    }

    pub fn make_extruded_polygon(
        profile_xy: &[Point2],
        holes_xy: &[Vec<Point2>],
        base_z: f64,
        height: f64,
        material: Option<String>,
    ) -> Option<(Self, SmartRecipe)> {
        if profile_xy.len() < 3 || height.abs() <= 1.0e-9 {
            return None;
        }
        let mut outer = profile_xy.to_vec();
        if polygon_signed_area(&outer) < 0.0 {
            outer.reverse();
        }
        let (z_lo, z_hi) = if height >= 0.0 {
            (base_z, base_z + height)
        } else {
            (base_z + height, base_z)
        };

        let bot_pts: Vec<Point3> = outer.iter().map(|p| Point3::new(p.x, p.y, z_lo)).collect();
        let top_pts: Vec<Point3> = outer.iter().map(|p| Point3::new(p.x, p.y, z_hi)).collect();

        let bot_holes: Vec<Vec<Point3>> = holes_xy
            .iter()
            .map(|h| h.iter().map(|p| Point3::new(p.x, p.y, z_lo)).collect())
            .collect();
        let top_holes: Vec<Vec<Point3>> = holes_xy
            .iter()
            .map(|h| h.iter().map(|p| Point3::new(p.x, p.y, z_hi)).collect())
            .collect();

        let mut fs = Self::new();
        let tol = 1.0e-6;
        let mut bot_rev = bot_pts.clone();
        bot_rev.reverse();
        fs.add_face_from_points(&bot_rev, &bot_holes, material.clone(), tol);
        fs.add_face_from_points(&top_pts, &top_holes, material.clone(), tol);

        for i in 0..outer.len() {
            let j = (i + 1) % outer.len();
            fs.add_face_from_points(
                &[bot_pts[i], bot_pts[j], top_pts[j], top_pts[i]],
                &[],
                material.clone(),
                tol,
            );
        }
        for hole in holes_xy {
            let mut h = hole.clone();
            if polygon_signed_area(&h) < 0.0 {
                h.reverse();
            }
            for i in 0..h.len() {
                let j = (i + 1) % h.len();
                let b_i = Point3::new(h[i].x, h[i].y, z_lo);
                let b_j = Point3::new(h[j].x, h[j].y, z_lo);
                let t_i = Point3::new(h[i].x, h[i].y, z_hi);
                let t_j = Point3::new(h[j].x, h[j].y, z_hi);
                // Hole walls point inward into the hole void
                fs.add_face_from_points(&[b_j, b_i, t_i, t_j], &[], material.clone(), tol);
            }
        }

        Some((
            fs,
            SmartRecipe::PolygonExtrusion {
                profile_xy: outer,
                base_z,
                height,
            },
        ))
    }

    // -----------------------------------------------------------------------
    // Free-Form 3D Modelling Operations
    // -----------------------------------------------------------------------

    /// Draws a closed 3D polygon loop onto an existing planar face `host_face_id`:
    /// adds the loop as an inner hole of `host_face_id` AND inserts a new coplanar
    /// inner `PlanarFace` filling that hole (ready for `push_pull`, material assignment,
    /// or deletion!).
    pub fn draw_on_face(
        &mut self,
        host_face_id: FaceId,
        loop_3d: &[Point3],
        tol: f64,
    ) -> Result<FaceId, String> {
        if loop_3d.len() < 3 {
            return Err("draw_on_face requires at least 3 vertices".into());
        }
        let host = self
            .faces
            .get(&host_face_id)
            .cloned()
            .ok_or_else(|| format!("Face {host_face_id} not found"))?;

        // Project points onto host plane and verify enclosure inside host outer loop
        let projected: Vec<Point3> = loop_3d
            .iter()
            .map(|&p| host.plane.project_point(p))
            .collect();
        let (origin, u, v) = host
            .plane
            .orthonormal_basis(self.vertices[&host.outer_loop[0]]);
        let to_2d = |p: Point3| -> Point2 {
            let d = p - origin;
            Point2::new(d.dot(u), d.dot(v))
        };
        let host_outer_2d: Vec<Point2> = host
            .outer_loop
            .iter()
            .map(|id| to_2d(self.vertices[id]))
            .collect();
        let sub_2d: Vec<Point2> = projected.iter().map(|&p| to_2d(p)).collect();
        if !sub_2d.iter().all(|&q| point_in_polygon(q, &host_outer_2d)) {
            return Err("Drawn profile lies outside host face boundary".into());
        }

        // Order loop CCW in host plane basis so its normal matches host.plane.normal
        let mut ordered_3d = projected;
        if polygon_signed_area(&sub_2d) < 0.0 {
            ordered_3d.reverse();
        }
        let sub_vids: Vec<VertexId> = ordered_3d
            .iter()
            .map(|&p| self.intern_vertex(p, tol))
            .collect();

        // Add hole to host face
        if let Some(hface) = self.faces.get_mut(&host_face_id) {
            let mut hole_loop = sub_vids.clone();
            hole_loop.reverse(); // Holes wind opposite to outer loop
            hface.holes.push(hole_loop);
        }

        // Create inner sub-face sharing the exact hole vertices and host UV projection
        let new_fid = self.alloc_face_id();
        self.faces.insert(
            new_fid,
            PlanarFace {
                id: new_fid,
                outer_loop: sub_vids,
                holes: Vec::new(),
                plane: host.plane,
                front_material: host.front_material.clone(),
                back_material: host.back_material.clone(),
                uv_projection: host.uv_projection,
                provenance_tag: host.provenance_tag,
            },
        );
        self.rebuild_radial_topology();
        Ok(new_fid)
    }

    /// SketchUp-style Push/Pull on `face_id` by `distance` along its outward normal:
    /// - Extrudes or intrudes side walls,
    /// - **Push-through hole cutting**: when an inner face is pushed inward (`distance < 0`)
    ///   all the way to an opposite parallel face (`-plane.normal`), cuts a clean through-hole
    ///   opening connecting both faces and deletes the pushed cap!
    /// - **Coplanar merge**: merges adjacent coplanar faces with matching materials!
    pub fn push_pull(
        &mut self,
        face_id: FaceId,
        distance: f64,
        tol: f64,
    ) -> Result<PushPullOutcome, String> {
        if distance.abs() <= tol * 0.1 {
            return Ok(PushPullOutcome {
                pushed_face: Some(face_id),
                cut_through_hole_on: None,
                merged_faces: Vec::new(),
            });
        }
        let face = self
            .faces
            .get(&face_id)
            .cloned()
            .ok_or_else(|| format!("Face {face_id} not found"))?;
        let normal = face.plane.normal;
        let shift = normal.scale(distance);
        let src_pts: Vec<Point3> = face.outer_loop.iter().map(|id| self.vertices[id]).collect();
        let dst_pts: Vec<Point3> = src_pts.iter().map(|&p| (p + shift).normalized()).collect();

        // Check if `face_id` is embedded inside a coplanar surrounding face (i.e. drawn on a face!)
        let host_has_hole = self.faces.values().any(|other| {
            other.id != face_id
                && other.plane.normal.dot(normal) > 0.999
                && other
                    .holes
                    .iter()
                    .any(|h| same_vertex_set(h, &face.outer_loop))
        });

        // Check if destination loop lands directly on an opposite parallel face (`normal_opp ≈ -normal`)
        let target_opposite_face =
            self.find_enclosing_opposite_face(face_id, &dst_pts, normal, tol);

        // Case 1: Embedded sub-face pushed inward all the way to the opposite face -> THROUGH-HOLE!
        if distance < 0.0 {
            if let Some(opp_id) = target_opposite_face {
                if host_has_hole {
                    // Remove pushed cap face
                    self.faces.remove(&face_id);
                    // Project dst_pts onto opposite face plane and add as a hole on `opp_id`
                    let opp_plane = self.faces[&opp_id].plane;
                    let opp_mat = self.faces[&opp_id].front_material.clone();
                    let proj_dst: Vec<Point3> = dst_pts
                        .iter()
                        .map(|&p| opp_plane.project_point(p))
                        .collect();
                    let dst_vids: Vec<VertexId> = proj_dst
                        .iter()
                        .map(|&p| self.intern_vertex(p, tol))
                        .collect();

                    // Ensure hole loop winds CW relative to opp_plane.normal
                    let (orig, u, v) = opp_plane.orthonormal_basis(proj_dst[0]);
                    let dst_2d: Vec<Point2> = proj_dst
                        .iter()
                        .map(|&p| {
                            let d = p - orig;
                            Point2::new(d.dot(u), d.dot(v))
                        })
                        .collect();
                    let mut opp_hole = dst_vids.clone();
                    if polygon_signed_area(&dst_2d) > 0.0 {
                        opp_hole.reverse();
                    }
                    if let Some(opp_face) = self.faces.get_mut(&opp_id) {
                        opp_face.holes.push(opp_hole);
                    }

                    // Stitch tunnel side faces pointing into the hole void
                    let n = src_pts.len();
                    for i in 0..n {
                        let j = (i + 1) % n;
                        // Since distance < 0, src_pts -> proj_dst goes along -normal;
                        // inward void normal points toward the hole center: `[src[j], src[i], dst[i], dst[j]]`
                        self.add_face_from_points(
                            &[src_pts[j], src_pts[i], proj_dst[i], proj_dst[j]],
                            &[],
                            face.front_material.clone().or_else(|| opp_mat.clone()),
                            tol,
                        );
                    }
                    self.rebuild_radial_topology();
                    return Ok(PushPullOutcome {
                        pushed_face: None,
                        cut_through_hole_on: Some(opp_id),
                        merged_faces: Vec::new(),
                    });
                }
            }
        }

        // Case 2: Embedded sub-face or standalone open face -> keep original perimeter anchored,
        // move cap to `dst_pts`, and create side walls!
        // Case 3: Full face of a closed prism whose side faces are perpendicular to `normal`
        // and share vertices ONLY with `face_id` -> we can translate those vertices if none are shared
        // by a coplanar neighbor, OR extrude cleanly and merge coplanar side walls!
        let shares_coplanar_neighbor = self.faces.values().any(|other| {
            other.id != face_id
                && (other.plane.normal.dot(normal)).abs() > 0.999
                && other
                    .outer_loop
                    .iter()
                    .chain(other.holes.iter().flatten())
                    .any(|v| face.outer_loop.contains(v))
        });

        let has_other_faces = self.faces.len() > 1;
        if !shares_coplanar_neighbor && has_other_faces {
            // Check if all incident faces on `face.outer_loop` are perpendicular side walls
            let all_perp_sides = self.faces.values().all(|other| {
                if other.id == face_id {
                    return true;
                }
                let touches = other.outer_loop.iter().any(|v| face.outer_loop.contains(v));
                !touches || other.plane.normal.dot(normal).abs() <= 1.0e-3
            });

            if all_perp_sides {
                // Move vertices of `face_id` directly along normal and update plane!
                let unique_vids: BTreeSet<VertexId> = face
                    .outer_loop
                    .iter()
                    .copied()
                    .chain(face.holes.iter().flatten().copied())
                    .collect();
                for vid in unique_vids {
                    if let Some(pt) = self.vertices.get_mut(&vid) {
                        *pt = (*pt + shift).normalized();
                    }
                }
                // Recompute planes of modified faces
                let fids: Vec<FaceId> = self.faces.keys().copied().collect();
                for fid in fids {
                    let pts: Vec<Point3> = self.faces[&fid]
                        .outer_loop
                        .iter()
                        .map(|v| self.vertices[v])
                        .collect();
                    if let Some(pl) = Plane3::from_polygon(&pts) {
                        if let Some(f) = self.faces.get_mut(&fid) {
                            f.plane = pl;
                        }
                    }
                }
                self.rebuild_radial_topology();
                let merged = self.merge_coplanar_faces(tol);
                return Ok(PushPullOutcome {
                    pushed_face: Some(face_id),
                    cut_through_hole_on: None,
                    merged_faces: merged,
                });
            }
        }

        // General extrusion/intrusion from embedded or standalone face:
        // Move `face_id` cap to `dst_pts`, if standalone open face also leave a back cap!
        let was_standalone = self.faces.len() == 1;
        let dst_vids: Vec<VertexId> = dst_pts
            .iter()
            .map(|&p| self.intern_vertex(p, tol))
            .collect();
        let new_plane = Plane3::from_polygon(&dst_pts).unwrap_or(face.plane);
        if let Some(f) = self.faces.get_mut(&face_id) {
            f.outer_loop = dst_vids.clone();
            f.plane = new_plane;
        }
        if was_standalone {
            let mut back_pts = src_pts.clone();
            if distance > 0.0 {
                back_pts.reverse();
            }
            self.add_face_from_points(&back_pts, &[], face.front_material.clone(), tol);
        }

        let n = src_pts.len();
        for i in 0..n {
            let j = (i + 1) % n;
            let quad = if distance > 0.0 {
                [src_pts[i], src_pts[j], dst_pts[j], dst_pts[i]]
            } else {
                [src_pts[j], src_pts[i], dst_pts[i], dst_pts[j]]
            };
            self.add_face_from_points(&quad, &[], face.front_material.clone(), tol);
        }
        self.rebuild_radial_topology();
        let merged = self.merge_coplanar_faces(tol);
        Ok(PushPullOutcome {
            pushed_face: Some(face_id),
            cut_through_hole_on: None,
            merged_faces: merged,
        })
    }

    fn find_enclosing_opposite_face(
        &self,
        pushed_id: FaceId,
        dst_pts: &[Point3],
        normal: Vec3,
        tol: f64,
    ) -> Option<FaceId> {
        for (&fid, other) in &self.faces {
            if fid == pushed_id {
                continue;
            }
            // Opposite parallel normal
            if other.plane.normal.dot(normal) > -0.999 {
                continue;
            }
            // All destination points lie on `other.plane` within `tol`
            if !dst_pts
                .iter()
                .all(|&p| other.plane.signed_distance(p).abs() <= tol * 2.0)
            {
                continue;
            }
            let (orig, u, v) = other
                .plane
                .orthonormal_basis(self.vertices[&other.outer_loop[0]]);
            let outer_2d: Vec<Point2> = other
                .outer_loop
                .iter()
                .map(|id| {
                    let d = self.vertices[id] - orig;
                    Point2::new(d.dot(u), d.dot(v))
                })
                .collect();
            let inside = dst_pts.iter().all(|&p| {
                let d = p - orig;
                point_in_polygon(Point2::new(d.dot(u), d.dot(v)), &outer_2d)
            });
            if inside {
                return Some(fid);
            }
        }
        None
    }

    /// Merges pairs of manifold-adjacent coplanar faces (without holes) that share an edge
    /// and carry the same material.
    pub fn merge_coplanar_faces(&mut self, tol: f64) -> Vec<(FaceId, FaceId)> {
        let mut merged_pairs = Vec::new();
        loop {
            let mut candidate: Option<(EdgeId, FaceId, FaceId)> = None;
            for (&eid, edge) in &self.edges {
                if edge.uses.len() != 2 {
                    continue;
                }
                let u0 = &edge.uses[0];
                let u1 = &edge.uses[1];
                if u0.face_id == u1.face_id || u0.is_hole || u1.is_hole {
                    continue;
                }
                let (Some(fa), Some(fb)) =
                    (self.faces.get(&u0.face_id), self.faces.get(&u1.face_id))
                else {
                    continue;
                };
                if !fa.holes.is_empty() || !fb.holes.is_empty() {
                    continue;
                }
                if fa.front_material != fb.front_material {
                    continue;
                }
                if fa.plane.normal.dot(fb.plane.normal) > 0.9999
                    && (fa.plane.d - fb.plane.d).abs() <= tol * 2.0
                {
                    candidate = Some((eid, fa.id.min(fb.id), fa.id.max(fb.id)));
                    break;
                }
            }

            let Some((eid, keep_id, drop_id)) = candidate else {
                break;
            };
            let edge = self.edges[&eid].clone();
            let loop_a = self.faces[&keep_id].outer_loop.clone();
            let loop_b = self.faces[&drop_id].outer_loop.clone();
            if let Some(combined) = splice_loops_across_edge(&loop_a, &loop_b, edge.v1, edge.v2) {
                // Remove collinear degree-2 vertices along straight merged edges
                let cleaned = remove_collinear_loop_vertices(&combined, &self.vertices, tol);
                if cleaned.len() >= 3 {
                    if let Some(f) = self.faces.get_mut(&keep_id) {
                        f.outer_loop = cleaned;
                    }
                    self.faces.remove(&drop_id);
                    self.rebuild_radial_topology();
                    merged_pairs.push((keep_id, drop_id));
                    continue;
                }
            }
            break;
        }
        merged_pairs
    }

    /// Offsets a face boundary inward (`distance > 0`) on its plane, splitting into an inner
    /// offset face and surrounding ring face via `draw_on_face`.
    pub fn offset_face(
        &mut self,
        face_id: FaceId,
        distance: f64,
        tol: f64,
    ) -> Result<FaceId, String> {
        let face = self
            .faces
            .get(&face_id)
            .cloned()
            .ok_or_else(|| format!("Face {face_id} not found"))?;
        let (orig, u, v) = face
            .plane
            .orthonormal_basis(self.vertices[&face.outer_loop[0]]);
        let mut pts_2d: Vec<Point2> = face
            .outer_loop
            .iter()
            .map(|id| {
                let d = self.vertices[id] - orig;
                Point2::new(d.dot(u), d.dot(v))
            })
            .collect();
        if polygon_signed_area(&pts_2d) < 0.0 {
            pts_2d.reverse();
        }
        let poly = Polyline2::from_points(&pts_2d, true);
        let offset_poly = offset_polyline(&poly, distance, tol)
            .ok_or_else(|| "Offset collapsed face polygon".to_string())?;
        let pts_3d: Vec<Point3> = offset_poly
            .vertices
            .iter()
            .map(|pv| orig + u.scale(pv.point.x) + v.scale(pv.point.y))
            .collect();
        if distance > 0.0 {
            self.draw_on_face(face_id, &pts_3d, tol)
        } else {
            // Outward offset: grow the outer face boundary and keep the original inside
            let orig_3d: Vec<Point3> = face.outer_loop.iter().map(|id| self.vertices[id]).collect();
            let grown_vids: Vec<VertexId> =
                pts_3d.iter().map(|&p| self.intern_vertex(p, tol)).collect();
            if let Some(f) = self.faces.get_mut(&face_id) {
                f.outer_loop = grown_vids;
            }
            self.rebuild_radial_topology();
            self.draw_on_face(face_id, &orig_3d, tol)
        }
    }

    /// Follow-Me sweep: sweeps a closed 2D profile along a 3D polyline path with exact mitre
    /// bisector planes at interior corners!
    pub fn follow_me(
        profile_2d: &[Point2],
        path_3d: &[Point3],
        material: Option<String>,
    ) -> Result<(Self, SmartRecipe), String> {
        if profile_2d.len() < 3 || path_3d.len() < 2 {
            return Err("follow_me requires >= 3 profile vertices and >= 2 path points".into());
        }
        let mut prof = profile_2d.to_vec();
        if polygon_signed_area(&prof) < 0.0 {
            prof.reverse();
        }

        let closed_path = path_3d.len() >= 3
            && path_3d.first().unwrap().distance(*path_3d.last().unwrap()) <= 1.0e-6;
        let path: Vec<Point3> = if closed_path {
            path_3d[..path_3d.len() - 1].to_vec()
        } else {
            path_3d.to_vec()
        };
        let m = path.len();

        // Build propagated Frenet / parallel-transport frames and corner mitre planes
        let mut seg_dirs: Vec<Vec3> = Vec::with_capacity(m);
        let seg_count = if closed_path { m } else { m - 1 };
        for i in 0..seg_count {
            let d = (path[(i + 1) % m] - path[i])
                .normalized()
                .ok_or_else(|| "Zero-length segment in follow_me path".to_string())?;
            seg_dirs.push(d);
        }

        let d0 = seg_dirs[0];
        let up_ref = if d0.z.abs() < 0.9 {
            Vec3::new(0.0, 0.0, 1.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let mut frame_u = d0
            .cross(up_ref)
            .normalized()
            .unwrap_or(Vec3::new(1.0, 0.0, 0.0));
        let mut frame_v = frame_u
            .cross(d0)
            .normalized()
            .unwrap_or(Vec3::new(0.0, 0.0, 1.0));

        let mut rings: Vec<Vec<Point3>> = Vec::with_capacity(m);
        for i in 0..m {
            let incoming = if i == 0 {
                if closed_path {
                    seg_dirs[m - 1]
                } else {
                    seg_dirs[0]
                }
            } else {
                seg_dirs[i - 1]
            };
            let outgoing = if i == m - 1 && !closed_path {
                seg_dirs[m - 2]
            } else {
                seg_dirs[i]
            };

            if i > 0 {
                // Parallel-transport frame from `incoming` to `outgoing`
                let rot_axis = incoming.cross(outgoing);
                if let Some(ax) = rot_axis.normalized() {
                    let cos_a = incoming.dot(outgoing).clamp(-1.0, 1.0);
                    let sin_a = rot_axis.length().clamp(-1.0, 1.0);
                    let rodrigues = |vec: Vec3| -> Vec3 {
                        vec.scale(cos_a)
                            + ax.cross(vec).scale(sin_a)
                            + ax.scale(ax.dot(vec) * (1.0 - cos_a))
                    };
                    if i < m - 1 || closed_path {
                        // Project frame along incoming onto mitre plane `normal = normalize(incoming + outgoing)`
                        let mitre_n = (incoming + outgoing).normalized().unwrap_or(outgoing);
                        let mut ring = Vec::with_capacity(prof.len());
                        for &p2 in &prof {
                            let base_pt = path[i] + frame_u.scale(p2.x) + frame_v.scale(p2.y);
                            // Intersect line through base_pt parallel to incoming with mitre plane through path[i]
                            let denom = incoming.dot(mitre_n);
                            let t = if denom.abs() > 1.0e-6 {
                                (path[i] - base_pt).dot(mitre_n) / denom
                            } else {
                                0.0
                            };
                            ring.push((base_pt + incoming.scale(t)).normalized());
                        }
                        rings.push(ring);
                        frame_u = rodrigues(frame_u);
                        frame_v = rodrigues(frame_v);
                        continue;
                    }
                }
            }

            let ring: Vec<Point3> = prof
                .iter()
                .map(|&p2| (path[i] + frame_u.scale(p2.x) + frame_v.scale(p2.y)).normalized())
                .collect();
            rings.push(ring);
        }

        let mut fs = Self::new();
        let tol = 1.0e-6;
        let np = prof.len();
        for s in 0..seg_count {
            let next_s = (s + 1) % m;
            for k in 0..np {
                let next_k = (k + 1) % np;
                fs.add_face_from_points(
                    &[
                        rings[s][k],
                        rings[s][next_k],
                        rings[next_s][next_k],
                        rings[next_s][k],
                    ],
                    &[],
                    material.clone(),
                    tol,
                );
            }
        }
        if !closed_path {
            let mut start_cap = rings[0].clone();
            start_cap.reverse();
            fs.add_face_from_points(&start_cap, &[], material.clone(), tol);
            fs.add_face_from_points(&rings[m - 1], &[], material, tol);
        }

        Ok((
            fs,
            SmartRecipe::Sweep {
                profile_2d: prof,
                path_3d: path_3d.to_vec(),
            },
        ))
    }

    /// Computes exact segment intersections between `self` and `other`.
    pub fn intersect_faces(&self, other: &Self, tol: f64) -> Vec<(Point3, Point3)> {
        let mut segments = Vec::new();
        for fa in self.faces.values() {
            let poly_a: Vec<Point3> = fa.outer_loop.iter().map(|v| self.vertices[v]).collect();
            for fb in other.faces.values() {
                let poly_b: Vec<Point3> = fb.outer_loop.iter().map(|v| other.vertices[v]).collect();
                if let Some(seg) =
                    intersect_convex_or_planar_polygons(&poly_a, &fa.plane, &poly_b, &fb.plane, tol)
                {
                    segments.push(seg);
                }
            }
        }
        segments
    }

    /// Slices all faces in this `FaceSet` against `section_plane`, returning closed/chained 3D cut polylines.
    pub fn section_cut(&self, section_plane: &Plane3, tol: f64) -> Vec<Vec<Point3>> {
        let mut raw_segs: Vec<(Point3, Point3)> = Vec::new();
        for face in self.faces.values() {
            let poly: Vec<Point3> = face.outer_loop.iter().map(|v| self.vertices[v]).collect();
            if let Some(seg) = clip_polygon_with_plane_segment(&poly, section_plane, tol) {
                raw_segs.push(seg);
            }
        }
        chain_3d_segments(&raw_segs, tol.max(1.0e-5))
    }

    // -----------------------------------------------------------------------
    // BSP Polyhedral Solid Booleans (Union, Subtract, Intersect)
    // -----------------------------------------------------------------------

    pub fn boolean_union(&self, other: &Self, tol: f64) -> Self {
        bsp_boolean(self, other, BooleanOp::Union, tol)
    }

    pub fn boolean_subtract(&self, other: &Self, tol: f64) -> Self {
        bsp_boolean(self, other, BooleanOp::Subtract, tol)
    }

    pub fn boolean_intersect(&self, other: &Self, tol: f64) -> Self {
        bsp_boolean(self, other, BooleanOp::Intersect, tol)
    }

    // -----------------------------------------------------------------------
    // Hole-Bridging + Exact-Predicate Ear-Clipping Triangulator
    // -----------------------------------------------------------------------

    /// Triangulates `face_id` (supporting arbitrary non-convex polygons + multiple inner holes!)
    /// into `[VertexId; 3]` triangles using exact Shewchuk `orient2d_raw`.
    pub fn triangulate_face(&self, face_id: FaceId) -> Vec<[VertexId; 3]> {
        let Some(face) = self.faces.get(&face_id) else {
            return Vec::new();
        };
        if face.outer_loop.len() < 3 {
            return Vec::new();
        }
        let (orig, u, v) = face
            .plane
            .orthonormal_basis(self.vertices[&face.outer_loop[0]]);
        let proj = |vid: VertexId| -> Point2 {
            let d = self.vertices[&vid] - orig;
            Point2::new(d.dot(u), d.dot(v))
        };

        let mut outer: Vec<(VertexId, Point2)> =
            face.outer_loop.iter().map(|&id| (id, proj(id))).collect();
        let outer_pts: Vec<Point2> = outer.iter().map(|x| x.1).collect();
        if polygon_signed_area(&outer_pts) < 0.0 {
            outer.reverse();
        }

        // Bridge holes in descending rightmost-X order (Eberly's hole-bridging algorithm)
        let mut holes: Vec<Vec<(VertexId, Point2)>> = face
            .holes
            .iter()
            .filter(|h| h.len() >= 3)
            .map(|h| {
                let mut hv: Vec<(VertexId, Point2)> = h.iter().map(|&id| (id, proj(id))).collect();
                let hp: Vec<Point2> = hv.iter().map(|x| x.1).collect();
                // Holes must wind CW (signed_area < 0)
                if polygon_signed_area(&hp) > 0.0 {
                    hv.reverse();
                }
                hv
            })
            .collect();

        holes.sort_by(|ha, hb| {
            let max_a = ha.iter().map(|x| x.1.x).fold(f64::NEG_INFINITY, f64::max);
            let max_b = hb.iter().map(|x| x.1.x).fold(f64::NEG_INFINITY, f64::max);
            max_b
                .partial_cmp(&max_a)
                .unwrap_or(core::cmp::Ordering::Equal)
        });

        for hole in holes {
            outer = bridge_hole_into_outer(&outer, &hole);
        }

        ear_clip_polygon(&outer)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PushPullOutcome {
    pub pushed_face: Option<FaceId>,
    pub cut_through_hole_on: Option<FaceId>,
    pub merged_faces: Vec<(FaceId, FaceId)>,
}

// ---------------------------------------------------------------------------
// Internal Topology, Triangulation & BSP Solid Boolean Helpers
// ---------------------------------------------------------------------------

fn canonical_pair(a: VertexId, b: VertexId) -> (VertexId, VertexId) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

fn dedup_cycle(ids: &[VertexId]) -> Vec<VertexId> {
    let mut out = Vec::with_capacity(ids.len());
    for &v in ids {
        if out.last().copied() != Some(v) {
            out.push(v);
        }
    }
    while out.len() >= 2 && out.first() == out.last() {
        out.pop();
    }
    out
}

type EdgeUseAccum = BTreeMap<(VertexId, VertexId), Vec<(FaceId, bool, bool)>>;

fn record_loop_edges(loop_ids: &[VertexId], fid: FaceId, is_hole: bool, map: &mut EdgeUseAccum) {
    let n = loop_ids.len();
    for i in 0..n {
        let a = loop_ids[i];
        let b = loop_ids[(i + 1) % n];
        if a == b {
            continue;
        }
        let pair = canonical_pair(a, b);
        let forward = a == pair.0;
        map.entry(pair).or_default().push((fid, forward, is_hole));
    }
}

fn same_vertex_set(a: &[VertexId], b: &[VertexId]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let sa: BTreeSet<VertexId> = a.iter().copied().collect();
    let sb: BTreeSet<VertexId> = b.iter().copied().collect();
    sa == sb
}

fn splice_loops_across_edge(
    loop_a: &[VertexId],
    loop_b: &[VertexId],
    v1: VertexId,
    v2: VertexId,
) -> Option<Vec<VertexId>> {
    // Find directed edge (x -> y) in loop_a and opposing (y -> x) in loop_b
    let na = loop_a.len();
    let nb = loop_b.len();
    let mut idx_a = None;
    for i in 0..na {
        let a = loop_a[i];
        let b = loop_a[(i + 1) % na];
        if (a == v1 && b == v2) || (a == v2 && b == v1) {
            idx_a = Some((i, a, b));
            break;
        }
    }
    let (ia, ea_start, ea_end) = idx_a?;
    let mut idx_b = None;
    for j in 0..nb {
        let a = loop_b[j];
        let b = loop_b[(j + 1) % nb];
        if a == ea_end && b == ea_start {
            idx_b = Some(j);
            break;
        }
    }
    let ib = idx_b?;

    // Traverse loop_a from (ia + 1) around back to ia, then loop_b from (ib + 1) around back to ib
    let mut out = Vec::with_capacity(na + nb - 2);
    for step in 1..na {
        out.push(loop_a[(ia + step) % na]);
    }
    for step in 1..nb {
        out.push(loop_b[(ib + step) % nb]);
    }
    Some(dedup_cycle(&out))
}

fn remove_collinear_loop_vertices(
    loop_ids: &[VertexId],
    verts: &BTreeMap<VertexId, Point3>,
    tol: f64,
) -> Vec<VertexId> {
    let mut cur = loop_ids.to_vec();
    let mut changed = true;
    while changed && cur.len() > 3 {
        changed = false;
        let n = cur.len();
        for i in 0..n {
            let prev = verts[&cur[(i + n - 1) % n]];
            let mid = verts[&cur[i]];
            let next = verts[&cur[(i + 1) % n]];
            let d1 = mid - prev;
            let d2 = next - mid;
            if d1.cross(d2).length() <= tol * (d1.length() + d2.length()).max(1.0)
                && d1.dot(d2) > 0.0
            {
                cur.remove(i);
                changed = true;
                break;
            }
        }
    }
    cur
}

fn bridge_hole_into_outer(
    outer: &[(VertexId, Point2)],
    hole: &[(VertexId, Point2)],
) -> Vec<(VertexId, Point2)> {
    // Find rightmost vertex M in hole
    let mut hm_idx = 0usize;
    for (i, &(_, p)) in hole.iter().enumerate().skip(1) {
        if p.x > hole[hm_idx].1.x {
            hm_idx = i;
        }
    }
    let m_pt = hole[hm_idx].1;

    // Shoot horizontal ray +X from m_pt to intersect outer edges and find closest visible outer vertex
    let n = outer.len();
    let mut best_dist = f64::INFINITY;
    let mut best_outer_idx = 0usize;

    for i in 0..n {
        let a = outer[i].1;
        let b = outer[(i + 1) % n].1;
        if (a.y <= m_pt.y && b.y >= m_pt.y) || (b.y <= m_pt.y && a.y >= m_pt.y) {
            let dy = b.y - a.y;
            let ix_x = if dy.abs() <= 1.0e-12 {
                a.x.max(b.x)
            } else {
                a.x + (m_pt.y - a.y) * (b.x - a.x) / dy
            };
            if ix_x >= m_pt.x - 1.0e-9 && (ix_x - m_pt.x) < best_dist {
                best_dist = ix_x - m_pt.x;
                best_outer_idx = if a.x >= b.x { i } else { (i + 1) % n };
            }
        }
    }

    // Splice: outer[0..=best] + hole[hm..] + hole[..=hm] + outer[best..]
    let mut combined = Vec::with_capacity(outer.len() + hole.len() + 2);
    for item in &outer[..=best_outer_idx] {
        combined.push(*item);
    }
    for step in 0..=hole.len() {
        combined.push(hole[(hm_idx + step) % hole.len()]);
    }
    for item in &outer[best_outer_idx..] {
        combined.push(*item);
    }
    combined
}

fn ear_clip_polygon(poly: &[(VertexId, Point2)]) -> Vec<[VertexId; 3]> {
    let mut rem: Vec<(VertexId, Point2)> = poly.to_vec();
    let mut tris = Vec::new();
    let mut guard = rem.len() * rem.len() + 16;

    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let n = rem.len();
        let mut clipped = false;
        for i in 0..n {
            let prev = rem[(i + n - 1) % n];
            let curr = rem[i];
            let next = rem[(i + 1) % n];

            if orient2d_raw(prev.1, curr.1, next.1) <= 1.0e-14 {
                continue;
            }
            let mut contains_other = false;
            for (j, &other) in rem.iter().enumerate() {
                if j == (i + n - 1) % n || j == i || j == (i + 1) % n {
                    continue;
                }
                if other.0 == prev.0 || other.0 == curr.0 || other.0 == next.0 {
                    continue;
                }
                if orient2d_raw(prev.1, curr.1, other.1) >= -1.0e-14
                    && orient2d_raw(curr.1, next.1, other.1) >= -1.0e-14
                    && orient2d_raw(next.1, prev.1, other.1) >= -1.0e-14
                {
                    contains_other = true;
                    break;
                }
            }
            if !contains_other {
                if prev.0 != curr.0 && curr.0 != next.0 && next.0 != prev.0 {
                    tris.push([prev.0, curr.0, next.0]);
                }
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Fallback fan for near-degenerate collinear bridge vertices
            if rem[0].0 != rem[1].0 && rem[1].0 != rem[2].0 && rem[2].0 != rem[0].0 {
                tris.push([rem[0].0, rem[1].0, rem[2].0]);
            }
            rem.remove(1);
        }
    }
    if rem.len() == 3 && rem[0].0 != rem[1].0 && rem[1].0 != rem[2].0 && rem[2].0 != rem[0].0 {
        tris.push([rem[0].0, rem[1].0, rem[2].0]);
    }
    tris
}

fn clip_polygon_with_plane_segment(
    poly: &[Point3],
    plane: &Plane3,
    tol: f64,
) -> Option<(Point3, Point3)> {
    let mut hits: Vec<Point3> = Vec::new();
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let da = plane.signed_distance(a);
        let db = plane.signed_distance(b);
        if da.abs() <= tol && !hits.iter().any(|p| p.distance(a) <= tol) {
            hits.push(a);
        }
        if (da > tol && db < -tol) || (da < -tol && db > tol) {
            let t = da / (da - db);
            let p = a.lerp(b, t);
            if !hits.iter().any(|q| q.distance(p) <= tol) {
                hits.push(p);
            }
        }
    }
    if hits.len() >= 2 {
        Some((hits[0], hits[1]))
    } else {
        None
    }
}

fn intersect_convex_or_planar_polygons(
    poly_a: &[Point3],
    plane_a: &Plane3,
    poly_b: &[Point3],
    plane_b: &Plane3,
    tol: f64,
) -> Option<(Point3, Point3)> {
    let seg_a = clip_polygon_with_plane_segment(poly_a, plane_b, tol)?;
    let seg_b = clip_polygon_with_plane_segment(poly_b, plane_a, tol)?;
    let dir = (seg_a.1 - seg_a.0).normalized()?;
    let ta0 = 0.0f64;
    let ta1 = (seg_a.1 - seg_a.0).dot(dir);
    let tb0 = (seg_b.0 - seg_a.0).dot(dir);
    let tb1 = (seg_b.1 - seg_a.0).dot(dir);
    let lo = ta0.min(ta1).max(tb0.min(tb1));
    let hi = ta0.max(ta1).min(tb0.max(tb1));
    if hi - lo > tol {
        Some((seg_a.0 + dir.scale(lo), seg_a.0 + dir.scale(hi)))
    } else {
        None
    }
}

fn chain_3d_segments(segs: &[(Point3, Point3)], tol: f64) -> Vec<Vec<Point3>> {
    let mut used = vec![false; segs.len()];
    let mut chains = Vec::new();
    for i in 0..segs.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut chain = vec![segs[i].0, segs[i].1];
        loop {
            let tail = *chain.last().unwrap();
            let mut extended = false;
            for (j, &(a, b)) in segs.iter().enumerate() {
                if used[j] {
                    continue;
                }
                if tail.distance(a) <= tol {
                    chain.push(b);
                    used[j] = true;
                    extended = true;
                    break;
                } else if tail.distance(b) <= tol {
                    chain.push(a);
                    used[j] = true;
                    extended = true;
                    break;
                }
            }
            if !extended {
                break;
            }
        }
        chains.push(chain);
    }
    chains
}

// --- Clean-Room BSP Polyhedral Solid Booleans ---

#[derive(Clone, Copy)]
enum BooleanOp {
    Union,
    Subtract,
    Intersect,
}

#[derive(Clone)]
struct BspPoly {
    vertices: Vec<Point3>,
    plane: Plane3,
    material: Option<String>,
}

impl BspPoly {
    fn flipped(&self) -> Self {
        let mut v = self.vertices.clone();
        v.reverse();
        Self {
            vertices: v,
            plane: Plane3 {
                normal: self.plane.normal.scale(-1.0),
                d: normalize_zero(-self.plane.d),
            },
            material: self.material.clone(),
        }
    }
}

struct BspNode {
    plane: Plane3,
    coplanar: Vec<BspPoly>,
    front: Option<Box<BspNode>>,
    back: Option<Box<BspNode>>,
}

impl BspNode {
    fn build(polys: Vec<BspPoly>, tol: f64) -> Option<Box<Self>> {
        let mut iter = polys.into_iter();
        let first = iter.next()?;
        let plane = first.plane;
        let mut coplanar = vec![first];
        let mut front_list = Vec::new();
        let mut back_list = Vec::new();
        for p in iter {
            split_poly_to_node(
                &plane,
                p,
                &mut coplanar,
                &mut front_list,
                &mut back_list,
                tol,
            );
        }
        Some(Box::new(Self {
            plane,
            coplanar,
            front: Self::build(front_list, tol),
            back: Self::build(back_list, tol),
        }))
    }

    fn invert(&mut self) {
        for p in &mut self.coplanar {
            *p = p.flipped();
        }
        self.plane = Plane3 {
            normal: self.plane.normal.scale(-1.0),
            d: normalize_zero(-self.plane.d),
        };
        if let Some(f) = &mut self.front {
            f.invert();
        }
        if let Some(b) = &mut self.back {
            b.invert();
        }
        core::mem::swap(&mut self.front, &mut self.back);
    }

    fn clip_polygons(&self, polys: Vec<BspPoly>, tol: f64) -> Vec<BspPoly> {
        let mut front_list = Vec::new();
        let mut back_list = Vec::new();
        for p in polys {
            split_poly_for_clip(&self.plane, p, &mut front_list, &mut back_list, tol);
        }
        let clipped_front = if let Some(f) = &self.front {
            f.clip_polygons(front_list, tol)
        } else {
            front_list
        };
        let clipped_back = if let Some(b) = &self.back {
            b.clip_polygons(back_list, tol)
        } else {
            Vec::new() // Discard interior fragments!
        };
        let mut out = clipped_front;
        out.extend(clipped_back);
        out
    }

    fn clip_to(&mut self, other: &BspNode, tol: f64) {
        self.coplanar = other.clip_polygons(core::mem::take(&mut self.coplanar), tol);
        if let Some(f) = &mut self.front {
            f.clip_to(other, tol);
        }
        if let Some(b) = &mut self.back {
            b.clip_to(other, tol);
        }
    }

    fn all_polygons(&self, out: &mut Vec<BspPoly>) {
        out.extend(self.coplanar.iter().cloned());
        if let Some(f) = &self.front {
            f.all_polygons(out);
        }
        if let Some(b) = &self.back {
            b.all_polygons(out);
        }
    }

    fn insert(&mut self, polys: Vec<BspPoly>, tol: f64) {
        let mut front_list = Vec::new();
        let mut back_list = Vec::new();
        for p in polys {
            split_poly_to_node(
                &self.plane,
                p,
                &mut self.coplanar,
                &mut front_list,
                &mut back_list,
                tol,
            );
        }
        if !front_list.is_empty() {
            if let Some(f) = &mut self.front {
                f.insert(front_list, tol);
            } else {
                self.front = Self::build(front_list, tol);
            }
        }
        if !back_list.is_empty() {
            if let Some(b) = &mut self.back {
                b.insert(back_list, tol);
            } else {
                self.back = Self::build(back_list, tol);
            }
        }
    }
}

fn split_poly_to_node(
    plane: &Plane3,
    poly: BspPoly,
    coplanar: &mut Vec<BspPoly>,
    front: &mut Vec<BspPoly>,
    back: &mut Vec<BspPoly>,
    tol: f64,
) {
    let mut cf = Vec::new();
    let mut cb = Vec::new();
    split_poly_by_plane(plane, poly, &mut cf, &mut cb, front, back, tol);
    coplanar.extend(cf);
    coplanar.extend(cb);
}

fn split_poly_for_clip(
    plane: &Plane3,
    poly: BspPoly,
    front: &mut Vec<BspPoly>,
    back: &mut Vec<BspPoly>,
    tol: f64,
) {
    let mut cf = Vec::new();
    let mut cb = Vec::new();
    split_poly_by_plane(plane, poly, &mut cf, &mut cb, front, back, tol);
    front.extend(cf);
    back.extend(cb);
}

fn split_poly_by_plane(
    plane: &Plane3,
    poly: BspPoly,
    coplanar_front: &mut Vec<BspPoly>,
    coplanar_back: &mut Vec<BspPoly>,
    front: &mut Vec<BspPoly>,
    back: &mut Vec<BspPoly>,
    tol: f64,
) {
    const COPLANAR: u8 = 0;
    const FRONT: u8 = 1;
    const BACK: u8 = 2;
    const SPANNING: u8 = 3;

    let mut poly_type = 0u8;
    let mut types = Vec::with_capacity(poly.vertices.len());
    for &v in &poly.vertices {
        let t = plane.signed_distance(v);
        let ty = if t < -tol {
            BACK
        } else if t > tol {
            FRONT
        } else {
            COPLANAR
        };
        poly_type |= ty;
        types.push((ty, t));
    }

    match poly_type {
        COPLANAR => {
            if plane.normal.dot(poly.plane.normal) > 0.0 {
                coplanar_front.push(poly);
            } else {
                coplanar_back.push(poly);
            }
        }
        FRONT => front.push(poly),
        BACK => back.push(poly),
        SPANNING => {
            let mut f_verts = Vec::new();
            let mut b_verts = Vec::new();
            let n = poly.vertices.len();
            for i in 0..n {
                let j = (i + 1) % n;
                let (ti, di) = types[i];
                let (tj, dj) = types[j];
                let vi = poly.vertices[i];
                let vj = poly.vertices[j];
                if ti != BACK {
                    f_verts.push(vi);
                }
                if ti != FRONT {
                    b_verts.push(vi);
                }
                if (ti | tj) == SPANNING {
                    let t = di / (di - dj);
                    let mid = vi.lerp(vj, t);
                    f_verts.push(mid);
                    b_verts.push(mid);
                }
            }
            if f_verts.len() >= 3 {
                front.push(BspPoly {
                    vertices: f_verts,
                    plane: poly.plane,
                    material: poly.material.clone(),
                });
            }
            if b_verts.len() >= 3 {
                back.push(BspPoly {
                    vertices: b_verts,
                    plane: poly.plane,
                    material: poly.material,
                });
            }
        }
        _ => {}
    }
}

fn faceset_to_bsp_polys(fs: &FaceSet) -> Vec<BspPoly> {
    let mut out = Vec::new();
    for (&fid, face) in &fs.faces {
        if face.holes.is_empty() {
            let verts: Vec<Point3> = face.outer_loop.iter().map(|v| fs.vertices[v]).collect();
            if verts.len() >= 3 {
                out.push(BspPoly {
                    vertices: verts,
                    plane: face.plane,
                    material: face.front_material.clone(),
                });
            }
        } else {
            for tri in fs.triangulate_face(fid) {
                let verts = vec![
                    fs.vertices[&tri[0]],
                    fs.vertices[&tri[1]],
                    fs.vertices[&tri[2]],
                ];
                out.push(BspPoly {
                    vertices: verts,
                    plane: face.plane,
                    material: face.front_material.clone(),
                });
            }
        }
    }
    out
}

fn bsp_boolean(fs_a: &FaceSet, fs_b: &FaceSet, op: BooleanOp, tol: f64) -> FaceSet {
    let eps = tol.max(1.0e-5);
    let polys_a = faceset_to_bsp_polys(fs_a);
    let polys_b = faceset_to_bsp_polys(fs_b);
    let (Some(mut a), Some(mut b)) = (BspNode::build(polys_a, eps), BspNode::build(polys_b, eps))
    else {
        return match op {
            BooleanOp::Union | BooleanOp::Subtract => fs_a.clone(),
            BooleanOp::Intersect => FaceSet::new(),
        };
    };

    match op {
        BooleanOp::Union => {
            a.clip_to(&b, eps);
            b.clip_to(&a, eps);
            b.invert();
            b.clip_to(&a, eps);
            b.invert();
            let mut b_rem = Vec::new();
            b.all_polygons(&mut b_rem);
            a.insert(b_rem, eps);
        }
        BooleanOp::Subtract => {
            a.invert();
            a.clip_to(&b, eps);
            b.clip_to(&a, eps);
            b.invert();
            b.clip_to(&a, eps);
            b.invert();
            let mut b_rem = Vec::new();
            b.all_polygons(&mut b_rem);
            a.insert(b_rem, eps);
            a.invert();
        }
        BooleanOp::Intersect => {
            a.invert();
            b.clip_to(&a, eps);
            b.invert();
            a.clip_to(&b, eps);
            b.clip_to(&a, eps);
            let mut b_rem = Vec::new();
            b.all_polygons(&mut b_rem);
            a.insert(b_rem, eps);
            a.invert();
        }
    }

    let mut result_polys = Vec::new();
    a.all_polygons(&mut result_polys);
    let mut out = FaceSet::new();
    for p in result_polys {
        out.add_face_from_points(&p.vertices, &[], p.material, eps);
    }
    out.merge_coplanar_faces(eps);
    out
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::document::{CanonicalDocument, Units};
    use crate::oplog::{AuthorKind, ExecutionContext, Transaction};
    use crate::registries::CommandRegistry;
    use crate::solver::{validate_five_gates, GateIntent};

    #[test]
    fn transaction_with_shape_ops_round_trips_and_validates_gates() {
        let reg = CommandRegistry::new_with_builtins();
        let base = CanonicalDocument::new(Units::M);
        let ctx1 = ExecutionContext {
            author_id: "user:test".to_string(),
            author_kind: AuthorKind::User,
            run_id: None,
            sequence_hint: 1,
        };
        let (doc1, tx1) = reg
            .execute(
                &base,
                "model3d.draw_on_face",
                json!({
                    "id": "shape-roundtrip",
                    "points": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0]],
                    "material": "plaster"
                }),
                &ctx1,
            )
            .expect("draw_on_face should succeed");
        let ctx2 = ExecutionContext {
            sequence_hint: 2,
            ..ctx1
        };
        let (doc2, tx2) = reg
            .execute(
                &doc1,
                "model3d.push_pull",
                json!({ "shape_id": "shape-roundtrip", "face_id": 1, "distance": 0.5 }),
                &ctx2,
            )
            .expect("push_pull should succeed");

        let json_txs = serde_json::to_string(&vec![tx1, tx2]).expect("serialize txs");
        let parsed: Vec<Transaction> =
            serde_json::from_str(&json_txs).expect("deserialize txs with u32 FaceSet keys");
        assert_eq!(parsed.len(), 2);

        let intent = GateIntent {
            target_finding_key: None,
            allowed_scope_ids: None,
            ai_decided_finding_keys: Vec::new(),
            ai_reverified: false,
        };
        let report = validate_five_gates(&base, &doc2, &parsed, &intent);
        assert!(report.all_passed, "expected gates pass: {:?}", report.gates);
    }
}
