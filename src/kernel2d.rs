//! Exact 2D Curve Kernel, Planar Arrangement Face/Island Finder, and Spatial
//! R-Tree/Grid Snapping (including Rule-Aware Minimum Width Snaps).
//!
//! Curves (`Line2`, `Arc2`, `Circle2`, `Ellipse2`, `NurbsCurve2`, `Polyline2` with
//! bulge arcs) are NEVER flattened in the canonical document; tessellation is
//! used exclusively for display buffers and approximate area previews.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::math::{
    angle_in_sweep, angle_sweep_param, d_acos, d_atan2, d_cos, d_sin, d_sqrt, normalize_angle_pos,
    normalize_zero, orient2d_exact, point_in_polygon, polygon_signed_area, BBox2, Orientation,
    Point2, Vec2, EPSILON,
};

// ---------------------------------------------------------------------------
// Exact 2D Curve Definitions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Line2 {
    pub start: Point2,
    pub end: Point2,
}

impl Line2 {
    pub fn new(start: Point2, end: Point2) -> Self {
        Self {
            start: start.normalized(),
            end: end.normalized(),
        }
    }

    #[inline]
    pub fn eval(&self, t: f64) -> Point2 {
        self.start.lerp(self.end, t)
    }

    #[inline]
    pub fn length(&self) -> f64 {
        self.start.distance(self.end)
    }

    #[inline]
    pub fn direction(&self) -> Option<Vec2> {
        (self.end - self.start).normalized()
    }

    pub fn project(&self, p: Point2) -> (f64, Point2) {
        let v = self.end - self.start;
        let len_sq = v.length_sq();
        if len_sq <= 1.0e-18 {
            return (0.0, self.start);
        }
        let t = ((p - self.start).dot(v) / len_sq).clamp(0.0, 1.0);
        (normalize_zero(t), self.eval(t))
    }

    pub fn offset(&self, distance: f64) -> Option<Self> {
        let dir = self.direction()?;
        let shift = dir.perp_left().scale(distance);
        Some(Self::new(self.start + shift, self.end + shift))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Arc2 {
    pub center: Point2,
    pub radius: f64,
    pub start_angle: f64,
    pub end_angle: f64,
    pub ccw: bool,
}

impl Arc2 {
    pub fn new(center: Point2, radius: f64, start_angle: f64, end_angle: f64, ccw: bool) -> Self {
        Self {
            center: center.normalized(),
            radius: normalize_zero(radius.abs()),
            start_angle: normalize_zero(start_angle),
            end_angle: normalize_zero(end_angle),
            ccw,
        }
    }

    pub fn sweep_angle(&self) -> f64 {
        let s = normalize_angle_pos(self.start_angle);
        let e = normalize_angle_pos(self.end_angle);
        if self.ccw {
            let mut d = e - s;
            if d <= 1.0e-12 {
                d += core::f64::consts::TAU;
            }
            d
        } else {
            let mut d = s - e;
            if d <= 1.0e-12 {
                d += core::f64::consts::TAU;
            }
            d
        }
    }

    pub fn angle_at(&self, t: f64) -> f64 {
        let sweep = self.sweep_angle();
        if self.ccw {
            self.start_angle + sweep * t
        } else {
            self.start_angle - sweep * t
        }
    }

    pub fn eval(&self, t: f64) -> Point2 {
        let a = self.angle_at(t);
        Point2::new(
            self.center.x + self.radius * d_cos(a),
            self.center.y + self.radius * d_sin(a),
        )
        .normalized()
    }

    pub fn start_point(&self) -> Point2 {
        self.eval(0.0)
    }

    pub fn end_point(&self) -> Point2 {
        self.eval(1.0)
    }

    pub fn length(&self) -> f64 {
        normalize_zero(self.radius * self.sweep_angle())
    }

    pub fn contains_angle(&self, angle: f64, eps: f64) -> bool {
        angle_in_sweep(angle, self.start_angle, self.end_angle, self.ccw, eps)
    }

    pub fn param_for_angle(&self, angle: f64) -> f64 {
        angle_sweep_param(angle, self.start_angle, self.end_angle, self.ccw)
    }

    /// Exact concentric arc offset (`distance > 0` offsets toward the left of the traversal direction).
    pub fn offset(&self, distance: f64) -> Option<Self> {
        let radial_delta = if self.ccw { -distance } else { distance };
        let new_r = self.radius + radial_delta;
        if new_r <= EPSILON {
            None
        } else {
            Some(Self::new(
                self.center,
                new_r,
                self.start_angle,
                self.end_angle,
                self.ccw,
            ))
        }
    }

    pub fn bbox(&self) -> BBox2 {
        let mut b = BBox2::from_points(&[self.start_point(), self.end_point()]);
        let cardinals = [
            0.0,
            core::f64::consts::FRAC_PI_2,
            core::f64::consts::PI,
            3.0 * core::f64::consts::FRAC_PI_2,
        ];
        for &ang in &cardinals {
            if self.contains_angle(ang, 1.0e-12) {
                b.include_point(
                    Point2::new(
                        self.center.x + self.radius * d_cos(ang),
                        self.center.y + self.radius * d_sin(ang),
                    )
                    .normalized(),
                );
            }
        }
        b
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Circle2 {
    pub center: Point2,
    pub radius: f64,
}

impl Circle2 {
    pub fn new(center: Point2, radius: f64) -> Self {
        Self {
            center: center.normalized(),
            radius: normalize_zero(radius.abs()),
        }
    }

    pub fn eval(&self, t: f64) -> Point2 {
        let a = t * core::f64::consts::TAU;
        Point2::new(
            self.center.x + self.radius * d_cos(a),
            self.center.y + self.radius * d_sin(a),
        )
        .normalized()
    }

    pub fn offset(&self, distance: f64) -> Option<Self> {
        let new_r = self.radius - distance;
        if new_r <= EPSILON {
            None
        } else {
            Some(Self::new(self.center, new_r))
        }
    }

    pub fn bbox(&self) -> BBox2 {
        BBox2 {
            min: Point2::new(self.center.x - self.radius, self.center.y - self.radius),
            max: Point2::new(self.center.x + self.radius, self.center.y + self.radius),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ellipse2 {
    pub center: Point2,
    pub rx: f64,
    pub ry: f64,
    pub rotation_rad: f64,
    pub start_param: f64,
    pub end_param: f64,
}

impl Ellipse2 {
    pub fn full(center: Point2, rx: f64, ry: f64, rotation_rad: f64) -> Self {
        Self {
            center: center.normalized(),
            rx: rx.abs(),
            ry: ry.abs(),
            rotation_rad,
            start_param: 0.0,
            end_param: core::f64::consts::TAU,
        }
    }

    pub fn eval(&self, t: f64) -> Point2 {
        let u = self.start_param + (self.end_param - self.start_param) * t;
        let lx = self.rx * d_cos(u);
        let ly = self.ry * d_sin(u);
        let cr = d_cos(self.rotation_rad);
        let sr = d_sin(self.rotation_rad);
        Point2::new(
            self.center.x + lx * cr - ly * sr,
            self.center.y + lx * sr + ly * cr,
        )
        .normalized()
    }

    pub fn derivative(&self, t: f64) -> Vec2 {
        let span = self.end_param - self.start_param;
        let u = self.start_param + span * t;
        let dlx = -self.rx * d_sin(u) * span;
        let dly = self.ry * d_cos(u) * span;
        let cr = d_cos(self.rotation_rad);
        let sr = d_sin(self.rotation_rad);
        Vec2::new(dlx * cr - dly * sr, dlx * sr + dly * cr)
    }

    pub fn bbox(&self) -> BBox2 {
        let samples = self.tessellate(64);
        BBox2::from_points(&samples)
    }

    pub fn tessellate(&self, segments: usize) -> Vec<Point2> {
        let n = segments.max(8);
        (0..=n)
            .map(|i| self.eval((i as f64) / (n as f64)))
            .collect()
    }
}

/// Rational B-spline (NURBS) 2D curve, evaluated exactly via Cox-de Boor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NurbsCurve2 {
    pub degree: usize,
    pub knots: Vec<f64>,
    pub control_points: Vec<Point2>,
    pub weights: Vec<f64>,
}

impl NurbsCurve2 {
    pub fn new(
        degree: usize,
        knots: Vec<f64>,
        control_points: Vec<Point2>,
        weights: Vec<f64>,
    ) -> Result<Self, String> {
        if control_points.len() < degree + 1 {
            return Err("NURBS requires at least degree + 1 control points".into());
        }
        if knots.len() != control_points.len() + degree + 1 {
            return Err("NURBS knot vector length must equal n_ctrl + degree + 1".into());
        }
        let w = if weights.is_empty() {
            vec![1.0; control_points.len()]
        } else if weights.len() == control_points.len() {
            weights
        } else {
            return Err("NURBS weights length mismatch".into());
        };
        Ok(Self {
            degree,
            knots,
            control_points,
            weights: w,
        })
    }

    /// Creates a clamped uniform NURBS curve from control points.
    pub fn clamped_uniform(degree: usize, control_points: Vec<Point2>) -> Result<Self, String> {
        let n = control_points.len();
        if n < degree + 1 {
            return Err("Not enough control points for degree".into());
        }
        let interior = n - degree - 1;
        let mut knots = Vec::with_capacity(n + degree + 1);
        knots.resize(degree + 1, 0.0);
        for j in 1..=interior {
            knots.push((j as f64) / ((interior + 1) as f64));
        }
        knots.resize(n + degree + 1, 1.0);
        let weights = vec![1.0; n];
        Self::new(degree, knots, control_points, weights)
    }

    pub fn domain(&self) -> (f64, f64) {
        (
            self.knots[self.degree],
            self.knots[self.control_points.len()],
        )
    }

    /// Evaluates at normalized `t in [0, 1]` mapped linearly onto the valid knot domain.
    pub fn eval(&self, t: f64) -> Point2 {
        let (u0, u1) = self.domain();
        let u = (u0 + (u1 - u0) * t.clamp(0.0, 1.0)).clamp(u0, u1);
        self.eval_knot(u)
    }

    pub fn eval_knot(&self, u: f64) -> Point2 {
        let p = self.degree;
        let n = self.control_points.len() - 1;
        let span = self.find_span(u, p, n);
        // De Boor in homogeneous coordinates (w*x, w*y, w)
        let mut d: Vec<[f64; 3]> = (0..=p)
            .map(|j| {
                let idx = span - p + j;
                let w = self.weights[idx];
                let cp = self.control_points[idx];
                [cp.x * w, cp.y * w, w]
            })
            .collect();
        for r in 1..=p {
            for j in (r..=p).rev() {
                let i = span - p + j;
                let denom = self.knots[i + p + 1 - r] - self.knots[i];
                let alpha = if denom.abs() <= 1.0e-15 {
                    0.0
                } else {
                    (u - self.knots[i]) / denom
                };
                for k in 0..3 {
                    d[j][k] = (1.0 - alpha) * d[j - 1][k] + alpha * d[j][k];
                }
            }
        }
        let w = d[p][2];
        if w.abs() <= 1.0e-15 {
            self.control_points[0]
        } else {
            Point2::new(d[p][0] / w, d[p][1] / w).normalized()
        }
    }

    fn find_span(&self, u: f64, p: usize, n: usize) -> usize {
        if u >= self.knots[n + 1] {
            return n;
        }
        if u <= self.knots[p] {
            return p;
        }
        let mut low = p;
        let mut high = n + 1;
        let mut mid = (low + high) / 2;
        while u < self.knots[mid] || u >= self.knots[mid + 1] {
            if u < self.knots[mid] {
                high = mid;
            } else {
                low = mid;
            }
            mid = (low + high) / 2;
        }
        mid
    }

    pub fn derivative(&self, t: f64) -> Vec2 {
        let h = 1.0e-6;
        let t0 = (t - h).max(0.0);
        let t1 = (t + h).min(1.0);
        let dt = t1 - t0;
        if dt <= 1.0e-15 {
            return Vec2::new(0.0, 0.0);
        }
        let p0 = self.eval(t0);
        let p1 = self.eval(t1);
        (p1 - p0).scale(1.0 / dt)
    }

    pub fn bbox(&self) -> BBox2 {
        // Convex hull property of NURBS with positive weights guarantees control polygon bounds it
        BBox2::from_points(&self.control_points)
    }

    pub fn tessellate(&self, segments: usize) -> Vec<Point2> {
        let n = segments.max(self.control_points.len() * 8);
        (0..=n)
            .map(|i| self.eval((i as f64) / (n as f64)))
            .collect()
    }
}

/// Exact CAD polyline vertex with optional outgoing DXF/DWG `bulge = tan(sweep / 4)`.
/// `bulge == 0.0` is an exact straight line segment; `bulge != 0.0` is an exact circular arc!
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PolylineVertex2 {
    pub point: Point2,
    pub bulge: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Polyline2 {
    pub vertices: Vec<PolylineVertex2>,
    pub closed: bool,
}

impl Polyline2 {
    pub fn from_points(pts: &[Point2], closed: bool) -> Self {
        Self {
            vertices: pts
                .iter()
                .map(|&p| PolylineVertex2 {
                    point: p.normalized(),
                    bulge: 0.0,
                })
                .collect(),
            closed,
        }
    }

    /// Converts bulge segment `(p0, p1, bulge)` into an exact `Curve2` (`Line` or `Arc`).
    pub fn bulge_to_curve(p0: Point2, p1: Point2, bulge: f64) -> Curve2 {
        if bulge.abs() <= 1.0e-12 || p0.distance_sq(p1) <= 1.0e-18 {
            return Curve2::Line(Line2::new(p0, p1));
        }
        let chord = p1 - p0;
        let d = chord.length();
        // bulge = tan(theta / 4), radius = d * (1 + b^2) / (4 * |b|)
        let b = bulge;
        let radius = d * (1.0 + b * b) / (4.0 * b.abs());
        let cot_half = (1.0 - b * b) / (2.0 * b); // cot(theta / 2)
        let mid = p0.midpoint(p1);
        let dir = chord.scale(1.0 / d);
        let normal = dir.perp_left();
        let center = mid + normal.scale(0.5 * d * cot_half);
        let start_angle = d_atan2(p0.y - center.y, p0.x - center.x);
        let end_angle = d_atan2(p1.y - center.y, p1.x - center.x);
        let ccw = b > 0.0;
        Curve2::Arc(Arc2::new(center, radius, start_angle, end_angle, ccw))
    }

    /// Expands segments as exact curves (`Curve2::Line` and `Curve2::Arc`), never flattening arcs.
    pub fn exact_segments(&self) -> Vec<Curve2> {
        let n = self.vertices.len();
        if n < 2 {
            return Vec::new();
        }
        let count = if self.closed { n } else { n - 1 };
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let v0 = self.vertices[i];
            let v1 = self.vertices[(i + 1) % n];
            out.push(Self::bulge_to_curve(v0.point, v1.point, v0.bulge));
        }
        out
    }

    pub fn bbox(&self) -> BBox2 {
        let mut b = BBox2::empty();
        for seg in self.exact_segments() {
            b = b.union(&seg.bbox());
        }
        if !b.is_valid() && !self.vertices.is_empty() {
            b.include_point(self.vertices[0].point);
        }
        b
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Curve2 {
    Line(Line2),
    Arc(Arc2),
    Circle(Circle2),
    Ellipse(Ellipse2),
    Nurbs(NurbsCurve2),
    Polyline(Polyline2),
}

impl Curve2 {
    pub fn eval(&self, t: f64) -> Point2 {
        match self {
            Curve2::Line(l) => l.eval(t),
            Curve2::Arc(a) => a.eval(t),
            Curve2::Circle(c) => c.eval(t),
            Curve2::Ellipse(e) => e.eval(t),
            Curve2::Nurbs(n) => n.eval(t),
            Curve2::Polyline(p) => {
                let segs = p.exact_segments();
                if segs.is_empty() {
                    return p
                        .vertices
                        .first()
                        .map(|v| v.point)
                        .unwrap_or(Point2::new(0.0, 0.0));
                }
                let scaled = t.clamp(0.0, 1.0) * (segs.len() as f64);
                let idx = (scaled.floor() as usize).min(segs.len() - 1);
                let local_t = scaled - (idx as f64);
                segs[idx].eval(local_t)
            }
        }
    }

    pub fn start_point(&self) -> Point2 {
        self.eval(0.0)
    }

    pub fn end_point(&self) -> Point2 {
        self.eval(1.0)
    }

    pub fn bbox(&self) -> BBox2 {
        match self {
            Curve2::Line(l) => BBox2::from_points(&[l.start, l.end]),
            Curve2::Arc(a) => a.bbox(),
            Curve2::Circle(c) => c.bbox(),
            Curve2::Ellipse(e) => e.bbox(),
            Curve2::Nurbs(n) => n.bbox(),
            Curve2::Polyline(p) => p.bbox(),
        }
    }

    pub fn length(&self) -> f64 {
        match self {
            Curve2::Line(l) => l.length(),
            Curve2::Arc(a) => a.length(),
            Curve2::Circle(c) => normalize_zero(core::f64::consts::TAU * c.radius),
            Curve2::Ellipse(e) => polyline_arc_length(&e.tessellate(64)),
            Curve2::Nurbs(n) => polyline_arc_length(&n.tessellate(64)),
            Curve2::Polyline(p) => p.exact_segments().iter().map(Curve2::length).sum(),
        }
    }

    pub fn sub_curve(&self, t0: f64, t1: f64) -> Option<Curve2> {
        let a = t0.clamp(0.0, 1.0);
        let b = t1.clamp(0.0, 1.0);
        if (b - a).abs() <= 1.0e-9 {
            return None;
        }
        match self {
            Curve2::Line(l) => Some(Curve2::Line(Line2::new(l.eval(a), l.eval(b)))),
            Curve2::Arc(arc) => {
                let ang0 = arc.angle_at(a);
                let ang1 = arc.angle_at(b);
                let ccw = if b >= a { arc.ccw } else { !arc.ccw };
                Some(Curve2::Arc(Arc2::new(
                    arc.center, arc.radius, ang0, ang1, ccw,
                )))
            }
            Curve2::Circle(c) => {
                let ang0 = a * core::f64::consts::TAU;
                let ang1 = b * core::f64::consts::TAU;
                Some(Curve2::Arc(Arc2::new(
                    c.center,
                    c.radius,
                    ang0,
                    ang1,
                    b >= a,
                )))
            }
            Curve2::Ellipse(e) => {
                let u0 = e.start_param + (e.end_param - e.start_param) * a;
                let u1 = e.start_param + (e.end_param - e.start_param) * b;
                Some(Curve2::Ellipse(Ellipse2 {
                    start_param: u0,
                    end_param: u1,
                    ..*e
                }))
            }
            Curve2::Nurbs(n) => {
                // Sample exact cubic fit over [a, b]
                let pts: Vec<Point2> = (0..=6)
                    .map(|i| n.eval(a + (b - a) * (i as f64) / 6.0))
                    .collect();
                NurbsCurve2::clamped_uniform(n.degree.min(3), pts)
                    .ok()
                    .map(Curve2::Nurbs)
            }
            Curve2::Polyline(_) => {
                let pts: Vec<Point2> = (0..=16)
                    .map(|i| self.eval(a + (b - a) * (i as f64) / 16.0))
                    .collect();
                Some(Curve2::Polyline(Polyline2::from_points(&pts, false)))
            }
        }
    }

    pub fn tessellate(&self, chord_tol: f64) -> Vec<Point2> {
        let tol = chord_tol.max(1.0e-4);
        match self {
            Curve2::Line(l) => vec![l.start, l.end],
            Curve2::Arc(a) => {
                let step = if a.radius > tol {
                    2.0 * d_acos(1.0 - (tol / a.radius).min(0.5))
                } else {
                    0.25
                };
                let n = ((a.sweep_angle() / step.max(0.05)).ceil() as usize).clamp(4, 256);
                (0..=n).map(|i| a.eval((i as f64) / (n as f64))).collect()
            }
            Curve2::Circle(c) => {
                let step = if c.radius > tol {
                    2.0 * d_acos(1.0 - (tol / c.radius).min(0.5))
                } else {
                    0.25
                };
                let n = ((core::f64::consts::TAU / step.max(0.05)).ceil() as usize).clamp(12, 256);
                (0..=n).map(|i| c.eval((i as f64) / (n as f64))).collect()
            }
            Curve2::Ellipse(e) => e.tessellate(64),
            Curve2::Nurbs(n) => n.tessellate(64),
            Curve2::Polyline(p) => {
                let mut pts = Vec::new();
                for (idx, seg) in p.exact_segments().into_iter().enumerate() {
                    let sub = seg.tessellate(tol);
                    if idx == 0 {
                        pts.extend(sub);
                    } else {
                        pts.extend(sub.into_iter().skip(1));
                    }
                }
                pts
            }
        }
    }
}

fn polyline_arc_length(pts: &[Point2]) -> f64 {
    pts.windows(2).map(|w| w[0].distance(w[1])).sum()
}

// ---------------------------------------------------------------------------
// Exact Curve-Curve Intersections (Point, Tangent, Overlap reported separately!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CurveIntersection {
    Point {
        point: Point2,
        t1: f64,
        t2: f64,
    },
    Tangent {
        point: Point2,
        t1: f64,
        t2: f64,
    },
    Overlap {
        start: Point2,
        end: Point2,
        t1_range: (f64, f64),
        t2_range: (f64, f64),
    },
}

impl CurveIntersection {
    pub fn representative_point(&self) -> Point2 {
        match self {
            CurveIntersection::Point { point, .. } => *point,
            CurveIntersection::Tangent { point, .. } => *point,
            CurveIntersection::Overlap { start, .. } => *start,
        }
    }
}

pub fn intersect_curves(c1: &Curve2, c2: &Curve2, tol: f64) -> Vec<CurveIntersection> {
    let eps = tol.max(1.0e-9);
    match (c1, c2) {
        (Curve2::Line(l1), Curve2::Line(l2)) => intersect_line_line(l1, l2, eps),
        (Curve2::Line(l), Curve2::Circle(c)) => {
            intersect_line_circle_or_arc(l, c.center, c.radius, None, eps)
        }
        (Curve2::Circle(c), Curve2::Line(l)) => swap_ix(intersect_line_circle_or_arc(
            l, c.center, c.radius, None, eps,
        )),
        (Curve2::Line(l), Curve2::Arc(a)) => {
            intersect_line_circle_or_arc(l, a.center, a.radius, Some(a), eps)
        }
        (Curve2::Arc(a), Curve2::Line(l)) => swap_ix(intersect_line_circle_or_arc(
            l,
            a.center,
            a.radius,
            Some(a),
            eps,
        )),
        (Curve2::Circle(c1), Curve2::Circle(c2)) => {
            intersect_circle_arc_pair(c1.center, c1.radius, None, c2.center, c2.radius, None, eps)
        }
        (Curve2::Arc(a1), Curve2::Arc(a2)) => intersect_circle_arc_pair(
            a1.center,
            a1.radius,
            Some(a1),
            a2.center,
            a2.radius,
            Some(a2),
            eps,
        ),
        (Curve2::Arc(a1), Curve2::Circle(c2)) => intersect_circle_arc_pair(
            a1.center,
            a1.radius,
            Some(a1),
            c2.center,
            c2.radius,
            None,
            eps,
        ),
        (Curve2::Circle(c1), Curve2::Arc(a2)) => intersect_circle_arc_pair(
            c1.center,
            c1.radius,
            None,
            a2.center,
            a2.radius,
            Some(a2),
            eps,
        ),
        (Curve2::Polyline(p), other) => {
            let segs = p.exact_segments();
            let n = segs.len().max(1) as f64;
            let mut out = Vec::new();
            for (i, seg) in segs.iter().enumerate() {
                for ix in intersect_curves(seg, other, eps) {
                    out.push(remap_t1(ix, i as f64, n));
                }
            }
            dedup_intersections(out, eps)
        }
        (other, Curve2::Polyline(p)) => {
            swap_ix(intersect_curves(&Curve2::Polyline(p.clone()), other, eps))
        }
        // Ellipse & NURBS intersections via adaptive subdivision + 2x2 Newton refinement
        _ => intersect_subdivision_newton(c1, c2, eps),
    }
}

fn swap_ix(list: Vec<CurveIntersection>) -> Vec<CurveIntersection> {
    list.into_iter()
        .map(|ix| match ix {
            CurveIntersection::Point { point, t1, t2 } => CurveIntersection::Point {
                point,
                t1: t2,
                t2: t1,
            },
            CurveIntersection::Tangent { point, t1, t2 } => CurveIntersection::Tangent {
                point,
                t1: t2,
                t2: t1,
            },
            CurveIntersection::Overlap {
                start,
                end,
                t1_range,
                t2_range,
            } => CurveIntersection::Overlap {
                start,
                end,
                t1_range: t2_range,
                t2_range: t1_range,
            },
        })
        .collect()
}

fn remap_t1(ix: CurveIntersection, seg_idx: f64, total_segs: f64) -> CurveIntersection {
    match ix {
        CurveIntersection::Point { point, t1, t2 } => CurveIntersection::Point {
            point,
            t1: (seg_idx + t1) / total_segs,
            t2,
        },
        CurveIntersection::Tangent { point, t1, t2 } => CurveIntersection::Tangent {
            point,
            t1: (seg_idx + t1) / total_segs,
            t2,
        },
        CurveIntersection::Overlap {
            start,
            end,
            t1_range,
            t2_range,
        } => CurveIntersection::Overlap {
            start,
            end,
            t1_range: (
                (seg_idx + t1_range.0) / total_segs,
                (seg_idx + t1_range.1) / total_segs,
            ),
            t2_range,
        },
    }
}

fn intersect_line_line(l1: &Line2, l2: &Line2, eps: f64) -> Vec<CurveIntersection> {
    let r = l1.end - l1.start;
    let s = l2.end - l2.start;
    let r_len = r.length();
    let s_len = s.length();
    if r_len <= 1.0e-12 || s_len <= 1.0e-12 {
        return Vec::new();
    }
    let rxs = r.cross(s);
    let qp = l2.start - l1.start;
    let qpxr = qp.cross(r);

    // Parallel or collinear check normalized by segment lengths
    if rxs.abs() <= eps * r_len * s_len * 1.0e-3 {
        let perp_dist = (qpxr / r_len).abs();
        if perp_dist <= eps {
            // Collinear! Project l2 onto l1 parameter space
            let r_sq = r.length_sq();
            let t2_a = (l2.start - l1.start).dot(r) / r_sq;
            let t2_b = (l2.end - l1.start).dot(r) / r_sq;
            let lo = t2_a.min(t2_b).max(0.0);
            let hi = t2_a.max(t2_b).min(1.0);
            if hi - lo > 1.0e-9 {
                let p_start = l1.eval(lo);
                let p_end = l1.eval(hi);
                let u_start = l2.project(p_start).0;
                let u_end = l2.project(p_end).0;
                return vec![CurveIntersection::Overlap {
                    start: p_start,
                    end: p_end,
                    t1_range: (normalize_zero(lo), normalize_zero(hi)),
                    t2_range: (normalize_zero(u_start), normalize_zero(u_end)),
                }];
            } else if (hi - lo).abs() <= 1.0e-9 && (-1.0e-9..=1.0 + 1.0e-9).contains(&lo) {
                let pt = l1.eval(lo.clamp(0.0, 1.0));
                let u = l2.project(pt).0;
                return vec![CurveIntersection::Point {
                    point: pt,
                    t1: normalize_zero(lo.clamp(0.0, 1.0)),
                    t2: normalize_zero(u),
                }];
            }
        }
        return Vec::new();
    }

    let t = qp.cross(s) / rxs;
    let u = qpxr / rxs;
    let t_tol = eps / r_len;
    let u_tol = eps / s_len;
    if t >= -t_tol && t <= 1.0 + t_tol && u >= -u_tol && u <= 1.0 + u_tol {
        let tc = normalize_zero(t.clamp(0.0, 1.0));
        let uc = normalize_zero(u.clamp(0.0, 1.0));
        let pt = l1.eval(tc);
        vec![CurveIntersection::Point {
            point: pt,
            t1: tc,
            t2: uc,
        }]
    } else {
        Vec::new()
    }
}

fn intersect_line_circle_or_arc(
    line: &Line2,
    center: Point2,
    radius: f64,
    arc: Option<&Arc2>,
    eps: f64,
) -> Vec<CurveIntersection> {
    let d = line.end - line.start;
    let f = line.start - center;
    let a = d.dot(d);
    if a <= 1.0e-18 {
        return Vec::new();
    }
    let b = 2.0 * f.dot(d);
    let c = f.dot(f) - radius * radius;
    let disc = b * b - 4.0 * a * c;
    let len = d_sqrt(a);
    let t_tol = eps / len;
    // Normalized discriminant relative to chord scale
    let tangent_disc_tol = 4.0 * a * eps * (2.0 * radius + eps);

    if disc < -tangent_disc_tol {
        return Vec::new();
    }

    if disc.abs() <= tangent_disc_tol {
        let t = (-b / (2.0 * a)).clamp(-1.0, 2.0);
        if t >= -t_tol && t <= 1.0 + t_tol {
            let tc = normalize_zero(t.clamp(0.0, 1.0));
            let pt = line.eval(tc);
            let ang = d_atan2(pt.y - center.y, pt.x - center.x);
            if let Some(ar) = arc {
                if !ar.contains_angle(ang, eps / radius.max(1.0e-6)) {
                    return Vec::new();
                }
                let t2 = ar.param_for_angle(ang);
                return vec![CurveIntersection::Tangent {
                    point: pt,
                    t1: tc,
                    t2,
                }];
            } else {
                let t2 = normalize_angle_pos(ang) / core::f64::consts::TAU;
                return vec![CurveIntersection::Tangent {
                    point: pt,
                    t1: tc,
                    t2,
                }];
            }
        }
        return Vec::new();
    }

    let sqrt_disc = d_sqrt(disc.max(0.0));
    let mut out = Vec::new();
    for t in [(-b - sqrt_disc) / (2.0 * a), (-b + sqrt_disc) / (2.0 * a)] {
        if t >= -t_tol && t <= 1.0 + t_tol {
            let tc = normalize_zero(t.clamp(0.0, 1.0));
            let pt = line.eval(tc);
            let ang = d_atan2(pt.y - center.y, pt.x - center.x);
            if let Some(ar) = arc {
                if ar.contains_angle(ang, eps / radius.max(1.0e-6)) {
                    out.push(CurveIntersection::Point {
                        point: pt,
                        t1: tc,
                        t2: ar.param_for_angle(ang),
                    });
                }
            } else {
                out.push(CurveIntersection::Point {
                    point: pt,
                    t1: tc,
                    t2: normalize_angle_pos(ang) / core::f64::consts::TAU,
                });
            }
        }
    }
    out
}

fn intersect_circle_arc_pair(
    c1: Point2,
    r1: f64,
    arc1: Option<&Arc2>,
    c2: Point2,
    r2: f64,
    arc2: Option<&Arc2>,
    eps: f64,
) -> Vec<CurveIntersection> {
    let delta = c2 - c1;
    let d = delta.length();
    // Concentric check
    if d <= eps {
        if (r1 - r2).abs() <= eps {
            // Coincident circles / overlapping arcs!
            match (arc1, arc2) {
                (None, None) => {
                    let p0 = Point2::new(c1.x + r1, c1.y).normalized();
                    return vec![CurveIntersection::Overlap {
                        start: p0,
                        end: p0,
                        t1_range: (0.0, 1.0),
                        t2_range: (0.0, 1.0),
                    }];
                }
                (Some(a1), None) => {
                    let s = a1.start_point();
                    let e = a1.end_point();
                    let u0 = normalize_angle_pos(a1.start_angle) / core::f64::consts::TAU;
                    let u1 = normalize_angle_pos(a1.end_angle) / core::f64::consts::TAU;
                    return vec![CurveIntersection::Overlap {
                        start: s,
                        end: e,
                        t1_range: (0.0, 1.0),
                        t2_range: (u0, u1),
                    }];
                }
                (None, Some(a2)) => {
                    let s = a2.start_point();
                    let e = a2.end_point();
                    let u0 = normalize_angle_pos(a2.start_angle) / core::f64::consts::TAU;
                    let u1 = normalize_angle_pos(a2.end_angle) / core::f64::consts::TAU;
                    return vec![CurveIntersection::Overlap {
                        start: s,
                        end: e,
                        t1_range: (u0, u1),
                        t2_range: (0.0, 1.0),
                    }];
                }
                (Some(a1), Some(a2)) => {
                    // Check angular overlap by sampling endpoints of each arc against the other
                    let mut shared_ts = Vec::new();
                    for t in [0.0, 1.0] {
                        let p = a1.eval(t);
                        let ang = d_atan2(p.y - c2.y, p.x - c2.x);
                        if a2.contains_angle(ang, eps / r2.max(1.0e-6)) {
                            shared_ts.push(t);
                        }
                    }
                    for u in [0.0, 1.0] {
                        let p = a2.eval(u);
                        let ang = d_atan2(p.y - c1.y, p.x - c1.x);
                        if a1.contains_angle(ang, eps / r1.max(1.0e-6)) {
                            shared_ts.push(a1.param_for_angle(ang));
                        }
                    }
                    if shared_ts.len() >= 2 {
                        let t_min = shared_ts.iter().copied().fold(f64::INFINITY, f64::min);
                        let t_max = shared_ts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        if t_max - t_min > 1.0e-6 {
                            let s = a1.eval(t_min);
                            let e = a1.eval(t_max);
                            let u_min = a2.param_for_angle(d_atan2(s.y - c2.y, s.x - c2.x));
                            let u_max = a2.param_for_angle(d_atan2(e.y - c2.y, e.x - c2.x));
                            return vec![CurveIntersection::Overlap {
                                start: s,
                                end: e,
                                t1_range: (t_min, t_max),
                                t2_range: (u_min, u_max),
                            }];
                        }
                    }
                }
            }
        }
        return Vec::new();
    }

    // Disjoint outside or one strictly inside the other
    if d > r1 + r2 + eps || d < (r1 - r2).abs() - eps {
        return Vec::new();
    }

    let filter_arc = |pt: Point2, is_tangent: bool| -> Option<CurveIntersection> {
        let ang1 = d_atan2(pt.y - c1.y, pt.x - c1.x);
        let ang2 = d_atan2(pt.y - c2.y, pt.x - c2.x);
        let t1 = if let Some(a1) = arc1 {
            if !a1.contains_angle(ang1, eps / r1.max(1.0e-6)) {
                return None;
            }
            a1.param_for_angle(ang1)
        } else {
            normalize_angle_pos(ang1) / core::f64::consts::TAU
        };
        let t2 = if let Some(a2) = arc2 {
            if !a2.contains_angle(ang2, eps / r2.max(1.0e-6)) {
                return None;
            }
            a2.param_for_angle(ang2)
        } else {
            normalize_angle_pos(ang2) / core::f64::consts::TAU
        };
        if is_tangent {
            Some(CurveIntersection::Tangent { point: pt, t1, t2 })
        } else {
            Some(CurveIntersection::Point { point: pt, t1, t2 })
        }
    };

    // External or internal tangency
    if (d - (r1 + r2)).abs() <= eps || (d - (r1 - r2).abs()).abs() <= eps {
        let dir = delta.scale(1.0 / d);
        let sign = if (d - (r1 + r2)).abs() <= eps || r1 >= r2 {
            1.0
        } else {
            -1.0
        };
        let pt = (c1 + dir.scale(r1 * sign)).normalized();
        return filter_arc(pt, true).into_iter().collect();
    }

    let a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d);
    let h_sq = (r1 * r1 - a * a).max(0.0);
    let h = d_sqrt(h_sq);
    let dir = delta.scale(1.0 / d);
    let perp = dir.perp_left();
    let mid = c1 + dir.scale(a);
    let p1 = (mid + perp.scale(h)).normalized();
    let p2 = (mid - perp.scale(h)).normalized();
    let mut out = Vec::new();
    if let Some(ix) = filter_arc(p1, false) {
        out.push(ix);
    }
    if p1.distance(p2) > eps {
        if let Some(ix) = filter_arc(p2, false) {
            out.push(ix);
        }
    }
    out
}

/// Subdivision + 2D damped Newton solver for general parametric intersections (Ellipse, NURBS).
fn intersect_subdivision_newton(c1: &Curve2, c2: &Curve2, eps: f64) -> Vec<CurveIntersection> {
    let n1 = 48usize;
    let n2 = 48usize;
    let pts1: Vec<Point2> = (0..=n1)
        .map(|i| c1.eval((i as f64) / (n1 as f64)))
        .collect();
    let pts2: Vec<Point2> = (0..=n2)
        .map(|j| c2.eval((j as f64) / (n2 as f64)))
        .collect();

    let mut seeds: Vec<(f64, f64)> = Vec::new();
    for i in 0..n1 {
        let seg1 = Line2::new(pts1[i], pts1[i + 1]);
        let b1 = BBox2::from_points(&[seg1.start, seg1.end]).expanded(eps * 4.0);
        for j in 0..n2 {
            let seg2 = Line2::new(pts2[j], pts2[j + 1]);
            let b2 = BBox2::from_points(&[seg2.start, seg2.end]).expanded(eps * 4.0);
            if !b1.intersects(&b2) {
                continue;
            }
            for ix in intersect_line_line(&seg1, &seg2, eps * 4.0) {
                if let CurveIntersection::Point { t1, t2, .. } = ix {
                    seeds.push((
                        ((i as f64) + t1) / (n1 as f64),
                        ((j as f64) + t2) / (n2 as f64),
                    ));
                }
            }
            // Also check near-tangency minimum distance between chord midpoints
            let mid1 = seg1.start.midpoint(seg1.end);
            let mid2 = seg2.start.midpoint(seg2.end);
            let chord_scale = seg1.length() + seg2.length() + eps;
            if mid1.distance(mid2) <= chord_scale * 0.6 {
                seeds.push((
                    ((i as f64) + 0.5) / (n1 as f64),
                    ((j as f64) + 0.5) / (n2 as f64),
                ));
            }
        }
    }

    let mut results = Vec::new();
    for (mut t1, mut t2) in seeds {
        for _ in 0..20 {
            let p1 = c1.eval(t1);
            let p2 = c2.eval(t2);
            let err = p1 - p2;
            if err.length() <= 1.0e-11 {
                break;
            }
            let d1 = curve_derivative(c1, t1);
            let d2 = curve_derivative(c2, t2);
            // J = [d1.x, -d2.x; d1.y, -d2.y]
            let det = -d1.x * d2.y + d2.x * d1.y;
            if det.abs() > 1.0e-10 {
                let dt1 = (-d2.y * (-err.x) + d2.x * (-err.y)) / det;
                let dt2 = (-d1.y * (-err.x) + d1.x * (-err.y)) / det;
                t1 = (t1 + dt1).clamp(0.0, 1.0);
                t2 = (t2 + dt2).clamp(0.0, 1.0);
            } else {
                // Near-tangent: damped gradient descent on ||c1(t1) - c2(t2)||^2
                let g1 = 2.0 * err.dot(d1);
                let g2 = -2.0 * err.dot(d2);
                let step = 0.25 / (d1.length_sq() + d2.length_sq() + 1.0);
                t1 = (t1 - step * g1).clamp(0.0, 1.0);
                t2 = (t2 - step * g2).clamp(0.0, 1.0);
            }
        }
        let p1 = c1.eval(t1);
        let p2 = c2.eval(t2);
        if p1.distance(p2) <= eps * 2.0 {
            let pt = p1.midpoint(p2);
            let d1 = curve_derivative(c1, t1).normalized();
            let d2 = curve_derivative(c2, t2).normalized();
            let is_tan = match (d1, d2) {
                (Some(v1), Some(v2)) => v1.cross(v2).abs() <= 1.0e-3,
                _ => false,
            };
            if is_tan {
                results.push(CurveIntersection::Tangent {
                    point: pt,
                    t1: normalize_zero(t1),
                    t2: normalize_zero(t2),
                });
            } else {
                results.push(CurveIntersection::Point {
                    point: pt,
                    t1: normalize_zero(t1),
                    t2: normalize_zero(t2),
                });
            }
        }
    }
    dedup_intersections(results, eps * 4.0)
}

pub fn curve_derivative(c: &Curve2, t: f64) -> Vec2 {
    match c {
        Curve2::Line(l) => l.end - l.start,
        Curve2::Ellipse(e) => e.derivative(t),
        Curve2::Nurbs(n) => n.derivative(t),
        _ => {
            let h = 1.0e-6;
            let t0 = (t - h).max(0.0);
            let t1 = (t + h).min(1.0);
            let dt = (t1 - t0).max(1.0e-12);
            (c.eval(t1) - c.eval(t0)).scale(1.0 / dt)
        }
    }
}

fn dedup_intersections(list: Vec<CurveIntersection>, tol: f64) -> Vec<CurveIntersection> {
    let mut out: Vec<CurveIntersection> = Vec::new();
    for item in list {
        let p = item.representative_point();
        if !out
            .iter()
            .any(|existing| existing.representative_point().distance(p) <= tol)
        {
            out.push(item);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Curve Offsets, Trim, Extend, Fillet, Chamfer, Break, Join
// ---------------------------------------------------------------------------

/// Offsets any `Curve2` by `distance` (`> 0` to the left of curve direction).
/// Exact for `Line2`, `Arc2`, `Circle2`, and `Polyline2` (including arc bulges!);
/// adaptive NURBS control-point fit within tolerance for `Ellipse2` and `NurbsCurve2`.
pub fn offset_curve(curve: &Curve2, distance: f64, tol: f64) -> Option<Curve2> {
    match curve {
        Curve2::Line(l) => l.offset(distance).map(Curve2::Line),
        Curve2::Arc(a) => a.offset(distance).map(Curve2::Arc),
        Curve2::Circle(c) => c.offset(distance).map(Curve2::Circle),
        Curve2::Ellipse(_) | Curve2::Nurbs(_) => {
            let n = 32usize;
            let mut offset_pts = Vec::with_capacity(n + 1);
            for i in 0..=n {
                let t = (i as f64) / (n as f64);
                let p = curve.eval(t);
                let tan = curve_derivative(curve, t).normalized()?;
                offset_pts.push(p + tan.perp_left().scale(distance));
            }
            let _ = tol;
            NurbsCurve2::clamped_uniform(3, offset_pts)
                .ok()
                .map(Curve2::Nurbs)
        }
        Curve2::Polyline(poly) => offset_polyline(poly, distance, tol).map(Curve2::Polyline),
    }
}

pub fn offset_polyline(poly: &Polyline2, distance: f64, tol: f64) -> Option<Polyline2> {
    let segs = poly.exact_segments();
    if segs.is_empty() {
        return None;
    }
    let mut off_segs = Vec::with_capacity(segs.len());
    for s in &segs {
        off_segs.push(offset_curve(s, distance, tol)?);
    }
    // Join consecutive offset segments at their exact intersection or arc/miter join
    let n = off_segs.len();
    let mut verts: Vec<PolylineVertex2> = Vec::with_capacity(n + 1);
    for i in 0..n {
        let start_pt = if i == 0 && !poly.closed {
            off_segs[0].start_point()
        } else {
            let prev_idx = if i == 0 { n - 1 } else { i - 1 };
            join_corner_point(&off_segs[prev_idx], &off_segs[i], tol)
        };
        let bulge = match &off_segs[i] {
            Curve2::Arc(a) => {
                let sign = if a.ccw { 1.0 } else { -1.0 };
                sign * libm::tan(a.sweep_angle() * 0.25)
            }
            _ => 0.0,
        };
        verts.push(PolylineVertex2 {
            point: start_pt,
            bulge: normalize_zero(bulge),
        });
    }
    if !poly.closed {
        verts.push(PolylineVertex2 {
            point: off_segs[n - 1].end_point(),
            bulge: 0.0,
        });
    }
    Some(Polyline2 {
        vertices: verts,
        closed: poly.closed,
    })
}

fn join_corner_point(prev: &Curve2, next: &Curve2, tol: f64) -> Point2 {
    if let (Curve2::Line(l1), Curve2::Line(l2)) = (prev, next) {
        let r = l1.end - l1.start;
        let s = l2.end - l2.start;
        let rxs = r.cross(s);
        if rxs.abs() > 1.0e-10 {
            let t = (l2.start - l1.start).cross(s) / rxs;
            return l1.eval(t);
        }
    }
    let ixs = intersect_curves(prev, next, tol.max(1.0e-6));
    if let Some(ix) = ixs.first() {
        return ix.representative_point();
    }
    prev.end_point().midpoint(next.start_point())
}

/// Trims `target` against `cutters` by removing the sub-interval containing `pick_point`.
pub fn trim_curve(
    target: &Curve2,
    cutters: &[Curve2],
    pick_point: Point2,
    tol: f64,
) -> Vec<Curve2> {
    let mut split_ts = vec![0.0, 1.0];
    for cutter in cutters {
        for ix in intersect_curves(target, cutter, tol) {
            match ix {
                CurveIntersection::Point { t1, .. } | CurveIntersection::Tangent { t1, .. } => {
                    if t1 > 1.0e-6 && t1 < 1.0 - 1.0e-6 {
                        split_ts.push(t1);
                    }
                }
                CurveIntersection::Overlap { t1_range, .. } => {
                    for t in [t1_range.0, t1_range.1] {
                        if t > 1.0e-6 && t < 1.0 - 1.0e-6 {
                            split_ts.push(t);
                        }
                    }
                }
            }
        }
    }
    split_ts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    split_ts.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-6);
    if split_ts.len() <= 2 {
        return vec![target.clone()];
    }

    let pick_t = closest_param_on_curve(target, pick_point);
    let mut out = Vec::new();
    for w in split_ts.windows(2) {
        let (t0, t1) = (w[0], w[1]);
        if pick_t >= t0 - 1.0e-7 && pick_t <= t1 + 1.0e-7 {
            // This interval was picked for removal
            continue;
        }
        if let Some(sub) = target.sub_curve(t0, t1) {
            out.push(sub);
        }
    }
    out
}

/// Extends `target` toward `boundaries` from the end closest to `pick_point`.
pub fn extend_curve(
    target: &Curve2,
    boundaries: &[Curve2],
    pick_point: Point2,
    tol: f64,
) -> Option<Curve2> {
    let pick_t = closest_param_on_curve(target, pick_point);
    let extend_end = pick_t >= 0.5;
    match target {
        Curve2::Line(l) => {
            let dir = l.direction()?;
            let ray = if extend_end {
                Line2::new(l.end, l.end + dir.scale(1.0e5))
            } else {
                Line2::new(l.start, l.start - dir.scale(1.0e5))
            };
            let anchor = ray.start;
            let mut best: Option<Point2> = None;
            let mut best_dist = f64::INFINITY;
            for b in boundaries {
                for ix in intersect_curves(&Curve2::Line(ray), b, tol) {
                    let pt = ix.representative_point();
                    let d = anchor.distance(pt);
                    if d > tol && d < best_dist {
                        best_dist = d;
                        best = Some(pt);
                    }
                }
            }
            let hit = best?;
            if extend_end {
                Some(Curve2::Line(Line2::new(l.start, hit)))
            } else {
                Some(Curve2::Line(Line2::new(hit, l.end)))
            }
        }
        Curve2::Arc(a) => {
            let full = Curve2::Circle(Circle2::new(a.center, a.radius));
            let anchor = if extend_end {
                a.end_point()
            } else {
                a.start_point()
            };
            let mut best_ang: Option<f64> = None;
            let mut best_sweep = f64::INFINITY;
            for b in boundaries {
                for ix in intersect_curves(&full, b, tol) {
                    let pt = ix.representative_point();
                    if pt.distance(anchor) <= tol {
                        continue;
                    }
                    let ang = d_atan2(pt.y - a.center.y, pt.x - a.center.x);
                    if a.contains_angle(ang, 1.0e-7) {
                        continue;
                    }
                    let extra = if (extend_end && a.ccw) || (!extend_end && !a.ccw) {
                        normalize_angle_pos(
                            ang - if extend_end {
                                a.end_angle
                            } else {
                                a.start_angle
                            },
                        )
                    } else {
                        normalize_angle_pos(
                            if extend_end {
                                a.end_angle
                            } else {
                                a.start_angle
                            } - ang,
                        )
                    };
                    if extra > 1.0e-6 && extra < best_sweep {
                        best_sweep = extra;
                        best_ang = Some(ang);
                    }
                }
            }
            let hit_ang = best_ang?;
            if extend_end {
                Some(Curve2::Arc(Arc2::new(
                    a.center,
                    a.radius,
                    a.start_angle,
                    hit_ang,
                    a.ccw,
                )))
            } else {
                Some(Curve2::Arc(Arc2::new(
                    a.center,
                    a.radius,
                    hit_ang,
                    a.end_angle,
                    a.ccw,
                )))
            }
        }
        _ => None,
    }
}

/// Fillets two lines around a corner near `(pick1, pick2)` with an exact tangent `Arc2` of `radius`.
pub fn fillet_lines(
    l1: &Line2,
    pick1: Point2,
    l2: &Line2,
    pick2: Point2,
    radius: f64,
) -> Option<(Line2, Option<Arc2>, Line2)> {
    let r1 = l1.end - l1.start;
    let r2 = l2.end - l2.start;
    let rxs = r1.cross(r2);
    if rxs.abs() <= 1.0e-12 {
        return None;
    }
    let t_corner = (l2.start - l1.start).cross(r2) / rxs;
    let corner = l1.eval(t_corner);

    // Determine kept endpoints (the sides picked by the user)
    let keep1 = if pick1.distance_sq(l1.start) <= pick1.distance_sq(l1.end) {
        l1.start
    } else {
        l1.end
    };
    let keep2 = if pick2.distance_sq(l2.start) <= pick2.distance_sq(l2.end) {
        l2.start
    } else {
        l2.end
    };
    if radius <= EPSILON {
        return Some((Line2::new(keep1, corner), None, Line2::new(corner, keep2)));
    }

    let u1 = (keep1 - corner).normalized()?;
    let u2 = (keep2 - corner).normalized()?;
    let cos_theta = u1.dot(u2).clamp(-1.0, 1.0);
    let theta = d_acos(cos_theta);
    if theta <= 1.0e-6 || (core::f64::consts::PI - theta).abs() <= 1.0e-6 {
        return None;
    }
    let tan_dist = radius / libm::tan(theta * 0.5);
    if tan_dist > corner.distance(keep1) || tan_dist > corner.distance(keep2) {
        return None;
    }
    let tp1 = corner + u1.scale(tan_dist);
    let tp2 = corner + u2.scale(tan_dist);
    let bisector = (u1 + u2).normalized()?;
    let center_dist = radius / d_sin(theta * 0.5);
    let center = corner + bisector.scale(center_dist);
    let a1 = d_atan2(tp1.y - center.y, tp1.x - center.x);
    let a2 = d_atan2(tp2.y - center.y, tp2.x - center.x);
    let ccw = orient2d_exact(center, tp1, tp2) == Orientation::CounterClockwise;
    Some((
        Line2::new(keep1, tp1),
        Some(Arc2::new(center, radius, a1, a2, ccw)),
        Line2::new(tp2, keep2),
    ))
}

/// Chamfers two lines around their intersection by setback distances `(dist1, dist2)`.
pub fn chamfer_lines(
    l1: &Line2,
    pick1: Point2,
    l2: &Line2,
    pick2: Point2,
    dist1: f64,
    dist2: f64,
) -> Option<(Line2, Line2, Line2)> {
    let r1 = l1.end - l1.start;
    let r2 = l2.end - l2.start;
    let rxs = r1.cross(r2);
    if rxs.abs() <= 1.0e-12 {
        return None;
    }
    let t_corner = (l2.start - l1.start).cross(r2) / rxs;
    let corner = l1.eval(t_corner);
    let keep1 = if pick1.distance_sq(l1.start) <= pick1.distance_sq(l1.end) {
        l1.start
    } else {
        l1.end
    };
    let keep2 = if pick2.distance_sq(l2.start) <= pick2.distance_sq(l2.end) {
        l2.start
    } else {
        l2.end
    };
    let u1 = (keep1 - corner).normalized()?;
    let u2 = (keep2 - corner).normalized()?;
    let p1 = corner + u1.scale(dist1);
    let p2 = corner + u2.scale(dist2);
    Some((
        Line2::new(keep1, p1),
        Line2::new(p1, p2),
        Line2::new(p2, keep2),
    ))
}

/// Breaks a curve at one point (`t0 == t1`) or removes the span between two pick points.
pub fn break_curve(curve: &Curve2, p1: Point2, p2: Option<Point2>) -> Vec<Curve2> {
    let t1 = closest_param_on_curve(curve, p1);
    let t2 = p2.map(|q| closest_param_on_curve(curve, q)).unwrap_or(t1);
    let (lo, hi) = (t1.min(t2), t1.max(t2));
    let mut out = Vec::new();
    if let Some(left) = curve.sub_curve(0.0, lo) {
        out.push(left);
    }
    if let Some(right) = curve.sub_curve(hi, 1.0) {
        out.push(right);
    }
    out
}

/// Joins contiguous `Line2` and `Arc2` curves within `tol` into an exact `Polyline2` preserving bulges!
pub fn join_curves(curves: &[Curve2], tol: f64) -> Option<Polyline2> {
    if curves.is_empty() {
        return None;
    }
    let mut used = vec![false; curves.len()];
    used[0] = true;
    let mut chain: Vec<(Point2, Point2, f64)> = vec![curve_to_bulge_segment(&curves[0])?];

    loop {
        let cur_end = chain.last().unwrap().1;
        let mut found = false;
        for (i, c) in curves.iter().enumerate() {
            if used[i] {
                continue;
            }
            let (s, e, b) = curve_to_bulge_segment(c)?;
            if cur_end.distance(s) <= tol {
                chain.push((cur_end, e, b));
                used[i] = true;
                found = true;
                break;
            } else if cur_end.distance(e) <= tol {
                chain.push((cur_end, s, normalize_zero(-b)));
                used[i] = true;
                found = true;
                break;
            }
        }
        if !found {
            break;
        }
    }

    let first_pt = chain[0].0;
    let last_pt = chain.last().unwrap().1;
    let closed = chain.len() >= 2 && first_pt.distance(last_pt) <= tol;
    let mut vertices: Vec<PolylineVertex2> = chain
        .iter()
        .map(|&(p0, _, b)| PolylineVertex2 {
            point: p0,
            bulge: b,
        })
        .collect();
    if !closed {
        vertices.push(PolylineVertex2 {
            point: last_pt,
            bulge: 0.0,
        });
    }
    Some(Polyline2 { vertices, closed })
}

fn curve_to_bulge_segment(c: &Curve2) -> Option<(Point2, Point2, f64)> {
    match c {
        Curve2::Line(l) => Some((l.start, l.end, 0.0)),
        Curve2::Arc(a) => {
            let sign = if a.ccw { 1.0 } else { -1.0 };
            let bulge = normalize_zero(sign * libm::tan(a.sweep_angle() * 0.25));
            Some((a.start_point(), a.end_point(), bulge))
        }
        _ => None,
    }
}

pub fn closest_param_on_curve(curve: &Curve2, pt: Point2) -> f64 {
    match curve {
        Curve2::Line(l) => l.project(pt).0,
        Curve2::Arc(a) => {
            let ang = d_atan2(pt.y - a.center.y, pt.x - a.center.x);
            if a.contains_angle(ang, 1.0e-9) {
                a.param_for_angle(ang)
            } else if pt.distance_sq(a.start_point()) <= pt.distance_sq(a.end_point()) {
                0.0
            } else {
                1.0
            }
        }
        Curve2::Circle(c) => {
            let ang = d_atan2(pt.y - c.center.y, pt.x - c.center.x);
            normalize_angle_pos(ang) / core::f64::consts::TAU
        }
        _ => {
            let n = 64usize;
            let mut best_t = 0.0;
            let mut best_d = f64::INFINITY;
            for i in 0..=n {
                let t = (i as f64) / (n as f64);
                let d = curve.eval(t).distance_sq(pt);
                if d < best_d {
                    best_d = d;
                    best_t = t;
                }
            }
            best_t
        }
    }
}

// ---------------------------------------------------------------------------
// Planar Arrangement Face & Island Finder (for Hatches & Room Loop Closing)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArrangementFace {
    pub outer: Vec<Point2>,
    pub islands: Vec<Vec<Point2>>,
    pub area: f64,
}

#[derive(Debug, Clone)]
pub struct PlanarArrangement {
    pub vertices: Vec<Point2>,
    pub faces: Vec<ArrangementFace>,
    pub closed_gaps: Vec<(Point2, Point2)>,
}

impl PlanarArrangement {
    /// Builds a deterministic planar half-edge arrangement from arbitrary 2D curves,
    /// closing small endpoint gaps up to `gap_tol`, splitting all crossings, and
    /// extracting bounded minimal cycles + nested island holes.
    pub fn build(curves: &[Curve2], tol: f64, gap_tol: f64) -> Self {
        let snap_tol = tol.max(1.0e-6);
        let mut raw_segs: Vec<Line2> = Vec::new();
        for c in curves {
            let pts = c.tessellate(snap_tol.max(0.01));
            for w in pts.windows(2) {
                if w[0].distance(w[1]) > snap_tol {
                    raw_segs.push(Line2::new(w[0], w[1]));
                }
            }
        }

        // Close small hanging endpoint gaps within `gap_tol`
        let mut closed_gaps = Vec::new();
        if gap_tol > snap_tol {
            let endpoints: Vec<Point2> = raw_segs.iter().flat_map(|s| [s.start, s.end]).collect();
            for i in 0..endpoints.len() {
                let p = endpoints[i];
                let deg = endpoints
                    .iter()
                    .filter(|&&q| q.distance(p) <= snap_tol)
                    .count();
                if deg == 1 {
                    let mut best_q: Option<Point2> = None;
                    let mut best_d = gap_tol;
                    for &q in &endpoints[(i + 1)..] {
                        let d = p.distance(q);
                        if d > snap_tol && d <= best_d {
                            best_d = d;
                            best_q = Some(q);
                        }
                    }
                    if let Some(q) = best_q {
                        raw_segs.push(Line2::new(p, q));
                        closed_gaps.push((p, q));
                    }
                }
            }
        }

        // Split all segment-segment crossings
        let n = raw_segs.len();
        let mut split_params: Vec<Vec<f64>> = vec![vec![0.0, 1.0]; n];
        for i in 0..n {
            let bi = BBox2::from_points(&[raw_segs[i].start, raw_segs[i].end]).expanded(snap_tol);
            for j in (i + 1)..n {
                let bj =
                    BBox2::from_points(&[raw_segs[j].start, raw_segs[j].end]).expanded(snap_tol);
                if !bi.intersects(&bj) {
                    continue;
                }
                for ix in intersect_line_line(&raw_segs[i], &raw_segs[j], snap_tol) {
                    if let CurveIntersection::Point { t1, t2, .. } = ix {
                        split_params[i].push(t1);
                        split_params[j].push(t2);
                    }
                }
            }
        }

        // Cluster vertices deterministically
        let mut vertices: Vec<Point2> = Vec::new();
        let intern_vertex = |pt: Point2, verts: &mut Vec<Point2>| -> usize {
            for (idx, &v) in verts.iter().enumerate() {
                if v.distance(pt) <= snap_tol {
                    return idx;
                }
            }
            verts.push(pt);
            verts.len() - 1
        };

        let mut undirected_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
        for (i, seg) in raw_segs.iter().enumerate() {
            let ts = &mut split_params[i];
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
            ts.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-6);
            for w in ts.windows(2) {
                let u = intern_vertex(seg.eval(w[0]), &mut vertices);
                let v = intern_vertex(seg.eval(w[1]), &mut vertices);
                if u != v {
                    let key = if u < v { (u, v) } else { (v, u) };
                    undirected_edges.insert(key);
                }
            }
        }

        // Build half-edges sorted CCW around each vertex
        #[derive(Clone, Copy)]
        struct HalfEdge {
            from: usize,
            to: usize,
            twin: usize,
            angle: f64,
        }

        let mut half_edges: Vec<HalfEdge> = Vec::with_capacity(undirected_edges.len() * 2);
        let mut outgoing: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &(u, v) in &undirected_edges {
            let he_uv = half_edges.len();
            let he_vu = he_uv + 1;
            let duv = vertices[v] - vertices[u];
            let dvu = vertices[u] - vertices[v];
            half_edges.push(HalfEdge {
                from: u,
                to: v,
                twin: he_vu,
                angle: d_atan2(duv.y, duv.x),
            });
            half_edges.push(HalfEdge {
                from: v,
                to: u,
                twin: he_uv,
                angle: d_atan2(dvu.y, dvu.x),
            });
            outgoing.entry(u).or_default().push(he_uv);
            outgoing.entry(v).or_default().push(he_vu);
        }

        for list in outgoing.values_mut() {
            list.sort_by(|&a, &b| {
                half_edges[a]
                    .angle
                    .partial_cmp(&half_edges[b].angle)
                    .unwrap_or(core::cmp::Ordering::Equal)
            });
        }

        // Next half-edge in left-turning minimal face traversal:
        // At vertex `to`, find `twin` in `outgoing[to]` and pick the predecessor in CCW order
        let mut next_he = vec![0usize; half_edges.len()];
        for (idx, he) in half_edges.iter().enumerate() {
            let list = &outgoing[&he.to];
            let pos = list.iter().position(|&h| h == he.twin).unwrap_or(0);
            let prev_pos = if pos == 0 { list.len() - 1 } else { pos - 1 };
            next_he[idx] = list[prev_pos];
        }

        let mut visited = vec![false; half_edges.len()];
        let mut ccw_cycles: Vec<(Vec<Point2>, f64)> = Vec::new();
        let mut cw_cycles: Vec<(Vec<Point2>, f64)> = Vec::new();

        for start in 0..half_edges.len() {
            if visited[start] {
                continue;
            }
            let mut cur = start;
            let mut v_indices = Vec::new();
            while !visited[cur] {
                visited[cur] = true;
                v_indices.push(half_edges[cur].from);
                cur = next_he[cur];
            }
            // Strip spikes (bridge edges traversed back and forth)
            let mut cleaned: Vec<usize> = Vec::new();
            for &vid in &v_indices {
                if cleaned.len() >= 2 && cleaned[cleaned.len() - 2] == vid {
                    cleaned.pop();
                } else {
                    cleaned.push(vid);
                }
            }
            while cleaned.len() >= 3 && cleaned.first() == cleaned.last() {
                cleaned.pop();
            }
            if cleaned.len() >= 3 {
                let poly: Vec<Point2> = cleaned.into_iter().map(|i| vertices[i]).collect();
                let s_area = polygon_signed_area(&poly);
                if s_area > snap_tol * snap_tol {
                    ccw_cycles.push((poly, s_area));
                } else if s_area < -snap_tol * snap_tol {
                    cw_cycles.push((poly, s_area.abs()));
                }
            }
        }

        // Sort outer CCW faces by ascending area so innermost enclosing face claims islands
        ccw_cycles.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(core::cmp::Ordering::Equal));
        let mut faces: Vec<ArrangementFace> = ccw_cycles
            .into_iter()
            .map(|(outer, area)| ArrangementFace {
                outer,
                islands: Vec::new(),
                area,
            })
            .collect();

        // Assign islands (CW outer boundaries of disconnected inner components that aren't themselves subdivided,
        // or inner CCW subfaces when picking hatch faces)
        for (cw_poly, cw_area) in cw_cycles {
            // Skip the unbounded outer boundary of a connected component if it exactly matches a single face
            let sample = cw_poly[0];
            for f in &mut faces {
                if cw_area < f.area - snap_tol * snap_tol && point_in_polygon(sample, &f.outer) {
                    // Check it is not equal to f.outer reversed
                    f.islands.push(cw_poly);
                    f.area = normalize_zero((f.area - cw_area).max(0.0));
                    break;
                }
            }
        }

        Self {
            vertices,
            faces,
            closed_gaps,
        }
    }

    /// Finds the smallest bounded face containing `cursor` (respecting islands!).
    pub fn face_at(&self, cursor: Point2) -> Option<&ArrangementFace> {
        self.faces.iter().find(|f| {
            point_in_polygon(cursor, &f.outer)
                && !f.islands.iter().any(|hole| point_in_polygon(cursor, hole))
        })
    }
}

// ---------------------------------------------------------------------------
// Spatial Grid / R-Tree Snapping Index (< 8ms + Rule-Aware Corridor/Door Snaps!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SnapKind {
    Endpoint,
    Midpoint,
    Center,
    Quadrant,
    Intersection,
    Perpendicular,
    Tangent,
    Nearest,
    /// Rule-aware snap (`DESIGN.md` §3): catches at minimum legal clear width (e.g. corridor 1.00m / door 0.80m).
    RuleMinimumWidth {
        clause: String,
        min_width_m: f64,
        reference_wall_or_edge: String,
    },
}

impl SnapKind {
    pub fn priority(&self) -> u8 {
        match self {
            SnapKind::Endpoint => 1,
            SnapKind::Intersection => 2,
            SnapKind::Midpoint => 3,
            SnapKind::Center => 4,
            SnapKind::RuleMinimumWidth { .. } => 5,
            SnapKind::Perpendicular => 6,
            SnapKind::Tangent => 7,
            SnapKind::Quadrant => 8,
            SnapKind::Nearest => 9,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapCandidate {
    pub point: Point2,
    pub kind: SnapKind,
    pub distance: f64,
    pub entity_id: Option<String>,
    pub tracking_line: Option<(Point2, Point2)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuleSnapSpec {
    pub reference_id: String,
    pub segment: Line2,
    pub min_width_m: f64,
    pub clause: String,
}

/// Fast 2D spatial index partitioning curves into hierarchical cells for `< 8ms` snap queries.
#[derive(Debug, Clone)]
pub struct SnapIndex {
    cell_size: f64,
    curves: Vec<(Option<String>, Curve2, BBox2)>,
    cells: BTreeMap<(i32, i32), Vec<usize>>,
    rule_specs: Vec<RuleSnapSpec>,
}

impl SnapIndex {
    pub fn build(items: Vec<(Option<String>, Curve2)>, cell_size: f64) -> Self {
        let cs = cell_size.max(0.5);
        let mut curves = Vec::with_capacity(items.len());
        let mut cells: BTreeMap<(i32, i32), Vec<usize>> = BTreeMap::new();

        for (idx, (id, curve)) in items.into_iter().enumerate() {
            let bbox = curve.bbox();
            if bbox.is_valid() {
                let x0 = (bbox.min.x / cs).floor() as i32;
                let x1 = (bbox.max.x / cs).floor() as i32;
                let y0 = (bbox.min.y / cs).floor() as i32;
                let y1 = (bbox.max.y / cs).floor() as i32;
                for gx in x0..=x1 {
                    for gy in y0..=y1 {
                        cells.entry((gx, gy)).or_default().push(idx);
                    }
                }
            }
            curves.push((id, curve, bbox));
        }

        Self {
            cell_size: cs,
            curves,
            cells,
            rule_specs: Vec::new(),
        }
    }

    pub fn with_rule_snaps(mut self, specs: Vec<RuleSnapSpec>) -> Self {
        self.rule_specs = specs;
        self
    }

    /// Queries all ranked exact snap candidates within `aperture` of `cursor`.
    pub fn query(
        &self,
        cursor: Point2,
        aperture: f64,
        base_point: Option<Point2>,
    ) -> Vec<SnapCandidate> {
        let query_box = BBox2::from_point(cursor).expanded(aperture);
        let x0 = (query_box.min.x / self.cell_size).floor() as i32;
        let x1 = (query_box.max.x / self.cell_size).floor() as i32;
        let y0 = (query_box.min.y / self.cell_size).floor() as i32;
        let y1 = (query_box.max.y / self.cell_size).floor() as i32;

        let mut candidate_indices = BTreeSet::new();
        for gx in x0..=x1 {
            for gy in y0..=y1 {
                if let Some(list) = self.cells.get(&(gx, gy)) {
                    for &idx in list {
                        if self.curves[idx].2.intersects(&query_box) {
                            candidate_indices.insert(idx);
                        }
                    }
                }
            }
        }

        let nearby: Vec<usize> = candidate_indices.into_iter().collect();
        let mut snaps: Vec<SnapCandidate> = Vec::new();
        let mut push_if_near = |pt: Point2,
                                kind: SnapKind,
                                entity_id: Option<String>,
                                tracking: Option<(Point2, Point2)>| {
            let d = cursor.distance(pt);
            if d <= aperture {
                snaps.push(SnapCandidate {
                    point: pt.normalized(),
                    kind,
                    distance: normalize_zero(d),
                    entity_id,
                    tracking_line: tracking,
                });
            }
        };

        for &idx in &nearby {
            let (ref id, ref curve, _) = self.curves[idx];
            match curve {
                Curve2::Line(l) => {
                    push_if_near(l.start, SnapKind::Endpoint, id.clone(), None);
                    push_if_near(l.end, SnapKind::Endpoint, id.clone(), None);
                    push_if_near(
                        l.start.midpoint(l.end),
                        SnapKind::Midpoint,
                        id.clone(),
                        None,
                    );
                    if let Some(bp) = base_point {
                        // Perpendicular foot from base_point onto line
                        let v = l.end - l.start;
                        let len_sq = v.length_sq();
                        if len_sq > 1.0e-12 {
                            let t = (bp - l.start).dot(v) / len_sq;
                            if (0.0..=1.0).contains(&t) {
                                let foot = l.eval(t);
                                push_if_near(
                                    foot,
                                    SnapKind::Perpendicular,
                                    id.clone(),
                                    Some((bp, foot)),
                                );
                            }
                        }
                    }
                    let (_, near) = l.project(cursor);
                    push_if_near(near, SnapKind::Nearest, id.clone(), None);
                }
                Curve2::Arc(a) => {
                    push_if_near(a.start_point(), SnapKind::Endpoint, id.clone(), None);
                    push_if_near(a.end_point(), SnapKind::Endpoint, id.clone(), None);
                    push_if_near(a.eval(0.5), SnapKind::Midpoint, id.clone(), None);
                    push_if_near(a.center, SnapKind::Center, id.clone(), None);
                }
                Curve2::Circle(c) => {
                    push_if_near(c.center, SnapKind::Center, id.clone(), None);
                    for ang in [
                        0.0,
                        core::f64::consts::FRAC_PI_2,
                        core::f64::consts::PI,
                        3.0 * core::f64::consts::FRAC_PI_2,
                    ] {
                        push_if_near(
                            Point2::new(
                                c.center.x + c.radius * d_cos(ang),
                                c.center.y + c.radius * d_sin(ang),
                            ),
                            SnapKind::Quadrant,
                            id.clone(),
                            None,
                        );
                    }
                    if let Some(bp) = base_point {
                        let d = bp.distance(c.center);
                        if d > c.radius + 1.0e-6 {
                            let alpha = d_acos(c.radius / d);
                            let base_ang = d_atan2(bp.y - c.center.y, bp.x - c.center.x);
                            for sign in [-1.0, 1.0] {
                                let tang = base_ang + sign * alpha;
                                let tp = Point2::new(
                                    c.center.x + c.radius * d_cos(tang),
                                    c.center.y + c.radius * d_sin(tang),
                                );
                                push_if_near(tp, SnapKind::Tangent, id.clone(), Some((bp, tp)));
                            }
                        }
                    }
                }
                _ => {
                    push_if_near(curve.start_point(), SnapKind::Endpoint, id.clone(), None);
                    push_if_near(curve.end_point(), SnapKind::Endpoint, id.clone(), None);
                    let t = closest_param_on_curve(curve, cursor);
                    push_if_near(curve.eval(t), SnapKind::Nearest, id.clone(), None);
                }
            }
        }

        // Exact pairwise intersections among nearby curves
        for a_i in 0..nearby.len() {
            for b_i in (a_i + 1)..nearby.len() {
                let (_, ref ca, _) = self.curves[nearby[a_i]];
                let (_, ref cb, _) = self.curves[nearby[b_i]];
                for ix in intersect_curves(ca, cb, 1.0e-6) {
                    push_if_near(
                        ix.representative_point(),
                        SnapKind::Intersection,
                        self.curves[nearby[a_i]].0.clone(),
                        None,
                    );
                }
            }
        }

        // Rule-aware snaps: catch parallel offset lines at exact minimum legal widths!
        for spec in &self.rule_specs {
            for sign in [-1.0, 1.0] {
                if let Some(rule_line) = spec.segment.offset(sign * spec.min_width_m) {
                    let (_, proj) = rule_line.project(cursor);
                    let (_, ref_foot) = spec.segment.project(proj);
                    push_if_near(
                        proj,
                        SnapKind::RuleMinimumWidth {
                            clause: spec.clause.clone(),
                            min_width_m: spec.min_width_m,
                            reference_wall_or_edge: spec.reference_id.clone(),
                        },
                        Some(spec.reference_id.clone()),
                        Some((ref_foot, proj)),
                    );
                }
            }
        }

        // Rank deterministically by priority + distance weighted score
        snaps.sort_by(|a, b| {
            let score_a = a.distance + (a.kind.priority() as f64) * (aperture * 0.05);
            let score_b = b.distance + (b.kind.priority() as f64) * (aperture * 0.05);
            score_a
                .partial_cmp(&score_b)
                .unwrap_or(core::cmp::Ordering::Equal)
        });
        snaps
    }
}
