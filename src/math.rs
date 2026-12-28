//! Deterministic floating-point primitives, transforms, bounding boxes, and
//! range-checked Shewchuk exact adaptive predicates.
//!
//! All trigonometric evaluations route through pure-Rust `libm` routines rather
//! than hardware instructions so native (`aarch64`, `x86_64`) and WebAssembly
//! (`wasm32-unknown-unknown`) produce identical bit/value outputs.

use robust::{Coord, Coord3D};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Maximum safe input magnitude for Shewchuk's adaptive predicates (`~1e150`
/// theoretically; we clamp/verify to `1e18` m so no intermediate product ever
/// overflows or underflows IEEE-754 double precision).
pub const MAX_SAFE_COORD: f64 = 1.0e18;

/// Default topological zero epsilon for floating-point degeneracy checks when
/// constructing new points (distinct from document human tolerance).
pub const EPSILON: f64 = 1.0e-9;

/// Normalizes `-0.0` to `+0.0` and optionally snaps tiny noise to zero so
/// serialized JSON and SHA-256 hashes are bit-identical across architectures.
#[inline]
pub fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 || v.abs() < 1.0e-15 {
        0.0
    } else {
        v
    }
}

/// Rounds a metric displacement to `1 mm` (`0.001 m`), normalized for `-0.0`.
#[inline]
pub fn round_mm(v: f64) -> f64 {
    normalize_zero(libm::round(v * 1000.0) / 1000.0)
}

/// Deterministic sine via software `libm`.
#[inline]
pub fn d_sin(rad: f64) -> f64 {
    normalize_zero(libm::sin(rad))
}

/// Deterministic cosine via software `libm`.
#[inline]
pub fn d_cos(rad: f64) -> f64 {
    normalize_zero(libm::cos(rad))
}

/// Deterministic `atan2` via software `libm`.
#[inline]
pub fn d_atan2(y: f64, x: f64) -> f64 {
    normalize_zero(libm::atan2(y, x))
}

/// Deterministic `acos` clamped to `[-1, 1]` via software `libm`.
#[inline]
pub fn d_acos(v: f64) -> f64 {
    normalize_zero(libm::acos(v.clamp(-1.0, 1.0)))
}

/// Deterministic square root.
#[inline]
pub fn d_sqrt(v: f64) -> f64 {
    if v <= 0.0 {
        0.0
    } else {
        normalize_zero(libm::sqrt(v))
    }
}

/// Normalize angle into `[0, 2*PI)`.
#[inline]
pub fn normalize_angle_pos(angle: f64) -> f64 {
    let two_pi = core::f64::consts::TAU;
    let mut a = libm::fmod(angle, two_pi);
    if a < 0.0 {
        a += two_pi;
    }
    if (two_pi - a) < 1.0e-14 {
        0.0
    } else {
        normalize_zero(a)
    }
}

/// Checks whether `angle` lies within a directed arc from `start_angle` to
/// `end_angle` (CCW if `ccw == true`, CW otherwise), inclusive within `eps`.
pub fn angle_in_sweep(angle: f64, start_angle: f64, end_angle: f64, ccw: bool, eps: f64) -> bool {
    let a = normalize_angle_pos(angle);
    let s = normalize_angle_pos(start_angle);
    let e = normalize_angle_pos(end_angle);
    let sweep = if ccw {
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
    };
    let rel = if ccw {
        normalize_angle_pos(a - s)
    } else {
        normalize_angle_pos(s - a)
    };
    if rel <= sweep + eps {
        return true;
    }
    // Check wrap-around near 0 (just before start_angle)
    (core::f64::consts::TAU - rel) <= eps
}

/// Fraction `t in [0, 1]` of `angle` along a directed sweep.
pub fn angle_sweep_param(angle: f64, start_angle: f64, end_angle: f64, ccw: bool) -> f64 {
    let a = normalize_angle_pos(angle);
    let s = normalize_angle_pos(start_angle);
    let e = normalize_angle_pos(end_angle);
    let sweep = if ccw {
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
    };
    let mut rel = if ccw {
        normalize_angle_pos(a - s)
    } else {
        normalize_angle_pos(s - a)
    };
    if rel > sweep && (core::f64::consts::TAU - rel) < (rel - sweep) {
        rel = 0.0;
    }
    (rel / sweep).clamp(0.0, 1.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point2 {
    pub x: f64,
    pub y: f64,
}

impl Point2 {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn normalized(self) -> Self {
        Self {
            x: normalize_zero(self.x),
            y: normalize_zero(self.y),
        }
    }

    #[inline]
    pub fn is_valid_range(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.x.abs() <= MAX_SAFE_COORD
            && self.y.abs() <= MAX_SAFE_COORD
    }

    #[inline]
    pub fn distance_sq(self, other: Self) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        dx * dx + dy * dy
    }

    #[inline]
    pub fn distance(self, other: Self) -> f64 {
        d_sqrt(self.distance_sq(other))
    }

    #[inline]
    pub fn midpoint(self, other: Self) -> Self {
        Self::new((self.x + other.x) * 0.5, (self.y + other.y) * 0.5).normalized()
    }

    #[inline]
    pub fn lerp(self, other: Self, t: f64) -> Self {
        Self::new(
            self.x + (other.x - self.x) * t,
            self.y + (other.y - self.y) * t,
        )
        .normalized()
    }

    #[inline]
    pub fn to_array(self) -> [f64; 2] {
        [normalize_zero(self.x), normalize_zero(self.y)]
    }

    #[inline]
    pub fn from_array(a: [f64; 2]) -> Self {
        Self::new(a[0], a[1]).normalized()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn from_points(a: Point2, b: Point2) -> Self {
        Self::new(b.x - a.x, b.y - a.y)
    }

    #[inline]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y
    }

    #[inline]
    pub fn cross(self, other: Self) -> f64 {
        self.x * other.y - self.y * other.x
    }

    #[inline]
    pub fn length_sq(self) -> f64 {
        self.x * self.x + self.y * self.y
    }

    #[inline]
    pub fn length(self) -> f64 {
        d_sqrt(self.length_sq())
    }

    #[inline]
    pub fn normalized(self) -> Option<Self> {
        let len = self.length();
        if len <= 1.0e-15 {
            None
        } else {
            Some(Self::new(
                normalize_zero(self.x / len),
                normalize_zero(self.y / len),
            ))
        }
    }

    /// Left-hand unit/unnormalized perpendicular `(-y, x)`.
    #[inline]
    pub fn perp_left(self) -> Self {
        Self::new(normalize_zero(-self.y), normalize_zero(self.x))
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(normalize_zero(self.x * s), normalize_zero(self.y * s))
    }

    #[inline]
    pub fn rotate(self, rad: f64) -> Self {
        let c = d_cos(rad);
        let s = d_sin(rad);
        Self::new(
            normalize_zero(self.x * c - self.y * s),
            normalize_zero(self.x * s + self.y * c),
        )
    }
}

impl core::ops::Add<Vec2> for Point2 {
    type Output = Point2;
    #[inline]
    fn add(self, rhs: Vec2) -> Point2 {
        Point2::new(self.x + rhs.x, self.y + rhs.y).normalized()
    }
}

impl core::ops::Sub<Vec2> for Point2 {
    type Output = Point2;
    #[inline]
    fn sub(self, rhs: Vec2) -> Point2 {
        Point2::new(self.x - rhs.x, self.y - rhs.y).normalized()
    }
}

impl core::ops::Sub<Point2> for Point2 {
    type Output = Vec2;
    #[inline]
    fn sub(self, rhs: Point2) -> Vec2 {
        Vec2::from_points(rhs, self)
    }
}

impl core::ops::Add<Vec2> for Vec2 {
    type Output = Vec2;
    #[inline]
    fn add(self, rhs: Vec2) -> Vec2 {
        Vec2::new(
            normalize_zero(self.x + rhs.x),
            normalize_zero(self.y + rhs.y),
        )
    }
}

impl core::ops::Sub<Vec2> for Vec2 {
    type Output = Vec2;
    #[inline]
    fn sub(self, rhs: Vec2) -> Vec2 {
        Vec2::new(
            normalize_zero(self.x - rhs.x),
            normalize_zero(self.y - rhs.y),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Point3 {
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn normalized(self) -> Self {
        Self {
            x: normalize_zero(self.x),
            y: normalize_zero(self.y),
            z: normalize_zero(self.z),
        }
    }

    #[inline]
    pub fn is_valid_range(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.z.is_finite()
            && self.x.abs() <= MAX_SAFE_COORD
            && self.y.abs() <= MAX_SAFE_COORD
            && self.z.abs() <= MAX_SAFE_COORD
    }

    #[inline]
    pub fn distance_sq(self, other: Self) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        dx * dx + dy * dy + dz * dz
    }

    #[inline]
    pub fn distance(self, other: Self) -> f64 {
        d_sqrt(self.distance_sq(other))
    }

    #[inline]
    pub fn lerp(self, other: Self, t: f64) -> Self {
        Self::new(
            self.x + (other.x - self.x) * t,
            self.y + (other.y - self.y) * t,
            self.z + (other.z - self.z) * t,
        )
        .normalized()
    }

    #[inline]
    pub fn to_array(self) -> [f64; 3] {
        [
            normalize_zero(self.x),
            normalize_zero(self.y),
            normalize_zero(self.z),
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    #[inline]
    pub fn cross(self, other: Self) -> Self {
        Self::new(
            normalize_zero(self.y * other.z - self.z * other.y),
            normalize_zero(self.z * other.x - self.x * other.z),
            normalize_zero(self.x * other.y - self.y * other.x),
        )
    }

    #[inline]
    pub fn length_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn length(self) -> f64 {
        d_sqrt(self.length_sq())
    }

    #[inline]
    pub fn normalized(self) -> Option<Self> {
        let len = self.length();
        if len <= 1.0e-15 {
            None
        } else {
            Some(Self::new(
                normalize_zero(self.x / len),
                normalize_zero(self.y / len),
                normalize_zero(self.z / len),
            ))
        }
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(
            normalize_zero(self.x * s),
            normalize_zero(self.y * s),
            normalize_zero(self.z * s),
        )
    }
}

impl core::ops::Add<Vec3> for Point3 {
    type Output = Point3;
    #[inline]
    fn add(self, rhs: Vec3) -> Point3 {
        Point3::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z).normalized()
    }
}

impl core::ops::Sub<Point3> for Point3 {
    type Output = Vec3;
    #[inline]
    fn sub(self, rhs: Point3) -> Vec3 {
        Vec3::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl core::ops::Add<Vec3> for Vec3 {
    type Output = Vec3;
    #[inline]
    fn add(self, rhs: Vec3) -> Vec3 {
        Vec3::new(
            normalize_zero(self.x + rhs.x),
            normalize_zero(self.y + rhs.y),
            normalize_zero(self.z + rhs.z),
        )
    }
}

impl core::ops::Sub<Vec3> for Vec3 {
    type Output = Vec3;
    #[inline]
    fn sub(self, rhs: Vec3) -> Vec3 {
        Vec3::new(
            normalize_zero(self.x - rhs.x),
            normalize_zero(self.y - rhs.y),
            normalize_zero(self.z - rhs.z),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Plane3 {
    /// Unit normal vector.
    pub normal: Vec3,
    /// Signed offset such that `normal . p + d == 0` on the plane.
    pub d: f64,
}

impl Plane3 {
    pub fn from_normal_and_point(normal: Vec3, point: Point3) -> Option<Self> {
        let n = normal.normalized()?;
        let d = normalize_zero(-(n.x * point.x + n.y * point.y + n.z * point.z));
        Some(Self { normal: n, d })
    }

    /// Newell's method plane fit for arbitrary polygons (handles non-convex polygons cleanly).
    pub fn from_polygon(pts: &[Point3]) -> Option<Self> {
        if pts.len() < 3 {
            return None;
        }
        let mut nx = 0.0;
        let mut ny = 0.0;
        let mut nz = 0.0;
        let mut cx = 0.0;
        let mut cy = 0.0;
        let mut cz = 0.0;
        let n = pts.len();
        for i in 0..n {
            let cur = pts[i];
            let next = pts[(i + 1) % n];
            nx += (cur.y - next.y) * (cur.z + next.z);
            ny += (cur.z - next.z) * (cur.x + next.x);
            nz += (cur.x - next.x) * (cur.y + next.y);
            cx += cur.x;
            cy += cur.y;
            cz += cur.z;
        }
        let centroid = Point3::new(cx / (n as f64), cy / (n as f64), cz / (n as f64));
        Self::from_normal_and_point(Vec3::new(nx, ny, nz), centroid)
    }

    #[inline]
    pub fn signed_distance(&self, p: Point3) -> f64 {
        self.normal.x * p.x + self.normal.y * p.y + self.normal.z * p.z + self.d
    }

    #[inline]
    pub fn project_point(&self, p: Point3) -> Point3 {
        let dist = self.signed_distance(p);
        p + self.normal.scale(-dist)
    }

    /// Orthonormal 2D basis `(origin, u_axis, v_axis)` lying on the plane.
    pub fn orthonormal_basis(&self, origin: Point3) -> (Point3, Vec3, Vec3) {
        let ref_axis = if self.normal.z.abs() < 0.9 {
            Vec3::new(0.0, 0.0, 1.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        let u = ref_axis
            .cross(self.normal)
            .normalized()
            .unwrap_or(Vec3::new(1.0, 0.0, 0.0));
        let v = self
            .normal
            .cross(u)
            .normalized()
            .unwrap_or(Vec3::new(0.0, 1.0, 0.0));
        (self.project_point(origin), u, v)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox2 {
    pub min: Point2,
    pub max: Point2,
}

impl BBox2 {
    pub fn empty() -> Self {
        Self {
            min: Point2::new(f64::INFINITY, f64::INFINITY),
            max: Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
        }
    }

    pub fn from_point(p: Point2) -> Self {
        Self { min: p, max: p }
    }

    pub fn from_points(pts: &[Point2]) -> Self {
        let mut b = Self::empty();
        for &p in pts {
            b.include_point(p);
        }
        b
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min.x <= self.max.x && self.min.y <= self.max.y
    }

    #[inline]
    pub fn include_point(&mut self, p: Point2) {
        if p.x < self.min.x {
            self.min.x = p.x;
        }
        if p.y < self.min.y {
            self.min.y = p.y;
        }
        if p.x > self.max.x {
            self.max.x = p.x;
        }
        if p.y > self.max.y {
            self.max.y = p.y;
        }
    }

    #[inline]
    pub fn union(&self, other: &Self) -> Self {
        if !self.is_valid() {
            return *other;
        }
        if !other.is_valid() {
            return *self;
        }
        Self {
            min: Point2::new(self.min.x.min(other.min.x), self.min.y.min(other.min.y)),
            max: Point2::new(self.max.x.max(other.max.x), self.max.y.max(other.max.y)),
        }
    }

    #[inline]
    pub fn expanded(&self, margin: f64) -> Self {
        Self {
            min: Point2::new(self.min.x - margin, self.min.y - margin),
            max: Point2::new(self.max.x + margin, self.max.y + margin),
        }
    }

    #[inline]
    pub fn intersects(&self, other: &Self) -> bool {
        self.is_valid()
            && other.is_valid()
            && self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox3 {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl BBox3 {
    pub fn empty() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }

    pub fn is_valid(&self) -> bool {
        self.min[0] <= self.max[0] && self.min[1] <= self.max[1] && self.min[2] <= self.max[2]
    }

    pub fn include_point(&mut self, p: Point3) {
        self.min[0] = self.min[0].min(p.x);
        self.min[1] = self.min[1].min(p.y);
        self.min[2] = self.min[2].min(p.z);
        self.max[0] = self.max[0].max(p.x);
        self.max[1] = self.max[1].max(p.y);
        self.max[2] = self.max[2].max(p.z);
    }

    pub fn finalize_or_zero(self) -> Self {
        if self.is_valid() {
            Self {
                min: [
                    normalize_zero(self.min[0]),
                    normalize_zero(self.min[1]),
                    normalize_zero(self.min[2]),
                ],
                max: [
                    normalize_zero(self.max[0]),
                    normalize_zero(self.max[1]),
                    normalize_zero(self.max[2]),
                ],
            }
        } else {
            Self {
                min: [0.0, 0.0, 0.0],
                max: [0.0, 0.0, 0.0],
            }
        }
    }
}

/// 2D affine transform (`translation`, `rotation_rad`, `scale`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform2 {
    pub tx: f64,
    pub ty: f64,
    pub rotation_rad: f64,
    pub scale: f64,
}

impl Default for Transform2 {
    fn default() -> Self {
        Self::identity()
    }
}

impl Transform2 {
    pub const fn identity() -> Self {
        Self {
            tx: 0.0,
            ty: 0.0,
            rotation_rad: 0.0,
            scale: 1.0,
        }
    }

    pub fn apply(&self, p: Point2) -> Point2 {
        let c = d_cos(self.rotation_rad) * self.scale;
        let s = d_sin(self.rotation_rad) * self.scale;
        Point2::new(p.x * c - p.y * s + self.tx, p.x * s + p.y * c + self.ty).normalized()
    }
}

/// 3D affine 4x4 column-major or row-major matrix (stored as 4x4 row-major `[f64; 16]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform3 {
    pub matrix: [f64; 16],
}

impl Default for Transform3 {
    fn default() -> Self {
        Self::identity()
    }
}

impl Transform3 {
    pub const fn identity() -> Self {
        Self {
            matrix: [
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                0.0, 0.0, 0.0, 1.0,
            ],
        }
    }

    pub fn translation(dx: f64, dy: f64, dz: f64) -> Self {
        Self {
            matrix: [
                1.0,
                0.0,
                0.0,
                normalize_zero(dx),
                0.0,
                1.0,
                0.0,
                normalize_zero(dy),
                0.0,
                0.0,
                1.0,
                normalize_zero(dz),
                0.0,
                0.0,
                0.0,
                1.0,
            ],
        }
    }

    pub fn apply_point(&self, p: Point3) -> Point3 {
        let m = &self.matrix;
        Point3::new(
            m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
            m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
            m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11],
        )
        .normalized()
    }

    pub fn apply_vec(&self, v: Vec3) -> Vec3 {
        let m = &self.matrix;
        Vec3::new(
            normalize_zero(m[0] * v.x + m[1] * v.y + m[2] * v.z),
            normalize_zero(m[4] * v.x + m[5] * v.y + m[6] * v.z),
            normalize_zero(m[8] * v.x + m[9] * v.y + m[10] * v.z),
        )
    }

    /// Determinant of the upper-left 3x3 linear block (negative for mirrored instances!).
    pub fn determinant_3x3(&self) -> f64 {
        let m = &self.matrix;
        m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
            + m[2] * (m[4] * m[9] - m[5] * m[8])
    }
}

// ---------------------------------------------------------------------------
// Shewchuk Adaptive Exact Predicates (Range-Checked) & Indirect Predicates
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Orientation {
    CounterClockwise,
    Clockwise,
    Collinear,
}

/// Exact 2D orientation test via Shewchuk's adaptive arithmetic (`robust::orient2d`).
/// Returns `> 0` if `(a, b, c)` turns left (CCW), `< 0` if right (CW), `0` if collinear.
pub fn orient2d_raw(a: Point2, b: Point2, c: Point2) -> f64 {
    assert!(
        a.is_valid_range() && b.is_valid_range() && c.is_valid_range(),
        "Coordinates out of safe range for exact predicate"
    );
    robust::orient2d(
        Coord { x: a.x, y: a.y },
        Coord { x: b.x, y: b.y },
        Coord { x: c.x, y: c.y },
    )
}

#[inline]
pub fn orient2d_exact(a: Point2, b: Point2, c: Point2) -> Orientation {
    let det = orient2d_raw(a, b, c);
    if det > 0.0 {
        Orientation::CounterClockwise
    } else if det < 0.0 {
        Orientation::Clockwise
    } else {
        Orientation::Collinear
    }
}

/// Exact 2D incircle test via Shewchuk's adaptive arithmetic (`robust::incircle`).
/// For CCW `(a, b, c)`, returns `> 0` if `d` lies strictly inside the circumcircle.
pub fn incircle_raw(a: Point2, b: Point2, c: Point2, d: Point2) -> f64 {
    assert!(
        a.is_valid_range() && b.is_valid_range() && c.is_valid_range() && d.is_valid_range(),
        "Coordinates out of safe range for exact incircle predicate"
    );
    robust::incircle(
        Coord { x: a.x, y: a.y },
        Coord { x: b.x, y: b.y },
        Coord { x: c.x, y: c.y },
        Coord { x: d.x, y: d.y },
    )
}

/// Exact 3D orientation test (`robust::orient3d`).
pub fn orient3d_raw(a: Point3, b: Point3, c: Point3, d: Point3) -> f64 {
    assert!(
        a.is_valid_range() && b.is_valid_range() && c.is_valid_range() && d.is_valid_range(),
        "Coordinates out of safe range for exact orient3d predicate"
    );
    robust::orient3d(
        Coord3D {
            x: a.x,
            y: a.y,
            z: a.z,
        },
        Coord3D {
            x: b.x,
            y: b.y,
            z: b.z,
        },
        Coord3D {
            x: c.x,
            y: c.y,
            z: c.z,
        },
        Coord3D {
            x: d.x,
            y: d.y,
            z: d.z,
        },
    )
}

/// Indirect orientation predicate: determines which side of directed line `(q1 -> q2)`
/// the intersection `X = line(l1a, l1b) ∩ line(l2a, l2b)` lies on, evaluated directly
/// from the four original endpoints without relying on rounded `X` coordinates when
/// near-degenerate.
pub fn orient2d_indirect_intersection(
    l1a: Point2,
    l1b: Point2,
    l2a: Point2,
    l2b: Point2,
    q1: Point2,
    q2: Point2,
) -> Orientation {
    let o_a = orient2d_raw(l2a, l2b, l1a);
    let o_b = orient2d_raw(l2a, l2b, l1b);
    let denom = o_a - o_b;
    if denom.abs() <= 1.0e-30 {
        return Orientation::Collinear;
    }
    // Parametric intersection along l1: X = l1a + (o_a / (o_a - o_b)) * (l1b - l1a)
    // orient2d(q1, q2, X) = (1 - t) * orient2d(q1, q2, l1a) + t * orient2d(q1, q2, l1b)
    //                     = ( -o_b * orient2d(q1, q2, l1a) + o_a * orient2d(q1, q2, l1b) ) / (o_a - o_b)
    let q_a = orient2d_raw(q1, q2, l1a);
    let q_b = orient2d_raw(q1, q2, l1b);
    let num = -o_b * q_a + o_a * q_b;
    let val = num * denom.signum();
    if val > 1.0e-24 {
        Orientation::CounterClockwise
    } else if val < -1.0e-24 {
        Orientation::Clockwise
    } else {
        Orientation::Collinear
    }
}

// ---------------------------------------------------------------------------
// Polygon Metrics (Signed Area, Winding, Minimum Width, Point-in-Polygon)
// ---------------------------------------------------------------------------

/// Signed area of a closed 2D polygon (`> 0` for CCW, `< 0` for CW).
pub fn polygon_signed_area(poly: &[Point2]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += a.x * b.y - b.x * a.y;
    }
    normalize_zero(0.5 * sum)
}

/// Unsigned area of a closed 2D polygon in square units.
#[inline]
pub fn polygon_area(poly: &[Point2]) -> f64 {
    polygon_signed_area(poly).abs()
}

/// Centroid of a 2D polygon.
pub fn polygon_centroid(poly: &[Point2]) -> Point2 {
    if poly.is_empty() {
        return Point2::new(0.0, 0.0);
    }
    let area6 = polygon_signed_area(poly) * 6.0;
    if area6.abs() <= 1.0e-12 {
        let mut sx = 0.0;
        let mut sy = 0.0;
        for p in poly {
            sx += p.x;
            sy += p.y;
        }
        let inv = 1.0 / (poly.len() as f64);
        return Point2::new(sx * inv, sy * inv).normalized();
    }
    let mut cx = 0.0;
    let mut cy = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let f = a.x * b.y - b.x * a.y;
        cx += (a.x + b.x) * f;
        cy += (a.y + b.y) * f;
    }
    Point2::new(cx / area6, cy / area6).normalized()
}

/// Minimum room width (rotating-caliper projection width across all polygon edge directions).
pub fn polygon_min_width(poly: &[Point2]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut min_span = f64::INFINITY;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        if let Some(dir) = (b - a).normalized() {
            let normal = dir.perp_left();
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &p in poly {
                let proj = p.x * normal.x + p.y * normal.y;
                lo = lo.min(proj);
                hi = hi.max(proj);
            }
            let span = hi - lo;
            if span > 1.0e-6 && span < min_span {
                min_span = span;
            }
        }
    }
    if min_span.is_finite() {
        normalize_zero(min_span)
    } else {
        0.0
    }
}

/// Exact-predicate winding-number point-in-polygon test (`true` if strictly inside or on boundary).
pub fn point_in_polygon(pt: Point2, poly: &[Point2]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut winding = 0i32;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        // Check on-segment boundary
        if orient2d_exact(a, b, pt) == Orientation::Collinear {
            let min_x = a.x.min(b.x) - 1.0e-9;
            let max_x = a.x.max(b.x) + 1.0e-9;
            let min_y = a.y.min(b.y) - 1.0e-9;
            let max_y = a.y.max(b.y) + 1.0e-9;
            if pt.x >= min_x && pt.x <= max_x && pt.y >= min_y && pt.y <= max_y {
                return true;
            }
        }
        if a.y <= pt.y {
            if b.y > pt.y && orient2d_exact(a, b, pt) == Orientation::CounterClockwise {
                winding += 1;
            }
        } else if b.y <= pt.y && orient2d_exact(a, b, pt) == Orientation::Clockwise {
            winding -= 1;
        }
    }
    winding != 0
}

/// SHA-256 hex digest helper for deterministic document/cache hashing.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let out = hasher.finalize();
    let mut s = String::with_capacity(64);
    for b in out {
        use core::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}
