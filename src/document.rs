//! Canonical Document, Provenance (`Val<T>`), Locks, UnknownOpaque Preservation,
//! and Parametric Building Elements (`Storey`, `Wall`, `Opening`, `Slab`, `Roof`,
//! `Stair`, `Railing`, `Fixture`, `Space`) with Topological Consequence Propagation.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::kernel2d::{intersect_curves, offset_curve, Curve2, CurveIntersection, Line2};
use crate::math::{
    d_atan2, normalize_zero, polygon_area, polygon_min_width, sha256_hex, Point2, Point3,
    Transform2, Transform3, Vec2,
};
use crate::radial3d::{FaceSet, SmartRecipe};

pub const SCHEMA_VERSION: u32 = 1;
pub const ENGINE_VERSION: &str = "0.1.0";

/// Namespace UUID for deterministic Nimer entity IDs (`Uuid::new_v5`).
pub const NIMER_NAMESPACE: Uuid = Uuid::from_bytes([
    0x6e, 0x69, 0x6d, 0x65, 0x72, 0x2d, 0x67, 0x65, 0x6f, 0x6d, 0x2d, 0x76, 0x30, 0x31, 0x30, 0x30,
]);

/// Persistent entity identity (`Id`): never a list index, never reused.
pub type Id = String;

/// Deterministic UUID v5 from a scoped seed string.
pub fn deterministic_id(seed: &str) -> Id {
    Uuid::new_v5(&NIMER_NAMESPACE, seed.as_bytes()).to_string()
}

/// Bilingual Hebrew-first label (`AGENTS.md` §3: Hebrew comes first!).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BilingualText {
    pub he: String,
    pub en: String,
}

impl BilingualText {
    pub fn new(he: impl Into<String>, en: impl Into<String>) -> Self {
        Self {
            he: he.into(),
            en: en.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Drawing,
    Section,
    Note,
    Import,
    Default,
    User,
    Assistant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    Low,
    Medium,
    High,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ref {
    pub file_version: Id,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sheet: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub handles: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ifc_guid: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sketchup_pid: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pdf_paths: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outline: Vec<Point2>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reason {
    pub evidence_kind: String,
    pub points_to: String,
    pub weight: f64,
    pub text: BilingualText,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Confirmation {
    pub by: Id,
    pub at: String,
}

/// Every measured or judged value carries its provenance, confidence, basis references,
/// judgement reasons, and optional human confirmation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Val<T> {
    pub value: T,
    pub source: Source,
    pub confidence: Confidence,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub basis: Vec<Ref>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<Reason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confirmed: Option<Confirmation>,
}

impl<T> Val<T> {
    pub fn new(value: T, source: Source, confidence: Confidence) -> Self {
        Self {
            value,
            source,
            confidence,
            basis: Vec::new(),
            reasons: Vec::new(),
            confirmed: None,
        }
    }

    pub fn from_drawing(value: T) -> Self {
        Self::new(value, Source::Drawing, Confidence::High)
    }

    pub fn from_user(value: T) -> Self {
        Self::new(value, Source::User, Confidence::High)
    }

    pub fn from_default(value: T) -> Self {
        Self::new(value, Source::Default, Confidence::Low)
    }

    /// True if a rule-check finding is permitted to rest on this value (a default
    /// height without human confirmation never carries a finding).
    pub fn may_support_finding(&self) -> bool {
        if self.confirmed.is_some() {
            return true;
        }
        match self.source {
            Source::Default => false,
            _ => self.confidence != Confidence::Low,
        }
    }
}

/// Explicit lock reason (never an unspecified "unknown wall").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LockReason {
    ProtectedRoom,
    Shaft,
    Core,
    LoadBearing,
    Facade,
    Boundary,
    Xref,
    Foreign,
    Person,
    StudioRule,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnlockRecord {
    pub by: Id,
    pub at: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lock {
    pub why: LockReason,
    pub source: Source,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unlocked: Option<UnlockRecord>,
}

impl Lock {
    pub fn active(why: LockReason, source: Source) -> Self {
        Self {
            why,
            source,
            unlocked: None,
        }
    }

    #[inline]
    pub fn is_locked(&self) -> bool {
        self.unlocked.is_none()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Units {
    Mm,
    Cm,
    M,
    In,
    Ft,
}

impl Units {
    pub fn scale_to_meters(self) -> f64 {
        match self {
            Units::Mm => 0.001,
            Units::Cm => 0.01,
            Units::M => 1.0,
            Units::In => 0.0254,
            Units::Ft => 0.3048,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Units::Mm => "mm",
            Units::Cm => "cm",
            Units::M => "m",
            Units::In => "in",
            Units::Ft => "ft",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Layer {
    pub id: Id,
    pub name: String,
    pub color_rgba: [u8; 4],
    pub line_weight_mm: f64,
    pub linetype: String,
    pub visible: bool,
    pub locked: bool,
    pub frozen: bool,
    pub plottable: bool,
}

impl Layer {
    pub fn default_zero() -> Self {
        Self {
            id: deterministic_id("layer:0"),
            name: "0".into(),
            color_rgba: [255, 255, 255, 255],
            line_weight_mm: 0.25,
            linetype: "CONTINUOUS".into(),
            visible: true,
            locked: false,
            frozen: false,
            plottable: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Layer 1: Exact 2D/3D Drafting Entities (including UnknownOpaque)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "entity_kind", rename_all = "snake_case")]
pub enum DraftingGeometry {
    Line {
        curve: Curve2,
    },
    Polyline {
        curve: Curve2,
    },
    Arc {
        curve: Curve2,
    },
    Circle {
        curve: Curve2,
    },
    Ellipse {
        curve: Curve2,
    },
    NurbsSpline {
        curve: Curve2,
    },
    Text {
        position: Point2,
        height: f64,
        rotation_rad: f64,
        raw_text: String,
        style: String,
    },
    MText {
        position: Point2,
        width: f64,
        height: f64,
        rotation_rad: f64,
        raw_text: String,
        style: String,
    },
    Dimension {
        p1: Point2,
        p2: Point2,
        dim_line_point: Point2,
        drawn_value: f64,
        /// Raw written override string (empty or `"<>"` means associative automatic measurement).
        written_override: String,
        /// Optional associative link to measured building/drafting entity IDs.
        associated_ids: Vec<Id>,
        /// Set when an associated element moved while `written_override` held manual text.
        flagged_manual_override: bool,
    },
    Leader {
        vertices: Vec<Point2>,
        text: String,
    },
    Hatch {
        pattern_name: String,
        scale: f64,
        angle_rad: f64,
        solid_fill: bool,
        outer_boundary: Vec<Curve2>,
        islands: Vec<Vec<Curve2>>,
    },
    BlockDef {
        name: String,
        base_point: Point2,
        member_ids: Vec<Id>,
    },
    BlockInsert {
        block_name: String,
        position: Point2,
        scale_xy: [f64; 2],
        rotation_rad: f64,
        attributes: BTreeMap<String, String>,
    },
    Table {
        position: Point2,
        rows: usize,
        cols: usize,
        cells: Vec<Vec<String>>,
    },
    RevisionCloud {
        arcs: Vec<Curve2>,
        note: String,
    },
    Wipeout {
        boundary: Vec<Point2>,
    },
    Layout {
        name: String,
        paper_width_mm: f64,
        paper_height_mm: f64,
    },
    Viewport {
        layout_name: String,
        center: Point2,
        width: f64,
        height: f64,
        view_center: Point2,
        view_scale: f64,
    },
    /// Unknown / third-party proxy entity: preserved bit-for-bit, drawn from proxy wireframe, locked as `Foreign`!
    UnknownOpaque {
        original_entity_type: String,
        bbox: Option<[Point3; 2]>,
        proxy_lines: Vec<Line2>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DraftingRecord {
    pub id: Id,
    pub type_version: u32,
    pub layer_id: Id,
    pub refs: Vec<Ref>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub original_blob_key: Option<String>,
    pub lock: Option<Lock>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ext: BTreeMap<String, serde_json::Value>,
    pub geometry: DraftingGeometry,
}

impl DraftingRecord {
    pub fn new(id: Id, layer_id: Id, geometry: DraftingGeometry) -> Self {
        let lock = match &geometry {
            DraftingGeometry::UnknownOpaque { .. } => {
                Some(Lock::active(LockReason::Foreign, Source::Import))
            }
            _ => None,
        };
        Self {
            id,
            type_version: 1,
            layer_id,
            refs: Vec::new(),
            original_blob_key: None,
            lock,
            ext: BTreeMap::new(),
            geometry,
        }
    }

    pub fn is_locked(&self) -> bool {
        self.lock.as_ref().map(Lock::is_locked).unwrap_or(false)
    }
}

// ---------------------------------------------------------------------------
// Layer 2: Free 3D Shapes & Component Definitions / Instances
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FreeShape {
    pub id: Id,
    pub label: String,
    pub storey: Option<Id>,
    pub faces: FaceSet,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub smart: Option<SmartRecipe>,
    pub refs: Vec<Ref>,
    pub lock: Option<Lock>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentDefinition {
    pub id: Id,
    pub name: String,
    pub shape_ids: Vec<Id>,
    pub drafting_ids: Vec<Id>,
    /// When placed onto a planar face or wall, aligns automatically.
    pub glue_to_face: bool,
    /// Cuts an opening loop in the glued host face.
    pub cuts_opening: bool,
    pub cut_loop_2d: Vec<Point2>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentInstance {
    pub id: Id,
    pub definition_id: Id,
    pub transform: Transform3,
    pub glued_to_shape_face: Option<(Id, u32)>,
    pub lock: Option<Lock>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SectionPlaneRecord {
    pub id: Id,
    pub label: String,
    pub origin: Point3,
    pub normal: [f64; 3],
    pub active: bool,
    pub fill_hatch: String,
}

// ---------------------------------------------------------------------------
// Layer 3: Parametric Building Elements
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Storey {
    pub id: Id,
    pub name: BilingualText,
    pub order: i32,
    pub elevation: Val<f64>,
    pub floor_to_floor: Val<f64>,
    pub plan_transform: Transform2,
    pub heights_confirmed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WallRole {
    Partition,
    LoadBearing,
    ShaftOrCore,
    ProtectedRoom,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WallEnd {
    Start,
    End,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JoinKind {
    L,
    T,
    X,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WallJoin {
    pub at: WallEnd,
    pub wall: Id,
    pub kind: JoinKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Wall {
    pub id: Id,
    pub label: String,
    pub storey: Id,
    pub axis: Vec<Curve2>,
    pub thickness: Val<f64>,
    pub base: Val<f64>,
    pub height: Val<f64>,
    pub exterior: Val<bool>,
    pub role: Val<WallRole>,
    pub joins: Vec<WallJoin>,
    pub refs: Vec<Ref>,
    pub lock: Option<Lock>,
}

impl Wall {
    pub fn primary_line(&self) -> Option<Line2> {
        match self.axis.first()? {
            Curve2::Line(l) => Some(*l),
            other => Some(Line2::new(other.start_point(), other.end_point())),
        }
    }

    pub fn length(&self) -> f64 {
        self.axis.iter().map(Curve2::length).sum()
    }

    /// Evaluates world point & tangent angle `(Point2, rotation_deg)` at `offset_m` along the wall axis!
    pub fn point_and_angle_at_offset(&self, offset_m: f64) -> (Point2, f64) {
        let total = self.length();
        if total <= 1.0e-9 || self.axis.is_empty() {
            return (Point2::new(0.0, 0.0), 0.0);
        }
        let clamped = offset_m.clamp(0.0, total);
        let mut acc = 0.0;
        for seg in &self.axis {
            let slen = seg.length();
            if acc + slen >= clamped || slen <= 1.0e-9 {
                let t = if slen <= 1.0e-9 {
                    0.0
                } else {
                    ((clamped - acc) / slen).clamp(0.0, 1.0)
                };
                let pt = seg.eval(t);
                let deriv = crate::kernel2d::curve_derivative(seg, t);
                let deg = normalize_zero(d_atan2(deriv.y, deriv.x).to_degrees().rem_euclid(360.0));
                return (pt, deg);
            }
            acc += slen;
        }
        let last = self.axis.last().unwrap();
        let pt = last.end_point();
        let deriv = crate::kernel2d::curve_derivative(last, 1.0);
        (
            pt,
            normalize_zero(d_atan2(deriv.y, deriv.x).to_degrees().rem_euclid(360.0)),
        )
    }

    pub fn is_locked(&self) -> bool {
        self.lock.as_ref().map(Lock::is_locked).unwrap_or(false)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpeningKind {
    Door,
    Window,
    Void,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwingSide {
    Left,
    Right,
    Double,
    Sliding,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Swing {
    pub hinge: SwingSide,
    /// `+1` opens toward left normal of wall axis, `-1` toward right normal.
    pub toward_left: bool,
    pub angle_deg: f64,
}

/// Parametric Opening hosted on a `Wall` at `offset` metres from the wall's start.
/// Note: `clear_width` is never equated to nominal `width` without evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Opening {
    pub id: Id,
    pub label: String,
    pub storey: Id,
    pub host: Id,
    /// Distance in metres from host wall start to opening center.
    pub offset: f64,
    pub kind: OpeningKind,
    pub width: Val<f64>,
    pub clear_width: Option<Val<f64>>,
    pub height: Val<f64>,
    pub sill: Val<f64>,
    pub swing: Option<Swing>,
    pub blast: bool,
    /// Derived world center `[x, y]` updated whenever host wall moves!
    pub derived_center: Point2,
    /// Derived orientation in degrees updated whenever host wall rotates/moves!
    pub derived_rotation_deg: f64,
    pub refs: Vec<Ref>,
    pub lock: Option<Lock>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Slab {
    pub id: Id,
    pub label: String,
    pub storey: Id,
    pub outline: Vec<Curve2>,
    pub thickness: Val<f64>,
    #[serde(default)]
    pub top_offset: f64,
    pub holes: Vec<Vec<Curve2>>,
    pub refs: Vec<Ref>,
    pub lock: Option<Lock>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoofForm {
    Flat,
    Shed,
    Gable,
    Hip,
    Complex,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Roof {
    pub id: Id,
    pub label: String,
    pub storey: Id,
    pub outline: Vec<Curve2>,
    pub form: RoofForm,
    pub pitch: Option<Val<f64>>,
    pub refs: Vec<Ref>,
    pub lock: Option<Lock>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Flight {
    pub start: Point2,
    pub end: Point2,
    pub risers: u32,
    pub width_m: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stair {
    pub id: Id,
    pub label: String,
    pub storey: Id,
    pub to_storey: Option<Id>,
    pub flights: Vec<Flight>,
    pub riser: Val<f64>,
    pub tread: Val<f64>,
    pub width: Val<f64>,
    pub refs: Vec<Ref>,
    pub lock: Option<Lock>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Railing {
    pub id: Id,
    pub label: String,
    pub storey: Id,
    pub points: Vec<Point2>,
    pub height: Val<f64>,
    pub at: String,
    pub room: Option<Id>,
    pub refs: Vec<Ref>,
    pub lock: Option<Lock>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fixture {
    pub id: Id,
    pub label: String,
    pub storey: Id,
    pub kind: String,
    pub room: Option<Id>,
    pub position: Point2,
    pub rotation_deg: f64,
    pub width_m: f64,
    pub depth_m: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height_m: Option<f64>,
    #[serde(default)]
    pub sill_m: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WallSide {
    Left,
    Right,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpaceBoundaryEdge {
    pub wall: Id,
    pub side: WallSide,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Space {
    pub id: Id,
    pub label: String,
    pub storey: Id,
    pub name: String,
    /// When non-empty, `polygon`, `area_m2`, and `min_width_m` recompute automatically whenever any bounding wall moves!
    pub boundary: Vec<SpaceBoundaryEdge>,
    pub polygon: Vec<Point2>,
    pub area_m2: f64,
    pub min_width_m: f64,
    pub use_kind: Val<String>,
    pub wet_kind: Option<String>,
    pub mech_vent: bool,
    pub ceiling: Val<f64>,
    pub stated_area: Option<Val<f64>>,
    pub refs: Vec<Ref>,
    pub lock: Option<Lock>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BuildingModel {
    pub storeys: BTreeMap<Id, Storey>,
    pub walls: BTreeMap<Id, Wall>,
    pub openings: BTreeMap<Id, Opening>,
    pub slabs: BTreeMap<Id, Slab>,
    pub roofs: BTreeMap<Id, Roof>,
    pub stairs: BTreeMap<Id, Stair>,
    pub railings: BTreeMap<Id, Railing>,
    pub fixtures: BTreeMap<Id, Fixture>,
    pub spaces: BTreeMap<Id, Space>,
}

/// File read/write loss & preservation report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileReportCounts {
    pub understood: usize,
    pub kept_opaque: usize,
    pub approximated: usize,
    pub lost: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileReportItem {
    pub status: String,
    pub handle: String,
    pub entity_type: String,
    pub sheet: String,
    pub message_he: String,
    pub message_en: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileReport {
    pub codec: String,
    pub codec_version: String,
    pub format: String,
    pub format_version: String,
    pub operation: String,
    pub counts: FileReportCounts,
    pub items: Vec<FileReportItem>,
    pub font_substitutions: Vec<String>,
    pub warnings: Vec<BilingualText>,
}

/// Identifies an entity whose `storey` (or `to_storey`) references a missing `Storey` ID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrphanStoreyRef {
    pub collection: String,
    pub entity_id: Id,
    pub label: String,
    pub storey_id: Id,
}

#[inline(never)]
fn push_orphan_warning(out: &mut Vec<BilingualText>, o: OrphanStoreyRef) {
    let mut he = String::with_capacity(64);
    he.push_str("קומה חסרה ");
    he.push_str(&o.storey_id);
    he.push_str(": ");
    he.push_str(&o.collection);
    he.push(' ');
    he.push_str(&o.label);
    let mut en = String::with_capacity(64);
    en.push_str(&o.collection);
    en.push_str(" '");
    en.push_str(&o.label);
    en.push_str("' missing storey '");
    en.push_str(&o.storey_id);
    en.push('\'');
    out.push(BilingualText::new(he, en));
}
/// The single Canonical Document behind all 2D, 3D, companion, and compliance views.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalDocument {
    pub schema_version: u32,
    pub engine_version: String,
    pub units: Units,
    pub survey_offset: [f64; 3],
    pub tolerance_m: f64,
    pub layers: BTreeMap<Id, Layer>,
    pub drafting: BTreeMap<Id, DraftingRecord>,
    pub shapes: BTreeMap<Id, FreeShape>,
    pub definitions: BTreeMap<Id, ComponentDefinition>,
    pub instances: BTreeMap<Id, ComponentInstance>,
    pub section_planes: BTreeMap<Id, SectionPlaneRecord>,
    pub building: BuildingModel,
}

impl Default for CanonicalDocument {
    fn default() -> Self {
        Self::new(Units::M)
    }
}

impl CanonicalDocument {
    pub fn new(units: Units) -> Self {
        let mut layers = BTreeMap::new();
        let l0 = Layer::default_zero();
        layers.insert(l0.id.clone(), l0);
        Self {
            schema_version: SCHEMA_VERSION,
            engine_version: ENGINE_VERSION.to_string(),
            units,
            survey_offset: [0.0, 0.0, 0.0],
            tolerance_m: 0.001,
            layers,
            drafting: BTreeMap::new(),
            shapes: BTreeMap::new(),
            definitions: BTreeMap::new(),
            instances: BTreeMap::new(),
            section_planes: BTreeMap::new(),
            building: BuildingModel::default(),
        }
    }

    pub fn default_layer_id(&self) -> Id {
        self.layers
            .keys()
            .next()
            .cloned()
            .unwrap_or_else(|| deterministic_id("layer:0"))
    }

    /// Deterministic SHA-256 hash of the entire canonical document state.
    pub fn version_hash(&self) -> String {
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        sha256_hex(&bytes)
    }

    /// Returns every entity across all `building` collections (`walls`, `openings`,
    /// `slabs`, `roofs`, `stairs` including `to_storey`, `railings`, `fixtures`, `spaces`)
    /// and `shapes` whose `storey` ID is absent from `building.storeys`.
    #[inline(never)]
    pub fn find_orphaned_storeys(&self) -> Vec<OrphanStoreyRef> {
        #[inline(never)]
        fn push_if_missing(
            storeys: &BTreeMap<Id, Storey>,
            out: &mut Vec<OrphanStoreyRef>,
            collection: &str,
            id: &str,
            label: &str,
            sid: &str,
        ) {
            if !storeys.contains_key(sid) {
                out.push(OrphanStoreyRef {
                    collection: collection.into(),
                    entity_id: id.into(),
                    label: label.into(),
                    storey_id: sid.into(),
                });
            }
        }

        let mut o = Vec::new();
        let s = &self.building.storeys;
        for (id, w) in &self.building.walls {
            push_if_missing(s, &mut o, "walls", id, &w.label, &w.storey);
        }
        for (id, op) in &self.building.openings {
            push_if_missing(s, &mut o, "openings", id, &op.label, &op.storey);
        }
        for (id, sl) in &self.building.slabs {
            push_if_missing(s, &mut o, "slabs", id, &sl.label, &sl.storey);
        }
        for (id, rf) in &self.building.roofs {
            push_if_missing(s, &mut o, "roofs", id, &rf.label, &rf.storey);
        }
        for (id, st) in &self.building.stairs {
            push_if_missing(s, &mut o, "stairs", id, &st.label, &st.storey);
            if let Some(to_sid) = &st.to_storey {
                push_if_missing(s, &mut o, "stairs.to_storey", id, &st.label, to_sid);
            }
        }
        for (id, rl) in &self.building.railings {
            push_if_missing(s, &mut o, "railings", id, &rl.label, &rl.storey);
        }
        for (id, fx) in &self.building.fixtures {
            push_if_missing(s, &mut o, "fixtures", id, &fx.label, &fx.storey);
        }
        for (id, sp) in &self.building.spaces {
            push_if_missing(s, &mut o, "spaces", id, &sp.label, &sp.storey);
        }
        for (id, sh) in &self.shapes {
            if let Some(sid) = &sh.storey {
                push_if_missing(s, &mut o, "shapes", id, &sh.label, sid);
            }
        }
        o
    }

    /// Validates that every `storey` reference across `building` and `shapes`
    /// resolves to an existing entry in `building.storeys`.
    pub fn validate_storey_refs(&self) -> Result<(), Vec<OrphanStoreyRef>> {
        let orphans = self.find_orphaned_storeys();
        if orphans.is_empty() {
            Ok(())
        } else {
            Err(orphans)
        }
    }

    /// Generates a summary `FileReport` reflecting understood vs `UnknownOpaque` records.
    pub fn make_file_report(&self, format: &str, operation: &str) -> FileReport {
        let mut understood = 0usize;
        let mut kept_opaque = 0usize;
        let mut items = Vec::new();
        for rec in self.drafting.values() {
            match &rec.geometry {
                DraftingGeometry::UnknownOpaque {
                    original_entity_type,
                    ..
                } => {
                    kept_opaque += 1;
                    let handle = rec
                        .refs
                        .first()
                        .and_then(|r| r.handles.first())
                        .cloned()
                        .unwrap_or_else(|| rec.id.clone());
                    items.push(FileReportItem {
                        status: "kept_opaque".into(),
                        handle,
                        entity_type: original_entity_type.clone(),
                        sheet: "Model".into(),
                        message_he: "עצם חיצוני נשמר כפי שהוא ללא שינוי".into(),
                        message_en: "Foreign proxy entity preserved bit-for-bit".into(),
                    });
                }
                _ => understood += 1,
            }
        }
        understood += self.shapes.len()
            + self.building.walls.len()
            + self.building.openings.len()
            + self.building.spaces.len()
            + self.building.slabs.len()
            + self.building.roofs.len()
            + self.building.stairs.len();

        let mut warnings = Vec::new();
        for o in self.find_orphaned_storeys() {
            push_orphan_warning(&mut warnings, o);
        }

        FileReport {
            codec: "nimer-geom".into(),
            codec_version: ENGINE_VERSION.into(),
            format: format.into(),
            format_version: format!("schema-v{SCHEMA_VERSION}"),
            operation: operation.into(),
            counts: FileReportCounts {
                understood,
                kept_opaque,
                approximated: 0,
                lost: 0,
            },
            items,
            font_substitutions: Vec::new(),
            warnings,
        }
    }

    // -----------------------------------------------------------------------
    // Topological Consequence Propagation Engine
    // -----------------------------------------------------------------------

    /// Translates or replaces a wall's axis, automatically healing L/T/X joined neighbor
    /// wall endpoints, updating hosted openings, recomputing bound room polygons & areas,
    /// and updating/flagging attached associative dimensions!
    ///
    /// Returns `(followed_ids, areas_before_after)`.
    pub fn propagate_wall_change(
        &mut self,
        wall_id: &str,
        old_line: Option<Line2>,
        new_line: Line2,
    ) -> (Vec<Id>, BTreeMap<Id, (f64, f64)>) {
        let mut followed: Vec<Id> = Vec::new();
        let mut areas_ba: BTreeMap<Id, (f64, f64)> = BTreeMap::new();

        // Snapshot areas before
        for (sid, sp) in &self.building.spaces {
            if sp.boundary.iter().any(|b| b.wall == wall_id) {
                areas_ba.insert(sid.clone(), (sp.area_m2, sp.area_m2));
            }
        }

        // 1. Update L / T joined walls so corners stay closed!
        if let Some(prev_l) = old_line {
            let joins = self
                .building
                .walls
                .get(wall_id)
                .map(|w| w.joins.clone())
                .unwrap_or_default();
            let neighbor_ids: Vec<Id> = self
                .building
                .walls
                .keys()
                .filter(|id| id.as_str() != wall_id)
                .cloned()
                .collect();

            for nid in neighbor_ids {
                let Some(nline) = self.building.walls.get(&nid).and_then(Wall::primary_line) else {
                    continue;
                };
                // Check explicit join OR geometric endpoint touch on `prev_l`
                let joined_explicitly = joins.iter().any(|j| j.wall == nid)
                    || self.building.walls[&nid]
                        .joins
                        .iter()
                        .any(|j| j.wall == wall_id);
                let start_on_prev = point_near_infinite_or_segment(nline.start, prev_l, 0.15);
                let end_on_prev = point_near_infinite_or_segment(nline.end, prev_l, 0.15);

                if !joined_explicitly && !start_on_prev && !end_on_prev {
                    continue;
                }
                // Intersect infinite line of `nline` with infinite line of `new_line`
                if let Some(ix_pt) = infinite_line_intersection(nline, new_line) {
                    let mut updated_nline = nline;
                    let mut touched = false;
                    if start_on_prev
                        || (joined_explicitly
                            && nline
                                .start
                                .distance(prev_l.start)
                                .min(nline.start.distance(prev_l.end))
                                <= nline
                                    .end
                                    .distance(prev_l.start)
                                    .min(nline.end.distance(prev_l.end)))
                    {
                        if updated_nline.start.distance(ix_pt) > 1.0e-7 {
                            updated_nline.start = ix_pt;
                            touched = true;
                        }
                    } else if (end_on_prev || joined_explicitly)
                        && updated_nline.end.distance(ix_pt) > 1.0e-7
                    {
                        updated_nline.end = ix_pt;
                        touched = true;
                    }
                    if touched {
                        if let Some(nw) = self.building.walls.get_mut(&nid) {
                            nw.axis = vec![Curve2::Line(updated_nline)];
                            followed.push(nid.clone());
                        }
                    }
                }
            }
        }

        // 2. Recompute all hosted openings on `wall_id` and any stretched neighbor walls
        let affected_walls: Vec<Id> = core::iter::once(wall_id.to_string())
            .chain(followed.iter().cloned())
            .collect();
        self.recompute_hosted_openings(&affected_walls, &mut followed);

        // 3. Recompute all bound spaces
        self.recompute_spaces(&mut followed, &mut areas_ba);

        // 4. Update or flag associative dimensions attached to `wall_id` or `followed`
        self.recompute_associative_dimensions(&affected_walls, old_line, new_line, &mut followed);

        followed.sort();
        followed.dedup();
        (followed, areas_ba)
    }

    pub fn recompute_all_topology(&mut self) {
        let all_walls: Vec<Id> = self.building.walls.keys().cloned().collect();
        let mut followed = Vec::new();
        let mut areas = BTreeMap::new();
        self.recompute_wall_joins();
        self.recompute_hosted_openings(&all_walls, &mut followed);
        self.recompute_spaces(&mut followed, &mut areas);
    }

    /// Detects L, T, and X joins among walls on the same storey within tolerance.
    pub fn recompute_wall_joins(&mut self) {
        let tol = self.tolerance_m.max(0.05);
        let wall_ids: Vec<Id> = self.building.walls.keys().cloned().collect();
        let mut joins_map: BTreeMap<Id, Vec<WallJoin>> = BTreeMap::new();

        for i in 0..wall_ids.len() {
            for j in (i + 1)..wall_ids.len() {
                let wa = &self.building.walls[&wall_ids[i]];
                let wb = &self.building.walls[&wall_ids[j]];
                if wa.storey != wb.storey {
                    continue;
                }
                let (Some(la), Some(lb)) = (wa.primary_line(), wb.primary_line()) else {
                    continue;
                };
                let half_t = 0.5 * (wa.thickness.value + wb.thickness.value) + tol;

                // Endpoint-to-endpoint -> L join
                for (end_a, pa) in [(WallEnd::Start, la.start), (WallEnd::End, la.end)] {
                    for (end_b, pb) in [(WallEnd::Start, lb.start), (WallEnd::End, lb.end)] {
                        if pa.distance(pb) <= half_t {
                            joins_map.entry(wa.id.clone()).or_default().push(WallJoin {
                                at: end_a,
                                wall: wb.id.clone(),
                                kind: JoinKind::L,
                            });
                            joins_map.entry(wb.id.clone()).or_default().push(WallJoin {
                                at: end_b,
                                wall: wa.id.clone(),
                                kind: JoinKind::L,
                            });
                        }
                    }
                }

                // Endpoint-to-interior -> T join
                for (end_a, pa) in [(WallEnd::Start, la.start), (WallEnd::End, la.end)] {
                    let (t, proj) = lb.project(pa);
                    if t > 0.05 && t < 0.95 && pa.distance(proj) <= half_t {
                        joins_map.entry(wa.id.clone()).or_default().push(WallJoin {
                            at: end_a,
                            wall: wb.id.clone(),
                            kind: JoinKind::T,
                        });
                    }
                }
                for (end_b, pb) in [(WallEnd::Start, lb.start), (WallEnd::End, lb.end)] {
                    let (t, proj) = la.project(pb);
                    if t > 0.05 && t < 0.95 && pb.distance(proj) <= half_t {
                        joins_map.entry(wb.id.clone()).or_default().push(WallJoin {
                            at: end_b,
                            wall: wa.id.clone(),
                            kind: JoinKind::T,
                        });
                    }
                }

                // Interior crossing -> X join
                for ix in intersect_curves(&Curve2::Line(la), &Curve2::Line(lb), tol) {
                    if let CurveIntersection::Point { t1, t2, .. } = ix {
                        if t1 > 0.05 && t1 < 0.95 && t2 > 0.05 && t2 < 0.95 {
                            joins_map.entry(wa.id.clone()).or_default().push(WallJoin {
                                at: WallEnd::Start,
                                wall: wb.id.clone(),
                                kind: JoinKind::X,
                            });
                            joins_map.entry(wb.id.clone()).or_default().push(WallJoin {
                                at: WallEnd::Start,
                                wall: wa.id.clone(),
                                kind: JoinKind::X,
                            });
                        }
                    }
                }
            }
        }

        for (wid, wall) in &mut self.building.walls {
            wall.joins = joins_map.remove(wid).unwrap_or_default();
        }
    }

    fn recompute_hosted_openings(&mut self, wall_ids: &[Id], followed: &mut Vec<Id>) {
        let opening_ids: Vec<Id> = self.building.openings.keys().cloned().collect();
        for oid in opening_ids {
            let host_id = self.building.openings[&oid].host.clone();
            if !wall_ids.contains(&host_id) {
                continue;
            }
            let Some(wall) = self.building.walls.get(&host_id) else {
                continue;
            };
            let wlen = wall.length();
            let half_w = 0.5 * self.building.openings[&oid].width.value;
            let clamped_offset = if wlen >= 2.0 * half_w {
                self.building.openings[&oid]
                    .offset
                    .clamp(half_w, wlen - half_w)
            } else {
                (wlen * 0.5).max(0.0)
            };
            let (pt, rot) = wall.point_and_angle_at_offset(clamped_offset);
            if let Some(op) = self.building.openings.get_mut(&oid) {
                op.offset = normalize_zero(clamped_offset);
                op.derived_center = pt;
                op.derived_rotation_deg = rot;
                followed.push(oid);
            }
        }
    }

    /// Recomputes every `Space` whose `boundary` references `Wall`s by intersecting the
    /// inward-offset wall face lines (`side: Left` -> `+thickness/2`, `side: Right` -> `-thickness/2`).
    pub fn recompute_spaces(
        &mut self,
        followed: &mut Vec<Id>,
        areas_ba: &mut BTreeMap<Id, (f64, f64)>,
    ) {
        let space_ids: Vec<Id> = self.building.spaces.keys().cloned().collect();
        for sid in space_ids {
            let boundary = self.building.spaces[&sid].boundary.clone();
            let before_area = self.building.spaces[&sid].area_m2;
            let mut new_poly: Option<Vec<Point2>> = None;

            if boundary.len() >= 3 {
                let mut offset_lines: Vec<Line2> = Vec::with_capacity(boundary.len());
                let mut all_valid = true;
                for edge in &boundary {
                    let Some(wall) = self.building.walls.get(&edge.wall) else {
                        all_valid = false;
                        break;
                    };
                    let Some(base_curve) = wall.axis.first() else {
                        all_valid = false;
                        break;
                    };
                    let signed_offset = match edge.side {
                        WallSide::Left => 0.5 * wall.thickness.value,
                        WallSide::Right => -0.5 * wall.thickness.value,
                    };
                    match offset_curve(base_curve, signed_offset, self.tolerance_m) {
                        Some(Curve2::Line(l)) => offset_lines.push(l),
                        Some(other) => {
                            offset_lines.push(Line2::new(other.start_point(), other.end_point()))
                        }
                        None => {
                            all_valid = false;
                            break;
                        }
                    }
                }

                if all_valid && offset_lines.len() >= 3 {
                    let n = offset_lines.len();
                    let mut corners = Vec::with_capacity(n);
                    for i in 0..n {
                        let l_prev = offset_lines[(i + n - 1) % n];
                        let l_curr = offset_lines[i];
                        if let Some(pt) = infinite_line_intersection(l_prev, l_curr) {
                            corners.push(pt);
                        } else {
                            corners.push(l_prev.end.midpoint(l_curr.start));
                        }
                    }
                    new_poly = Some(corners);
                }
            }

            if let Some(sp) = self.building.spaces.get_mut(&sid) {
                if let Some(poly) = new_poly {
                    let changed = poly != sp.polygon;
                    sp.polygon = poly;
                    sp.area_m2 =
                        normalize_zero(libm::round(polygon_area(&sp.polygon) * 10000.0) / 10000.0);
                    sp.min_width_m = normalize_zero(
                        libm::round(polygon_min_width(&sp.polygon) * 1000.0) / 1000.0,
                    );
                    // Update stated_area automatically ONLY if it was previously equal to measured area (`whatif.py` rule!)
                    if let Some(stated) = &mut sp.stated_area {
                        if (stated.value - before_area).abs() <= (0.02 * before_area).max(0.05)
                            && stated.source != Source::Drawing
                        {
                            stated.value = normalize_zero(libm::round(sp.area_m2 * 100.0) / 100.0);
                        }
                    }
                    if changed || (sp.area_m2 - before_area).abs() > 1.0e-6 {
                        followed.push(sid.clone());
                        areas_ba
                            .entry(sid)
                            .and_modify(|e| e.1 = sp.area_m2)
                            .or_insert((before_area, sp.area_m2));
                    }
                } else if sp.polygon.len() >= 3 {
                    sp.area_m2 =
                        normalize_zero(libm::round(polygon_area(&sp.polygon) * 10000.0) / 10000.0);
                    sp.min_width_m = normalize_zero(
                        libm::round(polygon_min_width(&sp.polygon) * 1000.0) / 1000.0,
                    );
                }
            }
        }
    }

    fn recompute_associative_dimensions(
        &mut self,
        affected_walls: &[Id],
        old_line: Option<Line2>,
        new_line: Line2,
        followed: &mut Vec<Id>,
    ) {
        let delta: Option<Vec2> = old_line.map(|ol| {
            let old_mid = ol.start.midpoint(ol.end);
            let new_mid = new_line.start.midpoint(new_line.end);
            new_mid - old_mid
        });

        let draft_ids: Vec<Id> = self.drafting.keys().cloned().collect();
        for did in draft_ids {
            let Some(rec) = self.drafting.get_mut(&did) else {
                continue;
            };
            if let DraftingGeometry::Dimension {
                p1,
                p2,
                drawn_value,
                written_override,
                associated_ids,
                flagged_manual_override,
                ..
            } = &mut rec.geometry
            {
                let linked = associated_ids.iter().any(|id| affected_walls.contains(id));
                if !linked {
                    continue;
                }
                if let (Some(ol), Some(dvec)) = (old_line, delta) {
                    if point_near_infinite_or_segment(*p1, ol, 0.25) {
                        *p1 = (*p1 + dvec).normalized();
                    } else if point_near_infinite_or_segment(*p2, ol, 0.25) {
                        *p2 = (*p2 + dvec).normalized();
                    }
                }
                *drawn_value = normalize_zero(p1.distance(*p2));
                let is_auto = written_override.trim().is_empty() || written_override.trim() == "<>";
                if !is_auto {
                    // Never recalculate typed manual text in silence: flag it!
                    *flagged_manual_override = true;
                }
                followed.push(did);
            }
        }
    }
}

fn point_near_infinite_or_segment(pt: Point2, seg: Line2, tol: f64) -> bool {
    let (_, proj) = seg.project(pt);
    pt.distance(proj) <= tol
}

pub fn infinite_line_intersection(l1: Line2, l2: Line2) -> Option<Point2> {
    let r = l1.end - l1.start;
    let s = l2.end - l2.start;
    let rxs = r.cross(s);
    if rxs.abs() <= 1.0e-10 {
        return None;
    }
    let t = (l2.start - l1.start).cross(s) / rxs;
    Some(l1.eval(t))
}
