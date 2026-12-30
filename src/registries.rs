//! The 6 Extensible Registries (`FormatRegistry`, `EntityTypeRegistry`,
//! `CommandRegistry`, `ToolRegistry`, `RenderPassRegistry`, `CheckRegistry`)
//! and all Built-in Commands (Legacy `whatif.py` + Level A/B 2D Drafting +
//! Level A/B 3D Modelling & Parametric Building Commands).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::document::{
    deterministic_id, BilingualText, CanonicalDocument, ComponentDefinition, ComponentInstance,
    Confidence, DraftingGeometry, DraftingRecord, Flight, FreeShape, Id, Lock, LockReason, Opening,
    OpeningKind, Railing, Roof, RoofForm, SectionPlaneRecord, Slab, Source, Space, Stair, Storey,
    Swing, SwingSide, UnlockRecord, Val, Wall, WallRole, ENGINE_VERSION,
};
use crate::kernel2d::{
    break_curve, chamfer_lines, extend_curve, fillet_lines, join_curves, offset_curve, trim_curve,
    Arc2, Circle2, Curve2, Ellipse2, Line2, NurbsCurve2, PlanarArrangement, Polyline2,
    PolylineVertex2,
};
use crate::math::{
    d_atan2, d_cos, d_sin, normalize_zero, polygon_area, polygon_min_width, Plane3, Point2, Point3,
    Transform3, Vec2, Vec3,
};
use crate::oplog::{diff_documents_to_ops, Consequences, ExecutionContext, Op, Transaction};
use crate::radial3d::{FaceSet, SmartRecipe};

// ---------------------------------------------------------------------------
// 1. FormatRegistry
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatCapabilities {
    pub read: bool,
    pub write: bool,
    pub patch_in_place: bool,
    pub solids: bool,
    pub keeps_unknown_opaque: bool,
    pub versions: Vec<String>,
}

pub type SniffFn = fn(&[u8]) -> Confidence;

#[derive(Clone)]
pub struct FormatEntry {
    pub id: String,
    pub version: String,
    pub label: BilingualText,
    pub extensions: Vec<String>,
    pub capabilities: FormatCapabilities,
    pub sniff: SniffFn,
}

#[derive(Default, Clone)]
pub struct FormatRegistry {
    entries: BTreeMap<String, FormatEntry>,
}

impl FormatRegistry {
    pub fn new_with_builtins() -> Self {
        let mut reg = Self::default();
        reg.register(FormatEntry {
            id: "canonical-json".into(),
            version: ENGINE_VERSION.into(),
            label: BilingualText::new("מסמך קנוני של נימר", "Nimer Canonical Document JSON"),
            extensions: vec!["json".into()],
            capabilities: FormatCapabilities {
                read: true,
                write: true,
                patch_in_place: true,
                solids: true,
                keeps_unknown_opaque: true,
                versions: vec!["1".into()],
            },
            sniff: |head| {
                if head.starts_with(b"{") {
                    Confidence::Medium
                } else {
                    Confidence::Low
                }
            },
        });
        reg.register(FormatEntry {
            id: "glb".into(),
            version: "2.0".into(),
            label: BilingualText::new("מודל תלת־ממדי GLB", "Binary glTF 2.0 (GLB)"),
            extensions: vec!["glb".into()],
            capabilities: FormatCapabilities {
                read: false,
                write: true,
                patch_in_place: false,
                solids: true,
                keeps_unknown_opaque: false,
                versions: vec!["2.0".into()],
            },
            sniff: |head| {
                if head.starts_with(b"glTF") {
                    Confidence::High
                } else {
                    Confidence::Low
                }
            },
        });
        reg.register(FormatEntry {
            id: "obj".into(),
            version: "1.0".into(),
            label: BilingualText::new("רשת תלת־ממדית OBJ", "Wavefront OBJ Mesh"),
            extensions: vec!["obj".into()],
            capabilities: FormatCapabilities {
                read: false,
                write: true,
                patch_in_place: false,
                solids: true,
                keeps_unknown_opaque: false,
                versions: vec!["1.0".into()],
            },
            sniff: |_| Confidence::Low,
        });
        reg.register(FormatEntry {
            id: "stl".into(),
            version: "1.0".into(),
            label: BilingualText::new("מודל להדפסה STL", "Binary Stereolithography (STL)"),
            extensions: vec!["stl".into()],
            capabilities: FormatCapabilities {
                read: false,
                write: true,
                patch_in_place: false,
                solids: true,
                keeps_unknown_opaque: false,
                versions: vec!["binary".into()],
            },
            sniff: |_| Confidence::Low,
        });
        reg
    }

    pub fn register(&mut self, entry: FormatEntry) {
        self.entries.insert(entry.id.clone(), entry);
    }

    pub fn get(&self, id: &str) -> Option<&FormatEntry> {
        self.entries.get(id)
    }

    pub fn list(&self) -> Vec<&FormatEntry> {
        self.entries.values().collect()
    }
}

// ---------------------------------------------------------------------------
// 2. EntityTypeRegistry
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityTypeEntry {
    pub type_name: String,
    pub schema_version: u32,
    pub layer_family: String,
    pub label: BilingualText,
    pub editable_properties: Vec<String>,
    pub supports_snaps: bool,
    pub supports_grips: bool,
}

#[derive(Default, Clone)]
pub struct EntityTypeRegistry {
    entries: BTreeMap<String, EntityTypeEntry>,
}

impl EntityTypeRegistry {
    pub fn new_with_builtins() -> Self {
        let mut reg = Self::default();
        let specs = [
            ("drafting.line", "drafting", "קו", "Line", true, true),
            (
                "drafting.polyline",
                "drafting",
                "פולילקו",
                "Polyline",
                true,
                true,
            ),
            ("drafting.arc", "drafting", "קשת", "Arc", true, true),
            ("drafting.circle", "drafting", "מעגל", "Circle", true, true),
            (
                "drafting.ellipse",
                "drafting",
                "אליפסה",
                "Ellipse",
                true,
                true,
            ),
            (
                "drafting.nurbs_spline",
                "drafting",
                "עקום ספליין",
                "NURBS Spline",
                true,
                true,
            ),
            ("drafting.text", "drafting", "טקסט", "Text", true, true),
            (
                "drafting.mtext",
                "drafting",
                "טקסט עשיר",
                "Rich MText",
                true,
                true,
            ),
            (
                "drafting.dimension",
                "drafting",
                "מידה",
                "Dimension",
                true,
                true,
            ),
            (
                "drafting.leader",
                "drafting",
                "חץ הפניה",
                "Leader",
                true,
                true,
            ),
            (
                "drafting.hatch",
                "drafting",
                "קיווקוו",
                "Hatch",
                false,
                true,
            ),
            (
                "drafting.block_insert",
                "drafting",
                "מופע בלוק",
                "Block Insert",
                true,
                true,
            ),
            ("drafting.table", "drafting", "טבלה", "Table", true, true),
            (
                "drafting.revcloud",
                "drafting",
                "ענן תיקון",
                "Revision Cloud",
                false,
                true,
            ),
            (
                "drafting.wipeout",
                "drafting",
                "מיסוך",
                "Wipeout Mask",
                true,
                true,
            ),
            (
                "drafting.unknown_opaque",
                "drafting",
                "עצם חיצוני שמור",
                "Preserved Foreign Entity",
                false,
                false,
            ),
            (
                "shape.free_shape",
                "shapes",
                "צורה תלת־ממדית חופשית",
                "Free 3D Shape",
                true,
                true,
            ),
            (
                "component.definition",
                "components",
                "הגדרת רכיב",
                "Component Definition",
                false,
                false,
            ),
            (
                "component.instance",
                "components",
                "מופע רכיב",
                "Component Instance",
                true,
                true,
            ),
            (
                "building.storey",
                "building",
                "קומה",
                "Storey",
                false,
                false,
            ),
            ("building.wall", "building", "קיר", "Wall", true, true),
            ("building.opening", "building", "פתח", "Opening", true, true),
            (
                "building.slab",
                "building",
                "תקרה / רצפה",
                "Slab",
                true,
                true,
            ),
            ("building.roof", "building", "גג", "Roof", true, true),
            ("building.stair", "building", "מדרגות", "Stair", true, true),
            (
                "building.railing",
                "building",
                "מעקה",
                "Railing",
                true,
                true,
            ),
            (
                "building.space",
                "building",
                "חלל / חדר",
                "Space / Room",
                true,
                true,
            ),
        ];
        for (name, fam, he, en, snaps, grips) in specs {
            reg.register(EntityTypeEntry {
                type_name: name.into(),
                schema_version: 1,
                layer_family: fam.into(),
                label: BilingualText::new(he, en),
                editable_properties: vec!["layer_id".into(), "lock".into()],
                supports_snaps: snaps,
                supports_grips: grips,
            });
        }
        reg
    }

    pub fn register(&mut self, entry: EntityTypeEntry) {
        self.entries.insert(entry.type_name.clone(), entry);
    }

    pub fn get(&self, name: &str) -> Option<&EntityTypeEntry> {
        self.entries.get(name)
    }

    pub fn list(&self) -> Vec<&EntityTypeEntry> {
        self.entries.values().collect()
    }
}

// ---------------------------------------------------------------------------
// 3. CommandRegistry
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionTier {
    Reading,
    Own,
    AlwaysAsk,
}

/// Every command explicitly states its behavior on `UnknownOpaque` entities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnknownOpaquePolicy {
    LeaveAloneRefuseEdit,
    DeleteWholeOnlyWhenUnlocked,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandError {
    pub code: String,
    pub message: BilingualText,
}

impl CommandError {
    pub fn new(code: impl Into<String>, he: impl Into<String>, en: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: BilingualText::new(he, en),
        }
    }

    pub fn bad_param(detail: impl Into<String>) -> Self {
        let d = detail.into();
        Self::new(
            "bad_value",
            format!("פרמטר לא תקין: {d}"),
            format!("Invalid parameter: {d}"),
        )
    }

    pub fn not_found(kind: &str, id: &str) -> Self {
        Self::new(
            format!("unknown_{kind}"),
            format!("העצם {id} ({kind}) לא נמצא"),
            format!("{kind} '{id}' not found"),
        )
    }

    pub fn locked(id: &str, why: &str) -> Self {
        Self::new(
            "entity_locked",
            format!("העצם {id} נעול ({why}) ואין לשנותו ללא פתיחת נעילה מפורשת"),
            format!(
                "Entity '{id}' is locked ({why}) and cannot be modified without explicit unlock"
            ),
        )
    }
}

pub type CommandExecFn = fn(
    &CanonicalDocument,
    &Value,
    &ExecutionContext,
) -> Result<(CanonicalDocument, Consequences), CommandError>;

#[derive(Clone)]
pub struct CommandSpec {
    pub name: String,
    pub aliases: Vec<String>,
    pub category: String,
    pub label: BilingualText,
    pub permission_tier: PermissionTier,
    pub unknown_policy: UnknownOpaquePolicy,
    pub json_schema: Value,
    pub exec: CommandExecFn,
}

#[derive(Default, Clone)]
pub struct CommandRegistry {
    commands: BTreeMap<String, CommandSpec>,
    alias_to_name: BTreeMap<String, String>,
}

impl CommandRegistry {
    pub fn new_with_builtins() -> Self {
        let mut reg = Self::default();
        register_legacy_whatif_commands(&mut reg);
        register_drafting_2d_commands(&mut reg);
        register_modify_2d_commands(&mut reg);
        register_model3d_and_building_commands(&mut reg);
        reg
    }

    pub fn register(&mut self, spec: CommandSpec) {
        for alias in &spec.aliases {
            self.alias_to_name
                .insert(alias.to_lowercase(), spec.name.clone());
        }
        self.commands.insert(spec.name.clone(), spec);
    }

    pub fn resolve(&self, name_or_alias: &str) -> Option<&CommandSpec> {
        if let Some(s) = self.commands.get(name_or_alias) {
            return Some(s);
        }
        let lower = name_or_alias.to_lowercase();
        if let Some(canonical) = self.alias_to_name.get(&lower) {
            return self.commands.get(canonical);
        }
        None
    }

    pub fn list(&self) -> Vec<&CommandSpec> {
        self.commands.values().collect()
    }

    /// Executes a command deterministically on `&CanonicalDocument` without mutating it in-place on failure,
    /// returning a complete `Transaction` with atomic `ops`, exact `inverse_ops`, and `Consequences`.
    pub fn execute(
        &self,
        doc: &CanonicalDocument,
        name_or_alias: &str,
        params: Value,
        ctx: &ExecutionContext,
    ) -> Result<(CanonicalDocument, Transaction), CommandError> {
        let spec = self.resolve(name_or_alias).ok_or_else(|| {
            CommandError::new(
                "unknown_command",
                format!("פקודה לא מוכרת: {name_or_alias}"),
                format!("Unknown command: {name_or_alias}"),
            )
        })?;

        let base_hash = doc.version_hash();
        let (next_doc, consequences) = (spec.exec)(doc, &params, ctx)?;
        let ops = diff_documents_to_ops(doc, &next_doc);
        let inverse_ops: Vec<Op> = ops.iter().rev().map(Op::inverse).collect();
        let after_hash = next_doc.version_hash();
        let tx_id = deterministic_id(&format!(
            "tx:{}:{}:{}:{}",
            spec.name, ctx.sequence_hint, base_hash, after_hash
        ));

        let tx = Transaction {
            tx_id,
            sequence: ctx.sequence_hint,
            author_id: ctx.author_id.clone(),
            author_kind: ctx.author_kind,
            run_id: ctx.run_id.clone(),
            command_name: spec.name.clone(),
            params,
            base_version_hash: base_hash,
            after_version_hash: after_hash,
            ops,
            inverse_ops,
            consequences,
            engine_version: ENGINE_VERSION.into(),
            undoes_tx_ids: Vec::new(),
        };
        Ok((next_doc, tx))
    }
}

// ---------------------------------------------------------------------------
// 4. ToolRegistry (Interactive tools that emit registered commands, never mutating Document directly)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub id: String,
    pub label: BilingualText,
    pub steps: Vec<String>,
    pub emits_command: String,
}

#[derive(Default, Clone)]
pub struct ToolRegistry {
    tools: BTreeMap<String, ToolSpec>,
}

impl ToolRegistry {
    pub fn new_with_builtins() -> Self {
        let mut reg = Self::default();
        let items = [
            (
                "tool.line",
                "שרטוט קו",
                "Draw Line",
                vec!["pick_start", "pick_end"],
                "draft.line",
            ),
            (
                "tool.polyline",
                "שרטוט פולילקו",
                "Draw Polyline",
                vec!["pick_vertices", "finish"],
                "draft.polyline",
            ),
            (
                "tool.arc",
                "שרטוט קשת",
                "Draw Arc",
                vec!["pick_center", "pick_start", "pick_end"],
                "draft.arc",
            ),
            (
                "tool.trim",
                "חיתוך לקו",
                "Trim Curve",
                vec!["select_cutters", "pick_segment"],
                "modify.trim",
            ),
            (
                "tool.fillet",
                "עיגול פינה",
                "Fillet Corner",
                vec!["pick_first_line", "pick_second_line"],
                "modify.fillet",
            ),
            (
                "tool.push_pull",
                "דחיפה ומשיכה",
                "Push / Pull Face",
                vec!["pick_face", "drag_distance"],
                "model3d.push_pull",
            ),
            (
                "tool.wall",
                "בניית קיר",
                "Place Wall",
                vec!["pick_start", "pick_end"],
                "building.place_wall",
            ),
            (
                "tool.move_wall",
                "הזזת קיר",
                "Move Wall",
                vec!["select_wall", "drag_offset"],
                "building.move_wall",
            ),
            (
                "tool.opening",
                "מיקום דלת / חלון",
                "Place Opening",
                vec!["pick_host_wall", "pick_offset"],
                "building.place_opening",
            ),
        ];
        for (id, he, en, steps, cmd) in items {
            reg.register(ToolSpec {
                id: id.into(),
                label: BilingualText::new(he, en),
                steps: steps.into_iter().map(String::from).collect(),
                emits_command: cmd.into(),
            });
        }
        reg
    }

    pub fn register(&mut self, tool: ToolSpec) {
        self.tools.insert(tool.id.clone(), tool);
    }

    pub fn list(&self) -> Vec<&ToolSpec> {
        self.tools.values().collect()
    }
}

// ---------------------------------------------------------------------------
// 5. RenderPassRegistry
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderPassSpec {
    pub id: String,
    pub order: u32,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub label: BilingualText,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderStyleSpec {
    pub id: String,
    pub label: BilingualText,
    pub passes: Vec<String>,
}

#[derive(Default, Clone)]
pub struct RenderPassRegistry {
    passes: BTreeMap<String, RenderPassSpec>,
    styles: BTreeMap<String, RenderStyleSpec>,
}

impl RenderPassRegistry {
    pub fn new_with_builtins() -> Self {
        let mut reg = Self::default();
        let passes = [
            ("pass.plan_2d", 10, "שרטוט דו־ממדי", "2D Plan Vectors"),
            ("pass.opaque_3d", 20, "משטחים אטומים", "3D Opaque Surfaces"),
            (
                "pass.section_cap",
                30,
                "מילוי חתך",
                "Section Plane Cut Fill",
            ),
            (
                "pass.edges_3d",
                40,
                "קווי מתאר ומקצועות",
                "3D Crease & Profile Edges",
            ),
            (
                "pass.xray_blend",
                50,
                "שקיפות רנטגן",
                "Weighted-Blended X-Ray",
            ),
            (
                "pass.shadows",
                60,
                "הצללה סולארית",
                "Cascaded Solar Shadows",
            ),
            (
                "pass.sketch_jitter",
                70,
                "קו סקיצה",
                "Sketchy Edge Extension",
            ),
            ("pass.pick_id", 80, "חוצץ בחירה", "Element Pick ID Buffer"),
        ];
        for (id, order, he, en) in passes {
            reg.register_pass(RenderPassSpec {
                id: id.into(),
                order,
                inputs: vec!["display_list".into()],
                outputs: vec!["color".into(), "depth".into()],
                label: BilingualText::new(he, en),
            });
        }
        let styles = [
            (
                "shaded",
                "מוצלל",
                "Shaded",
                vec![
                    "pass.opaque_3d",
                    "pass.section_cap",
                    "pass.edges_3d",
                    "pass.shadows",
                ],
            ),
            (
                "white",
                "מודל לבן",
                "White Architectural Model",
                vec!["pass.opaque_3d", "pass.section_cap", "pass.edges_3d"],
            ),
            (
                "hidden_line",
                "קווים נסתרים",
                "Hidden Line",
                vec!["pass.opaque_3d", "pass.edges_3d"],
            ),
            (
                "xray",
                "שקיפות",
                "X-Ray",
                vec!["pass.xray_blend", "pass.edges_3d"],
            ),
            (
                "sketchy",
                "סקיצה ידנית",
                "Sketchy",
                vec!["pass.opaque_3d", "pass.edges_3d", "pass.sketch_jitter"],
            ),
        ];
        for (id, he, en, list) in styles {
            reg.register_style(RenderStyleSpec {
                id: id.into(),
                label: BilingualText::new(he, en),
                passes: list.into_iter().map(String::from).collect(),
            });
        }
        reg
    }

    pub fn register_pass(&mut self, pass: RenderPassSpec) {
        self.passes.insert(pass.id.clone(), pass);
    }

    pub fn register_style(&mut self, style: RenderStyleSpec) {
        self.styles.insert(style.id.clone(), style);
    }

    pub fn list_passes(&self) -> Vec<&RenderPassSpec> {
        self.passes.values().collect()
    }

    pub fn list_styles(&self) -> Vec<&RenderStyleSpec> {
        self.styles.values().collect()
    }
}

// ---------------------------------------------------------------------------
// 6. CheckRegistry (Incremental Live Checking via Declared Property Dependencies!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PropertyDep {
    pub entity_family: String,
    pub property: String,
}

impl PropertyDep {
    pub fn new(entity_family: &str, property: &str) -> Self {
        Self {
            entity_family: entity_family.into(),
            property: property.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveFinding {
    pub check_id: String,
    pub key: String,
    pub clause: String,
    pub severity: String, // "fail" | "advisory" | "gap"
    pub entity_id: Id,
    pub measured: Option<f64>,
    pub required: Option<f64>,
    pub title: BilingualText,
    pub requires_ai_recheck: bool,
}

pub type CheckEvalFn = fn(&CanonicalDocument) -> Vec<LiveFinding>;

#[derive(Clone)]
pub struct CheckSpec {
    pub id: String,
    pub clause: String,
    pub label: BilingualText,
    /// Declared property dependencies: during an interactive drag, ONLY checks whose
    /// `depends_on` intersects the changed `(entity_family, property)` pairs are executed!
    pub depends_on: Vec<PropertyDep>,
    pub evaluate: CheckEvalFn,
}

#[derive(Default, Clone)]
pub struct CheckRegistry {
    checks: BTreeMap<String, CheckSpec>,
}

impl CheckRegistry {
    pub fn new_with_builtins() -> Self {
        let mut reg = Self::default();

        // 1. Door clear width check (uses `clear_width` when known; reports missing evidence gap if unknown!)
        reg.register(CheckSpec {
            id: "check.door_clear_width".into(),
            clause: "תקנות התכנון והבנייה ת״ש 3.2.1.3".into(),
            label: BilingualText::new("רוחב פנוי בדלת", "Door Clear Width"),
            depends_on: vec![
                PropertyDep::new("building.opening", "clear_width"),
                PropertyDep::new("building.opening", "width"),
                PropertyDep::new("building.space", "use_kind"),
            ],
            evaluate: |doc| {
                let mut out = Vec::new();
                for op in doc.building.openings.values() {
                    if op.kind != OpeningKind::Door {
                        continue;
                    }
                    let lbl_low = op.label.to_lowercase();
                    let is_exit = ["exit", "entrance", "entry", "main", "כניסה", "יציאה"]
                        .iter()
                        .any(|t| lbl_low.contains(t));
                    let (mut has_service, mut has_main_room) = (false, false);
                    for sp in doc.building.spaces.values() {
                        if !sp.boundary.iter().any(|e| e.wall == op.host) {
                            continue;
                        }
                        match sp.use_kind.value.as_str() {
                            "storage" | "service" | "technical" | "shaft" | "outdoor" => {
                                has_service = true;
                            }
                            "habitable" | "shelter" | "kitchen" | "toilet" | "bathroom"
                            | "shower" | "unknown" => {
                                has_main_room = true;
                            }
                            _ => {}
                        }
                    }
                    // IL-CD-204(b): blast door clear width >= 0.70 m (max 0.80 m).
                    // IL-P-3.2.1.3: exit door >= 0.80 m, habitable/WC >= 0.70 m, service >= 0.60 m.
                    let req = if op.blast {
                        0.70
                    } else if is_exit {
                        0.80
                    } else if has_service && !has_main_room {
                        0.60
                    } else {
                        0.70
                    };
                    let clause = if op.blast {
                        "הג״א 204(ב)"
                    } else {
                        "ת״ש 3.2.1.3"
                    };
                    match &op.clear_width {
                        Some(cw) => {
                            if cw.value + 1.0e-6 < req {
                                out.push(LiveFinding {
                                    check_id: "check.door_clear_width".into(),
                                    key: format!("door_clear_width:{}", op.label),
                                    clause: clause.into(),
                                    severity: "fail".into(),
                                    entity_id: op.id.clone(),
                                    measured: Some(cw.value),
                                    required: Some(req),
                                    title: BilingualText::new(
                                        format!(
                                            "רוחב פנוי בדלת {} קטן מהנדרש ({:.2} מ׳ < {:.2} מ׳)",
                                            op.label, cw.value, req
                                        ),
                                        format!(
                                            "Door {} clear width below minimum ({:.2}m < {:.2}m)",
                                            op.label, cw.value, req
                                        ),
                                    ),
                                    requires_ai_recheck: false,
                                });
                            }
                        }
                        None => {
                            // Clear width is never equated to nominal width without evidence!
                            // Standard frame allowance is ~10-12 cm, so warn when nominal width < req + 0.12.
                            if op.width.value < req + 0.12 {
                                out.push(LiveFinding {
                                    check_id: "check.door_clear_width".into(),
                                    key: format!("door_clear_width_unknown:{}", op.label),
                                    clause: clause.into(),
                                    severity: "gap".into(),
                                    entity_id: op.id.clone(),
                                    measured: None,
                                    required: Some(req),
                                    title: BilingualText::new(
                                        format!(
                                            "רוחב פנוי נטו בדלת {} אינו מצוין בשרטוט",
                                            op.label
                                        ),
                                        format!(
                                            "Door {} net clear width is not evidenced in drawing",
                                            op.label
                                        ),
                                    ),
                                    requires_ai_recheck: false,
                                });
                            }
                        }
                    }
                }
                out
            },
        });

        // 2. Habitable & Corridor minimum room area / minimum width check
        reg.register(CheckSpec {
            id: "check.space_minimums".into(),
            clause: "תקנות התכנון והבנייה ת״ש 2.03–2.06".into(),
            label: BilingualText::new(
                "שטח ורוחב מזערי של חדר ומסדרון",
                "Minimum Room Area & Width",
            ),
            depends_on: vec![
                PropertyDep::new("building.wall", "axis"),
                PropertyDep::new("building.wall", "thickness"),
                PropertyDep::new("building.space", "polygon"),
                PropertyDep::new("building.space", "use_kind"),
            ],
            evaluate: |doc| {
                let mut out = Vec::new();
                for sp in doc.building.spaces.values() {
                    let (min_area, min_w) =
                        crate::solver::default_room_minimums(&sp.use_kind.value);
                    if min_area > 0.0 && sp.area_m2 + 1.0e-4 < min_area {
                        out.push(LiveFinding {
                            check_id: "check.space_minimums".into(),
                            key: format!("room_area:{}", sp.label),
                            clause: "ת״ש 2.04".into(),
                            severity: "fail".into(),
                            entity_id: sp.id.clone(),
                            measured: Some(sp.area_m2),
                            required: Some(min_area),
                            title: BilingualText::new(
                                format!(
                                    "שטח החדר {} קטן מהמותר ({:.2} מ״ר < {:.2} מ״ר)",
                                    sp.name, sp.area_m2, min_area
                                ),
                                format!(
                                    "Room '{}' area below minimum ({:.2} m² < {:.2} m²)",
                                    sp.name, sp.area_m2, min_area
                                ),
                            ),
                            requires_ai_recheck: false,
                        });
                    }
                    if min_w > 0.0 && sp.min_width_m > 0.0 && sp.min_width_m + 1.0e-4 < min_w {
                        out.push(LiveFinding {
                            check_id: "check.space_minimums".into(),
                            key: format!("room_width:{}", sp.label),
                            clause: "ת״ש 2.04".into(),
                            severity: "fail".into(),
                            entity_id: sp.id.clone(),
                            measured: Some(sp.min_width_m),
                            required: Some(min_w),
                            title: BilingualText::new(
                                format!(
                                    "רוחב מזערי ב־{} קטן מהנדרש ({:.2} מ׳ < {:.2} מ׳)",
                                    sp.name, sp.min_width_m, min_w
                                ),
                                format!(
                                    "Space '{}' width below minimum ({:.2}m < {:.2}m)",
                                    sp.name, sp.min_width_m, min_w
                                ),
                            ),
                            requires_ai_recheck: false,
                        });
                    }
                }
                out
            },
        });

        // 3. Ceiling height check (never carries a finding on a default unconfirmed height)
        reg.register(CheckSpec {
            id: "check.ceiling_height".into(),
            clause: "תקנות התכנון והבנייה ת״ש 2.03".into(),
            label: BilingualText::new("גובה תקרה בחדר", "Room Ceiling Height"),
            depends_on: vec![
                PropertyDep::new("building.space", "ceiling"),
                PropertyDep::new("building.storey", "floor_to_floor"),
            ],
            evaluate: |doc| {
                let mut out = Vec::new();
                for sp in doc.building.spaces.values() {
                    if sp.use_kind.value != "habitable" && sp.use_kind.value != "kitchen" {
                        continue;
                    }
                    if !sp.ceiling.may_support_finding() {
                        out.push(LiveFinding {
                            check_id: "check.ceiling_height".into(),
                            key: format!("ceiling_missing_section:{}", sp.label),
                            clause: "ת״ש 2.03".into(),
                            severity: "gap".into(),
                            entity_id: sp.id.clone(),
                            measured: None,
                            required: Some(2.50),
                            title: BilingualText::new(
                                format!("מידע חסר: גובה החדר {} מבוסס על ברירת מחדל בלבד (יש להוסיף חתך)", sp.name),
                                format!("Missing information: room '{}' ceiling height is a default (section required)", sp.name),
                            ),
                            requires_ai_recheck: false,
                        });
                    } else if sp.ceiling.value + 1.0e-4 < 2.50 {
                        out.push(LiveFinding {
                            check_id: "check.ceiling_height".into(),
                            key: format!("ceiling_height:{}", sp.label),
                            clause: "ת״ש 2.03".into(),
                            severity: "fail".into(),
                            entity_id: sp.id.clone(),
                            measured: Some(sp.ceiling.value),
                            required: Some(2.50),
                            title: BilingualText::new(
                                format!("גובה החדר {} נמוך מ־2.50 מ׳ ({:.2} מ׳)", sp.name, sp.ceiling.value),
                                format!("Room '{}' ceiling height below 2.50m ({:.2}m)", sp.name, sp.ceiling.value),
                            ),
                            requires_ai_recheck: false,
                        });
                    }
                }
                out
            },
        });

        // 4. Stair riser/tread comfort & safety check (2R + T in [0.61, 0.65] & riser <= 0.175m)
        reg.register(CheckSpec {
            id: "check.stair_geometry".into(),
            clause: "תקנות התכנון והבנייה ת״ש 3.2.2.5".into(),
            label: BilingualText::new("מידות רום ושלח במדרגות", "Stair Riser & Tread"),
            depends_on: vec![
                PropertyDep::new("building.stair", "riser"),
                PropertyDep::new("building.stair", "tread"),
                PropertyDep::new("building.stair", "width"),
            ],
            evaluate: |doc| {
                let mut out = Vec::new();
                for st in doc.building.stairs.values() {
                    if st.riser.value > 0.175 + 1.0e-4 {
                        out.push(LiveFinding {
                            check_id: "check.stair_geometry".into(),
                            key: format!("stair_riser:{}", st.label),
                            clause: "ת״ש 3.2.2.5".into(),
                            severity: "fail".into(),
                            entity_id: st.id.clone(),
                            measured: Some(st.riser.value),
                            required: Some(0.175),
                            title: BilingualText::new(
                                format!(
                                    "רום מדרגה ב־{} גבוה מ־17.5 ס״מ ({:.3} מ׳)",
                                    st.label, st.riser.value
                                ),
                                format!(
                                    "Stair {} riser exceeds 0.175m ({:.3}m)",
                                    st.label, st.riser.value
                                ),
                            ),
                            requires_ai_recheck: false,
                        });
                    }
                }
                out
            },
        });

        reg
    }

    pub fn register(&mut self, spec: CheckSpec) {
        self.checks.insert(spec.id.clone(), spec);
    }

    pub fn list(&self) -> Vec<&CheckSpec> {
        self.checks.values().collect()
    }

    pub fn run_all(&self, doc: &CanonicalDocument) -> Vec<LiveFinding> {
        let mut out = Vec::new();
        for spec in self.checks.values() {
            out.extend((spec.evaluate)(doc));
        }
        out
    }

    /// Runs ONLY checks whose `depends_on` intersects `changed_props` (for `< 16ms` live checks during drag!).
    /// Returns `(executed_check_ids, findings)`.
    pub fn run_incremental(
        &self,
        doc: &CanonicalDocument,
        changed_props: &BTreeSet<PropertyDep>,
    ) -> (Vec<String>, Vec<LiveFinding>) {
        let mut ran = Vec::new();
        let mut findings = Vec::new();
        for spec in self.checks.values() {
            if spec
                .depends_on
                .iter()
                .any(|dep| changed_props.contains(dep))
            {
                ran.push(spec.id.clone());
                findings.extend((spec.evaluate)(doc));
            }
        }
        (ran, findings)
    }
}

/// Bundle holding all 6 extensible registries in one place.
#[derive(Clone)]
pub struct EngineRegistries {
    pub formats: FormatRegistry,
    pub entity_types: EntityTypeRegistry,
    pub commands: CommandRegistry,
    pub tools: ToolRegistry,
    pub render_passes: RenderPassRegistry,
    pub checks: CheckRegistry,
}

impl Default for EngineRegistries {
    fn default() -> Self {
        Self::new_with_builtins()
    }
}

impl EngineRegistries {
    pub fn new_with_builtins() -> Self {
        Self {
            formats: FormatRegistry::new_with_builtins(),
            entity_types: EntityTypeRegistry::new_with_builtins(),
            commands: CommandRegistry::new_with_builtins(),
            tools: ToolRegistry::new_with_builtins(),
            render_passes: RenderPassRegistry::new_with_builtins(),
            checks: CheckRegistry::new_with_builtins(),
        }
    }
}

// ===========================================================================
// Built-in Command Implementations
// ===========================================================================

fn req_str<'a>(v: &'a Value, key: &str) -> Result<&'a str, CommandError> {
    v.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| CommandError::bad_param(format!("missing string '{key}'")))
}

fn req_f64(v: &Value, key: &str) -> Result<f64, CommandError> {
    let x = v
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| CommandError::bad_param(format!("missing number '{key}'")))?;
    if !x.is_finite() {
        return Err(CommandError::bad_param(format!(
            "non-finite number '{key}'"
        )));
    }
    Ok(normalize_zero(x))
}

fn opt_f64(v: &Value, key: &str) -> Option<f64> {
    v.get(key)
        .and_then(Value::as_f64)
        .filter(|x| x.is_finite())
        .map(normalize_zero)
}

fn req_pt2(v: &Value, key: &str) -> Result<Point2, CommandError> {
    let arr = v
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| CommandError::bad_param(format!("missing [x, y] '{key}'")))?;
    if arr.len() < 2 {
        return Err(CommandError::bad_param(format!(
            "point '{key}' needs 2 numbers"
        )));
    }
    let x = arr[0]
        .as_f64()
        .ok_or_else(|| CommandError::bad_param(key))?;
    let y = arr[1]
        .as_f64()
        .ok_or_else(|| CommandError::bad_param(key))?;
    let pt = Point2::new(x, y).normalized();
    if !pt.is_valid_range() {
        return Err(CommandError::bad_param(format!(
            "point '{key}' out of range"
        )));
    }
    Ok(pt)
}

fn req_pt3(v: &Value, key: &str) -> Result<Point3, CommandError> {
    let arr = v
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| CommandError::bad_param(format!("missing [x, y, z] '{key}'")))?;
    if arr.len() < 3 {
        return Err(CommandError::bad_param(format!(
            "point3 '{key}' needs 3 numbers"
        )));
    }
    let p = Point3::new(
        arr[0]
            .as_f64()
            .ok_or_else(|| CommandError::bad_param(key))?,
        arr[1]
            .as_f64()
            .ok_or_else(|| CommandError::bad_param(key))?,
        arr[2]
            .as_f64()
            .ok_or_else(|| CommandError::bad_param(key))?,
    )
    .normalized();
    if !p.is_valid_range() {
        return Err(CommandError::bad_param(format!(
            "point3 '{key}' out of range"
        )));
    }
    Ok(p)
}

fn req_poly2(v: &Value, key: &str) -> Result<Vec<Point2>, CommandError> {
    let arr = v
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| CommandError::bad_param(format!("missing polygon '{key}'")))?;
    if arr.len() < 3 {
        return Err(CommandError::bad_param(format!(
            "polygon '{key}' needs >= 3 points"
        )));
    }
    let mut pts = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = item
            .as_array()
            .ok_or_else(|| CommandError::bad_param(key))?;
        if pair.len() < 2 {
            return Err(CommandError::bad_param(key));
        }
        pts.push(
            Point2::new(
                pair[0]
                    .as_f64()
                    .ok_or_else(|| CommandError::bad_param(key))?,
                pair[1]
                    .as_f64()
                    .ok_or_else(|| CommandError::bad_param(key))?,
            )
            .normalized(),
        );
    }
    Ok(pts)
}

fn ensure_default_storey(doc: &mut CanonicalDocument) -> Id {
    if let Some(id) = doc.building.storeys.keys().next().cloned() {
        return id;
    }
    let id = "F0".to_string();
    doc.building.storeys.insert(
        id.clone(),
        Storey {
            id: id.clone(),
            name: BilingualText::new("קומת קרקע", "Ground Floor"),
            order: 0,
            elevation: Val::from_drawing(0.0),
            floor_to_floor: Val::from_default(3.0),
            plan_transform: crate::math::Transform2::identity(),
            heights_confirmed: false,
        },
    );
    id
}

fn find_space_id(doc: &CanonicalDocument, key_or_id: &str) -> Result<Id, CommandError> {
    if doc.building.spaces.contains_key(key_or_id) {
        return Ok(key_or_id.to_string());
    }
    doc.building
        .spaces
        .values()
        .find(|s| s.label == key_or_id)
        .map(|s| s.id.clone())
        .ok_or_else(|| CommandError::not_found("room", key_or_id))
}

fn find_wall_id(doc: &CanonicalDocument, key_or_id: &str) -> Result<Id, CommandError> {
    if doc.building.walls.contains_key(key_or_id) {
        return Ok(key_or_id.to_string());
    }
    doc.building
        .walls
        .values()
        .find(|w| w.label == key_or_id)
        .map(|w| w.id.clone())
        .ok_or_else(|| CommandError::not_found("wall", key_or_id))
}

fn find_opening_id(doc: &CanonicalDocument, key_or_id: &str) -> Result<Id, CommandError> {
    if doc.building.openings.contains_key(key_or_id) {
        return Ok(key_or_id.to_string());
    }
    doc.building
        .openings
        .values()
        .find(|o| o.label == key_or_id)
        .map(|o| o.id.clone())
        .ok_or_else(|| CommandError::not_found("opening", key_or_id))
}

fn check_wall_unlocked(w: &Wall) -> Result<(), CommandError> {
    if let Some(lock) = &w.lock {
        if lock.is_locked() {
            return Err(CommandError::locked(&w.label, &format!("{:?}", lock.why)));
        }
    }
    Ok(())
}

fn check_drafting_unlocked_and_editable(rec: &DraftingRecord) -> Result<(), CommandError> {
    if matches!(rec.geometry, DraftingGeometry::UnknownOpaque { .. }) {
        return Err(CommandError::locked(&rec.id, "foreign_unknown_opaque"));
    }
    if let Some(lock) = &rec.lock {
        if lock.is_locked() {
            return Err(CommandError::locked(&rec.id, &format!("{:?}", lock.why)));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_cmd(
    reg: &mut CommandRegistry,
    name: &str,
    aliases: &[&str],
    category: &str,
    he: &str,
    en: &str,
    schema: Value,
    exec: CommandExecFn,
) {
    reg.register(CommandSpec {
        name: name.into(),
        aliases: aliases.iter().map(|s| (*s).to_string()).collect(),
        category: category.into(),
        label: BilingualText::new(he, en),
        permission_tier: PermissionTier::Own,
        unknown_policy: UnknownOpaquePolicy::LeaveAloneRefuseEdit,
        json_schema: schema,
        exec,
    });
}

// ---------------------------------------------------------------------------
// Group 1: Legacy `whatif.py` Operations (Upgraded with Topological Consequences!)
// ---------------------------------------------------------------------------

fn register_legacy_whatif_commands(reg: &mut CommandRegistry) {
    add_cmd(
        reg,
        "move_vertex",
        &["whatif.move_vertex"],
        "legacy_whatif",
        "הזזת קודקוד חדר",
        "Move Room Vertex",
        json!({"required": ["room", "index", "to"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let sid = find_space_id(&d, req_str(p, "room")?)?;
            let idx = p
                .get("index")
                .and_then(Value::as_u64)
                .ok_or_else(|| CommandError::bad_param("index"))? as usize;
            let to = req_pt2(p, "to")?;
            let before_area = d.building.spaces[&sid].area_m2;
            let sp = d.building.spaces.get_mut(&sid).unwrap();
            if idx >= sp.polygon.len() {
                return Err(CommandError::bad_param("vertex index out of bounds"));
            }
            sp.polygon[idx] = to;
            sp.boundary.clear(); // Direct polygon override detaches wall-loop binding
            sp.area_m2 = normalize_zero(polygon_area(&sp.polygon));
            sp.min_width_m = normalize_zero(polygon_min_width(&sp.polygon));
            let after_area = sp.area_m2;
            let mut areas = BTreeMap::new();
            areas.insert(sid.clone(), (before_area, after_area));
            Ok((
                d,
                Consequences {
                    moved: vec![sid],
                    areas_before_after: areas,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "set_polygon",
        &["whatif.set_polygon"],
        "legacy_whatif",
        "קביעת מצולע חדר",
        "Set Room Polygon",
        json!({"required": ["room", "polygon"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let sid = find_space_id(&d, req_str(p, "room")?)?;
            let poly = req_poly2(p, "polygon")?;
            let before = d.building.spaces[&sid].area_m2;
            let sp = d.building.spaces.get_mut(&sid).unwrap();
            sp.polygon = poly;
            sp.boundary.clear();
            sp.area_m2 = normalize_zero(polygon_area(&sp.polygon));
            sp.min_width_m = normalize_zero(polygon_min_width(&sp.polygon));
            let after = sp.area_m2;
            let mut areas = BTreeMap::new();
            areas.insert(sid.clone(), (before, after));
            Ok((
                d,
                Consequences {
                    moved: vec![sid],
                    areas_before_after: areas,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "set_room",
        &["whatif.set_room"],
        "legacy_whatif",
        "עדכון מאפייני חדר",
        "Update Room Properties",
        json!({"required": ["room"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let sid = find_space_id(&d, req_str(p, "room")?)?;
            let sp = d.building.spaces.get_mut(&sid).unwrap();
            if let Some(kind) = p.get("kind").and_then(Value::as_str) {
                sp.use_kind = Val::from_user(kind.to_string());
            }
            if let Some(name) = p.get("name").and_then(Value::as_str) {
                sp.name = name.to_string();
            }
            if let Some(wk) = p.get("wet_kind").and_then(Value::as_str) {
                sp.wet_kind = Some(wk.to_string());
            }
            if let Some(h) = opt_f64(p, "height_m") {
                sp.ceiling = Val::from_user(h);
            }
            if let Some(mv) = p.get("mech_vent").and_then(Value::as_bool) {
                sp.mech_vent = mv;
            }
            if let Some(sa) = opt_f64(p, "stated_area_m2") {
                sp.stated_area = Some(Val::from_user(sa));
            }
            Ok((
                d,
                Consequences {
                    moved: vec![sid],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "add_room",
        &["whatif.add_room"],
        "legacy_whatif",
        "הוספת חדר",
        "Add Room",
        json!({"required": ["polygon"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let storey = p
                .get("floor")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| ensure_default_storey(&mut d));
            let poly = req_poly2(p, "polygon")?;
            let kind = p.get("kind").and_then(Value::as_str).unwrap_or("unknown");
            let name = p
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let height = opt_f64(p, "height_m")
                .map(Val::from_user)
                .unwrap_or_else(|| Val::from_default(2.60));
            let num = d.building.spaces.len() + 1;
            let label = format!("{storey}-R{num:02}");
            let id = deterministic_id(&format!("space:{label}:{}", ctx.sequence_hint));
            let area = normalize_zero(polygon_area(&poly));
            let min_w = normalize_zero(polygon_min_width(&poly));
            d.building.spaces.insert(
                id.clone(),
                Space {
                    id: id.clone(),
                    label,
                    storey,
                    name,
                    boundary: Vec::new(),
                    polygon: poly,
                    area_m2: area,
                    min_width_m: min_w,
                    use_kind: Val::from_user(kind.to_string()),
                    wet_kind: None,
                    mech_vent: false,
                    ceiling: height,
                    stated_area: None,
                    refs: Vec::new(),
                    lock: None,
                },
            );
            let mut areas = BTreeMap::new();
            areas.insert(id.clone(), (0.0, area));
            Ok((
                d,
                Consequences {
                    moved: vec![id],
                    areas_before_after: areas,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "remove_room",
        &["whatif.remove_room"],
        "legacy_whatif",
        "מחיקת חדר",
        "Remove Room",
        json!({"required": ["room"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let sid = find_space_id(&d, req_str(p, "room")?)?;
            if let Some(lock) = &d.building.spaces[&sid].lock {
                if lock.is_locked() {
                    return Err(CommandError::locked(&sid, &format!("{:?}", lock.why)));
                }
            }
            let before = d.building.spaces.remove(&sid).unwrap().area_m2;
            let mut areas = BTreeMap::new();
            areas.insert(sid.clone(), (before, 0.0));
            Ok((
                d,
                Consequences {
                    moved: vec![sid],
                    areas_before_after: areas,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "set_opening",
        &["whatif.set_opening"],
        "legacy_whatif",
        "עדכון פתח",
        "Update Opening",
        json!({"required": ["opening"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let oid = find_opening_id(&d, req_str(p, "opening")?)?;
            let host_id = d.building.openings[&oid].host.clone();
            if let Some(w) = opt_f64(p, "width_m") {
                d.building.openings.get_mut(&oid).unwrap().width = Val::from_user(w);
            }
            if let Some(cw) = opt_f64(p, "clear_width_m") {
                d.building.openings.get_mut(&oid).unwrap().clear_width = Some(Val::from_user(cw));
            }
            if let Some(h) = opt_f64(p, "height_m") {
                d.building.openings.get_mut(&oid).unwrap().height = Val::from_user(h);
            }
            if let Some(s) = opt_f64(p, "sill_m") {
                d.building.openings.get_mut(&oid).unwrap().sill = Val::from_user(s);
            }
            if let Some(b) = p.get("blast").and_then(Value::as_bool) {
                d.building.openings.get_mut(&oid).unwrap().blast = b;
            }
            if let Ok(at) = req_pt2(p, "at") {
                if let Some(wall) = d.building.walls.get(&host_id) {
                    if let Some(line) = wall.primary_line() {
                        let (t, _) = line.project(at);
                        let off = t * line.length();
                        let (pt, rot) = wall.point_and_angle_at_offset(off);
                        let op = d.building.openings.get_mut(&oid).unwrap();
                        op.offset = normalize_zero(off);
                        op.derived_center = pt;
                        op.derived_rotation_deg = rot;
                    }
                } else {
                    d.building.openings.get_mut(&oid).unwrap().derived_center = at;
                }
            }
            Ok((
                d,
                Consequences {
                    moved: vec![oid],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "add_opening",
        &["whatif.add_opening"],
        "legacy_whatif",
        "הוספת פתח",
        "Add Opening",
        json!({"required": ["kind", "width_m", "at"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let storey = p
                .get("floor")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| ensure_default_storey(&mut d));
            let kind = match req_str(p, "kind")? {
                "door" => OpeningKind::Door,
                "window" => OpeningKind::Window,
                "void" => OpeningKind::Void,
                other => return Err(CommandError::bad_param(other)),
            };
            let width_m = req_f64(p, "width_m")?;
            let at = req_pt2(p, "at")?;
            // Host on nearest wall on the same storey
            let mut best_wall: Option<(Id, f64, f64)> = None;
            for (wid, w) in &d.building.walls {
                if w.storey != storey {
                    continue;
                }
                if let Some(l) = w.primary_line() {
                    let (t, proj) = l.project(at);
                    let dist = proj.distance(at);
                    if best_wall.as_ref().map(|b| dist < b.2).unwrap_or(true) {
                        best_wall = Some((wid.clone(), t * l.length(), dist));
                    }
                }
            }
            let (host, offset) = best_wall
                .map(|(w, off, _)| (w, off))
                .unwrap_or_else(|| (String::new(), 0.0));
            let (center, rot) = d
                .building
                .walls
                .get(&host)
                .map(|w| w.point_and_angle_at_offset(offset))
                .unwrap_or((at, opt_f64(p, "rotation").unwrap_or(0.0)));
            let letter = if kind == OpeningKind::Door { "D" } else { "W" };
            let label = format!("{storey}-{letter}{:02}", d.building.openings.len() + 1);
            let id = deterministic_id(&format!("opening:{label}:{}", ctx.sequence_hint));
            d.building.openings.insert(
                id.clone(),
                Opening {
                    id: id.clone(),
                    label,
                    storey,
                    host,
                    offset: normalize_zero(offset),
                    kind,
                    width: Val::from_user(width_m),
                    clear_width: opt_f64(p, "clear_width_m").map(Val::from_user),
                    height: Val::from_user(opt_f64(p, "height_m").unwrap_or(2.10)),
                    sill: Val::from_user(opt_f64(p, "sill_m").unwrap_or(
                        if kind == OpeningKind::Window {
                            1.0
                        } else {
                            0.0
                        },
                    )),
                    swing: if kind == OpeningKind::Door {
                        Some(Swing {
                            hinge: SwingSide::Left,
                            toward_left: true,
                            angle_deg: 90.0,
                        })
                    } else {
                        None
                    },
                    blast: p.get("blast").and_then(Value::as_bool).unwrap_or(false),
                    derived_center: center,
                    derived_rotation_deg: rot,
                    refs: Vec::new(),
                    lock: None,
                },
            );
            Ok((
                d,
                Consequences {
                    moved: vec![id],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "remove_opening",
        &["whatif.remove_opening"],
        "legacy_whatif",
        "מחיקת פתח",
        "Remove Opening",
        json!({"required": ["opening"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let oid = find_opening_id(&d, req_str(p, "opening")?)?;
            d.building.openings.remove(&oid);
            Ok((
                d,
                Consequences {
                    moved: vec![oid],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "set_stair",
        &["whatif.set_stair"],
        "legacy_whatif",
        "עדכון מדרגות",
        "Update Stair",
        json!({"required": ["stair"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let key = req_str(p, "stair")?;
            let st_id = d
                .building
                .stairs
                .values()
                .find(|s| s.id == key || s.label == key)
                .map(|s| s.id.clone())
                .ok_or_else(|| CommandError::not_found("stair", key))?;
            let st = d.building.stairs.get_mut(&st_id).unwrap();
            if let Some(r) = opt_f64(p, "riser_m") {
                st.riser = Val::from_user(r);
            }
            if let Some(t) = opt_f64(p, "tread_m") {
                st.tread = Val::from_user(t);
            }
            if let Some(w) = opt_f64(p, "width_m") {
                st.width = Val::from_user(w);
            }
            if let Some(risers) = p.get("risers").and_then(Value::as_u64) {
                if let Some(f) = st.flights.first_mut() {
                    f.risers = risers as u32;
                }
            }
            Ok((
                d,
                Consequences {
                    moved: vec![st_id],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "set_railing",
        &["whatif.set_railing"],
        "legacy_whatif",
        "עדכון מעקה",
        "Update Railing",
        json!({"required": ["railing"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let key = req_str(p, "railing")?;
            let rid = d
                .building
                .railings
                .values()
                .find(|r| r.id == key || r.label == key)
                .map(|r| r.id.clone())
                .ok_or_else(|| CommandError::not_found("railing", key))?;
            let r = d.building.railings.get_mut(&rid).unwrap();
            if let Some(h) = opt_f64(p, "height_m") {
                r.height = Val::from_user(h);
            }
            if p.get("points").is_some() {
                if let Ok(pts) = req_poly2(p, "points") {
                    r.points = pts;
                }
            }
            Ok((
                d,
                Consequences {
                    moved: vec![rid],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "add_railing",
        &["whatif.add_railing"],
        "legacy_whatif",
        "הוספת מעקה",
        "Add Railing",
        json!({"required": ["points"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let storey = p
                .get("floor")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| ensure_default_storey(&mut d));
            let arr = p
                .get("points")
                .and_then(Value::as_array)
                .ok_or_else(|| CommandError::bad_param("points"))?;
            if arr.len() < 2 {
                return Err(CommandError::bad_param("railing needs >= 2 points"));
            }
            let mut pts = Vec::with_capacity(arr.len());
            for item in arr {
                let pair = item
                    .as_array()
                    .ok_or_else(|| CommandError::bad_param("points"))?;
                pts.push(
                    Point2::new(
                        pair[0]
                            .as_f64()
                            .ok_or_else(|| CommandError::bad_param("x"))?,
                        pair[1]
                            .as_f64()
                            .ok_or_else(|| CommandError::bad_param("y"))?,
                    )
                    .normalized(),
                );
            }
            let label = format!("{storey}-RL{:02}", d.building.railings.len() + 1);
            let id = deterministic_id(&format!("railing:{label}:{}", ctx.sequence_hint));
            d.building.railings.insert(
                id.clone(),
                Railing {
                    id: id.clone(),
                    label,
                    storey,
                    points: pts,
                    height: Val::from_user(opt_f64(p, "height_m").unwrap_or(1.05)),
                    at: p
                        .get("at")
                        .and_then(Value::as_str)
                        .unwrap_or("other")
                        .into(),
                    room: p.get("room").and_then(Value::as_str).map(String::from),
                    refs: Vec::new(),
                    lock: None,
                },
            );
            Ok((
                d,
                Consequences {
                    moved: vec![id],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "remove_railing",
        &["whatif.remove_railing"],
        "legacy_whatif",
        "מחיקת מעקה",
        "Remove Railing",
        json!({"required": ["railing"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let key = req_str(p, "railing")?;
            let rid = d
                .building
                .railings
                .values()
                .find(|r| r.id == key || r.label == key)
                .map(|r| r.id.clone())
                .ok_or_else(|| CommandError::not_found("railing", key))?;
            d.building.railings.remove(&rid);
            Ok((
                d,
                Consequences {
                    moved: vec![rid],
                    ..Default::default()
                },
            ))
        },
    );

    // UPGRADED `set_wall`: moving `a` / `b` or changing `thickness_m` propagates full topological consequences!
    add_cmd(
        reg,
        "set_wall",
        &["whatif.set_wall"],
        "legacy_whatif",
        "עדכון והזזת קיר (עם השלכות טופולוגיות)",
        "Set Wall (with Topological Consequences)",
        json!({"required": ["wall"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let wid = find_wall_id(&d, req_str(p, "wall")?)?;
            check_wall_unlocked(&d.building.walls[&wid])?;
            let old_line = d.building.walls[&wid]
                .primary_line()
                .ok_or_else(|| CommandError::bad_param("wall has no axis"))?;
            let mut new_line = old_line;
            if let Ok(a) = req_pt2(p, "a") {
                new_line.start = a;
            }
            if let Ok(b) = req_pt2(p, "b") {
                new_line.end = b;
            }
            {
                let w = d.building.walls.get_mut(&wid).unwrap();
                if let Some(th) = opt_f64(p, "thickness_m") {
                    w.thickness = Val::from_user(th);
                }
                w.axis = vec![Curve2::Line(new_line)];
            }
            let (followed, areas_before_after) =
                d.propagate_wall_change(&wid, Some(old_line), new_line);
            Ok((
                d,
                Consequences {
                    moved: vec![wid],
                    followed,
                    areas_before_after,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "add_wall",
        &["whatif.add_wall"],
        "legacy_whatif",
        "הוספת קיר",
        "Add Wall",
        json!({"required": ["a", "b"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let storey = p
                .get("floor")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| ensure_default_storey(&mut d));
            let a = req_pt2(p, "a")?;
            let b = req_pt2(p, "b")?;
            let th = opt_f64(p, "thickness_m").unwrap_or(0.10);
            let kind = p.get("kind").and_then(Value::as_str).unwrap_or("interior");
            let role = match kind {
                "protected" => WallRole::ProtectedRoom,
                "exterior" => WallRole::LoadBearing,
                _ => WallRole::Partition,
            };
            let label = format!("{storey}-WL{:03}", d.building.walls.len() + 1);
            let id = deterministic_id(&format!("wall:{label}:{}", ctx.sequence_hint));
            d.building.walls.insert(
                id.clone(),
                Wall {
                    id: id.clone(),
                    label,
                    storey,
                    axis: vec![Curve2::Line(Line2::new(a, b))],
                    thickness: Val::from_user(th),
                    base: Val::from_drawing(0.0),
                    height: Val::from_default(2.70),
                    exterior: Val::from_user(kind == "exterior"),
                    role: Val::from_user(role),
                    joins: Vec::new(),
                    refs: Vec::new(),
                    lock: if role == WallRole::ProtectedRoom {
                        Some(Lock::active(LockReason::ProtectedRoom, Source::User))
                    } else {
                        None
                    },
                },
            );
            d.recompute_wall_joins();
            Ok((
                d,
                Consequences {
                    moved: vec![id],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "remove_wall",
        &["whatif.remove_wall"],
        "legacy_whatif",
        "מחיקת קיר",
        "Remove Wall",
        json!({"required": ["wall"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let wid = find_wall_id(&d, req_str(p, "wall")?)?;
            check_wall_unlocked(&d.building.walls[&wid])?;
            d.building.walls.remove(&wid);
            // Remove hosted openings on removed wall
            let hosted: Vec<Id> = d
                .building
                .openings
                .values()
                .filter(|o| o.host == wid)
                .map(|o| o.id.clone())
                .collect();
            for oid in &hosted {
                d.building.openings.remove(oid);
            }
            d.recompute_wall_joins();
            Ok((
                d,
                Consequences {
                    moved: vec![wid],
                    followed: hosted,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "set_dimension",
        &["whatif.set_dimension"],
        "legacy_whatif",
        "עדכון מידה",
        "Update Dimension Text",
        json!({"required": ["dimension", "written"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let dim_id = req_str(p, "dimension")?;
            let written = req_str(p, "written")?.to_string();
            let rec = d
                .drafting
                .get_mut(dim_id)
                .ok_or_else(|| CommandError::not_found("dimension", dim_id))?;
            check_drafting_unlocked_and_editable(rec)?;
            match &mut rec.geometry {
                DraftingGeometry::Dimension {
                    written_override,
                    flagged_manual_override,
                    ..
                } => {
                    *written_override = written;
                    *flagged_manual_override = false;
                }
                _ => return Err(CommandError::bad_param("record is not a dimension")),
            }
            Ok((
                d,
                Consequences {
                    moved: vec![dim_id.to_string()],
                    ..Default::default()
                },
            ))
        },
    );
}

// ---------------------------------------------------------------------------
// Group 2: Level A & B 2D Drafting Creation Commands
// ---------------------------------------------------------------------------

fn insert_drafting(
    doc: &CanonicalDocument,
    p: &Value,
    ctx: &ExecutionContext,
    prefix: &str,
    geom: DraftingGeometry,
) -> (CanonicalDocument, Consequences) {
    let mut d = doc.clone();
    let id = p
        .get("id")
        .and_then(Value::as_str)
        .map(String::from)
        .unwrap_or_else(|| {
            deterministic_id(&format!(
                "{prefix}:{}:{}",
                d.drafting.len(),
                ctx.sequence_hint
            ))
        });
    let layer_id = p
        .get("layer_id")
        .and_then(Value::as_str)
        .map(String::from)
        .unwrap_or_else(|| d.default_layer_id());
    d.drafting
        .insert(id.clone(), DraftingRecord::new(id.clone(), layer_id, geom));
    (
        d,
        Consequences {
            moved: vec![id],
            ..Default::default()
        },
    )
}

fn register_drafting_2d_commands(reg: &mut CommandRegistry) {
    add_cmd(
        reg,
        "draft.line",
        &["L", "LINE", "קו"],
        "draft_2d",
        "שרטוט קו",
        "Draw Line",
        json!({"required": ["start", "end"]}),
        |doc, p, ctx| {
            let l = Line2::new(req_pt2(p, "start")?, req_pt2(p, "end")?);
            Ok(insert_drafting(
                doc,
                p,
                ctx,
                "line",
                DraftingGeometry::Line {
                    curve: Curve2::Line(l),
                },
            ))
        },
    );

    add_cmd(
        reg,
        "draft.polyline",
        &["PL", "PLINE", "פולילקו"],
        "draft_2d",
        "שרטוט פולילקו (כולל קשתות bulge)",
        "Draw Polyline (with exact arc bulges)",
        json!({"required": ["vertices"]}),
        |doc, p, ctx| {
            let arr = p
                .get("vertices")
                .and_then(Value::as_array)
                .ok_or_else(|| CommandError::bad_param("vertices"))?;
            if arr.len() < 2 {
                return Err(CommandError::bad_param("polyline needs >= 2 vertices"));
            }
            let mut verts = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(pair) = item.as_array() {
                    let pt = Point2::new(
                        pair[0]
                            .as_f64()
                            .ok_or_else(|| CommandError::bad_param("x"))?,
                        pair[1]
                            .as_f64()
                            .ok_or_else(|| CommandError::bad_param("y"))?,
                    )
                    .normalized();
                    let bulge = pair.get(2).and_then(Value::as_f64).unwrap_or(0.0);
                    verts.push(PolylineVertex2 {
                        point: pt,
                        bulge: normalize_zero(bulge),
                    });
                } else {
                    let pt = req_pt2(item, "point")?;
                    let bulge = opt_f64(item, "bulge").unwrap_or(0.0);
                    verts.push(PolylineVertex2 { point: pt, bulge });
                }
            }
            let closed = p.get("closed").and_then(Value::as_bool).unwrap_or(false);
            Ok(insert_drafting(
                doc,
                p,
                ctx,
                "pline",
                DraftingGeometry::Polyline {
                    curve: Curve2::Polyline(Polyline2 {
                        vertices: verts,
                        closed,
                    }),
                },
            ))
        },
    );

    add_cmd(
        reg,
        "draft.arc",
        &["A", "ARC", "קשת"],
        "draft_2d",
        "שרטוט קשת",
        "Draw Arc",
        json!({"required": ["center", "radius", "start_angle", "end_angle"]}),
        |doc, p, ctx| {
            let arc = Arc2::new(
                req_pt2(p, "center")?,
                req_f64(p, "radius")?,
                req_f64(p, "start_angle")?,
                req_f64(p, "end_angle")?,
                p.get("ccw").and_then(Value::as_bool).unwrap_or(true),
            );
            Ok(insert_drafting(
                doc,
                p,
                ctx,
                "arc",
                DraftingGeometry::Arc {
                    curve: Curve2::Arc(arc),
                },
            ))
        },
    );

    add_cmd(
        reg,
        "draft.circle",
        &["C", "CIRCLE", "מעגל"],
        "draft_2d",
        "שרטוט מעגל",
        "Draw Circle",
        json!({"required": ["center", "radius"]}),
        |doc, p, ctx| {
            let c = Circle2::new(req_pt2(p, "center")?, req_f64(p, "radius")?);
            Ok(insert_drafting(
                doc,
                p,
                ctx,
                "circle",
                DraftingGeometry::Circle {
                    curve: Curve2::Circle(c),
                },
            ))
        },
    );

    add_cmd(
        reg,
        "draft.rect",
        &["REC", "RECTANGLE", "מלבן"],
        "draft_2d",
        "שרטוט מלבן",
        "Draw Rectangle",
        json!({"required": ["min", "max"]}),
        |doc, p, ctx| {
            let a = req_pt2(p, "min")?;
            let b = req_pt2(p, "max")?;
            let pts = [
                Point2::new(a.x, a.y),
                Point2::new(b.x, a.y),
                Point2::new(b.x, b.y),
                Point2::new(a.x, b.y),
            ];
            Ok(insert_drafting(
                doc,
                p,
                ctx,
                "rect",
                DraftingGeometry::Polyline {
                    curve: Curve2::Polyline(Polyline2::from_points(&pts, true)),
                },
            ))
        },
    );

    add_cmd(
        reg,
        "draft.polygon",
        &["POL", "POLYGON", "מצולע"],
        "draft_2d",
        "שרטוט מצולע משוכלל",
        "Draw Regular Polygon",
        json!({"required": ["center", "radius", "sides"]}),
        |doc, p, ctx| {
            let center = req_pt2(p, "center")?;
            let r = req_f64(p, "radius")?;
            let sides = p
                .get("sides")
                .and_then(Value::as_u64)
                .ok_or_else(|| CommandError::bad_param("sides"))?
                .clamp(3, 256) as usize;
            let pts: Vec<Point2> = (0..sides)
                .map(|i| {
                    let ang = (i as f64) * core::f64::consts::TAU / (sides as f64);
                    Point2::new(center.x + r * d_cos(ang), center.y + r * d_sin(ang)).normalized()
                })
                .collect();
            Ok(insert_drafting(
                doc,
                p,
                ctx,
                "polygon",
                DraftingGeometry::Polyline {
                    curve: Curve2::Polyline(Polyline2::from_points(&pts, true)),
                },
            ))
        },
    );

    add_cmd(
        reg,
        "draft.ellipse",
        &["EL", "ELLIPSE", "אליפסה"],
        "draft_2d",
        "שרטוט אליפסה",
        "Draw Ellipse",
        json!({"required": ["center", "rx", "ry"]}),
        |doc, p, ctx| {
            let e = Ellipse2 {
                center: req_pt2(p, "center")?,
                rx: req_f64(p, "rx")?,
                ry: req_f64(p, "ry")?,
                rotation_rad: opt_f64(p, "rotation_rad").unwrap_or(0.0),
                start_param: opt_f64(p, "start_param").unwrap_or(0.0),
                end_param: opt_f64(p, "end_param").unwrap_or(core::f64::consts::TAU),
            };
            Ok(insert_drafting(
                doc,
                p,
                ctx,
                "ellipse",
                DraftingGeometry::Ellipse {
                    curve: Curve2::Ellipse(e),
                },
            ))
        },
    );

    add_cmd(
        reg,
        "draft.spline",
        &["SPL", "SPLINE", "ספליין"],
        "draft_2d",
        "שרטוט עקום ספליין NURBS",
        "Draw NURBS Spline",
        json!({"required": ["control_points"]}),
        |doc, p, ctx| {
            let pts = req_poly2(p, "control_points")?;
            let deg = p
                .get("degree")
                .and_then(Value::as_u64)
                .unwrap_or(3)
                .min((pts.len() - 1) as u64) as usize;
            let nurbs = NurbsCurve2::clamped_uniform(deg, pts).map_err(CommandError::bad_param)?;
            Ok(insert_drafting(
                doc,
                p,
                ctx,
                "spline",
                DraftingGeometry::NurbsSpline {
                    curve: Curve2::Nurbs(nurbs),
                },
            ))
        },
    );

    add_cmd(
        reg,
        "draft.mtext",
        &["MT", "MTEXT", "טקסט"],
        "draft_2d",
        "כתיבת טקסט עשיר",
        "Create Rich MText",
        json!({"required": ["position", "text"]}),
        |doc, p, ctx| {
            let pos = req_pt2(p, "position")?;
            let raw_text = req_str(p, "text")?.to_string();
            Ok(insert_drafting(
                doc,
                p,
                ctx,
                "mtext",
                DraftingGeometry::MText {
                    position: pos,
                    width: opt_f64(p, "width").unwrap_or(2.0),
                    height: opt_f64(p, "height").unwrap_or(0.25),
                    rotation_rad: opt_f64(p, "rotation_rad").unwrap_or(0.0),
                    raw_text,
                    style: p
                        .get("style")
                        .and_then(Value::as_str)
                        .unwrap_or("STANDARD")
                        .into(),
                },
            ))
        },
    );

    add_cmd(
        reg,
        "draft.hatch",
        &["H", "HATCH", "קיווקוו"],
        "draft_2d",
        "מילוי / קיווקוו משטח",
        "Create Hatch (by boundary or cursor pick inside arrangement)",
        json!({}),
        |doc, p, ctx| {
            let pattern_name = p
                .get("pattern")
                .and_then(Value::as_str)
                .unwrap_or("ANSI31")
                .to_string();
            let (outer_boundary, islands) = if p.get("pick_point").is_some() {
                let pick = req_pt2(p, "pick_point")?;
                let curves: Vec<Curve2> = doc
                    .drafting
                    .values()
                    .filter_map(|r| extract_curve(&r.geometry))
                    .collect();
                let arr =
                    PlanarArrangement::build(&curves, doc.tolerance_m, doc.tolerance_m * 10.0);
                let face = arr.face_at(pick).ok_or_else(|| {
                    CommandError::new(
                        "no_closed_boundary",
                        "לא נמצא אזור סגור סביב נקודת הבחירה",
                        "No closed boundary found around pick point",
                    )
                })?;
                let outer = vec![Curve2::Polyline(Polyline2::from_points(&face.outer, true))];
                let isl = face
                    .islands
                    .iter()
                    .map(|h| vec![Curve2::Polyline(Polyline2::from_points(h, true))])
                    .collect();
                (outer, isl)
            } else {
                let pts = req_poly2(p, "boundary")?;
                (
                    vec![Curve2::Polyline(Polyline2::from_points(&pts, true))],
                    Vec::new(),
                )
            };
            Ok(insert_drafting(
                doc,
                p,
                ctx,
                "hatch",
                DraftingGeometry::Hatch {
                    pattern_name,
                    scale: opt_f64(p, "scale").unwrap_or(1.0),
                    angle_rad: opt_f64(p, "angle_rad").unwrap_or(0.0),
                    solid_fill: p
                        .get("solid_fill")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    outer_boundary,
                    islands,
                },
            ))
        },
    );

    add_cmd(
        reg,
        "draft.dimension",
        &["DIM", "DLI", "מידה"],
        "draft_2d",
        "הוספת מידה",
        "Add Linear/Aligned Dimension",
        json!({"required": ["p1", "p2"]}),
        |doc, p, ctx| {
            let p1 = req_pt2(p, "p1")?;
            let p2 = req_pt2(p, "p2")?;
            let dim_pt = req_pt2(p, "dim_line_point").unwrap_or_else(|_| p1.midpoint(p2));
            let assoc: Vec<Id> = p
                .get("associated_ids")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default();
            Ok(insert_drafting(
                doc,
                p,
                ctx,
                "dim",
                DraftingGeometry::Dimension {
                    p1,
                    p2,
                    dim_line_point: dim_pt,
                    drawn_value: normalize_zero(p1.distance(p2)),
                    written_override: p
                        .get("written")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .into(),
                    associated_ids: assoc,
                    flagged_manual_override: false,
                },
            ))
        },
    );

    add_cmd(
        reg,
        "draft.leader",
        &["LE", "MLEADER", "חץ"],
        "draft_2d",
        "חץ הפניה והערה",
        "Add Leader",
        json!({"required": ["vertices", "text"]}),
        |doc, p, ctx| {
            let arr = p
                .get("vertices")
                .and_then(Value::as_array)
                .ok_or_else(|| CommandError::bad_param("vertices"))?;
            let mut pts = Vec::new();
            for item in arr {
                let pair = item
                    .as_array()
                    .ok_or_else(|| CommandError::bad_param("vertices"))?;
                pts.push(
                    Point2::new(
                        pair[0].as_f64().unwrap_or(0.0),
                        pair[1].as_f64().unwrap_or(0.0),
                    )
                    .normalized(),
                );
            }
            Ok(insert_drafting(
                doc,
                p,
                ctx,
                "leader",
                DraftingGeometry::Leader {
                    vertices: pts,
                    text: req_str(p, "text")?.into(),
                },
            ))
        },
    );

    add_cmd(
        reg,
        "draft.table",
        &["TB", "TABLE", "טבלה"],
        "draft_2d",
        "יצירת טבלה",
        "Create Table",
        json!({"required": ["position", "cells"]}),
        |doc, p, ctx| {
            let pos = req_pt2(p, "position")?;
            let rows_arr = p
                .get("cells")
                .and_then(Value::as_array)
                .ok_or_else(|| CommandError::bad_param("cells"))?;
            let cells: Vec<Vec<String>> = rows_arr
                .iter()
                .map(|r| {
                    r.as_array()
                        .map(|a| {
                            a.iter()
                                .map(|c| c.as_str().unwrap_or("").to_string())
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect();
            let rows = cells.len();
            let cols = cells.first().map(Vec::len).unwrap_or(0);
            Ok(insert_drafting(
                doc,
                p,
                ctx,
                "table",
                DraftingGeometry::Table {
                    position: pos,
                    rows,
                    cols,
                    cells,
                },
            ))
        },
    );

    add_cmd(
        reg,
        "draft.revcloud",
        &["REVCLOUD", "ענן"],
        "draft_2d",
        "ענן תיקון",
        "Draw Revision Cloud",
        json!({"required": ["polygon"]}),
        |doc, p, ctx| {
            let poly = req_poly2(p, "polygon")?;
            let mut arcs = Vec::new();
            for i in 0..poly.len() {
                let a = poly[i];
                let b = poly[(i + 1) % poly.len()];
                arcs.push(Polyline2::bulge_to_curve(a, b, 0.5));
            }
            Ok(insert_drafting(
                doc,
                p,
                ctx,
                "revcloud",
                DraftingGeometry::RevisionCloud {
                    arcs,
                    note: p.get("note").and_then(Value::as_str).unwrap_or("").into(),
                },
            ))
        },
    );

    add_cmd(
        reg,
        "draft.wipeout",
        &["WIPEOUT", "מיסוך"],
        "draft_2d",
        "יצירת מיסוך",
        "Create Wipeout Mask",
        json!({"required": ["boundary"]}),
        |doc, p, ctx| {
            let boundary = req_poly2(p, "boundary")?;
            Ok(insert_drafting(
                doc,
                p,
                ctx,
                "wipeout",
                DraftingGeometry::Wipeout { boundary },
            ))
        },
    );
}

// ---------------------------------------------------------------------------
// Group 3: Level A & B 2D Modify Commands
// ---------------------------------------------------------------------------

fn extract_curve(g: &DraftingGeometry) -> Option<Curve2> {
    match g {
        DraftingGeometry::Line { curve }
        | DraftingGeometry::Polyline { curve }
        | DraftingGeometry::Arc { curve }
        | DraftingGeometry::Circle { curve }
        | DraftingGeometry::Ellipse { curve }
        | DraftingGeometry::NurbsSpline { curve } => Some(curve.clone()),
        _ => None,
    }
}

fn curve_to_drafting_geom(c: Curve2) -> DraftingGeometry {
    match c {
        Curve2::Line(_) => DraftingGeometry::Line { curve: c },
        Curve2::Polyline(_) => DraftingGeometry::Polyline { curve: c },
        Curve2::Arc(_) => DraftingGeometry::Arc { curve: c },
        Curve2::Circle(_) => DraftingGeometry::Circle { curve: c },
        Curve2::Ellipse(_) => DraftingGeometry::Ellipse { curve: c },
        Curve2::Nurbs(_) => DraftingGeometry::NurbsSpline { curve: c },
    }
}

fn transform_point2<F: Fn(Point2) -> Point2>(c: &Curve2, f: &F) -> Curve2 {
    match c {
        Curve2::Line(l) => Curve2::Line(Line2::new(f(l.start), f(l.end))),
        Curve2::Arc(a) => {
            let c_new = f(a.center);
            let s_new = f(a.start_point());
            let e_new = f(a.end_point());
            let m_new = f(a.eval(0.5));
            let r_new = c_new.distance(s_new);
            let sa = d_atan2(s_new.y - c_new.y, s_new.x - c_new.x);
            let ea = d_atan2(e_new.y - c_new.y, e_new.x - c_new.x);
            let ccw_candidate = Arc2::new(c_new, r_new, sa, ea, true);
            let ma = d_atan2(m_new.y - c_new.y, m_new.x - c_new.x);
            let ccw = ccw_candidate.contains_angle(ma, 1.0e-5);
            Curve2::Arc(Arc2::new(c_new, r_new, sa, ea, ccw))
        }
        Curve2::Circle(ci) => {
            let c_new = f(ci.center);
            let edge = f(Point2::new(ci.center.x + ci.radius, ci.center.y));
            Curve2::Circle(Circle2::new(c_new, c_new.distance(edge)))
        }
        Curve2::Ellipse(e) => {
            let c_new = f(e.center);
            let ux = f(Point2::new(
                e.center.x + e.rx * d_cos(e.rotation_rad),
                e.center.y + e.rx * d_sin(e.rotation_rad),
            ));
            let uy = f(Point2::new(
                e.center.x - e.ry * d_sin(e.rotation_rad),
                e.center.y + e.ry * d_cos(e.rotation_rad),
            ));
            Curve2::Ellipse(Ellipse2 {
                center: c_new,
                rx: c_new.distance(ux),
                ry: c_new.distance(uy),
                rotation_rad: d_atan2(ux.y - c_new.y, ux.x - c_new.x),
                start_param: e.start_param,
                end_param: e.end_param,
            })
        }
        Curve2::Nurbs(n) => Curve2::Nurbs(NurbsCurve2 {
            degree: n.degree,
            knots: n.knots.clone(),
            control_points: n.control_points.iter().map(|&p| f(p)).collect(),
            weights: n.weights.clone(),
        }),
        Curve2::Polyline(p) => {
            // Check orientation flip (for mirror)
            let flip = if p.vertices.len() >= 2 {
                let a = p.vertices[0].point;
                let b = p.vertices[1].point;
                let left = a + (b - a).perp_left();
                crate::math::orient2d_raw(f(a), f(b), f(left)) < 0.0
            } else {
                false
            };
            Curve2::Polyline(Polyline2 {
                vertices: p
                    .vertices
                    .iter()
                    .map(|v| PolylineVertex2 {
                        point: f(v.point),
                        bulge: normalize_zero(if flip { -v.bulge } else { v.bulge }),
                    })
                    .collect(),
                closed: p.closed,
            })
        }
    }
}

fn transform_drafting_geom<F: Fn(Point2) -> Point2>(
    g: &DraftingGeometry,
    f: &F,
) -> DraftingGeometry {
    if let Some(c) = extract_curve(g) {
        return curve_to_drafting_geom(transform_point2(&c, f));
    }
    match g {
        DraftingGeometry::Text {
            position,
            height,
            rotation_rad,
            raw_text,
            style,
        } => DraftingGeometry::Text {
            position: f(*position),
            height: *height,
            rotation_rad: *rotation_rad,
            raw_text: raw_text.clone(),
            style: style.clone(),
        },
        DraftingGeometry::MText {
            position,
            width,
            height,
            rotation_rad,
            raw_text,
            style,
        } => DraftingGeometry::MText {
            position: f(*position),
            width: *width,
            height: *height,
            rotation_rad: *rotation_rad,
            raw_text: raw_text.clone(),
            style: style.clone(),
        },
        DraftingGeometry::Dimension {
            p1,
            p2,
            dim_line_point,
            written_override,
            associated_ids,
            flagged_manual_override,
            ..
        } => {
            let np1 = f(*p1);
            let np2 = f(*p2);
            DraftingGeometry::Dimension {
                p1: np1,
                p2: np2,
                dim_line_point: f(*dim_line_point),
                drawn_value: normalize_zero(np1.distance(np2)),
                written_override: written_override.clone(),
                associated_ids: associated_ids.clone(),
                flagged_manual_override: *flagged_manual_override,
            }
        }
        DraftingGeometry::Leader { vertices, text } => DraftingGeometry::Leader {
            vertices: vertices.iter().map(|&p| f(p)).collect(),
            text: text.clone(),
        },
        DraftingGeometry::Wipeout { boundary } => DraftingGeometry::Wipeout {
            boundary: boundary.iter().map(|&p| f(p)).collect(),
        },
        other => other.clone(),
    }
}

fn req_ids(p: &Value, key: &str) -> Result<Vec<Id>, CommandError> {
    if let Some(s) = p.get(key).and_then(Value::as_str) {
        return Ok(vec![s.to_string()]);
    }
    let arr = p
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| CommandError::bad_param(format!("missing id list '{key}'")))?;
    Ok(arr
        .iter()
        .filter_map(Value::as_str)
        .map(String::from)
        .collect())
}

fn register_modify_2d_commands(reg: &mut CommandRegistry) {
    add_cmd(
        reg,
        "modify.move",
        &["M", "MOVE", "הזז"],
        "modify_2d",
        "הזזת עצמים",
        "Move Entities",
        json!({"required": ["ids", "delta"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let ids = req_ids(p, "ids")?;
            let delta = req_pt2(p, "delta")?;
            let shift = Vec2::new(delta.x, delta.y);
            for id in &ids {
                let rec = d
                    .drafting
                    .get_mut(id)
                    .ok_or_else(|| CommandError::not_found("drafting", id))?;
                check_drafting_unlocked_and_editable(rec)?;
                rec.geometry = transform_drafting_geom(&rec.geometry, &|pt| pt + shift);
            }
            Ok((
                d,
                Consequences {
                    moved: ids,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.copy",
        &["CO", "CP", "COPY", "העתק"],
        "modify_2d",
        "העתקת עצמים",
        "Copy Entities",
        json!({"required": ["ids", "delta"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let ids = req_ids(p, "ids")?;
            let delta = req_pt2(p, "delta")?;
            let shift = Vec2::new(delta.x, delta.y);
            let mut created = Vec::new();
            for (idx, id) in ids.iter().enumerate() {
                let src = d
                    .drafting
                    .get(id)
                    .cloned()
                    .ok_or_else(|| CommandError::not_found("drafting", id))?;
                check_drafting_unlocked_and_editable(&src)?;
                let new_id = deterministic_id(&format!("copy:{id}:{idx}:{}", ctx.sequence_hint));
                let geom = transform_drafting_geom(&src.geometry, &|pt| pt + shift);
                d.drafting.insert(
                    new_id.clone(),
                    DraftingRecord::new(new_id.clone(), src.layer_id, geom),
                );
                created.push(new_id);
            }
            Ok((
                d,
                Consequences {
                    moved: created,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.rotate",
        &["RO", "ROTATE", "סובב"],
        "modify_2d",
        "סיבוב עצמים",
        "Rotate Entities",
        json!({"required": ["ids", "center", "angle_rad"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let ids = req_ids(p, "ids")?;
            let center = req_pt2(p, "center")?;
            let angle = req_f64(p, "angle_rad")?;
            for id in &ids {
                let rec = d
                    .drafting
                    .get_mut(id)
                    .ok_or_else(|| CommandError::not_found("drafting", id))?;
                check_drafting_unlocked_and_editable(rec)?;
                rec.geometry = transform_drafting_geom(&rec.geometry, &|pt| {
                    center + (pt - center).rotate(angle)
                });
            }
            Ok((
                d,
                Consequences {
                    moved: ids,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.scale",
        &["SC", "SCALE", "קנה_מידה"],
        "modify_2d",
        "שינוי קנה מידה",
        "Scale Entities",
        json!({"required": ["ids", "center", "factor"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let ids = req_ids(p, "ids")?;
            let center = req_pt2(p, "center")?;
            let factor = req_f64(p, "factor")?;
            if factor.abs() <= 1.0e-9 {
                return Err(CommandError::bad_param("scale factor must be non-zero"));
            }
            for id in &ids {
                let rec = d
                    .drafting
                    .get_mut(id)
                    .ok_or_else(|| CommandError::not_found("drafting", id))?;
                check_drafting_unlocked_and_editable(rec)?;
                rec.geometry = transform_drafting_geom(&rec.geometry, &|pt| {
                    center + (pt - center).scale(factor)
                });
            }
            Ok((
                d,
                Consequences {
                    moved: ids,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.mirror",
        &["MI", "MIRROR", "מראה"],
        "modify_2d",
        "שיקוף עצמים נבחרים סביב ציר",
        "Mirror Chosen Entities Across Axis",
        json!({"required": ["ids", "axis_a", "axis_b"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let ids = req_ids(p, "ids")?;
            let a = req_pt2(p, "axis_a")?;
            let b = req_pt2(p, "axis_b")?;
            let dir = (b - a)
                .normalized()
                .ok_or_else(|| CommandError::bad_param("mirror axis points coincide"))?;
            let keep_original = p
                .get("keep_original")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let reflect = |pt: Point2| -> Point2 {
                let v = pt - a;
                let proj = dir.scale(v.dot(dir));
                let perp = v - proj;
                (a + proj - perp).normalized()
            };
            let mut touched = Vec::new();
            for (idx, id) in ids.iter().enumerate() {
                let src = d
                    .drafting
                    .get(id)
                    .cloned()
                    .ok_or_else(|| CommandError::not_found("drafting", id))?;
                check_drafting_unlocked_and_editable(&src)?;
                let mirrored_geom = transform_drafting_geom(&src.geometry, &reflect);
                if keep_original {
                    let new_id =
                        deterministic_id(&format!("mirror:{id}:{idx}:{}", ctx.sequence_hint));
                    d.drafting.insert(
                        new_id.clone(),
                        DraftingRecord::new(new_id.clone(), src.layer_id, mirrored_geom),
                    );
                    touched.push(new_id);
                } else {
                    d.drafting.get_mut(id).unwrap().geometry = mirrored_geom;
                    touched.push(id.clone());
                }
            }
            Ok((
                d,
                Consequences {
                    moved: touched,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.erase",
        &["E", "ERASE", "מחק"],
        "modify_2d",
        "מחיקת עצמים",
        "Erase Entities",
        json!({"required": ["ids"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let ids = req_ids(p, "ids")?;
            for id in &ids {
                let rec = d
                    .drafting
                    .get(id)
                    .ok_or_else(|| CommandError::not_found("drafting", id))?;
                if rec.is_locked() {
                    return Err(CommandError::locked(id, "locked"));
                }
                d.drafting.remove(id);
            }
            Ok((
                d,
                Consequences {
                    moved: ids,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.trim",
        &["TR", "TRIM", "חתוך"],
        "modify_2d",
        "חיתוך עקום לפי צד בחירה",
        "Trim Curve by Pick Side",
        json!({"required": ["target_id", "cutter_ids", "pick_point"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let tid = req_str(p, "target_id")?;
            let cutter_ids = req_ids(p, "cutter_ids")?;
            let pick = req_pt2(p, "pick_point")?;
            let target_rec = d
                .drafting
                .get(tid)
                .cloned()
                .ok_or_else(|| CommandError::not_found("drafting", tid))?;
            check_drafting_unlocked_and_editable(&target_rec)?;
            let target_curve = extract_curve(&target_rec.geometry)
                .ok_or_else(|| CommandError::bad_param("target has no 2D curve"))?;
            let mut cutters = Vec::new();
            for cid in &cutter_ids {
                if let Some(r) = d.drafting.get(cid) {
                    if let Some(c) = extract_curve(&r.geometry) {
                        cutters.push(c);
                    }
                }
            }
            let pieces = trim_curve(&target_curve, &cutters, pick, d.tolerance_m);
            d.drafting.remove(tid);
            let mut result_ids = Vec::new();
            for (idx, piece) in pieces.into_iter().enumerate() {
                let id = if idx == 0 {
                    tid.to_string()
                } else {
                    deterministic_id(&format!("trim:{tid}:{idx}:{}", ctx.sequence_hint))
                };
                d.drafting.insert(
                    id.clone(),
                    DraftingRecord::new(
                        id.clone(),
                        target_rec.layer_id.clone(),
                        curve_to_drafting_geom(piece),
                    ),
                );
                result_ids.push(id);
            }
            Ok((
                d,
                Consequences {
                    moved: result_ids,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.extend",
        &["EX", "EXTEND", "הארך"],
        "modify_2d",
        "הארכת עקום עד גבול",
        "Extend Curve to Boundary",
        json!({"required": ["target_id", "boundary_ids", "pick_point"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let tid = req_str(p, "target_id")?;
            let boundary_ids = req_ids(p, "boundary_ids")?;
            let pick = req_pt2(p, "pick_point")?;
            let target_rec = d
                .drafting
                .get(tid)
                .cloned()
                .ok_or_else(|| CommandError::not_found("drafting", tid))?;
            check_drafting_unlocked_and_editable(&target_rec)?;
            let target_curve = extract_curve(&target_rec.geometry)
                .ok_or_else(|| CommandError::bad_param("target has no 2D curve"))?;
            let boundaries: Vec<Curve2> = boundary_ids
                .iter()
                .filter_map(|id| d.drafting.get(id).and_then(|r| extract_curve(&r.geometry)))
                .collect();
            let extended = extend_curve(&target_curve, &boundaries, pick, d.tolerance_m)
                .ok_or_else(|| {
                    CommandError::new(
                        "no_intersection",
                        "העקום אינו פוגש את הגבול בכיוון שנבחר",
                        "Curve does not meet boundary in picked direction",
                    )
                })?;
            d.drafting.get_mut(tid).unwrap().geometry = curve_to_drafting_geom(extended);
            Ok((
                d,
                Consequences {
                    moved: vec![tid.to_string()],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.offset",
        &["O", "OFFSET", "היסט"],
        "modify_2d",
        "היסט מדויק של עקום",
        "Exact Curve Offset",
        json!({"required": ["source_id", "distance"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let sid = req_str(p, "source_id")?;
            let dist = req_f64(p, "distance")?;
            let src = d
                .drafting
                .get(sid)
                .cloned()
                .ok_or_else(|| CommandError::not_found("drafting", sid))?;
            check_drafting_unlocked_and_editable(&src)?;
            let curve = extract_curve(&src.geometry)
                .ok_or_else(|| CommandError::bad_param("source has no 2D curve"))?;
            let off = offset_curve(&curve, dist, d.tolerance_m).ok_or_else(|| {
                CommandError::new(
                    "offset_collapsed",
                    "ההיסט ביטל את העקום",
                    "Offset collapsed curve",
                )
            })?;
            let new_id = deterministic_id(&format!("offset:{sid}:{}", ctx.sequence_hint));
            d.drafting.insert(
                new_id.clone(),
                DraftingRecord::new(new_id.clone(), src.layer_id, curve_to_drafting_geom(off)),
            );
            Ok((
                d,
                Consequences {
                    moved: vec![new_id],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.fillet",
        &["F", "FILLET", "עיגול_פינה"],
        "modify_2d",
        "עיגול פינה בין שני קווים",
        "Fillet Two Lines",
        json!({"required": ["id1", "pick1", "id2", "pick2", "radius"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let id1 = req_str(p, "id1")?;
            let id2 = req_str(p, "id2")?;
            let pick1 = req_pt2(p, "pick1")?;
            let pick2 = req_pt2(p, "pick2")?;
            let radius = req_f64(p, "radius")?;
            let r1 = d
                .drafting
                .get(id1)
                .cloned()
                .ok_or_else(|| CommandError::not_found("drafting", id1))?;
            let r2 = d
                .drafting
                .get(id2)
                .cloned()
                .ok_or_else(|| CommandError::not_found("drafting", id2))?;
            check_drafting_unlocked_and_editable(&r1)?;
            check_drafting_unlocked_and_editable(&r2)?;
            let (Some(Curve2::Line(l1)), Some(Curve2::Line(l2))) =
                (extract_curve(&r1.geometry), extract_curve(&r2.geometry))
            else {
                return Err(CommandError::bad_param("fillet expects two line entities"));
            };
            let (nl1, arc_opt, nl2) = fillet_lines(&l1, pick1, &l2, pick2, radius)
                .ok_or_else(|| CommandError::bad_param("cannot fillet parallel or short lines"))?;
            d.drafting.get_mut(id1).unwrap().geometry = DraftingGeometry::Line {
                curve: Curve2::Line(nl1),
            };
            d.drafting.get_mut(id2).unwrap().geometry = DraftingGeometry::Line {
                curve: Curve2::Line(nl2),
            };
            let mut moved = vec![id1.to_string(), id2.to_string()];
            if let Some(arc) = arc_opt {
                let aid = deterministic_id(&format!("fillet:{id1}:{id2}:{}", ctx.sequence_hint));
                d.drafting.insert(
                    aid.clone(),
                    DraftingRecord::new(
                        aid.clone(),
                        r1.layer_id,
                        DraftingGeometry::Arc {
                            curve: Curve2::Arc(arc),
                        },
                    ),
                );
                moved.push(aid);
            }
            Ok((
                d,
                Consequences {
                    moved,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.chamfer",
        &["CHA", "CHAMFER", "פאזה"],
        "modify_2d",
        "קטימת פינה (פאזה)",
        "Chamfer Two Lines",
        json!({"required": ["id1", "pick1", "id2", "pick2", "dist1", "dist2"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let id1 = req_str(p, "id1")?;
            let id2 = req_str(p, "id2")?;
            let pick1 = req_pt2(p, "pick1")?;
            let pick2 = req_pt2(p, "pick2")?;
            let d1 = req_f64(p, "dist1")?;
            let d2 = req_f64(p, "dist2")?;
            let r1 = d
                .drafting
                .get(id1)
                .cloned()
                .ok_or_else(|| CommandError::not_found("drafting", id1))?;
            let r2 = d
                .drafting
                .get(id2)
                .cloned()
                .ok_or_else(|| CommandError::not_found("drafting", id2))?;
            check_drafting_unlocked_and_editable(&r1)?;
            check_drafting_unlocked_and_editable(&r2)?;
            let (Some(Curve2::Line(l1)), Some(Curve2::Line(l2))) =
                (extract_curve(&r1.geometry), extract_curve(&r2.geometry))
            else {
                return Err(CommandError::bad_param("chamfer expects two line entities"));
            };
            let (nl1, bevel, nl2) = chamfer_lines(&l1, pick1, &l2, pick2, d1, d2)
                .ok_or_else(|| CommandError::bad_param("cannot chamfer parallel lines"))?;
            d.drafting.get_mut(id1).unwrap().geometry = DraftingGeometry::Line {
                curve: Curve2::Line(nl1),
            };
            d.drafting.get_mut(id2).unwrap().geometry = DraftingGeometry::Line {
                curve: Curve2::Line(nl2),
            };
            let cid = deterministic_id(&format!("chamfer:{id1}:{id2}:{}", ctx.sequence_hint));
            d.drafting.insert(
                cid.clone(),
                DraftingRecord::new(
                    cid.clone(),
                    r1.layer_id,
                    DraftingGeometry::Line {
                        curve: Curve2::Line(bevel),
                    },
                ),
            );
            Ok((
                d,
                Consequences {
                    moved: vec![id1.to_string(), id2.to_string(), cid],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.break",
        &["BR", "BREAK", "פצל"],
        "modify_2d",
        "פיצול עקום בנקודה או מרווח",
        "Break Curve",
        json!({"required": ["target_id", "p1"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let tid = req_str(p, "target_id")?;
            let p1 = req_pt2(p, "p1")?;
            let p2 = req_pt2(p, "p2").ok();
            let rec = d
                .drafting
                .get(tid)
                .cloned()
                .ok_or_else(|| CommandError::not_found("drafting", tid))?;
            check_drafting_unlocked_and_editable(&rec)?;
            let curve = extract_curve(&rec.geometry)
                .ok_or_else(|| CommandError::bad_param("not a curve"))?;
            let parts = break_curve(&curve, p1, p2);
            d.drafting.remove(tid);
            let mut ids = Vec::new();
            for (idx, part) in parts.into_iter().enumerate() {
                let id = if idx == 0 {
                    tid.to_string()
                } else {
                    deterministic_id(&format!("break:{tid}:{idx}:{}", ctx.sequence_hint))
                };
                d.drafting.insert(
                    id.clone(),
                    DraftingRecord::new(
                        id.clone(),
                        rec.layer_id.clone(),
                        curve_to_drafting_geom(part),
                    ),
                );
                ids.push(id);
            }
            Ok((
                d,
                Consequences {
                    moved: ids,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.join",
        &["J", "JOIN", "חבר"],
        "modify_2d",
        "חיבור קווים וקשתות לפולילקו מדויק",
        "Join Curves into Exact Polyline",
        json!({"required": ["ids"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let ids = req_ids(p, "ids")?;
            if ids.len() < 2 {
                return Err(CommandError::bad_param("join requires >= 2 curves"));
            }
            let mut curves = Vec::new();
            let mut layer_id = d.default_layer_id();
            for (i, id) in ids.iter().enumerate() {
                let r = d
                    .drafting
                    .get(id)
                    .ok_or_else(|| CommandError::not_found("drafting", id))?;
                check_drafting_unlocked_and_editable(r)?;
                if i == 0 {
                    layer_id = r.layer_id.clone();
                }
                curves
                    .push(extract_curve(&r.geometry).ok_or_else(|| {
                        CommandError::bad_param("entity is not a joinable curve")
                    })?);
            }
            let poly = join_curves(&curves, d.tolerance_m * 2.0)
                .ok_or_else(|| CommandError::bad_param("curves cannot be joined"))?;
            for id in &ids {
                d.drafting.remove(id);
            }
            let new_id = deterministic_id(&format!("join:{}:{}", ids[0], ctx.sequence_hint));
            d.drafting.insert(
                new_id.clone(),
                DraftingRecord::new(
                    new_id.clone(),
                    layer_id,
                    DraftingGeometry::Polyline {
                        curve: Curve2::Polyline(poly),
                    },
                ),
            );
            Ok((
                d,
                Consequences {
                    moved: vec![new_id],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.explode",
        &["X", "EXPLODE", "פרק"],
        "modify_2d",
        "פירוק פולילקו לקווים וקשתות מדויקים",
        "Explode Polyline into Exact Lines and Arcs",
        json!({"required": ["id"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let id = req_str(p, "id")?;
            let rec = d
                .drafting
                .get(id)
                .cloned()
                .ok_or_else(|| CommandError::not_found("drafting", id))?;
            check_drafting_unlocked_and_editable(&rec)?;
            let Some(Curve2::Polyline(poly)) = extract_curve(&rec.geometry) else {
                return Err(CommandError::bad_param("explode expects a polyline"));
            };
            d.drafting.remove(id);
            let mut created = Vec::new();
            for (idx, seg) in poly.exact_segments().into_iter().enumerate() {
                let sid = deterministic_id(&format!("explode:{id}:{idx}:{}", ctx.sequence_hint));
                d.drafting.insert(
                    sid.clone(),
                    DraftingRecord::new(
                        sid.clone(),
                        rec.layer_id.clone(),
                        curve_to_drafting_geom(seg),
                    ),
                );
                created.push(sid);
            }
            Ok((
                d,
                Consequences {
                    moved: created,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.stretch",
        &["S", "STRETCH", "מתח"],
        "modify_2d",
        "מתיחת קודקודים בתוך חלון בחירה",
        "Stretch Vertices Inside Crossing Box",
        json!({"required": ["ids", "box_min", "box_max", "delta"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let ids = req_ids(p, "ids")?;
            let bmin = req_pt2(p, "box_min")?;
            let bmax = req_pt2(p, "box_max")?;
            let delta = req_pt2(p, "delta")?;
            let shift = Vec2::new(delta.x, delta.y);
            let in_box = |pt: Point2| -> bool {
                pt.x >= bmin.x && pt.x <= bmax.x && pt.y >= bmin.y && pt.y <= bmax.y
            };
            for id in &ids {
                let rec = d
                    .drafting
                    .get_mut(id)
                    .ok_or_else(|| CommandError::not_found("drafting", id))?;
                check_drafting_unlocked_and_editable(rec)?;
                rec.geometry = transform_drafting_geom(&rec.geometry, &|pt| {
                    if in_box(pt) {
                        pt + shift
                    } else {
                        pt
                    }
                });
            }
            Ok((
                d,
                Consequences {
                    moved: ids,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.array_rect",
        &["AR", "ARRAYRECT", "מערך_מלבני"],
        "modify_2d",
        "מערך מלבני",
        "Rectangular Array",
        json!({"required": ["source_id", "rows", "cols", "dx", "dy"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let sid = req_str(p, "source_id")?;
            let rows = p.get("rows").and_then(Value::as_u64).unwrap_or(1).max(1) as usize;
            let cols = p.get("cols").and_then(Value::as_u64).unwrap_or(1).max(1) as usize;
            let dx = req_f64(p, "dx")?;
            let dy = req_f64(p, "dy")?;
            let src = d
                .drafting
                .get(sid)
                .cloned()
                .ok_or_else(|| CommandError::not_found("drafting", sid))?;
            check_drafting_unlocked_and_editable(&src)?;
            let mut created = Vec::new();
            for r in 0..rows {
                for c in 0..cols {
                    if r == 0 && c == 0 {
                        continue;
                    }
                    let shift = Vec2::new((c as f64) * dx, (r as f64) * dy);
                    let nid =
                        deterministic_id(&format!("arr_rect:{sid}:{r}:{c}:{}", ctx.sequence_hint));
                    let geom = transform_drafting_geom(&src.geometry, &|pt| pt + shift);
                    d.drafting.insert(
                        nid.clone(),
                        DraftingRecord::new(nid.clone(), src.layer_id.clone(), geom),
                    );
                    created.push(nid);
                }
            }
            Ok((
                d,
                Consequences {
                    moved: created,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.array_polar",
        &["ARRAYPOLAR", "מערך_מעגלי"],
        "modify_2d",
        "מערך מעגלי",
        "Polar Array",
        json!({"required": ["source_id", "center", "count"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let sid = req_str(p, "source_id")?;
            let center = req_pt2(p, "center")?;
            let count = p.get("count").and_then(Value::as_u64).unwrap_or(2).max(2) as usize;
            let sweep = opt_f64(p, "sweep_rad").unwrap_or(core::f64::consts::TAU);
            let src = d
                .drafting
                .get(sid)
                .cloned()
                .ok_or_else(|| CommandError::not_found("drafting", sid))?;
            check_drafting_unlocked_and_editable(&src)?;
            let mut created = Vec::new();
            for i in 1..count {
                let ang = sweep * (i as f64) / (count as f64);
                let nid = deterministic_id(&format!("arr_polar:{sid}:{i}:{}", ctx.sequence_hint));
                let geom = transform_drafting_geom(&src.geometry, &|pt| {
                    center + (pt - center).rotate(ang)
                });
                d.drafting.insert(
                    nid.clone(),
                    DraftingRecord::new(nid.clone(), src.layer_id.clone(), geom),
                );
                created.push(nid);
            }
            Ok((
                d,
                Consequences {
                    moved: created,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.array_path",
        &["ARRAYPATH", "מערך_לאורך_נתיב"],
        "modify_2d",
        "מערך לאורך עקום נתיב",
        "Path Array",
        json!({"required": ["source_id", "path_id", "count"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let sid = req_str(p, "source_id")?;
            let pid = req_str(p, "path_id")?;
            let count = p.get("count").and_then(Value::as_u64).unwrap_or(2).max(2) as usize;
            let src = d
                .drafting
                .get(sid)
                .cloned()
                .ok_or_else(|| CommandError::not_found("drafting", sid))?;
            check_drafting_unlocked_and_editable(&src)?;
            let path_rec = d
                .drafting
                .get(pid)
                .ok_or_else(|| CommandError::not_found("drafting", pid))?;
            let path_curve = extract_curve(&path_rec.geometry)
                .ok_or_else(|| CommandError::bad_param("path has no 2D curve"))?;
            let p0 = path_curve.eval(0.0);
            let mut created = Vec::new();
            for i in 1..count {
                let t = (i as f64) / ((count - 1) as f64);
                let shift = path_curve.eval(t) - p0;
                let nid = deterministic_id(&format!("arr_path:{sid}:{i}:{}", ctx.sequence_hint));
                let geom = transform_drafting_geom(&src.geometry, &|pt| pt + shift);
                d.drafting.insert(
                    nid.clone(),
                    DraftingRecord::new(nid.clone(), src.layer_id.clone(), geom),
                );
                created.push(nid);
            }
            Ok((
                d,
                Consequences {
                    moved: created,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.align",
        &["AL", "ALIGN", "יישר"],
        "modify_2d",
        "יישור עצמים לפי שתי נקודות מקור ויעד",
        "Align Entities by Two Reference Pairs",
        json!({"required": ["ids", "src1", "dst1", "src2", "dst2"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let ids = req_ids(p, "ids")?;
            let s1 = req_pt2(p, "src1")?;
            let d1 = req_pt2(p, "dst1")?;
            let s2 = req_pt2(p, "src2")?;
            let d2 = req_pt2(p, "dst2")?;
            let vs = s2 - s1;
            let vd = d2 - d1;
            if vs.length() <= 1.0e-9 || vd.length() <= 1.0e-9 {
                return Err(CommandError::bad_param("align source/dest pairs coincide"));
            }
            let ang = d_atan2(vd.y, vd.x) - d_atan2(vs.y, vs.x);
            let scale = if p.get("scale").and_then(Value::as_bool).unwrap_or(false) {
                vd.length() / vs.length()
            } else {
                1.0
            };
            for id in &ids {
                let rec = d
                    .drafting
                    .get_mut(id)
                    .ok_or_else(|| CommandError::not_found("drafting", id))?;
                check_drafting_unlocked_and_editable(rec)?;
                rec.geometry = transform_drafting_geom(&rec.geometry, &|pt| {
                    d1 + (pt - s1).rotate(ang).scale(scale)
                });
            }
            Ok((
                d,
                Consequences {
                    moved: ids,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "modify.clean_overlaps",
        &["OVERKILL", "נקה_כפילויות"],
        "modify_2d",
        "ניקוי קווים חופפים וכפולים",
        "Clean Overlapping & Duplicate Lines",
        json!({}),
        |doc, p, _| {
            let mut d = doc.clone();
            let tol = opt_f64(p, "tolerance").unwrap_or(d.tolerance_m);
            let mut seen_lines: Vec<(Id, Id, Line2)> = Vec::new();
            let mut removed = Vec::new();
            let all_ids: Vec<Id> = d.drafting.keys().cloned().collect();
            for id in all_ids {
                let rec = &d.drafting[&id];
                if rec.is_locked() {
                    continue;
                }
                if let DraftingGeometry::Line {
                    curve: Curve2::Line(l),
                } = &rec.geometry
                {
                    let is_dup = seen_lines.iter().any(|(_, lay, existing)| {
                        *lay == rec.layer_id
                            && ((existing.start.distance(l.start) <= tol
                                && existing.end.distance(l.end) <= tol)
                                || (existing.start.distance(l.end) <= tol
                                    && existing.end.distance(l.start) <= tol))
                    });
                    if is_dup {
                        d.drafting.remove(&id);
                        removed.push(id);
                    } else {
                        seen_lines.push((id, rec.layer_id.clone(), *l));
                    }
                }
            }
            Ok((
                d,
                Consequences {
                    moved: removed,
                    ..Default::default()
                },
            ))
        },
    );
}

// ---------------------------------------------------------------------------
// Group 4: Level A & B 3D Modelling, Components & Parametric Building Commands
// ---------------------------------------------------------------------------

fn parse_pts3(p: &Value, key: &str) -> Result<Vec<Point3>, CommandError> {
    let arr = p
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| CommandError::bad_param(format!("missing 3D point list '{key}'")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let a = item
            .as_array()
            .ok_or_else(|| CommandError::bad_param(key))?;
        if a.len() < 3 {
            return Err(CommandError::bad_param(key));
        }
        out.push(
            Point3::new(
                a[0].as_f64().ok_or_else(|| CommandError::bad_param(key))?,
                a[1].as_f64().ok_or_else(|| CommandError::bad_param(key))?,
                a[2].as_f64().ok_or_else(|| CommandError::bad_param(key))?,
            )
            .normalized(),
        );
    }
    Ok(out)
}

fn register_model3d_and_building_commands(reg: &mut CommandRegistry) {
    add_cmd(
        reg,
        "model3d.draw_on_face",
        &["DRAWFACE", "ציור_על_פאה"],
        "model_3d",
        "ציור מצולע על פאה קיימת או יצירת צורה חדשה",
        "Draw Polygon on Face (or Create New 3D Face)",
        json!({"required": ["points"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let pts = parse_pts3(p, "points")?;
            if let Some(shape_id) = p.get("shape_id").and_then(Value::as_str) {
                let face_id = p
                    .get("face_id")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| CommandError::bad_param("face_id"))?
                    as u32;
                let shape = d
                    .shapes
                    .get_mut(shape_id)
                    .ok_or_else(|| CommandError::not_found("shape", shape_id))?;
                shape
                    .faces
                    .draw_on_face(face_id, &pts, d.tolerance_m)
                    .map_err(CommandError::bad_param)?;
                shape.smart = None;
                Ok((
                    d,
                    Consequences {
                        moved: vec![shape_id.to_string()],
                        ..Default::default()
                    },
                ))
            } else {
                let mut fs = FaceSet::new();
                fs.add_face_from_points(
                    &pts,
                    &[],
                    p.get("material").and_then(Value::as_str).map(String::from),
                    d.tolerance_m,
                )
                .ok_or_else(|| CommandError::bad_param("degenerate 3D face polygon"))?;
                let id = p
                    .get("id")
                    .and_then(Value::as_str)
                    .map(String::from)
                    .unwrap_or_else(|| {
                        deterministic_id(&format!("shape:{}:{}", d.shapes.len(), ctx.sequence_hint))
                    });
                d.shapes.insert(
                    id.clone(),
                    FreeShape {
                        id: id.clone(),
                        label: format!("S{}", d.shapes.len() + 1),
                        storey: p.get("storey").and_then(Value::as_str).map(String::from),
                        faces: fs,
                        smart: None,
                        refs: Vec::new(),
                        lock: None,
                    },
                );
                Ok((
                    d,
                    Consequences {
                        moved: vec![id],
                        ..Default::default()
                    },
                ))
            }
        },
    );

    add_cmd(
        reg,
        "model3d.push_pull",
        &["PP", "PUSHPULL", "דחיפה_משיכה"],
        "model_3d",
        "דחיפה ומשיכה של פאה (כולל ניקוב חור מלא ואיחוד מישורים)",
        "Push/Pull Face (with Push-Through Hole Cutting & Coplanar Merge)",
        json!({"required": ["shape_id", "face_id", "distance"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let sid = req_str(p, "shape_id")?;
            let fid = p
                .get("face_id")
                .and_then(Value::as_u64)
                .ok_or_else(|| CommandError::bad_param("face_id"))? as u32;
            let dist = req_f64(p, "distance")?;
            let tol = d.tolerance_m;
            let shape = d
                .shapes
                .get_mut(sid)
                .ok_or_else(|| CommandError::not_found("shape", sid))?;
            shape
                .faces
                .push_pull(fid, dist, tol)
                .map_err(CommandError::bad_param)?;
            // Update smart recipe height if simple box/cylinder/extrusion and single cap pushed
            if let Some(SmartRecipe::PolygonExtrusion { height, .. }) = &mut shape.smart {
                *height = normalize_zero(*height + dist);
            } else {
                shape.smart = None;
            }
            Ok((
                d,
                Consequences {
                    moved: vec![sid.to_string()],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "model3d.follow_me",
        &["FOLLOWME", "עקוב_אחרי"],
        "model_3d",
        "משיכת פרופיל לאורך נתיב תלת־ממדי",
        "Follow-Me Sweep Profile Along 3D Path",
        json!({"required": ["profile", "path"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let profile = req_poly2(p, "profile")?;
            let path = parse_pts3(p, "path")?;
            let mat = p.get("material").and_then(Value::as_str).map(String::from);
            let (fs, recipe) =
                FaceSet::follow_me(&profile, &path, mat).map_err(CommandError::bad_param)?;
            let id = p
                .get("id")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| {
                    deterministic_id(&format!("sweep:{}:{}", d.shapes.len(), ctx.sequence_hint))
                });
            d.shapes.insert(
                id.clone(),
                FreeShape {
                    id: id.clone(),
                    label: format!("S{}", d.shapes.len() + 1),
                    storey: p.get("storey").and_then(Value::as_str).map(String::from),
                    faces: fs,
                    smart: Some(recipe),
                    refs: Vec::new(),
                    lock: None,
                },
            );
            Ok((
                d,
                Consequences {
                    moved: vec![id],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "model3d.offset_face",
        &["OFFSETFACE", "היסט_פאה"],
        "model_3d",
        "היסט פנימי או חיצוני על פאה",
        "Offset Face Boundary on Plane",
        json!({"required": ["shape_id", "face_id", "distance"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let sid = req_str(p, "shape_id")?;
            let fid = p
                .get("face_id")
                .and_then(Value::as_u64)
                .ok_or_else(|| CommandError::bad_param("face_id"))? as u32;
            let dist = req_f64(p, "distance")?;
            let tol = d.tolerance_m;
            let shape = d
                .shapes
                .get_mut(sid)
                .ok_or_else(|| CommandError::not_found("shape", sid))?;
            shape
                .faces
                .offset_face(fid, dist, tol)
                .map_err(CommandError::bad_param)?;
            shape.smart = None;
            Ok((
                d,
                Consequences {
                    moved: vec![sid.to_string()],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "model3d.intersect_faces",
        &["INTERSECTFACES", "חיתוך_פאות"],
        "model_3d",
        "מציאת קווי חיתוך בין שתי צורות",
        "Intersect Faces Between Two Shapes",
        json!({"required": ["shape_a", "shape_b"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let a = req_str(p, "shape_a")?;
            let b = req_str(p, "shape_b")?;
            let sa = d
                .shapes
                .get(a)
                .ok_or_else(|| CommandError::not_found("shape", a))?;
            let sb = d
                .shapes
                .get(b)
                .ok_or_else(|| CommandError::not_found("shape", b))?;
            let segs = sa.faces.intersect_faces(&sb.faces, d.tolerance_m);
            let layer_id = d.default_layer_id();
            let mut created = Vec::new();
            for (idx, (p0, p1)) in segs.into_iter().enumerate() {
                let lid = deterministic_id(&format!("ix_seg:{a}:{b}:{idx}:{}", ctx.sequence_hint));
                d.drafting.insert(
                    lid.clone(),
                    DraftingRecord::new(
                        lid.clone(),
                        layer_id.clone(),
                        DraftingGeometry::Line {
                            curve: Curve2::Line(Line2::new(
                                Point2::new(p0.x, p0.y),
                                Point2::new(p1.x, p1.y),
                            )),
                        },
                    ),
                );
                created.push(lid);
            }
            Ok((
                d,
                Consequences {
                    moved: created,
                    ..Default::default()
                },
            ))
        },
    );

    for (cmd_name, he, en, mode) in [
        (
            "model3d.boolean_union",
            "איחוד גופים",
            "Solid Boolean Union",
            0u8,
        ),
        (
            "model3d.boolean_subtract",
            "חיסור גופים",
            "Solid Boolean Subtract",
            1u8,
        ),
        (
            "model3d.boolean_intersect",
            "חיתוך גופים משותף",
            "Solid Boolean Intersect",
            2u8,
        ),
    ] {
        reg.register(CommandSpec {
            name: cmd_name.into(),
            aliases: Vec::new(),
            category: "model_3d".into(),
            label: BilingualText::new(he, en),
            permission_tier: PermissionTier::Own,
            unknown_policy: UnknownOpaquePolicy::LeaveAloneRefuseEdit,
            json_schema: json!({"required": ["target_id", "tool_id"]}),
            exec: match mode {
                0 => |doc, p, _| exec_boolean(doc, p, 0),
                1 => |doc, p, _| exec_boolean(doc, p, 1),
                _ => |doc, p, _| exec_boolean(doc, p, 2),
            },
        });
    }

    add_cmd(
        reg,
        "model3d.section_plane",
        &["SECTIONPLANE", "מישור_חתך"],
        "model_3d",
        "הוספת מישור חתך חי",
        "Add Section Plane",
        json!({"required": ["origin", "normal"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let origin = req_pt3(p, "origin")?;
            let n_pt = req_pt3(p, "normal")?;
            let n = Vec3::new(n_pt.x, n_pt.y, n_pt.z)
                .normalized()
                .ok_or_else(|| CommandError::bad_param("zero section normal"))?;
            let plane = Plane3::from_normal_and_point(n, origin)
                .ok_or_else(|| CommandError::bad_param("invalid section plane"))?;
            let _ = plane;
            let id = deterministic_id(&format!(
                "secplane:{}:{}",
                d.section_planes.len(),
                ctx.sequence_hint
            ));
            d.section_planes.insert(
                id.clone(),
                SectionPlaneRecord {
                    id: id.clone(),
                    label: p
                        .get("label")
                        .and_then(Value::as_str)
                        .unwrap_or("חתך א-א")
                        .into(),
                    origin,
                    normal: [n.x, n.y, n.z],
                    active: p.get("active").and_then(Value::as_bool).unwrap_or(true),
                    fill_hatch: p
                        .get("fill_hatch")
                        .and_then(Value::as_str)
                        .unwrap_or("ANSI31")
                        .into(),
                },
            );
            Ok((
                d,
                Consequences {
                    moved: vec![id],
                    ..Default::default()
                },
            ))
        },
    );

    // --- Component Definitions & Instances (`group`, `make_unique`) ---

    add_cmd(
        reg,
        "component.group",
        &["GROUP", "MAKECOMPONENT", "צור_רכיב"],
        "components",
        "איגוד צורות לרכיב עם מופע",
        "Create Component Definition & Instance",
        json!({"required": ["name"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let name = req_str(p, "name")?.to_string();
            let shape_ids = req_ids(p, "shape_ids").unwrap_or_default();
            let drafting_ids = req_ids(p, "drafting_ids").unwrap_or_default();
            let glue = p
                .get("glue_to_face")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let cuts = p
                .get("cuts_opening")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let cut_loop = req_poly2(p, "cut_loop_2d").unwrap_or_default();

            let def_id = deterministic_id(&format!("comp_def:{name}:{}", ctx.sequence_hint));
            let inst_id = deterministic_id(&format!("comp_inst:{name}:{}", ctx.sequence_hint));

            // Optional glue-to-face hole cutting on target host shape face!
            let mut glued_to = None;
            if cuts && !cut_loop.is_empty() {
                if let (Some(h_sid), Some(h_fid)) = (
                    p.get("host_shape_id").and_then(Value::as_str),
                    p.get("host_face_id").and_then(Value::as_u64),
                ) {
                    let fid = h_fid as u32;
                    let tol = d.tolerance_m;
                    if let Some(hshape) = d.shapes.get_mut(h_sid) {
                        if let Some(hface) = hshape.faces.faces.get(&fid).cloned() {
                            let orig = hshape.faces.vertices[&hface.outer_loop[0]];
                            let p1 = hshape.faces.vertices[&hface.outer_loop[1]];
                            let u = (p1 - orig)
                                .normalized()
                                .unwrap_or_else(|| hface.plane.orthonormal_basis(orig).1);
                            let v = hface
                                .plane
                                .normal
                                .cross(u)
                                .normalized()
                                .unwrap_or_else(|| hface.plane.orthonormal_basis(orig).2);
                            let loop3: Vec<Point3> = cut_loop
                                .iter()
                                .map(|pt| orig + u.scale(pt.x) + v.scale(pt.y))
                                .collect();
                            if let Ok(inner_fid) = hshape.faces.draw_on_face(fid, &loop3, tol) {
                                // Remove the cut sub-face cap to leave an actual opening in the glued face!
                                hshape.faces.faces.remove(&inner_fid);
                                hshape.faces.rebuild_radial_topology();
                                glued_to = Some((h_sid.to_string(), fid));
                            }
                        }
                    }
                }
            }

            d.definitions.insert(
                def_id.clone(),
                ComponentDefinition {
                    id: def_id.clone(),
                    name,
                    shape_ids,
                    drafting_ids,
                    glue_to_face: glue,
                    cuts_opening: cuts,
                    cut_loop_2d: cut_loop,
                },
            );
            d.instances.insert(
                inst_id.clone(),
                ComponentInstance {
                    id: inst_id.clone(),
                    definition_id: def_id.clone(),
                    transform: Transform3::identity(),
                    glued_to_shape_face: glued_to,
                    lock: None,
                },
            );
            Ok((
                d,
                Consequences {
                    moved: vec![def_id, inst_id],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "component.make_unique",
        &["MAKEUNIQUE", "ייחד_רכיב"],
        "components",
        "הפרדת מופע רכיב להגדרה ייחודית עצמאית",
        "Make Component Instance Unique",
        json!({"required": ["instance_id"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let iid = req_str(p, "instance_id")?;
            let inst = d
                .instances
                .get(iid)
                .cloned()
                .ok_or_else(|| CommandError::not_found("instance", iid))?;
            let old_def = d
                .definitions
                .get(&inst.definition_id)
                .cloned()
                .ok_or_else(|| CommandError::not_found("definition", &inst.definition_id))?;

            let mut cloned_shapes = Vec::new();
            for sid in &old_def.shape_ids {
                if let Some(sh) = d.shapes.get(sid).cloned() {
                    let nsid = deterministic_id(&format!(
                        "unique_shape:{sid}:{iid}:{}",
                        ctx.sequence_hint
                    ));
                    let mut nsh = sh;
                    nsh.id = nsid.clone();
                    d.shapes.insert(nsid.clone(), nsh);
                    cloned_shapes.push(nsid);
                }
            }
            let new_def_id = deterministic_id(&format!("unique_def:{iid}:{}", ctx.sequence_hint));
            d.definitions.insert(
                new_def_id.clone(),
                ComponentDefinition {
                    id: new_def_id.clone(),
                    name: format!("{} #unique", old_def.name),
                    shape_ids: cloned_shapes.clone(),
                    drafting_ids: old_def.drafting_ids.clone(),
                    glue_to_face: old_def.glue_to_face,
                    cuts_opening: old_def.cuts_opening,
                    cut_loop_2d: old_def.cut_loop_2d,
                },
            );
            d.instances.get_mut(iid).unwrap().definition_id = new_def_id.clone();
            let mut moved = vec![iid.to_string(), new_def_id];
            moved.extend(cloned_shapes);
            Ok((
                d,
                Consequences {
                    moved,
                    ..Default::default()
                },
            ))
        },
    );

    // --- Parametric Building Commands ---

    add_cmd(
        reg,
        "building.place_wall",
        &["WALL", "בנה_קיר"],
        "building",
        "בניית קיר פרמטרי",
        "Place Parametric Wall",
        json!({"required": ["start", "end"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let storey = p
                .get("storey")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| ensure_default_storey(&mut d));
            let start = req_pt2(p, "start")?;
            let end = req_pt2(p, "end")?;
            let thickness = opt_f64(p, "thickness_m").unwrap_or(0.10);
            let height = opt_f64(p, "height_m").unwrap_or(2.70);
            let exterior = p.get("exterior").and_then(Value::as_bool).unwrap_or(false);
            let role = match p
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or(if exterior {
                    "load_bearing"
                } else {
                    "partition"
                }) {
                "load_bearing" => WallRole::LoadBearing,
                "shaft_or_core" => WallRole::ShaftOrCore,
                "protected_room" => WallRole::ProtectedRoom,
                "unknown" => WallRole::Unknown,
                _ => WallRole::Partition,
            };
            let label = p
                .get("label")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| format!("W{}", d.building.walls.len() + 1));
            let id = p
                .get("id")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| {
                    deterministic_id(&format!("wall:{label}:{}", ctx.sequence_hint))
                });
            d.building.walls.insert(
                id.clone(),
                Wall {
                    id: id.clone(),
                    label,
                    storey,
                    axis: vec![Curve2::Line(Line2::new(start, end))],
                    thickness: Val::from_user(thickness),
                    base: Val::from_user(opt_f64(p, "base_m").unwrap_or(0.0)),
                    height: Val::from_user(height),
                    exterior: Val::from_user(exterior),
                    role: Val::from_user(role),
                    joins: Vec::new(),
                    refs: Vec::new(),
                    lock: match role {
                        WallRole::ProtectedRoom => {
                            Some(Lock::active(LockReason::ProtectedRoom, Source::User))
                        }
                        WallRole::ShaftOrCore => Some(Lock::active(LockReason::Core, Source::User)),
                        WallRole::LoadBearing => {
                            Some(Lock::active(LockReason::LoadBearing, Source::User))
                        }
                        _ => None,
                    },
                },
            );
            d.recompute_wall_joins();
            Ok((
                d,
                Consequences {
                    moved: vec![id],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "building.move_wall",
        &["MOVEWALL", "הזז_קיר"],
        "building",
        "הזזת קיר בניצב לציר עם עדכון חדרים, פתחים ומידות",
        "Move Wall Along Normal with Full Topological Consequences",
        json!({"required": ["wall_id", "offset_m"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let wid = find_wall_id(&d, req_str(p, "wall_id")?)?;
            check_wall_unlocked(&d.building.walls[&wid])?;
            let offset_m = req_f64(p, "offset_m")?;
            let old_line = d.building.walls[&wid]
                .primary_line()
                .ok_or_else(|| CommandError::bad_param("wall has no primary line"))?;
            let new_line = old_line
                .offset(offset_m)
                .ok_or_else(|| CommandError::bad_param("zero-length wall"))?;
            d.building.walls.get_mut(&wid).unwrap().axis = vec![Curve2::Line(new_line)];
            let (followed, areas_before_after) =
                d.propagate_wall_change(&wid, Some(old_line), new_line);
            Ok((
                d,
                Consequences {
                    moved: vec![wid],
                    followed,
                    areas_before_after,
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "building.place_opening",
        &["DOOR", "WINDOW", "מקם_פתח"],
        "building",
        "מיקום דלת או חלון המתארחים בקיר",
        "Place Hosted Door / Window Opening on Wall",
        json!({"required": ["host_wall_id", "offset_m", "kind", "width_m"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let wid = find_wall_id(&d, req_str(p, "host_wall_id")?)?;
            let offset_m = req_f64(p, "offset_m")?;
            let width_m = req_f64(p, "width_m")?;
            let kind = match req_str(p, "kind")? {
                "door" => OpeningKind::Door,
                "window" => OpeningKind::Window,
                "void" => OpeningKind::Void,
                other => return Err(CommandError::bad_param(other)),
            };
            let wall = &d.building.walls[&wid];
            let storey = wall.storey.clone();
            let (center, rot) = wall.point_and_angle_at_offset(offset_m);
            let label = p
                .get("label")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| {
                    let ch = if kind == OpeningKind::Door { "D" } else { "W" };
                    format!("{ch}{}", d.building.openings.len() + 1)
                });
            let id = p
                .get("id")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| deterministic_id(&format!("op:{label}:{}", ctx.sequence_hint)));
            d.building.openings.insert(
                id.clone(),
                Opening {
                    id: id.clone(),
                    label,
                    storey,
                    host: wid,
                    offset: normalize_zero(offset_m),
                    kind,
                    width: Val::from_user(width_m),
                    // Never equate clear_width to width without explicit input!
                    clear_width: opt_f64(p, "clear_width_m").map(Val::from_user),
                    height: Val::from_user(opt_f64(p, "height_m").unwrap_or(2.10)),
                    sill: Val::from_user(opt_f64(p, "sill_m").unwrap_or(
                        if kind == OpeningKind::Window {
                            1.0
                        } else {
                            0.0
                        },
                    )),
                    swing: if kind == OpeningKind::Door {
                        Some(Swing {
                            hinge: SwingSide::Left,
                            toward_left: true,
                            angle_deg: 90.0,
                        })
                    } else {
                        None
                    },
                    blast: p.get("blast").and_then(Value::as_bool).unwrap_or(false),
                    derived_center: center,
                    derived_rotation_deg: rot,
                    refs: Vec::new(),
                    lock: None,
                },
            );
            Ok((
                d,
                Consequences {
                    moved: vec![id],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "building.resize_opening",
        &["RESIZEOPENING", "שנה_רוחב_פתח"],
        "building",
        "שינוי רוחב או היסט של פתח בקיר",
        "Resize or Shift Hosted Opening",
        json!({"required": ["opening_id"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let oid = find_opening_id(&d, req_str(p, "opening_id")?)?;
            let host_id = d.building.openings[&oid].host.clone();
            if let Some(w) = opt_f64(p, "width_m") {
                d.building.openings.get_mut(&oid).unwrap().width = Val::from_user(w);
            }
            if let Some(cw) = opt_f64(p, "clear_width_m") {
                d.building.openings.get_mut(&oid).unwrap().clear_width = Some(Val::from_user(cw));
            }
            if let Some(off) = opt_f64(p, "offset_m") {
                d.building.openings.get_mut(&oid).unwrap().offset = normalize_zero(off);
            }
            if let Some(h) = opt_f64(p, "height_m") {
                d.building.openings.get_mut(&oid).unwrap().height = Val::from_user(h);
            }
            if let Some(wall) = d.building.walls.get(&host_id) {
                let off = d.building.openings[&oid].offset;
                let (pt, rot) = wall.point_and_angle_at_offset(off);
                let op = d.building.openings.get_mut(&oid).unwrap();
                op.derived_center = pt;
                op.derived_rotation_deg = rot;
            }
            Ok((
                d,
                Consequences {
                    moved: vec![oid],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "building.flip_swing",
        &["FLIPSWING", "הפוך_פתיחת_דלת"],
        "building",
        "היפוך כיוון או ציר פתיחה של דלת",
        "Flip Door Swing Direction or Hinge Side",
        json!({"required": ["opening_id"]}),
        |doc, p, _| {
            let mut d = doc.clone();
            let oid = find_opening_id(&d, req_str(p, "opening_id")?)?;
            let op = d.building.openings.get_mut(&oid).unwrap();
            let flip_side = p
                .get("flip_hinge")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let flip_dir = p
                .get("flip_direction")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let mut sw = op.swing.unwrap_or(Swing {
                hinge: SwingSide::Left,
                toward_left: true,
                angle_deg: 90.0,
            });
            if flip_side {
                sw.hinge = match sw.hinge {
                    SwingSide::Left => SwingSide::Right,
                    SwingSide::Right => SwingSide::Left,
                    other => other,
                };
            }
            if flip_dir {
                sw.toward_left = !sw.toward_left;
            }
            op.swing = Some(sw);
            Ok((
                d,
                Consequences {
                    moved: vec![oid],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "building.place_slab",
        &["SLAB", "מקם_תקרה"],
        "building",
        "יצירת תקרה / רצפה עם פתחים",
        "Place Slab with Optional Holes",
        json!({"required": ["outline"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let storey = p
                .get("storey")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| ensure_default_storey(&mut d));
            let pts = req_poly2(p, "outline")?;
            let holes: Vec<Vec<Curve2>> = p
                .get("holes")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|h| {
                            let h_arr = h.as_array()?;
                            let h_pts: Vec<Point2> = h_arr
                                .iter()
                                .filter_map(|pair| {
                                    let pa = pair.as_array()?;
                                    Some(Point2::new(pa[0].as_f64()?, pa[1].as_f64()?).normalized())
                                })
                                .collect();
                            if h_pts.len() >= 3 {
                                Some(vec![Curve2::Polyline(Polyline2::from_points(&h_pts, true))])
                            } else {
                                None
                            }
                        })
                        .collect()
                })
                .unwrap_or_default();
            let label = format!("SL{}", d.building.slabs.len() + 1);
            let id = deterministic_id(&format!("slab:{label}:{}", ctx.sequence_hint));
            d.building.slabs.insert(
                id.clone(),
                Slab {
                    id: id.clone(),
                    label,
                    storey,
                    outline: vec![Curve2::Polyline(Polyline2::from_points(&pts, true))],
                    thickness: Val::from_user(opt_f64(p, "thickness_m").unwrap_or(0.20)),
                    top_offset: 0.0,
                    holes,
                    refs: Vec::new(),
                    lock: None,
                },
            );
            Ok((
                d,
                Consequences {
                    moved: vec![id],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "building.place_roof",
        &["ROOF", "מקם_גג"],
        "building",
        "יצירת גג פרמטרי",
        "Place Parametric Roof",
        json!({"required": ["outline", "form"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let storey = p
                .get("storey")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| ensure_default_storey(&mut d));
            let pts = req_poly2(p, "outline")?;
            let form = match req_str(p, "form")? {
                "flat" => RoofForm::Flat,
                "shed" => RoofForm::Shed,
                "gable" => RoofForm::Gable,
                "hip" => RoofForm::Hip,
                "complex" => RoofForm::Complex,
                other => return Err(CommandError::bad_param(other)),
            };
            let label = format!("RF{}", d.building.roofs.len() + 1);
            let id = deterministic_id(&format!("roof:{label}:{}", ctx.sequence_hint));
            d.building.roofs.insert(
                id.clone(),
                Roof {
                    id: id.clone(),
                    label,
                    storey,
                    outline: vec![Curve2::Polyline(Polyline2::from_points(&pts, true))],
                    form,
                    pitch: opt_f64(p, "pitch_deg").map(Val::from_user),
                    refs: Vec::new(),
                    lock: None,
                },
            );
            Ok((
                d,
                Consequences {
                    moved: vec![id],
                    ..Default::default()
                },
            ))
        },
    );

    add_cmd(
        reg,
        "building.place_stair",
        &["STAIR", "מקם_מדרגות"],
        "building",
        "יצירת גרם מדרגות פרמטרי",
        "Place Parametric Stair",
        json!({"required": ["start", "end", "risers"]}),
        |doc, p, ctx| {
            let mut d = doc.clone();
            let storey = p
                .get("storey")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| ensure_default_storey(&mut d));
            let start = req_pt2(p, "start")?;
            let end = req_pt2(p, "end")?;
            let risers = p
                .get("risers")
                .and_then(Value::as_u64)
                .ok_or_else(|| CommandError::bad_param("risers"))?
                .clamp(1, 60) as u32;
            let width_m = opt_f64(p, "width_m").unwrap_or(1.00);
            let riser_m = opt_f64(p, "riser_m").unwrap_or(0.165);
            let tread_m = opt_f64(p, "tread_m").unwrap_or_else(|| {
                normalize_zero(start.distance(end) / ((risers.saturating_sub(1)).max(1) as f64))
            });
            let label = format!("ST{}", d.building.stairs.len() + 1);
            let id = deterministic_id(&format!("stair:{label}:{}", ctx.sequence_hint));
            d.building.stairs.insert(
                id.clone(),
                Stair {
                    id: id.clone(),
                    label,
                    storey,
                    to_storey: p.get("to_storey").and_then(Value::as_str).map(String::from),
                    flights: vec![Flight {
                        start,
                        end,
                        risers,
                        width_m,
                    }],
                    riser: Val::from_user(riser_m),
                    tread: Val::from_user(tread_m),
                    width: Val::from_user(width_m),
                    refs: Vec::new(),
                    lock: None,
                },
            );
            Ok((
                d,
                Consequences {
                    moved: vec![id],
                    ..Default::default()
                },
            ))
        },
    );

    // Human overruling of wall role (overruling unlocks a load-bearing judgement when set to partition!)
    reg.register(CommandSpec {
        name: "building.set_wall_role".into(),
        aliases: vec!["WALLROLE".into()],
        category: "building".into(),
        label: BilingualText::new(
            "קביעת סיווג קיר על ידי עורך הבקשה",
            "Override Wall Role Judgement",
        ),
        permission_tier: PermissionTier::AlwaysAsk,
        unknown_policy: UnknownOpaquePolicy::LeaveAloneRefuseEdit,
        json_schema: json!({"required": ["wall_id", "role", "by"]}),
        exec: |doc, p, _| {
            let mut d = doc.clone();
            let wid = find_wall_id(&d, req_str(p, "wall_id")?)?;
            let by = req_str(p, "by")?.to_string();
            let reason = p
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or("הכרעת עורך הבקשה")
                .to_string();
            let role = match req_str(p, "role")? {
                "partition" => WallRole::Partition,
                "load_bearing" => WallRole::LoadBearing,
                "shaft_or_core" => WallRole::ShaftOrCore,
                "protected_room" => WallRole::ProtectedRoom,
                "unknown" => WallRole::Unknown,
                other => return Err(CommandError::bad_param(other)),
            };
            let w = d.building.walls.get_mut(&wid).unwrap();
            w.role = Val::from_user(role);
            if role == WallRole::Partition {
                if let Some(lock) = &mut w.lock {
                    lock.unlocked = Some(UnlockRecord {
                        by,
                        at: "user_override".into(),
                        reason,
                    });
                }
            } else {
                let why = match role {
                    WallRole::ProtectedRoom => LockReason::ProtectedRoom,
                    WallRole::ShaftOrCore => LockReason::Core,
                    _ => LockReason::LoadBearing,
                };
                w.lock = Some(Lock::active(why, Source::User));
            }
            Ok((
                d,
                Consequences {
                    moved: vec![wid],
                    ..Default::default()
                },
            ))
        },
    });
}

fn exec_boolean(
    doc: &CanonicalDocument,
    p: &Value,
    mode: u8,
) -> Result<(CanonicalDocument, Consequences), CommandError> {
    let mut d = doc.clone();
    let tid = req_str(p, "target_id")?;
    let tool_id = req_str(p, "tool_id")?;
    let target = d
        .shapes
        .get(tid)
        .cloned()
        .ok_or_else(|| CommandError::not_found("shape", tid))?;
    let tool = d
        .shapes
        .get(tool_id)
        .cloned()
        .ok_or_else(|| CommandError::not_found("shape", tool_id))?;
    let result_fs = match mode {
        0 => target.faces.boolean_union(&tool.faces, d.tolerance_m),
        1 => target.faces.boolean_subtract(&tool.faces, d.tolerance_m),
        _ => target.faces.boolean_intersect(&tool.faces, d.tolerance_m),
    };
    let s = d.shapes.get_mut(tid).unwrap();
    s.faces = result_fs;
    s.smart = None;
    if p.get("consume_tool")
        .and_then(Value::as_bool)
        .unwrap_or(true)
    {
        d.shapes.remove(tool_id);
    }
    Ok((
        d,
        Consequences {
            moved: vec![tid.to_string()],
            followed: vec![tool_id.to_string()],
            ..Default::default()
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::Units;

    #[test]
    fn door_and_space_checks_follow_israeli_minimums() {
        let regs = CheckRegistry::new_with_builtins();
        let mut doc = CanonicalDocument::new(Units::M);
        doc.building.storeys.insert(
            "F0".into(),
            Storey {
                id: "F0".into(),
                name: BilingualText::new("קומה 0", "Floor 0"),
                order: 0,
                elevation: Val::from_drawing(0.0),
                floor_to_floor: Val::from_drawing(2.8),
                plan_transform: crate::math::Transform2::identity(),
                heights_confirmed: true,
            },
        );
        doc.building.walls.insert(
            "W1".into(),
            Wall {
                id: "W1".into(),
                label: "W1".into(),
                storey: "F0".into(),
                axis: vec![Curve2::Line(Line2::new(
                    Point2::new(0.0, 0.0),
                    Point2::new(5.0, 0.0),
                ))],
                thickness: Val::from_drawing(0.2),
                base: Val::from_drawing(0.0),
                height: Val::from_drawing(2.7),
                exterior: Val::from_drawing(true),
                role: Val::from_drawing(WallRole::Partition),
                joins: Vec::new(),
                refs: Vec::new(),
                lock: None,
            },
        );
        doc.building.walls.insert(
            "W_SVC".into(),
            Wall {
                id: "W_SVC".into(),
                label: "W_SVC".into(),
                storey: "F0".into(),
                axis: vec![Curve2::Line(Line2::new(
                    Point2::new(0.0, 2.0),
                    Point2::new(3.0, 2.0),
                ))],
                thickness: Val::from_drawing(0.1),
                base: Val::from_drawing(0.0),
                height: Val::from_drawing(2.7),
                exterior: Val::from_drawing(false),
                role: Val::from_drawing(WallRole::Partition),
                joins: Vec::new(),
                refs: Vec::new(),
                lock: None,
            },
        );

        let make_door = |id: &str, label: &str, host: &str, cw: f64, blast: bool| Opening {
            id: id.into(),
            label: label.into(),
            storey: "F0".into(),
            host: host.into(),
            offset: 1.0,
            kind: OpeningKind::Door,
            width: Val::from_drawing(cw + 0.1),
            clear_width: Some(Val::from_drawing(cw)),
            height: Val::from_drawing(2.1),
            sill: Val::from_drawing(0.0),
            swing: None,
            blast,
            derived_center: Point2::new(1.0, 0.0),
            derived_rotation_deg: 0.0,
            refs: Vec::new(),
            lock: None,
        };
        // Blast door at 0.70 passes (min 0.70). Exit door at 0.75 fails (min 0.80).
        // Habitable/default door at 0.70 passes. Service door at 0.60 passes.
        doc.building.openings.insert(
            "D_BLAST".into(),
            make_door("D_BLAST", "F0-D01", "W1", 0.70, true),
        );
        doc.building.openings.insert(
            "D_EXIT".into(),
            make_door("D_EXIT", "דלת כניסה", "W1", 0.75, false),
        );
        doc.building.openings.insert(
            "D_HAB".into(),
            make_door("D_HAB", "F0-D02", "W1", 0.70, false),
        );
        doc.building.openings.insert(
            "D_SVC".into(),
            make_door("D_SVC", "F0-D03", "W_SVC", 0.60, false),
        );

        let make_space =
            |id: &str, use_kind: &str, area: f64, width: f64, wall: Option<&str>| Space {
                id: id.into(),
                label: id.into(),
                storey: "F0".into(),
                name: id.into(),
                boundary: wall
                    .map(|w| {
                        vec![crate::document::SpaceBoundaryEdge {
                            wall: w.into(),
                            side: crate::document::WallSide::Left,
                        }]
                    })
                    .unwrap_or_default(),
                polygon: vec![
                    Point2::new(0.0, 0.0),
                    Point2::new(width, 0.0),
                    Point2::new(width, area / width.max(0.1)),
                    Point2::new(0.0, area / width.max(0.1)),
                ],
                area_m2: area,
                min_width_m: width,
                use_kind: Val::from_drawing(use_kind.into()),
                wet_kind: None,
                mech_vent: false,
                ceiling: Val::from_drawing(2.6),
                stated_area: None,
                refs: Vec::new(),
                lock: None,
            };
        doc.building.spaces.insert(
            "SP_SHL".into(),
            make_space("SP_SHL", "shelter", 9.0, 1.60, None),
        );
        doc.building.spaces.insert(
            "SP_BTH".into(),
            make_space("SP_BTH", "bathroom", 2.5, 1.42, None),
        );
        doc.building.spaces.insert(
            "SP_WC".into(),
            make_space("SP_WC", "toilet", 1.1, 0.80, None),
        );
        doc.building.spaces.insert(
            "SP_SHW".into(),
            make_space("SP_SHW", "shower", 1.8, 0.88, None),
        );
        doc.building.spaces.insert(
            "SP_SVC".into(),
            make_space("SP_SVC", "storage", 2.0, 1.0, Some("W_SVC")),
        );

        let findings = regs.run_all(&doc);
        assert!(!findings.iter().any(|f| f.entity_id == "D_BLAST"));
        assert!(findings
            .iter()
            .any(|f| f.entity_id == "D_EXIT" && f.required == Some(0.80)));
        assert!(!findings.iter().any(|f| f.entity_id == "D_HAB"));
        assert!(!findings.iter().any(|f| f.entity_id == "D_SVC"));
        assert!(!findings.iter().any(|f| f.entity_id == "SP_SHL"));
        assert!(findings
            .iter()
            .any(|f| f.entity_id == "SP_BTH" && f.required == Some(1.45)));
        assert!(!findings.iter().any(|f| f.entity_id == "SP_WC"));
        assert!(findings
            .iter()
            .any(|f| f.entity_id == "SP_SHW" && f.required == Some(0.90)));
    }
}
