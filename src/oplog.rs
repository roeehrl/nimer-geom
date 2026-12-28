//! Deterministic Operation Log, Atomic Operations + Exact Inverses, Consequences,
//! Branches, Author-Scoped Undo (`undo(author_id)`), and Assistant Run Undo
//! (`undo_run(run_id)`).
//!
//! Matches `DESIGN.md` §§7, 11, 12.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::document::{
    deterministic_id, BilingualText, CanonicalDocument, ComponentDefinition, ComponentInstance,
    DraftingRecord, Fixture, FreeShape, Id, Layer, Opening, Railing, Roof, SectionPlaneRecord,
    Slab, Space, Stair, Storey, Wall, ENGINE_VERSION,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthorKind {
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockReason {
    pub entity_id: Id,
    pub code: String,
    pub limit_m: Option<f64>,
    pub message: BilingualText,
}

/// Complete topological consequence summary returned by every command transaction.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Consequences {
    pub moved: Vec<Id>,
    pub followed: Vec<Id>,
    pub areas_before_after: BTreeMap<Id, (f64, f64)>,
    pub blocked_by: Vec<BlockReason>,
    pub max_move_m: Option<f64>,
    pub warnings: Vec<BilingualText>,
}

/// Atomic deterministic document mutation (`Op`). Every variant carries full before/after
/// values so `inverse()` is exact and replaying old logs on newer engine versions produces
/// identical state without re-running heuristics (`DESIGN.md` §7 rule 4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op_kind", rename_all = "snake_case")]
pub enum Op {
    UpsertLayer {
        before: Option<Layer>,
        after: Layer,
    },
    RemoveLayer {
        before: Layer,
    },
    UpsertDrafting {
        before: Option<DraftingRecord>,
        after: DraftingRecord,
    },
    RemoveDrafting {
        before: DraftingRecord,
    },
    UpsertShape {
        before: Option<FreeShape>,
        after: FreeShape,
    },
    RemoveShape {
        before: FreeShape,
    },
    UpsertDefinition {
        before: Option<ComponentDefinition>,
        after: ComponentDefinition,
    },
    RemoveDefinition {
        before: ComponentDefinition,
    },
    UpsertInstance {
        before: Option<ComponentInstance>,
        after: ComponentInstance,
    },
    RemoveInstance {
        before: ComponentInstance,
    },
    UpsertSectionPlane {
        before: Option<SectionPlaneRecord>,
        after: SectionPlaneRecord,
    },
    RemoveSectionPlane {
        before: SectionPlaneRecord,
    },
    UpsertStorey {
        before: Option<Storey>,
        after: Storey,
    },
    RemoveStorey {
        before: Storey,
    },
    UpsertWall {
        before: Option<Wall>,
        after: Wall,
    },
    RemoveWall {
        before: Wall,
    },
    UpsertOpening {
        before: Option<Opening>,
        after: Opening,
    },
    RemoveOpening {
        before: Opening,
    },
    UpsertSlab {
        before: Option<Slab>,
        after: Slab,
    },
    RemoveSlab {
        before: Slab,
    },
    UpsertRoof {
        before: Option<Roof>,
        after: Roof,
    },
    RemoveRoof {
        before: Roof,
    },
    UpsertStair {
        before: Option<Stair>,
        after: Stair,
    },
    RemoveStair {
        before: Stair,
    },
    UpsertRailing {
        before: Option<Railing>,
        after: Railing,
    },
    RemoveRailing {
        before: Railing,
    },
    UpsertFixture {
        before: Option<Fixture>,
        after: Fixture,
    },
    RemoveFixture {
        before: Fixture,
    },
    UpsertSpace {
        before: Option<Space>,
        after: Space,
    },
    RemoveSpace {
        before: Space,
    },
}

impl Op {
    /// Exact algebraic inverse of this atomic operation.
    pub fn inverse(&self) -> Op {
        match self {
            Op::UpsertLayer {
                before: Some(b), ..
            } => Op::UpsertLayer {
                before: None,
                after: b.clone(),
            },
            Op::UpsertLayer {
                before: None,
                after,
            } => Op::RemoveLayer {
                before: after.clone(),
            },
            Op::RemoveLayer { before } => Op::UpsertLayer {
                before: None,
                after: before.clone(),
            },

            Op::UpsertDrafting {
                before: Some(b),
                after,
            } => Op::UpsertDrafting {
                before: Some(after.clone()),
                after: b.clone(),
            },
            Op::UpsertDrafting {
                before: None,
                after,
            } => Op::RemoveDrafting {
                before: after.clone(),
            },
            Op::RemoveDrafting { before } => Op::UpsertDrafting {
                before: None,
                after: before.clone(),
            },

            Op::UpsertShape {
                before: Some(b),
                after,
            } => Op::UpsertShape {
                before: Some(after.clone()),
                after: b.clone(),
            },
            Op::UpsertShape {
                before: None,
                after,
            } => Op::RemoveShape {
                before: after.clone(),
            },
            Op::RemoveShape { before } => Op::UpsertShape {
                before: None,
                after: before.clone(),
            },

            Op::UpsertDefinition {
                before: Some(b),
                after,
            } => Op::UpsertDefinition {
                before: Some(after.clone()),
                after: b.clone(),
            },
            Op::UpsertDefinition {
                before: None,
                after,
            } => Op::RemoveDefinition {
                before: after.clone(),
            },
            Op::RemoveDefinition { before } => Op::UpsertDefinition {
                before: None,
                after: before.clone(),
            },

            Op::UpsertInstance {
                before: Some(b),
                after,
            } => Op::UpsertInstance {
                before: Some(after.clone()),
                after: b.clone(),
            },
            Op::UpsertInstance {
                before: None,
                after,
            } => Op::RemoveInstance {
                before: after.clone(),
            },
            Op::RemoveInstance { before } => Op::UpsertInstance {
                before: None,
                after: before.clone(),
            },

            Op::UpsertSectionPlane {
                before: Some(b),
                after,
            } => Op::UpsertSectionPlane {
                before: Some(after.clone()),
                after: b.clone(),
            },
            Op::UpsertSectionPlane {
                before: None,
                after,
            } => Op::RemoveSectionPlane {
                before: after.clone(),
            },
            Op::RemoveSectionPlane { before } => Op::UpsertSectionPlane {
                before: None,
                after: before.clone(),
            },

            Op::UpsertStorey {
                before: Some(b),
                after,
            } => Op::UpsertStorey {
                before: Some(after.clone()),
                after: b.clone(),
            },
            Op::UpsertStorey {
                before: None,
                after,
            } => Op::RemoveStorey {
                before: after.clone(),
            },
            Op::RemoveStorey { before } => Op::UpsertStorey {
                before: None,
                after: before.clone(),
            },

            Op::UpsertWall {
                before: Some(b),
                after,
            } => Op::UpsertWall {
                before: Some(after.clone()),
                after: b.clone(),
            },
            Op::UpsertWall {
                before: None,
                after,
            } => Op::RemoveWall {
                before: after.clone(),
            },
            Op::RemoveWall { before } => Op::UpsertWall {
                before: None,
                after: before.clone(),
            },

            Op::UpsertOpening {
                before: Some(b),
                after,
            } => Op::UpsertOpening {
                before: Some(after.clone()),
                after: b.clone(),
            },
            Op::UpsertOpening {
                before: None,
                after,
            } => Op::RemoveOpening {
                before: after.clone(),
            },
            Op::RemoveOpening { before } => Op::UpsertOpening {
                before: None,
                after: before.clone(),
            },

            Op::UpsertSlab {
                before: Some(b),
                after,
            } => Op::UpsertSlab {
                before: Some(after.clone()),
                after: b.clone(),
            },
            Op::UpsertSlab {
                before: None,
                after,
            } => Op::RemoveSlab {
                before: after.clone(),
            },
            Op::RemoveSlab { before } => Op::UpsertSlab {
                before: None,
                after: before.clone(),
            },

            Op::UpsertRoof {
                before: Some(b),
                after,
            } => Op::UpsertRoof {
                before: Some(after.clone()),
                after: b.clone(),
            },
            Op::UpsertRoof {
                before: None,
                after,
            } => Op::RemoveRoof {
                before: after.clone(),
            },
            Op::RemoveRoof { before } => Op::UpsertRoof {
                before: None,
                after: before.clone(),
            },

            Op::UpsertStair {
                before: Some(b),
                after,
            } => Op::UpsertStair {
                before: Some(after.clone()),
                after: b.clone(),
            },
            Op::UpsertStair {
                before: None,
                after,
            } => Op::RemoveStair {
                before: after.clone(),
            },
            Op::RemoveStair { before } => Op::UpsertStair {
                before: None,
                after: before.clone(),
            },

            Op::UpsertRailing {
                before: Some(b),
                after,
            } => Op::UpsertRailing {
                before: Some(after.clone()),
                after: b.clone(),
            },
            Op::UpsertRailing {
                before: None,
                after,
            } => Op::RemoveRailing {
                before: after.clone(),
            },
            Op::RemoveRailing { before } => Op::UpsertRailing {
                before: None,
                after: before.clone(),
            },

            Op::UpsertFixture {
                before: Some(b),
                after,
            } => Op::UpsertFixture {
                before: Some(after.clone()),
                after: b.clone(),
            },
            Op::UpsertFixture {
                before: None,
                after,
            } => Op::RemoveFixture {
                before: after.clone(),
            },
            Op::RemoveFixture { before } => Op::UpsertFixture {
                before: None,
                after: before.clone(),
            },

            Op::UpsertSpace {
                before: Some(b),
                after,
            } => Op::UpsertSpace {
                before: Some(after.clone()),
                after: b.clone(),
            },
            Op::UpsertSpace {
                before: None,
                after,
            } => Op::RemoveSpace {
                before: after.clone(),
            },
            Op::RemoveSpace { before } => Op::UpsertSpace {
                before: None,
                after: before.clone(),
            },
        }
    }

    pub fn entity_id(&self) -> &str {
        match self {
            Op::UpsertLayer { after, .. } => &after.id,
            Op::RemoveLayer { before } => &before.id,
            Op::UpsertDrafting { after, .. } => &after.id,
            Op::RemoveDrafting { before } => &before.id,
            Op::UpsertShape { after, .. } => &after.id,
            Op::RemoveShape { before } => &before.id,
            Op::UpsertDefinition { after, .. } => &after.id,
            Op::RemoveDefinition { before } => &before.id,
            Op::UpsertInstance { after, .. } => &after.id,
            Op::RemoveInstance { before } => &before.id,
            Op::UpsertSectionPlane { after, .. } => &after.id,
            Op::RemoveSectionPlane { before } => &before.id,
            Op::UpsertStorey { after, .. } => &after.id,
            Op::RemoveStorey { before } => &before.id,
            Op::UpsertWall { after, .. } => &after.id,
            Op::RemoveWall { before } => &before.id,
            Op::UpsertOpening { after, .. } => &after.id,
            Op::RemoveOpening { before } => &before.id,
            Op::UpsertSlab { after, .. } => &after.id,
            Op::RemoveSlab { before } => &before.id,
            Op::UpsertRoof { after, .. } => &after.id,
            Op::RemoveRoof { before } => &before.id,
            Op::UpsertStair { after, .. } => &after.id,
            Op::RemoveStair { before } => &before.id,
            Op::UpsertRailing { after, .. } => &after.id,
            Op::RemoveRailing { before } => &before.id,
            Op::UpsertFixture { after, .. } => &after.id,
            Op::RemoveFixture { before } => &before.id,
            Op::UpsertSpace { after, .. } => &after.id,
            Op::RemoveSpace { before } => &before.id,
        }
    }

    pub fn apply(&self, doc: &mut CanonicalDocument) {
        match self {
            Op::UpsertLayer { after, .. } => {
                doc.layers.insert(after.id.clone(), after.clone());
            }
            Op::RemoveLayer { before } => {
                doc.layers.remove(&before.id);
            }
            Op::UpsertDrafting { after, .. } => {
                doc.drafting.insert(after.id.clone(), after.clone());
            }
            Op::RemoveDrafting { before } => {
                doc.drafting.remove(&before.id);
            }
            Op::UpsertShape { after, .. } => {
                doc.shapes.insert(after.id.clone(), after.clone());
            }
            Op::RemoveShape { before } => {
                doc.shapes.remove(&before.id);
            }
            Op::UpsertDefinition { after, .. } => {
                doc.definitions.insert(after.id.clone(), after.clone());
            }
            Op::RemoveDefinition { before } => {
                doc.definitions.remove(&before.id);
            }
            Op::UpsertInstance { after, .. } => {
                doc.instances.insert(after.id.clone(), after.clone());
            }
            Op::RemoveInstance { before } => {
                doc.instances.remove(&before.id);
            }
            Op::UpsertSectionPlane { after, .. } => {
                doc.section_planes.insert(after.id.clone(), after.clone());
            }
            Op::RemoveSectionPlane { before } => {
                doc.section_planes.remove(&before.id);
            }
            Op::UpsertStorey { after, .. } => {
                doc.building.storeys.insert(after.id.clone(), after.clone());
            }
            Op::RemoveStorey { before } => {
                doc.building.storeys.remove(&before.id);
            }
            Op::UpsertWall { after, .. } => {
                doc.building.walls.insert(after.id.clone(), after.clone());
            }
            Op::RemoveWall { before } => {
                doc.building.walls.remove(&before.id);
            }
            Op::UpsertOpening { after, .. } => {
                doc.building
                    .openings
                    .insert(after.id.clone(), after.clone());
            }
            Op::RemoveOpening { before } => {
                doc.building.openings.remove(&before.id);
            }
            Op::UpsertSlab { after, .. } => {
                doc.building.slabs.insert(after.id.clone(), after.clone());
            }
            Op::RemoveSlab { before } => {
                doc.building.slabs.remove(&before.id);
            }
            Op::UpsertRoof { after, .. } => {
                doc.building.roofs.insert(after.id.clone(), after.clone());
            }
            Op::RemoveRoof { before } => {
                doc.building.roofs.remove(&before.id);
            }
            Op::UpsertStair { after, .. } => {
                doc.building.stairs.insert(after.id.clone(), after.clone());
            }
            Op::RemoveStair { before } => {
                doc.building.stairs.remove(&before.id);
            }
            Op::UpsertRailing { after, .. } => {
                doc.building
                    .railings
                    .insert(after.id.clone(), after.clone());
            }
            Op::RemoveRailing { before } => {
                doc.building.railings.remove(&before.id);
            }
            Op::UpsertFixture { after, .. } => {
                doc.building
                    .fixtures
                    .insert(after.id.clone(), after.clone());
            }
            Op::RemoveFixture { before } => {
                doc.building.fixtures.remove(&before.id);
            }
            Op::UpsertSpace { after, .. } => {
                doc.building.spaces.insert(after.id.clone(), after.clone());
            }
            Op::RemoveSpace { before } => {
                doc.building.spaces.remove(&before.id);
            }
        }
    }
}

/// Computes exact minimal `Vec<Op>` transforming `before` into `after` across all maps.
pub fn diff_documents_to_ops(before: &CanonicalDocument, after: &CanonicalDocument) -> Vec<Op> {
    let mut ops = Vec::new();
    macro_rules! diff_map {
        ($bmap:expr, $amap:expr, $upsert:ident, $remove:ident) => {
            for (k, av) in $amap {
                let bv = $bmap.get(k);
                if bv != Some(av) {
                    ops.push(Op::$upsert {
                        before: bv.cloned(),
                        after: av.clone(),
                    });
                }
            }
            for (k, bv) in $bmap {
                if !$amap.contains_key(k) {
                    ops.push(Op::$remove { before: bv.clone() });
                }
            }
        };
    }

    diff_map!(&before.layers, &after.layers, UpsertLayer, RemoveLayer);
    diff_map!(
        &before.drafting,
        &after.drafting,
        UpsertDrafting,
        RemoveDrafting
    );
    diff_map!(&before.shapes, &after.shapes, UpsertShape, RemoveShape);
    diff_map!(
        &before.definitions,
        &after.definitions,
        UpsertDefinition,
        RemoveDefinition
    );
    diff_map!(
        &before.instances,
        &after.instances,
        UpsertInstance,
        RemoveInstance
    );
    diff_map!(
        &before.section_planes,
        &after.section_planes,
        UpsertSectionPlane,
        RemoveSectionPlane
    );
    diff_map!(
        &before.building.storeys,
        &after.building.storeys,
        UpsertStorey,
        RemoveStorey
    );
    diff_map!(
        &before.building.walls,
        &after.building.walls,
        UpsertWall,
        RemoveWall
    );
    diff_map!(
        &before.building.openings,
        &after.building.openings,
        UpsertOpening,
        RemoveOpening
    );
    diff_map!(
        &before.building.slabs,
        &after.building.slabs,
        UpsertSlab,
        RemoveSlab
    );
    diff_map!(
        &before.building.roofs,
        &after.building.roofs,
        UpsertRoof,
        RemoveRoof
    );
    diff_map!(
        &before.building.stairs,
        &after.building.stairs,
        UpsertStair,
        RemoveStair
    );
    diff_map!(
        &before.building.railings,
        &after.building.railings,
        UpsertRailing,
        RemoveRailing
    );
    diff_map!(
        &before.building.fixtures,
        &after.building.fixtures,
        UpsertFixture,
        RemoveFixture
    );
    diff_map!(
        &before.building.spaces,
        &after.building.spaces,
        UpsertSpace,
        RemoveSpace
    );
    ops
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transaction {
    pub tx_id: Id,
    pub sequence: u64,
    pub author_id: String,
    pub author_kind: AuthorKind,
    pub run_id: Option<String>,
    pub command_name: String,
    pub params: serde_json::Value,
    pub base_version_hash: String,
    pub after_version_hash: String,
    pub ops: Vec<Op>,
    pub inverse_ops: Vec<Op>,
    pub consequences: Consequences,
    pub engine_version: String,
    /// When this transaction is an undo, lists the `tx_id`s it reversed (append-only log: nothing is erased!).
    pub undoes_tx_ids: Vec<Id>,
}

impl Transaction {
    pub fn touched_entities(&self) -> BTreeSet<Id> {
        self.ops.iter().map(|o| o.entity_id().to_string()).collect()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionContext {
    pub author_id: String,
    pub author_kind: AuthorKind,
    pub run_id: Option<String>,
    pub sequence_hint: u64,
}

impl Default for ExecutionContext {
    fn default() -> Self {
        Self {
            author_id: "user:local".into(),
            author_kind: AuthorKind::User,
            run_id: None,
            sequence_hint: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum UndoOutcome {
    Applied {
        undo_transaction: Box<Transaction>,
    },
    NothingToUndo,
    /// Later edits by another author/user touched entities modified by the target transaction/run!
    Conflict {
        target_tx_ids: Vec<Id>,
        conflicting_tx_ids: Vec<Id>,
        conflicting_entities: Vec<Id>,
        message: BilingualText,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BranchKind {
    Draft,
    Trial,
    AssistantSandbox,
}

/// Immutable-log document branch (`DESIGN.md` §§7, 11, 12).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocumentBranch {
    pub branch_id: Id,
    pub kind: BranchKind,
    pub base_version_hash: String,
    pub document: CanonicalDocument,
    pub log: Vec<Transaction>,
}

impl DocumentBranch {
    pub fn new(
        branch_id: impl Into<String>,
        kind: BranchKind,
        document: CanonicalDocument,
    ) -> Self {
        let base_version_hash = document.version_hash();
        Self {
            branch_id: branch_id.into(),
            kind,
            base_version_hash,
            document,
            log: Vec::new(),
        }
    }

    pub fn next_sequence(&self) -> u64 {
        (self.log.len() as u64) + 1
    }

    /// Commits a generated `Transaction` onto `self.document` and appends it to `self.log`.
    pub fn commit(&mut self, mut tx: Transaction) {
        tx.sequence = self.next_sequence();
        for op in &tx.ops {
            op.apply(&mut self.document);
        }
        tx.after_version_hash = self.document.version_hash();
        self.log.push(tx);
    }

    /// Set of `tx_id`s that have already been undone by a later undo transaction.
    pub fn undone_tx_ids(&self) -> BTreeSet<Id> {
        let mut set = BTreeSet::new();
        for tx in &self.log {
            for id in &tx.undoes_tx_ids {
                set.insert(id.clone());
            }
        }
        set
    }

    /// **Author-Scoped Undo** (`DESIGN.md` §8.1 / Onshape rule & §9):
    /// Undoes ONLY `author_id`'s latest active (non-undone, non-undo) transaction by appending
    /// an inverse transaction, preserving concurrent assistant or peer transactions!
    /// If a later active transaction touched any entity modified by `author_id`'s transaction,
    /// returns `UndoOutcome::Conflict` without corrupting state.
    pub fn undo_author(&mut self, author_id: &str) -> UndoOutcome {
        let already_undone = self.undone_tx_ids();
        let Some(target_idx) = self.log.iter().rposition(|tx| {
            tx.author_id == author_id
                && tx.undoes_tx_ids.is_empty()
                && !already_undone.contains(&tx.tx_id)
        }) else {
            return UndoOutcome::NothingToUndo;
        };

        let target_tx = &self.log[target_idx];
        let target_entities = target_tx.touched_entities();

        // Check if any active later transaction touched overlapping entities
        let mut conflicting_txs = Vec::new();
        let mut conflicting_ents = BTreeSet::new();
        for later_tx in &self.log[(target_idx + 1)..] {
            if !later_tx.undoes_tx_ids.is_empty() || already_undone.contains(&later_tx.tx_id) {
                continue;
            }
            let overlap: Vec<Id> = later_tx
                .touched_entities()
                .intersection(&target_entities)
                .cloned()
                .collect();
            if !overlap.is_empty() {
                conflicting_txs.push(later_tx.tx_id.clone());
                conflicting_ents.extend(overlap);
            }
        }

        if !conflicting_txs.is_empty() {
            return UndoOutcome::Conflict {
                target_tx_ids: vec![target_tx.tx_id.clone()],
                conflicting_tx_ids: conflicting_txs,
                conflicting_entities: conflicting_ents.into_iter().collect(),
                message: BilingualText::new(
                    "לא ניתן לבטל פעולה זו אוטומטית כי שינוי מאוחר יותר נגע באותם עצמים",
                    "Cannot undo automatically because a subsequent edit modified the same entities",
                ),
            };
        }

        // Build inverse transaction against current state
        let base_hash = self.document.version_hash();
        let seq = self.next_sequence();
        let mut inv_ops = target_tx.inverse_ops.clone();
        // Refresh `before` snapshots in `inv_ops` from current `self.document` so double-inverse stays exact
        let mut preview_doc = self.document.clone();
        for op in &inv_ops {
            op.apply(&mut preview_doc);
        }
        inv_ops = diff_documents_to_ops(&self.document, &preview_doc);
        let double_inv: Vec<Op> = inv_ops.iter().rev().map(Op::inverse).collect();
        let after_hash = preview_doc.version_hash();

        let undo_tx = Transaction {
            tx_id: deterministic_id(&format!("undo:{seq}:{base_hash}")),
            sequence: seq,
            author_id: author_id.to_string(),
            author_kind: target_tx.author_kind,
            run_id: None,
            command_name: "oplog.undo_author".into(),
            params: serde_json::json!({ "author_id": author_id, "undone_tx": target_tx.tx_id }),
            base_version_hash: base_hash,
            after_version_hash: after_hash,
            ops: inv_ops,
            inverse_ops: double_inv,
            consequences: Consequences::default(),
            engine_version: ENGINE_VERSION.into(),
            undoes_tx_ids: vec![target_tx.tx_id.clone()],
        };
        self.document = preview_doc;
        self.log.push(undo_tx.clone());
        UndoOutcome::Applied {
            undo_transaction: Box::new(undo_tx),
        }
    }

    /// **Assistant Run Undo** (`DESIGN.md` §11 — ביטול כל הריצה):
    /// Reverses an entire assistant run (`run_id`) in one new version while preserving all
    /// subsequent user edits! If subsequent user work rests on an entity changed by the run,
    /// reports `UndoOutcome::Conflict` naming the exact entities and transactions.
    pub fn undo_run(&mut self, run_id: &str, requested_by: &str) -> UndoOutcome {
        let already_undone = self.undone_tx_ids();
        let run_indices: Vec<usize> = self
            .log
            .iter()
            .enumerate()
            .filter(|(_, tx)| {
                tx.run_id.as_deref() == Some(run_id)
                    && tx.undoes_tx_ids.is_empty()
                    && !already_undone.contains(&tx.tx_id)
            })
            .map(|(i, _)| i)
            .collect();

        if run_indices.is_empty() {
            return UndoOutcome::NothingToUndo;
        }

        let first_idx = run_indices[0];
        let run_tx_id_set: BTreeSet<Id> = run_indices
            .iter()
            .map(|&i| self.log[i].tx_id.clone())
            .collect();
        let mut run_entities = BTreeSet::new();
        for &i in &run_indices {
            run_entities.extend(self.log[i].touched_entities());
        }

        // Check non-run active transactions after `first_idx` for entity dependencies
        let mut conflicting_txs = Vec::new();
        let mut conflicting_ents = BTreeSet::new();
        for later_tx in &self.log[(first_idx + 1)..] {
            if run_tx_id_set.contains(&later_tx.tx_id)
                || !later_tx.undoes_tx_ids.is_empty()
                || already_undone.contains(&later_tx.tx_id)
            {
                continue;
            }
            let overlap: Vec<Id> = later_tx
                .touched_entities()
                .intersection(&run_entities)
                .cloned()
                .collect();
            if !overlap.is_empty() {
                conflicting_txs.push(later_tx.tx_id.clone());
                conflicting_ents.extend(overlap);
            }
        }

        if !conflicting_txs.is_empty() {
            return UndoOutcome::Conflict {
                target_tx_ids: run_tx_id_set.into_iter().collect(),
                conflicting_tx_ids: conflicting_txs,
                conflicting_entities: conflicting_ents.into_iter().collect(),
                message: BilingualText::new(
                    "עריכה מאוחרת יותר נשענת על שינוי מתוך הריצה; אשר/י כיצד להמשיך",
                    "Later edits depend on an entity modified in this assistant run; confirm before undoing",
                ),
            };
        }

        // Apply inverse_ops of every transaction in the run in reverse chronological order
        let base_hash = self.document.version_hash();
        let seq = self.next_sequence();
        let mut preview_doc = self.document.clone();
        for &idx in run_indices.iter().rev() {
            for op in &self.log[idx].inverse_ops {
                op.apply(&mut preview_doc);
            }
        }
        let inv_ops = diff_documents_to_ops(&self.document, &preview_doc);
        let double_inv: Vec<Op> = inv_ops.iter().rev().map(Op::inverse).collect();
        let after_hash = preview_doc.version_hash();
        let target_ids: Vec<Id> = run_indices
            .iter()
            .map(|&i| self.log[i].tx_id.clone())
            .collect();

        let undo_tx = Transaction {
            tx_id: deterministic_id(&format!("undo_run:{run_id}:{seq}:{base_hash}")),
            sequence: seq,
            author_id: requested_by.to_string(),
            author_kind: AuthorKind::User,
            run_id: Some(run_id.to_string()),
            command_name: "oplog.undo_run".into(),
            params: serde_json::json!({ "run_id": run_id, "undone_txs": target_ids }),
            base_version_hash: base_hash,
            after_version_hash: after_hash,
            ops: inv_ops,
            inverse_ops: double_inv,
            consequences: Consequences::default(),
            engine_version: ENGINE_VERSION.into(),
            undoes_tx_ids: target_ids,
        };
        self.document = preview_doc;
        self.log.push(undo_tx.clone());
        UndoOutcome::Applied {
            undo_transaction: Box::new(undo_tx),
        }
    }
}
