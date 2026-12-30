//! 1D Interval Clearance Solver (`how_far_can_move`, `what_blocks`, `solve_clearance`),
//! Clean-Room Two-Phase Simplex Multi-Wall Linear Programming Solver
//! (`solve_multi_wall_redesign`), and The 5 Deterministic Gates (`validate_five_gates`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::document::{BilingualText, CanonicalDocument, Id, WallRole, WallSide};
use crate::math::{normalize_zero, round_mm};
use crate::oplog::{AuthorKind, BlockReason, ExecutionContext, Transaction};
use crate::reconstruct::{judge_wall, WallJudgeContext};
use crate::registries::{CheckRegistry, CommandRegistry, LiveFinding};

// ---------------------------------------------------------------------------
// 1D Interval Solver (`how_far_can_move`, `what_blocks`, `solve_clearance`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoveInterval {
    pub wall_id: Id,
    /// Maximum feasible move toward right normal (`offset_m < 0`), `<= 0.0`.
    pub min_offset_m: f64,
    /// Maximum feasible move toward left normal (`offset_m > 0`), `>= 0.0`.
    pub max_offset_m: f64,
    pub min_blocked_by: Option<BlockReason>,
    pub max_blocked_by: Option<BlockReason>,
    pub movable: bool,
    pub thin_evidence: bool,
}

pub fn default_room_minimums(use_kind: &str) -> (f64, f64) {
    // Official Israeli Planning & Building / Home Front Command minimums:
    // habitable 2.04(a)(1), shelter IL-OREF-M02 / reg. 198(b), bathroom 2.04(a)(5),
    // toilet 2.04(a)(6), shower 2.04(a)(10), kitchen 2.04(a)(9), corridor 3.2.12.5.
    match use_kind {
        "habitable" => (8.0, 2.60),
        "shelter" => (9.0, 1.60),
        "corridor" => (0.0, 0.90),
        "bathroom" => (2.5, 1.45),
        "toilet" => (1.1, 0.80),
        "shower" => (1.8, 0.90),
        "kitchen" => (5.0, 1.70),
        _ => (0.0, 0.0),
    }
}

/// Computes the exact 1D feasible displacement interval `[min_offset_m, max_offset_m]`
/// along `wall_id`'s left normal (`offset > 0` moves toward `WallSide::Left`, shrinking
/// `Left` spaces and expanding `Right` spaces).
pub fn how_far_can_move(doc: &CanonicalDocument, wall_id: &str) -> Option<MoveInterval> {
    let wall = doc.building.walls.get(wall_id)?;
    let jctx = WallJudgeContext::default();
    let judgement = judge_wall(doc, wall_id, &jctx)?;

    // Check explicit lock or unmovable wall role
    if let Some(lock) = &wall.lock {
        if lock.is_locked() {
            let reason = BlockReason {
                entity_id: wall.id.clone(),
                code: format!("locked_{:?}", lock.why).to_ascii_lowercase(),
                limit_m: Some(0.0),
                message: BilingualText::new(
                    format!("הקיר {} נעול ({:?})", wall.label, lock.why),
                    format!("Wall {} is locked ({:?})", wall.label, lock.why),
                ),
            };
            return Some(MoveInterval {
                wall_id: wall.id.clone(),
                min_offset_m: 0.0,
                max_offset_m: 0.0,
                min_blocked_by: Some(reason.clone()),
                max_blocked_by: Some(reason),
                movable: false,
                thin_evidence: judgement.thin_evidence,
            });
        }
    }

    if !judgement.movable_by_assistant {
        let reason = BlockReason {
            entity_id: wall.id.clone(),
            code: format!("wall_role_{:?}", judgement.role).to_ascii_lowercase(),
            limit_m: Some(0.0),
            message: BilingualText::new(
                format!(
                    "הקיר {} סווג כ־{:?} ואינו ניתן להזזה",
                    wall.label, judgement.role
                ),
                format!(
                    "Wall {} judged as {:?} and cannot be moved",
                    wall.label, judgement.role
                ),
            ),
        };
        return Some(MoveInterval {
            wall_id: wall.id.clone(),
            min_offset_m: 0.0,
            max_offset_m: 0.0,
            min_blocked_by: Some(reason.clone()),
            max_blocked_by: Some(reason),
            movable: false,
            thin_evidence: judgement.thin_evidence,
        });
    }

    let wall_len = wall.length().max(0.1);
    let wall_line = wall.primary_line()?;
    let wall_dir = wall_line.direction()?;
    let left_normal = wall_dir.perp_left();

    let mut max_pos = 10.0f64; // max move toward +left_normal
    let mut max_neg = 10.0f64; // max magnitude toward -left_normal (`min_offset_m = -max_neg`)
    let mut pos_blocker: Option<BlockReason> = None;
    let mut neg_blocker: Option<BlockReason> = None;

    // 1. Adjacent bound spaces: minimum width, minimum area, and fixture clearances!
    for sp in doc.building.spaces.values() {
        let Some(edge) = sp.boundary.iter().find(|b| b.wall == wall_id) else {
            continue;
        };
        let (min_area, min_w) = default_room_minimums(&sp.use_kind.value);

        // Moving toward the space's side shrinks that space!
        let mut space_slack = f64::INFINITY;
        let mut limit_code = String::new();
        let mut limit_msg = BilingualText::new("", "");

        if min_w > 0.0 && sp.min_width_m > 0.0 {
            let w_slack = (sp.min_width_m - min_w).max(0.0);
            if w_slack < space_slack {
                space_slack = w_slack;
                limit_code = "min_room_width".into();
                limit_msg = BilingualText::new(
                    format!("רוחב מזערי של {} ({:.2} מ׳)", sp.name, min_w),
                    format!("Minimum width of '{}' ({:.2}m)", sp.name, min_w),
                );
            }
        }
        if min_area > 0.0 && sp.area_m2 > 0.0 {
            let a_slack = ((sp.area_m2 - min_area) / wall_len).max(0.0);
            if a_slack < space_slack {
                space_slack = a_slack;
                limit_code = "min_room_area".into();
                limit_msg = BilingualText::new(
                    format!("שטח מזערי של {} ({:.2} מ״ר)", sp.name, min_area),
                    format!("Minimum area of '{}' ({:.2} m²)", sp.name, min_area),
                );
            }
        }

        // Check fixtures inside `sp`: wall inner face cannot encroach within 0.60m clear front of fixture
        for fx in doc.building.fixtures.values() {
            if fx.room.as_deref() == Some(sp.id.as_str()) {
                let (_, foot) = wall_line.project(fx.position);
                let dist_center = (fx.position - foot).dot(left_normal).abs();
                let clear_dist = dist_center - 0.5 * wall.thickness.value - 0.5 * fx.depth_m;
                let fx_slack = (clear_dist - 0.55).max(0.0);
                if fx_slack < space_slack {
                    space_slack = fx_slack;
                    limit_code = "fixture_clearance".into();
                    limit_msg = BilingualText::new(
                        format!("מרווח שימוש סביב קבועה ({}) ב־{}", fx.kind, sp.name),
                        format!("Clearance around fixture ({}) in '{}'", fx.kind, sp.name),
                    );
                }
            }
        }

        if space_slack.is_finite() {
            match edge.side {
                WallSide::Left => {
                    if space_slack < max_pos {
                        max_pos = space_slack;
                        pos_blocker = Some(BlockReason {
                            entity_id: sp.id.clone(),
                            code: limit_code,
                            limit_m: Some(round_mm(space_slack)),
                            message: limit_msg,
                        });
                    }
                }
                WallSide::Right => {
                    if space_slack < max_neg {
                        max_neg = space_slack;
                        neg_blocker = Some(BlockReason {
                            entity_id: sp.id.clone(),
                            code: limit_code,
                            limit_m: Some(round_mm(-space_slack)),
                            message: limit_msg,
                        });
                    }
                }
            }
        }
    }

    // 2. Openings hosted on perpendicular joined walls: wall cannot collide into a door/window jamb!
    for j in &wall.joins {
        let Some(nw) = doc.building.walls.get(&j.wall) else {
            continue;
        };
        let Some(nl) = nw.primary_line() else {
            continue;
        };
        for op in doc.building.openings.values() {
            if op.host != nw.id {
                continue;
            }
            let (op_pt, _) = nw.point_and_angle_at_offset(op.offset);
            let (_, foot) = wall_line.project(op_pt);
            let signed_d = (op_pt - foot).dot(left_normal);
            let clear_to_jamb =
                (signed_d.abs() - 0.5 * op.width.value - 0.5 * wall.thickness.value - 0.05)
                    .max(0.0);
            let _ = nl;
            if signed_d > 0.0 && clear_to_jamb < max_pos {
                max_pos = clear_to_jamb;
                pos_blocker = Some(BlockReason {
                    entity_id: op.id.clone(),
                    code: "perpendicular_opening_jamb".into(),
                    limit_m: Some(round_mm(clear_to_jamb)),
                    message: BilingualText::new(
                        format!("מזוזת הפתח {} בקיר הסמוך", op.label),
                        format!("Jamb of opening {} on joined wall", op.label),
                    ),
                });
            } else if signed_d < 0.0 && clear_to_jamb < max_neg {
                max_neg = clear_to_jamb;
                neg_blocker = Some(BlockReason {
                    entity_id: op.id.clone(),
                    code: "perpendicular_opening_jamb".into(),
                    limit_m: Some(round_mm(-clear_to_jamb)),
                    message: BilingualText::new(
                        format!("מזוזת הפתח {} בקיר הסמוך", op.label),
                        format!("Jamb of opening {} on joined wall", op.label),
                    ),
                });
            }
        }
    }

    Some(MoveInterval {
        wall_id: wall.id.clone(),
        min_offset_m: round_mm(-max_neg),
        max_offset_m: round_mm(max_pos),
        min_blocked_by: neg_blocker,
        max_blocked_by: pos_blocker,
        movable: true,
        thin_evidence: judgement.thin_evidence,
    })
}

/// Reports every obstacle blocking `wall_id` from moving by `desired_offset_m`.
pub fn what_blocks(
    doc: &CanonicalDocument,
    wall_id: &str,
    desired_offset_m: f64,
) -> Vec<BlockReason> {
    let Some(interval) = how_far_can_move(doc, wall_id) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if desired_offset_m > interval.max_offset_m + 1.0e-6 {
        if let Some(b) = interval.max_blocked_by {
            out.push(b);
        }
    }
    if desired_offset_m < interval.min_offset_m - 1.0e-6 {
        if let Some(b) = interval.min_blocked_by {
            out.push(b);
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "goal", rename_all = "snake_case")]
pub enum ClearanceRequest {
    DoorClearWidth {
        opening_id: Id,
        required_clear_width_m: f64,
        frame_allowance_m: f64,
    },
    SpaceMinWidth {
        space_id: Id,
        required_width_m: f64,
    },
    SpaceMinArea {
        space_id: Id,
        required_area_m2: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum ClearanceSolution {
    Solved {
        command_name: String,
        params: serde_json::Value,
        applied_delta_m: f64,
        thin_evidence_warning: bool,
        summary: BilingualText,
    },
    NoSolution {
        conflicts: Vec<BlockReason>,
        explanation: BilingualText,
    },
}

/// Solves a 1-step clearance finding (door clear width, corridor/room minimum width, or room area)
/// using exact 1D intervals, rounding moves to `1 mm`.
pub fn solve_clearance(doc: &CanonicalDocument, req: &ClearanceRequest) -> ClearanceSolution {
    match req {
        ClearanceRequest::DoorClearWidth {
            opening_id,
            required_clear_width_m,
            frame_allowance_m,
        } => {
            let Some(op) = doc.building.openings.get(opening_id) else {
                return ClearanceSolution::NoSolution {
                    conflicts: Vec::new(),
                    explanation: BilingualText::new("הפתח לא נמצא", "Opening not found"),
                };
            };
            let Some(wall) = doc.building.walls.get(&op.host) else {
                return ClearanceSolution::NoSolution {
                    conflicts: Vec::new(),
                    explanation: BilingualText::new("הקיר המארח לא נמצא", "Host wall not found"),
                };
            };
            let needed_nominal = round_mm(required_clear_width_m + frame_allowance_m);
            let max_host_width = round_mm(wall.length() - 0.20); // at least 10cm jambs on each end
            if needed_nominal <= max_host_width {
                let new_offset = round_mm(op.offset.clamp(
                    0.5 * needed_nominal + 0.10,
                    wall.length() - 0.5 * needed_nominal - 0.10,
                ));
                return ClearanceSolution::Solved {
                    command_name: "building.resize_opening".into(),
                    params: json!({
                        "opening_id": op.id,
                        "width_m": needed_nominal,
                        "clear_width_m": round_mm(*required_clear_width_m),
                        "offset_m": new_offset,
                    }),
                    applied_delta_m: round_mm(needed_nominal - op.width.value),
                    thin_evidence_warning: false,
                    summary: BilingualText::new(
                        format!(
                            "הרחבת הדלת {} לרוחב פנוי {:.2} מ׳ (פתח בנייה {:.2} מ׳)",
                            op.label, required_clear_width_m, needed_nominal
                        ),
                        format!(
                            "Widen door {} to {:.2}m clear width ({:.2}m structural opening)",
                            op.label, required_clear_width_m, needed_nominal
                        ),
                    ),
                };
            }
            ClearanceSolution::NoSolution {
                conflicts: vec![BlockReason {
                    entity_id: wall.id.clone(),
                    code: "host_wall_too_short".into(),
                    limit_m: Some(max_host_width),
                    message: BilingualText::new(
                        format!(
                            "אורך הקיר המארח {} ({:.2} מ׳) קצר מהנדרש לדלת של {:.2} מ׳",
                            wall.label,
                            wall.length(),
                            needed_nominal
                        ),
                        format!(
                            "Host wall {} ({:.2}m) is too short for a {:.2}m door",
                            wall.label,
                            wall.length(),
                            needed_nominal
                        ),
                    ),
                }],
                explanation: BilingualText::new(
                    format!(
                        "אי אפשר להגיע לרוחב הנדרש ({:.2} מ׳) בלי להאריך את הקיר {}",
                        required_clear_width_m, wall.label
                    ),
                    format!(
                        "Cannot reach required clear width ({:.2}m) within host wall {}",
                        required_clear_width_m, wall.label
                    ),
                ),
            }
        }

        ClearanceRequest::SpaceMinWidth {
            space_id,
            required_width_m,
        }
        | ClearanceRequest::SpaceMinArea {
            space_id,
            required_area_m2: required_width_m,
        } => {
            let is_area = matches!(req, ClearanceRequest::SpaceMinArea { .. });
            let Some(sp) = doc.building.spaces.get(space_id) else {
                return ClearanceSolution::NoSolution {
                    conflicts: Vec::new(),
                    explanation: BilingualText::new("החדר לא נמצא", "Space not found"),
                };
            };
            let deficit = if is_area {
                (*required_width_m - sp.area_m2).max(0.0)
            } else {
                (*required_width_m - sp.min_width_m).max(0.0)
            };
            if deficit <= 1.0e-6 {
                return ClearanceSolution::Solved {
                    command_name: "noop".into(),
                    params: json!({}),
                    applied_delta_m: 0.0,
                    thin_evidence_warning: false,
                    summary: BilingualText::new("הדרישה כבר מתקיימת", "Requirement already met"),
                };
            }

            // Rank candidate bounding walls: prefer high-confidence partitions without thin evidence!
            let mut conflicts = Vec::new();
            let mut candidates: Vec<(Id, f64, bool)> = Vec::new();

            for edge in &sp.boundary {
                let Some(w) = doc.building.walls.get(&edge.wall) else {
                    continue;
                };
                let needed_move = if is_area {
                    round_mm(deficit / w.length().max(0.2) + 0.002)
                } else {
                    round_mm(deficit + 0.002)
                };
                // Moving AWAY from `sp` expands `sp`!
                // If `sp` is on `Left`, moving toward `Right` (`offset_m = -needed_move`) expands `sp`.
                // If `sp` is on `Right`, moving toward `Left` (`offset_m = +needed_move`) expands `sp`.
                let signed_move = match edge.side {
                    WallSide::Left => -needed_move,
                    WallSide::Right => needed_move,
                };
                if let Some(iv) = how_far_can_move(doc, &edge.wall) {
                    if signed_move >= iv.min_offset_m - 1.0e-6
                        && signed_move <= iv.max_offset_m + 1.0e-6
                        && iv.movable
                    {
                        candidates.push((edge.wall.clone(), signed_move, iv.thin_evidence));
                    } else {
                        conflicts.extend(what_blocks(doc, &edge.wall, signed_move));
                    }
                }
            }

            // Prefer walls where `thin_evidence == false`, then smallest absolute move!
            candidates.sort_by(|a, b| {
                a.2.cmp(&b.2).then_with(|| {
                    a.1.abs()
                        .partial_cmp(&b.1.abs())
                        .unwrap_or(core::cmp::Ordering::Equal)
                })
            });

            if let Some((best_wall, signed_move, thin)) = candidates.first().cloned() {
                let wlabel = doc.building.walls[&best_wall].label.clone();
                ClearanceSolution::Solved {
                    command_name: "building.move_wall".into(),
                    params: json!({
                        "wall_id": best_wall,
                        "offset_m": signed_move,
                    }),
                    applied_delta_m: signed_move,
                    thin_evidence_warning: thin,
                    summary: BilingualText::new(
                        format!(
                            "הזזת הקיר {} ב־{:.1} ס״מ להגדלת {}",
                            wlabel,
                            signed_move.abs() * 100.0,
                            sp.name
                        ),
                        format!(
                            "Move wall {} by {:.1} cm to enlarge '{}'",
                            wlabel,
                            signed_move.abs() * 100.0,
                            sp.name
                        ),
                    ),
                }
            } else {
                let reason_he = conflicts
                    .iter()
                    .map(|c| c.message.he.as_str())
                    .collect::<Vec<_>>()
                    .join(" או ");
                let reason_en = conflicts
                    .iter()
                    .map(|c| c.message.en.as_str())
                    .collect::<Vec<_>>()
                    .join(" or ");
                ClearanceSolution::NoSolution {
                    conflicts,
                    explanation: BilingualText::new(
                        format!(
                            "אי אפשר להגיע למידה הנדרשת ב־{} בלי לפגוע ב: {}",
                            sp.name, reason_he
                        ),
                        format!(
                            "Cannot reach required dimension in '{}' without violating: {}",
                            sp.name, reason_en
                        ),
                    ),
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Clean-Room Two-Phase Simplex Linear Programming Solver for Multi-Wall Redesign
// (`solve_multi_wall_redesign`, Level 3 Redesign)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoomTarget {
    pub space_id: Id,
    pub min_width_m: Option<f64>,
    pub min_area_m2: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiWallRedesignProblem {
    pub candidate_walls: Vec<Id>,
    pub room_targets: Vec<RoomTarget>,
    /// Optional per-wall movement penalty weights (e.g. higher weight on thin-evidence walls!).
    pub wall_weights: BTreeMap<Id, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum MultiWallRedesignSolution {
    Solved {
        wall_moves_m: BTreeMap<Id, f64>,
        total_displacement_m: f64,
        resulting_document: Box<CanonicalDocument>,
        transactions: Vec<Transaction>,
    },
    Infeasible {
        explanation: BilingualText,
    },
}

/// Solves a multi-wall room/apartment redesign (such as widening an accessible bathroom AND a
/// corridor simultaneously by shifting multiple coupled partitions without violating bedroom minimums!)
/// via a clean-room Two-Phase Simplex Linear Program followed by exact topological execution.
pub fn solve_multi_wall_redesign(
    doc: &CanonicalDocument,
    problem: &MultiWallRedesignProblem,
) -> MultiWallRedesignSolution {
    // Filter to movable walls and collect their 1D box bounds `[lo_i, hi_i]`
    let mut active_walls: Vec<(Id, f64, f64, f64)> = Vec::new(); // (id, lo, hi, weight)
    let jctx = WallJudgeContext::default();
    for wid in &problem.candidate_walls {
        let Some(w) = doc.building.walls.get(wid) else {
            continue;
        };
        if w.is_locked() {
            continue;
        }
        let Some(j) = judge_wall(doc, wid, &jctx) else {
            continue;
        };
        if !j.movable_by_assistant {
            continue;
        }
        let base_w = problem.wall_weights.get(wid).copied().unwrap_or(1.0);
        let weight = if j.thin_evidence || w.role.value == WallRole::Unknown {
            base_w * 2.5 // Penalize thin-evidence walls so high-confidence partitions move first!
        } else {
            base_w
        };
        // Generous physical wall box bound `[-1.5m, +1.5m]`; room constraints are added explicitly to LP
        active_walls.push((wid.clone(), -1.5, 1.5, weight));
    }

    if active_walls.is_empty() {
        return MultiWallRedesignSolution::Infeasible {
            explanation: BilingualText::new(
                "אין מחיצות הניתנות להזזה בתחום המבוקש",
                "No movable partition walls available in requested scope",
            ),
        };
    }

    let k = active_walls.len();
    let wall_index: BTreeMap<Id, usize> = active_walls
        .iter()
        .enumerate()
        .map(|(i, (id, _, _, _))| (id.clone(), i))
        .collect();

    // LP decision variables: for each wall `i`, split displacement `delta_i = x_{2i} - x_{2i+1}`
    // with `x_{2i} >= 0, x_{2i+1} >= 0`. Objective: `min sum_i weight_i * (x_{2i} + x_{2i+1})`.
    let num_vars = 2 * k;
    let mut c = vec![0.0; num_vars];
    let mut a_rows: Vec<Vec<f64>> = Vec::new();
    let mut b_rhs: Vec<f64> = Vec::new();

    for (i, (_, lo, hi, weight)) in active_walls.iter().enumerate() {
        c[2 * i] = *weight;
        c[2 * i + 1] = *weight;
        // delta_i <= hi  =>  x_{2i} - x_{2i+1} <= hi
        let mut r_hi = vec![0.0; num_vars];
        r_hi[2 * i] = 1.0;
        r_hi[2 * i + 1] = -1.0;
        a_rows.push(r_hi);
        b_rhs.push(*hi);
        // -delta_i <= -lo => -x_{2i} + x_{2i+1} <= -lo
        let mut r_lo = vec![0.0; num_vars];
        r_lo[2 * i] = -1.0;
        r_lo[2 * i + 1] = 1.0;
        a_rows.push(r_lo);
        b_rhs.push(-*lo);
    }

    // Collect explicit targets + default minimums on ALL spaces touched by any active wall!
    let mut space_reqs: BTreeMap<Id, (f64, f64)> = BTreeMap::new();
    for sp in doc.building.spaces.values() {
        if sp.boundary.iter().any(|e| wall_index.contains_key(&e.wall)) {
            space_reqs.insert(sp.id.clone(), default_room_minimums(&sp.use_kind.value));
        }
    }
    for rt in &problem.room_targets {
        let entry = space_reqs.entry(rt.space_id.clone()).or_insert((0.0, 0.0));
        if let Some(ma) = rt.min_area_m2 {
            entry.0 = entry.0.max(ma);
        }
        if let Some(mw) = rt.min_width_m {
            entry.1 = entry.1.max(mw);
        }
    }

    // Build linearized area & directional width constraints for every affected space
    for (sid, (req_area, req_width)) in &space_reqs {
        let Some(sp) = doc.building.spaces.get(sid) else {
            continue;
        };

        // 1. First-order area differential:
        // Moving wall `w` by `delta` (`>0` toward Left):
        // - If `sp` is on `Left`, `d(Area)/d(delta) = -length(w)`
        // - If `sp` is on `Right`, `d(Area)/d(delta) = +length(w)`
        // Constraint: `sp.area_m2 + sum_w (dA/ddelta_w)*delta_w >= req_area + safety`
        //   => `sum_w (-dA/ddelta_w)*delta_w <= sp.area_m2 - req_area`
        if *req_area > 0.0 {
            let mut row = vec![0.0; num_vars];
            let mut has_coeff = false;
            for edge in &sp.boundary {
                if let Some(&wi) = wall_index.get(&edge.wall) {
                    let wlen = doc.building.walls[&edge.wall].length();
                    let da_ddelta = match edge.side {
                        WallSide::Left => -wlen,
                        WallSide::Right => wlen,
                    };
                    // -da_ddelta * (x_+ - x_-)
                    row[2 * wi] += -da_ddelta;
                    row[2 * wi + 1] += da_ddelta;
                    has_coeff = true;
                }
            }
            if has_coeff {
                a_rows.push(row);
                b_rhs.push(sp.area_m2 - (*req_area + 0.02));
            }
        }

        // 2. Axis-grouped width differential:
        // Group bounding walls of `sp` into horizontal (`|dir.y| < |dir.x|`) and vertical (`|dir.y| >= |dir.x|`) spans!
        if *req_width > 0.0 && sp.polygon.len() >= 3 {
            let bbox = crate::math::BBox2::from_points(&sp.polygon);
            let span_x = bbox.max.x - bbox.min.x;
            let span_y = bbox.max.y - bbox.min.y;

            for (is_x_span, cur_span) in [(true, span_x), (false, span_y)] {
                // Only constrain axes that are currently near/below req_width or touched by movable walls perpendicular to that axis
                let mut row = vec![0.0; num_vars];
                let mut has_coeff = false;
                for edge in &sp.boundary {
                    if let Some(&wi) = wall_index.get(&edge.wall) {
                        if let Some(wl) = doc.building.walls[&edge.wall].primary_line() {
                            if let Some(dir) = wl.direction() {
                                // A vertical wall (`|dir.y| > |dir.x|`) changes the X-span (`is_x_span == true`)!
                                let wall_is_vertical = dir.y.abs() >= dir.x.abs();
                                if wall_is_vertical == is_x_span {
                                    let dw_ddelta = match edge.side {
                                        WallSide::Left => -1.0,
                                        WallSide::Right => 1.0,
                                    };
                                    row[2 * wi] += -dw_ddelta;
                                    row[2 * wi + 1] += dw_ddelta;
                                    has_coeff = true;
                                }
                            }
                        }
                    }
                }
                if has_coeff {
                    a_rows.push(row);
                    b_rhs.push(cur_span - (*req_width + 0.004));
                } else if cur_span + 1.0e-4 < *req_width {
                    // Unmovable span already violates requested width!
                    return MultiWallRedesignSolution::Infeasible {
                        explanation: BilingualText::new(
                            format!("אי אפשר להרחיב את {} ל־{:.2} מ׳ כי הקירות בכיוון זה אינם ניתנים להזזה", sp.name, req_width),
                            format!("Cannot widen '{}' to {:.2}m because walls along that axis are locked/structural", sp.name, req_width),
                        ),
                    };
                }
            }
        }
    }

    let Some(x_sol) = solve_lp_min(&c, &a_rows, &b_rhs) else {
        return MultiWallRedesignSolution::Infeasible {
            explanation: BilingualText::new(
                "מערכת האילוצים הליניארית חסרת פתרון: הדרישות בחדרים הסמוכים סותרות זו את זו",
                "Linear programming system is infeasible: adjacent room requirements conflict",
            ),
        };
    };

    // Extract 1mm-rounded wall moves and apply sequentially through `CommandRegistry`!
    let cmd_reg = CommandRegistry::new_with_builtins();
    let mut cur_doc = doc.clone();
    let mut wall_moves = BTreeMap::new();
    let mut txs = Vec::new();
    let mut total_disp = 0.0;

    for (i, (wid, _, _, _)) in active_walls.iter().enumerate() {
        let delta = round_mm(x_sol[2 * i] - x_sol[2 * i + 1]);
        if delta.abs() >= 0.001 {
            let ctx = ExecutionContext {
                author_id: "assistant:solver".into(),
                author_kind: AuthorKind::Assistant,
                run_id: Some("lp_redesign".into()),
                sequence_hint: (txs.len() as u64) + 1,
            };
            match cmd_reg.execute(
                &cur_doc,
                "building.move_wall",
                json!({ "wall_id": wid, "offset_m": delta }),
                &ctx,
            ) {
                Ok((next_doc, tx)) => {
                    cur_doc = next_doc;
                    wall_moves.insert(wid.clone(), delta);
                    total_disp += delta.abs();
                    txs.push(tx);
                }
                Err(e) => {
                    return MultiWallRedesignSolution::Infeasible {
                        explanation: e.message,
                    };
                }
            }
        }
    }

    // Exact non-linear post-verification of all room targets on `cur_doc`!
    for (sid, (req_area, req_width)) in &space_reqs {
        if let Some(sp) = cur_doc.building.spaces.get(sid) {
            if *req_area > 0.0 && sp.area_m2 + 1.0e-3 < *req_area {
                return MultiWallRedesignSolution::Infeasible {
                    explanation: BilingualText::new(
                        format!("לאחר אימות גאומטרי מדויק, שטח {} ({:.2} מ״ר) עדיין מתחת ל־{:.2} מ״ר", sp.name, sp.area_m2, req_area),
                        format!("Exact geometric verification failed: '{}' area ({:.2} m²) below {:.2} m²", sp.name, sp.area_m2, req_area),
                    ),
                };
            }
            if *req_width > 0.0 && sp.min_width_m + 1.0e-3 < *req_width {
                return MultiWallRedesignSolution::Infeasible {
                    explanation: BilingualText::new(
                        format!(
                            "לאחר אימות גאומטרי מדויק, רוחב {} ({:.2} מ׳) עדיין מתחת ל־{:.2} מ׳",
                            sp.name, sp.min_width_m, req_width
                        ),
                        format!(
                            "Exact geometric verification failed: '{}' width ({:.2}m) below {:.2}m",
                            sp.name, sp.min_width_m, req_width
                        ),
                    ),
                };
            }
        }
    }

    MultiWallRedesignSolution::Solved {
        wall_moves_m: wall_moves,
        total_displacement_m: round_mm(total_disp),
        resulting_document: Box::new(cur_doc),
        transactions: txs,
    }
}

/// Clean-room Two-Phase Simplex LP solver for:
/// `minimize c^T x` subject to `A x <= b`, `x >= 0`.
pub fn solve_lp_min(c: &[f64], a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = c.len();
    let m = a.len();
    if m == 0 {
        return Some(vec![0.0; n]);
    }

    // Standard form `A_eq z = b_pos, z >= 0`:
    // For row `i`: `a_i . x + s_i = b_i` (`s_i >= 0` slack).
    // If `b_i < 0`, multiply row by `-1`: `-a_i . x - s_i + art_i = -b_i` (`art_i >= 0` artificial!).
    // If `b_i >= 0`, `s_i` directly serves as the initial basic variable!
    let mut art_rows: Vec<usize> = Vec::new();
    for &bi in b {
        if bi < -1.0e-12 {
            art_rows.push(art_rows.len());
        }
    }
    let num_art = b.iter().filter(|&&bi| bi < -1.0e-12).count();
    let total_cols = n + m + num_art;

    // Build tableau of size `(m + 1) x (total_cols + 1)` (last column is RHS >= 0)
    let mut tab = vec![vec![0.0; total_cols + 1]; m + 1];
    let mut basis = vec![0usize; m];
    let mut art_idx = 0usize;

    for i in 0..m {
        if b[i] >= -1.0e-12 {
            for j in 0..n {
                tab[i][j] = a[i][j];
            }
            tab[i][n + i] = 1.0; // slack s_i
            tab[i][total_cols] = b[i].max(0.0);
            basis[i] = n + i;
        } else {
            for j in 0..n {
                tab[i][j] = -a[i][j];
            }
            tab[i][n + i] = -1.0; // surplus -s_i
            let a_col = n + m + art_idx;
            tab[i][a_col] = 1.0; // artificial
            tab[i][total_cols] = -b[i];
            basis[i] = a_col;
            art_idx += 1;
        }
    }

    // Phase 1: minimize sum of artificial variables
    if num_art > 0 {
        for item in tab[m].iter_mut().take(total_cols).skip(n + m) {
            *item = 1.0;
        }
        // Eliminate basic artificial variables from Phase 1 reduced-cost row
        for i in 0..m {
            if basis[i] >= n + m {
                for col in 0..=total_cols {
                    tab[m][col] -= tab[i][col];
                }
            }
        }
        if !simplex_pivots(&mut tab, &mut basis, total_cols, m, 500) {
            return None;
        }
        // Optimal Phase 1 objective value is `-tab[m][total_cols]` (since reduced costs store `c_j - c_B B^-1 A_j` and RHS stores `-c_B x_B`)
        if tab[m][total_cols].abs() > 1.0e-7 {
            return None; // Infeasible!
        }

        // Pivot out any degenerate basic artificial variable still in `basis`
        for i in 0..m {
            if basis[i] >= n + m {
                if let Some(enter) = (0..(n + m)).find(|&col| tab[i][col].abs() > 1.0e-9) {
                    pivot_tableau(&mut tab, &mut basis, i, enter, total_cols, m);
                }
            }
        }
    }

    // Phase 2: drop artificial columns `(n + m)..total_cols`, set original objective `c`
    let p2_cols = n + m;
    let mut tab2 = vec![vec![0.0; p2_cols + 1]; m + 1];
    for i in 0..m {
        for col in 0..p2_cols {
            tab2[i][col] = tab[i][col];
        }
        tab2[i][p2_cols] = tab[i][total_cols];
    }
    tab2[m][..n].copy_from_slice(&c[..n]);
    for i in 0..m {
        let bcol = basis[i];
        if bcol < n && tab2[m][bcol].abs() > 0.0 {
            let factor = tab2[m][bcol];
            for col in 0..=p2_cols {
                tab2[m][col] -= factor * tab2[i][col];
            }
        }
    }

    if !simplex_pivots(&mut tab2, &mut basis, p2_cols, m, 500) {
        return None;
    }

    let mut x = vec![0.0; n];
    for i in 0..m {
        if basis[i] < n {
            x[basis[i]] = normalize_zero(tab2[i][p2_cols].max(0.0));
        }
    }
    Some(x)
}

fn simplex_pivots(
    tab: &mut [Vec<f64>],
    basis: &mut [usize],
    num_cols: usize,
    m: usize,
    max_pivots: usize,
) -> bool {
    for _ in 0..max_pivots {
        // Bland's rule: pick first column with strictly negative reduced cost `tab[m][col] < -1e-9`
        let Some(enter) = (0..num_cols).find(|&col| tab[m][col] < -1.0e-9) else {
            return true; // Optimal!
        };

        // Minimum ratio test (with Bland's tie-breaker on leaving basic variable index)
        let mut leave: Option<usize> = None;
        let mut best_ratio = f64::INFINITY;
        for i in 0..m {
            let a_ie = tab[i][enter];
            if a_ie > 1.0e-9 {
                let ratio = tab[i][num_cols] / a_ie;
                if ratio < best_ratio - 1.0e-12
                    || ((ratio - best_ratio).abs() <= 1.0e-12
                        && leave.map(|l| basis[i] < basis[l]).unwrap_or(true))
                {
                    best_ratio = ratio;
                    leave = Some(i);
                }
            }
        }
        let Some(leave_row) = leave else {
            return false; // Unbounded!
        };
        pivot_tableau(tab, basis, leave_row, enter, num_cols, m);
    }
    false
}

fn pivot_tableau(
    tab: &mut [Vec<f64>],
    basis: &mut [usize],
    row: usize,
    col: usize,
    num_cols: usize,
    m: usize,
) {
    let pv = tab[row][col];
    for item in tab[row].iter_mut().take(num_cols + 1) {
        *item /= pv;
    }
    for i in 0..=m {
        if i != row {
            let factor = tab[i][col];
            if factor.abs() > 0.0 {
                for j in 0..=num_cols {
                    tab[i][j] -= factor * tab[row][j];
                }
            }
        }
    }
    basis[row] = col;
}

// ---------------------------------------------------------------------------
// The 5 Deterministic Gates
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateIntent {
    /// Optional finding key that this proposal claims to resolve.
    pub target_finding_key: Option<String>,
    /// Entities directly requested to change (`moved` + their expected `followed` dependents).
    pub allowed_scope_ids: Option<BTreeSet<Id>>,
    /// Any finding keys originally raised by the AI reviewer (`…@ai`) which cannot pass Gate 5 without AI re-decision!
    pub ai_decided_finding_keys: Vec<String>,
    /// Whether the AI reviewer has already re-verified `ai_decided_finding_keys` on `candidate_doc`.
    pub ai_reverified: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingleGateResult {
    pub gate_number: u8,
    pub gate_name: String,
    pub passed: bool,
    pub reasons: Vec<BilingualText>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FiveGatesReport {
    pub all_passed: bool,
    pub checked_state_hash: String,
    pub gates: [SingleGateResult; 5],
    pub findings_before: Vec<LiveFinding>,
    pub findings_after: Vec<LiveFinding>,
    pub resolved_keys: Vec<String>,
    pub introduced_keys: Vec<String>,
}

/// Evaluates all 5 deterministic rule-verification & safety gates before any
/// assistant proposal is shown or applied.
pub fn validate_five_gates(
    base_doc: &CanonicalDocument,
    candidate_doc: &CanonicalDocument,
    transactions: &[Transaction],
    intent: &GateIntent,
) -> FiveGatesReport {
    // --- Gate 1: Validity (openings hosted within wall bounds, spaces closed & positive area, no overlap) ---
    let mut g1_reasons = Vec::new();
    for op in candidate_doc.building.openings.values() {
        if let Some(host) = candidate_doc.building.walls.get(&op.host) {
            let half = 0.5 * op.width.value;
            if op.offset - half < -0.01 || op.offset + half > host.length() + 0.01 {
                g1_reasons.push(BilingualText::new(
                    format!("הפתח {} חורג מגבולות הקיר המארח {}", op.label, host.label),
                    format!(
                        "Opening {} extends outside host wall {}",
                        op.label, host.label
                    ),
                ));
            }
        } else {
            g1_reasons.push(BilingualText::new(
                format!("לפתח {} אין קיר מארח תקף", op.label),
                format!("Opening {} has no valid host wall", op.label),
            ));
        }
    }
    for sp in candidate_doc.building.spaces.values() {
        if sp.polygon.len() < 3 || sp.area_m2 <= 0.05 {
            g1_reasons.push(BilingualText::new(
                format!("החלל {} אינו סגור או ששטחו התאפס", sp.name),
                format!(
                    "Space '{}' is not closed or collapsed to zero area",
                    sp.name
                ),
            ));
        }
    }

    // --- Gate 2: Intent (requested change was actually made, and no room was deleted or renamed to game a finding!) ---
    let mut g2_reasons = Vec::new();
    if transactions.is_empty() || base_doc.version_hash() == candidate_doc.version_hash() {
        g2_reasons.push(BilingualText::new(
            "השינוי המבוקש לא ביצע שום פעולה במסמך",
            "Candidate change made no modification to the document",
        ));
    }
    // Anti-reward-hacking rule: deleting or renaming a room to make a finding disappear is forbidden!
    for (sid, base_sp) in &base_doc.building.spaces {
        match candidate_doc.building.spaces.get(sid) {
            None => g2_reasons.push(BilingualText::new(
                format!("אסור למחוק את החדר {} כדי להעלים ליקוי", base_sp.name),
                format!("Deleting room '{}' is not a valid fix", base_sp.name),
            )),
            Some(cand_sp) if cand_sp.use_kind.value != base_sp.use_kind.value => {
                g2_reasons.push(BilingualText::new(
                    format!(
                        "אסור לשנות את סיווג השימוש של החדר {} כדי להעלים ליקוי",
                        base_sp.name
                    ),
                    format!(
                        "Changing use classification of room '{}' is not a valid fix",
                        base_sp.name
                    ),
                ));
            }
            _ => {}
        }
    }

    // --- Gate 3: Dependency (hosted openings, bound room polygons, and dimensions accurately match current wall positions) ---
    let mut g3_reasons = Vec::new();
    for op in candidate_doc.building.openings.values() {
        if let Some(host) = candidate_doc.building.walls.get(&op.host) {
            let (expected_pt, _) = host.point_and_angle_at_offset(op.offset);
            if expected_pt.distance(op.derived_center) > 0.01 {
                g3_reasons.push(BilingualText::new(
                    format!(
                        "מיקום הפתח {} לא התעדכן יחד עם הקיר {}",
                        op.label, host.label
                    ),
                    format!(
                        "Hosted opening {} did not follow wall {}",
                        op.label, host.label
                    ),
                ));
            }
        }
    }
    let mut verify_doc = candidate_doc.clone();
    let mut dummy_f = Vec::new();
    let mut dummy_a = BTreeMap::new();
    verify_doc.recompute_spaces(&mut dummy_f, &mut dummy_a);
    for (sid, sp) in &candidate_doc.building.spaces {
        if !sp.boundary.is_empty() {
            let expected_area = verify_doc.building.spaces[sid].area_m2;
            if (sp.area_m2 - expected_area).abs() > 0.02 {
                g3_reasons.push(BilingualText::new(
                    format!("שטח החדר {} לא חושב מחדש לאחר הזזת הקירות", sp.name),
                    format!(
                        "Space '{}' area is out of sync with its bounding walls",
                        sp.name
                    ),
                ));
            }
        }
    }

    // --- Gate 4: Preservation (nothing outside moved + followed changed, UnknownOpaque untouched!) ---
    let mut g4_reasons = Vec::new();
    let mut permitted_ids: BTreeSet<Id> = BTreeSet::new();
    for tx in transactions {
        permitted_ids.extend(tx.consequences.moved.iter().cloned());
        permitted_ids.extend(tx.consequences.followed.iter().cloned());
    }
    if let Some(scope) = &intent.allowed_scope_ids {
        for id in &permitted_ids {
            if !scope.contains(id) {
                g4_reasons.push(BilingualText::new(
                    format!("העצם {id} שונה מחוץ לתחום המותר"),
                    format!("Entity '{id}' modified outside allowed scope"),
                ));
            }
        }
    }
    // Verify every `UnknownOpaque` entity in `base_doc` survived byte-for-byte identical
    for (did, rec) in &base_doc.drafting {
        if matches!(
            rec.geometry,
            crate::document::DraftingGeometry::UnknownOpaque { .. }
        ) && candidate_doc.drafting.get(did) != Some(rec)
        {
            g4_reasons.push(BilingualText::new(
                format!("עצם חיצוני שמור ({did}) שונה או נמחק בניגוד לכללי השימור"),
                format!("Foreign UnknownOpaque entity '{did}' was altered or deleted"),
            ));
        }
    }
    // Verify all diff ops lie inside `permitted_ids`
    for op in crate::oplog::diff_documents_to_ops(base_doc, candidate_doc) {
        if !permitted_ids.contains(op.entity_id()) {
            g4_reasons.push(BilingualText::new(
                format!("שינוי בלתי מוסבר בעצם {}", op.entity_id()),
                format!("Unaccounted change in entity '{}'", op.entity_id()),
            ));
        }
    }

    // --- Gate 5: Rule Verification (target finding resolved, zero new findings introduced, `@ai` findings re-decided!) ---
    let checks = CheckRegistry::new_with_builtins();
    let findings_before = checks.run_all(base_doc);
    let findings_after = checks.run_all(candidate_doc);
    let before_keys: BTreeSet<String> = findings_before
        .iter()
        .filter(|f| f.severity == "fail" && f.kind_is_determinable())
        .map(|f| f.key.clone())
        .collect();
    let after_keys: BTreeSet<String> = findings_after
        .iter()
        .filter(|f| f.severity == "fail" && f.kind_is_determinable())
        .map(|f| f.key.clone())
        .collect();

    let resolved_keys: Vec<String> = before_keys.difference(&after_keys).cloned().collect();
    let introduced_keys: Vec<String> = after_keys.difference(&before_keys).cloned().collect();

    let mut g5_reasons = Vec::new();
    if let Some(target_key) = &intent.target_finding_key {
        if after_keys.contains(target_key) {
            g5_reasons.push(BilingualText::new(
                format!("הליקוי המבוקש ({target_key}) עדיין קיים לאחר השינוי"),
                format!("Target finding '{target_key}' is still failing after the change"),
            ));
        }
    }
    for intro in &introduced_keys {
        g5_reasons.push(BilingualText::new(
            format!("השינוי יצר ליקוי חדש: {intro}"),
            format!("Change introduced a new compliance finding: '{intro}'"),
        ));
    }
    if !intent.ai_decided_finding_keys.is_empty() && !intent.ai_reverified {
        g5_reasons.push(BilingualText::new(
            "דרישה שהוכרעה על ידי סוקר ה־AI (@ai) חייבת לעבור הכרעה חוזרת של סוקר ה־AI",
            "Requirement decided by the AI reviewer (@ai) must be re-verified by the AI reviewer",
        ));
    }

    let gates = [
        SingleGateResult {
            gate_number: 1,
            gate_name: "validity".into(),
            passed: g1_reasons.is_empty(),
            reasons: g1_reasons,
        },
        SingleGateResult {
            gate_number: 2,
            gate_name: "intent".into(),
            passed: g2_reasons.is_empty(),
            reasons: g2_reasons,
        },
        SingleGateResult {
            gate_number: 3,
            gate_name: "dependency".into(),
            passed: g3_reasons.is_empty(),
            reasons: g3_reasons,
        },
        SingleGateResult {
            gate_number: 4,
            gate_name: "preservation".into(),
            passed: g4_reasons.is_empty(),
            reasons: g4_reasons,
        },
        SingleGateResult {
            gate_number: 5,
            gate_name: "compliance".into(),
            passed: g5_reasons.is_empty(),
            reasons: g5_reasons,
        },
    ];
    let all_passed = gates.iter().all(|g| g.passed);

    FiveGatesReport {
        all_passed,
        checked_state_hash: candidate_doc.version_hash(),
        gates,
        findings_before,
        findings_after,
        resolved_keys,
        introduced_keys,
    }
}

impl LiveFinding {
    fn kind_is_determinable(&self) -> bool {
        self.severity != "unchecked"
    }
}

#[cfg(test)]
mod tests {
    use super::default_room_minimums;

    #[test]
    fn default_room_minimums_match_israeli_regulations() {
        assert_eq!(default_room_minimums("habitable"), (8.0, 2.60));
        assert_eq!(default_room_minimums("shelter"), (9.0, 1.60));
        assert_eq!(default_room_minimums("corridor"), (0.0, 0.90));
        assert_eq!(default_room_minimums("bathroom"), (2.5, 1.45));
        assert_eq!(default_room_minimums("toilet"), (1.1, 0.80));
        assert_eq!(default_room_minimums("shower"), (1.8, 0.90));
        assert_eq!(default_room_minimums("kitchen"), (5.0, 1.70));
        assert_eq!(default_room_minimums("service"), (0.0, 0.0));
        assert_eq!(default_room_minimums("unknown"), (0.0, 0.0));
    }
}
