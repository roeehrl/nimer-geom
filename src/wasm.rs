//! Coarse JS <-> WebAssembly boundary (`wasm-bindgen`).
//!
//! Designed per `DESIGN.md` §§1, 6, 7: crossing frequently between JS and WASM
//! is expensive, so every WASM entry point accepts a coarse command/document
//! payload and returns a complete JSON envelope or binary `.glb` buffer.

use serde_json::{json, Value};
use wasm_bindgen::prelude::*;

use crate::document::{CanonicalDocument, Units};
use crate::export::{compile_display_list, export_glb, project_to_measure_model};
use crate::oplog::{DocumentBranch, ExecutionContext, Transaction};
use crate::reconstruct::{reconstruct_building, ReconstructOptions};
use crate::registries::EngineRegistries;
use crate::solver::{
    solve_clearance, solve_multi_wall_redesign, validate_five_gates, ClearanceRequest, GateIntent,
    MultiWallRedesignProblem,
};

#[wasm_bindgen]
pub fn create_document_json(units: &str) -> Result<String, JsValue> {
    let u = match units {
        "mm" => Units::Mm,
        "cm" => Units::Cm,
        "in" => Units::In,
        "ft" => Units::Ft,
        _ => Units::M,
    };
    let doc = CanonicalDocument::new(u);
    serde_json::to_string(&doc).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn reconstruct_building_json(doc_json: &str, opts_json: &str) -> Result<String, JsValue> {
    let mut doc: CanonicalDocument =
        serde_json::from_str(doc_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let opts: ReconstructOptions = if opts_json.trim().is_empty() {
        ReconstructOptions::default()
    } else {
        serde_json::from_str(opts_json).map_err(|e| JsValue::from_str(&e.to_string()))?
    };
    let report = reconstruct_building(&mut doc, &opts);
    serde_json::to_string(&json!({ "document": doc, "report": report }))
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn execute_command_json(
    doc_json: &str,
    command: &str,
    params_json: &str,
    ctx_json: &str,
) -> Result<String, JsValue> {
    let doc: CanonicalDocument =
        serde_json::from_str(doc_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let params: Value =
        serde_json::from_str(params_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let ctx: ExecutionContext = if ctx_json.trim().is_empty() {
        ExecutionContext::default()
    } else {
        serde_json::from_str(ctx_json).map_err(|e| JsValue::from_str(&e.to_string()))?
    };
    let regs = EngineRegistries::new_with_builtins();
    let (next_doc, tx) = regs
        .commands
        .execute(&doc, command, params, &ctx)
        .map_err(|e| JsValue::from_str(&serde_json::to_string(&e).unwrap_or_default()))?;
    serde_json::to_string(&json!({ "document": next_doc, "transaction": tx }))
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn undo_author_json(branch_json: &str, author_id: &str) -> Result<String, JsValue> {
    let mut branch: DocumentBranch =
        serde_json::from_str(branch_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let outcome = branch.undo_author(author_id);
    serde_json::to_string(&json!({ "branch": branch, "outcome": outcome }))
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn undo_run_json(
    branch_json: &str,
    run_id: &str,
    requested_by: &str,
) -> Result<String, JsValue> {
    let mut branch: DocumentBranch =
        serde_json::from_str(branch_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let outcome = branch.undo_run(run_id, requested_by);
    serde_json::to_string(&json!({ "branch": branch, "outcome": outcome }))
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn solve_clearance_json(doc_json: &str, req_json: &str) -> Result<String, JsValue> {
    let doc: CanonicalDocument =
        serde_json::from_str(doc_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let req: ClearanceRequest =
        serde_json::from_str(req_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let sol = solve_clearance(&doc, &req);
    serde_json::to_string(&sol).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn solve_redesign_json(doc_json: &str, problem_json: &str) -> Result<String, JsValue> {
    let doc: CanonicalDocument =
        serde_json::from_str(doc_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let problem: MultiWallRedesignProblem =
        serde_json::from_str(problem_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let sol = solve_multi_wall_redesign(&doc, &problem);
    serde_json::to_string(&sol).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn compile_display_list_json(doc_json: &str) -> Result<String, JsValue> {
    let doc: CanonicalDocument =
        serde_json::from_str(doc_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let dl = compile_display_list(&doc);
    serde_json::to_string(&dl).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn export_glb_bytes(doc_json: &str, storey_id: Option<String>) -> Result<Vec<u8>, JsValue> {
    let doc: CanonicalDocument =
        serde_json::from_str(doc_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(export_glb(&doc, storey_id.as_deref()))
}

#[wasm_bindgen]
pub fn to_measure_model_json(doc_json: &str) -> Result<String, JsValue> {
    let doc: CanonicalDocument =
        serde_json::from_str(doc_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    serde_json::to_string(&project_to_measure_model(&doc))
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn validate_gates_json(
    base_json: &str,
    cand_json: &str,
    txs_json: &str,
    intent_json: &str,
) -> Result<String, JsValue> {
    let base: CanonicalDocument =
        serde_json::from_str(base_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let cand: CanonicalDocument =
        serde_json::from_str(cand_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let txs: Vec<Transaction> =
        serde_json::from_str(txs_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let intent: GateIntent =
        serde_json::from_str(intent_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let rep = validate_five_gates(&base, &cand, &txs, &intent);
    serde_json::to_string(&rep).map_err(|e| JsValue::from_str(&e.to_string()))
}
