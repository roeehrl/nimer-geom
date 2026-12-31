//! Coarse JS <-> WebAssembly boundary (`wasm-bindgen`).
//!
//! Crossing frequently between JS and WASM is expensive, so every WASM entry
//! point accepts a coarse command/document payload and returns a complete JSON
//! envelope or binary `.glb` buffer.

use serde::{de::DeserializeOwned, Serialize};
use wasm_bindgen::prelude::*;

use crate::document::{CanonicalDocument, Units};
use crate::export::{compile_display_list, export_glb, project_to_measure_model};
use crate::oplog::{DocumentBranch, ExecutionContext, Transaction};
use crate::reconstruct::{reconstruct_building, ReconstructOptions};
use crate::registries::CommandRegistry;
use crate::solver::{
    solve_clearance, solve_multi_wall_redesign, validate_five_gates, ClearanceRequest, GateIntent,
    MultiWallRedesignProblem,
};

#[inline(never)]
fn js_err(e: serde_json::Error) -> JsValue {
    JsValue::from_str(&e.to_string())
}

#[inline(never)]
fn from_json<T: DeserializeOwned>(s: &str) -> Result<T, JsValue> {
    serde_json::from_str(s).map_err(js_err)
}

#[inline(never)]
fn from_json_or_default<T: DeserializeOwned + Default>(s: &str) -> Result<T, JsValue> {
    if s.trim().is_empty() {
        Ok(T::default())
    } else {
        from_json(s)
    }
}

#[inline(never)]
fn to_json<T: Serialize>(v: &T) -> Result<String, JsValue> {
    serde_json::to_string(v).map_err(js_err)
}

#[inline(never)]
fn doc_from_json(s: &str) -> Result<CanonicalDocument, JsValue> {
    serde_json::from_str(s).map_err(js_err)
}

#[inline(never)]
fn doc_to_json(doc: &CanonicalDocument) -> Result<String, JsValue> {
    serde_json::to_string(doc).map_err(js_err)
}

#[inline(never)]
fn branch_from_json(s: &str) -> Result<DocumentBranch, JsValue> {
    serde_json::from_str(s).map_err(js_err)
}

#[inline(never)]
fn branch_to_json(branch: &DocumentBranch) -> Result<String, JsValue> {
    serde_json::to_string(branch).map_err(js_err)
}

#[inline(never)]
fn wrap_two_json(k1: &str, v1: &str, k2: &str, v2: &str) -> String {
    let mut out = String::with_capacity(v1.len() + v2.len() + k1.len() + k2.len() + 10);
    out.push_str("{\"");
    out.push_str(k1);
    out.push_str("\":");
    out.push_str(v1);
    out.push_str(",\"");
    out.push_str(k2);
    out.push_str("\":");
    out.push_str(v2);
    out.push('}');
    out
}

#[wasm_bindgen]
pub fn create_document_json(units: &str) -> Result<String, JsValue> {
    let u = match units {
        "mm" => Units::Mm,
        "cm" => Units::Cm,
        "in" => Units::In,
        "ft" => Units::Ft,
        _ => Units::M,
    };
    doc_to_json(&CanonicalDocument::new(u))
}

#[wasm_bindgen]
pub fn reconstruct_building_json(doc_json: &str, opts_json: &str) -> Result<String, JsValue> {
    let mut doc = doc_from_json(doc_json)?;
    let opts: ReconstructOptions = from_json_or_default(opts_json)?;
    let report = reconstruct_building(&mut doc, &opts);
    Ok(wrap_two_json(
        "document",
        &doc_to_json(&doc)?,
        "report",
        &to_json(&report)?,
    ))
}

#[wasm_bindgen]
pub fn execute_command_json(
    doc_json: &str,
    command: &str,
    params_json: &str,
    ctx_json: &str,
) -> Result<String, JsValue> {
    let doc = doc_from_json(doc_json)?;
    let params: serde_json::Value = from_json(params_json)?;
    let ctx: ExecutionContext = from_json_or_default(ctx_json)?;
    let cmds = CommandRegistry::new_with_builtins();
    let (next_doc, tx) = cmds
        .execute(&doc, command, params, &ctx)
        .map_err(|e| JsValue::from_str(&serde_json::to_string(&e).unwrap_or_default()))?;
    Ok(wrap_two_json(
        "document",
        &doc_to_json(&next_doc)?,
        "transaction",
        &to_json(&tx)?,
    ))
}

#[wasm_bindgen]
pub fn undo_author_json(branch_json: &str, author_id: &str) -> Result<String, JsValue> {
    let mut branch = branch_from_json(branch_json)?;
    let outcome = branch.undo_author(author_id);
    Ok(wrap_two_json(
        "branch",
        &branch_to_json(&branch)?,
        "outcome",
        &to_json(&outcome)?,
    ))
}

#[wasm_bindgen]
pub fn undo_run_json(
    branch_json: &str,
    run_id: &str,
    requested_by: &str,
) -> Result<String, JsValue> {
    let mut branch = branch_from_json(branch_json)?;
    let outcome = branch.undo_run(run_id, requested_by);
    Ok(wrap_two_json(
        "branch",
        &branch_to_json(&branch)?,
        "outcome",
        &to_json(&outcome)?,
    ))
}

#[wasm_bindgen]
pub fn solve_clearance_json(doc_json: &str, req_json: &str) -> Result<String, JsValue> {
    let doc = doc_from_json(doc_json)?;
    let req: ClearanceRequest = from_json(req_json)?;
    to_json(&solve_clearance(&doc, &req))
}

#[wasm_bindgen]
pub fn solve_redesign_json(doc_json: &str, problem_json: &str) -> Result<String, JsValue> {
    let doc = doc_from_json(doc_json)?;
    let problem: MultiWallRedesignProblem = from_json(problem_json)?;
    to_json(&solve_multi_wall_redesign(&doc, &problem))
}

#[wasm_bindgen]
pub fn compile_display_list_json(doc_json: &str) -> Result<String, JsValue> {
    let doc = doc_from_json(doc_json)?;
    to_json(&compile_display_list(&doc))
}

#[wasm_bindgen]
pub fn export_glb_bytes(doc_json: &str, storey_id: Option<String>) -> Result<Vec<u8>, JsValue> {
    let doc = doc_from_json(doc_json)?;
    Ok(export_glb(&doc, storey_id.as_deref()))
}

#[wasm_bindgen]
pub fn to_measure_model_json(doc_json: &str) -> Result<String, JsValue> {
    let doc = doc_from_json(doc_json)?;
    to_json(&project_to_measure_model(&doc))
}

#[wasm_bindgen]
pub fn validate_gates_json(
    base_json: &str,
    cand_json: &str,
    txs_json: &str,
    intent_json: &str,
) -> Result<String, JsValue> {
    let base = doc_from_json(base_json)?;
    let cand = doc_from_json(cand_json)?;
    let txs: Vec<Transaction> = from_json(txs_json)?;
    let intent: GateIntent = from_json(intent_json)?;
    to_json(&validate_five_gates(&base, &cand, &txs, &intent))
}
