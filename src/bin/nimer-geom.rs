//! `nimer-geom` Command-Line Interface for isolated subprocess execution
//! (`ENGINE_SPEC.md` §3 & `DESIGN.md` §7 rule 6).
//!
//! Subcommands:
//! - `reconstruct [--input FILE] [--options JSON]`
//! - `exec --command NAME [--params JSON] [--input FILE]`
//! - `undo [--author ID | --run RUN_ID] [--input FILE]`
//! - `solve [--mode clearance|redesign] --request JSON [--input FILE]`
//! - `export-glb [--output FILE] [--storey ID] [--input FILE]`
//! - `export-obj [--output FILE] [--storey ID] [--input FILE]`
//! - `export-stl [--output FILE] [--storey ID] [--input FILE]`
//! - `compile-display-list [--input FILE] [--output FILE]` (alias: `display-list`)
//! - `to-measure-model [--input FILE] [--output FILE]`
//! - `validate-gates (--base FILE --candidate FILE | [--input FILE]) [--txs JSON] [--intent JSON] [--output FILE]`
//! - `registries`
//! - `generate-bindings --out-dir DIR`

use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process;

use serde_json::{json, Value};

use nimer_geom::document::CanonicalDocument;
use nimer_geom::export::{
    compile_display_list, export_glb, export_obj, export_stl, project_to_measure_model,
};
use nimer_geom::oplog::{DocumentBranch, ExecutionContext, Transaction};
use nimer_geom::reconstruct::{reconstruct_building, ReconstructOptions};
use nimer_geom::registries::EngineRegistries;
use nimer_geom::schema_gen::{generate_python_bindings, generate_typescript_bindings};
use nimer_geom::solver::{
    solve_clearance, solve_multi_wall_redesign, validate_five_gates, ClearanceRequest, GateIntent,
    MultiWallRedesignProblem,
};

fn main() {
    if let Err(err) = run() {
        let _ = writeln!(
            io::stderr(),
            "{}",
            serde_json::to_string(&json!({ "error": err })).unwrap_or(err)
        );
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return Ok(());
    }

    let sub = args[0].as_str();
    let rest = &args[1..];

    match sub {
        "reconstruct" => {
            let input_str = read_input_arg_or_stdin(rest)?;
            let mut doc: CanonicalDocument = serde_json::from_str(&input_str)
                .map_err(|e| format!("invalid document JSON: {e}"))?;
            let opts: ReconstructOptions = match flag_val(rest, "--options") {
                Some(s) => serde_json::from_str(&s).map_err(|e| format!("invalid options: {e}"))?,
                None => ReconstructOptions::default(),
            };
            let report = reconstruct_building(&mut doc, &opts);
            write_json_out(rest, &json!({ "document": doc, "report": report }))?;
        }

        "exec" => {
            let cmd = flag_val(rest, "--command")
                .ok_or_else(|| "missing --command <NAME>".to_string())?;
            let params_str = flag_val(rest, "--params").unwrap_or_else(|| "{}".into());
            let params: Value = serde_json::from_str(&params_str)
                .map_err(|e| format!("invalid --params JSON: {e}"))?;
            let ctx: ExecutionContext = match flag_val(rest, "--context") {
                Some(s) => {
                    serde_json::from_str(&s).map_err(|e| format!("invalid --context: {e}"))?
                }
                None => ExecutionContext::default(),
            };
            let input_str = read_input_arg_or_stdin(rest)?;
            let doc: CanonicalDocument = serde_json::from_str(&input_str)
                .map_err(|e| format!("invalid document JSON: {e}"))?;
            let regs = EngineRegistries::new_with_builtins();
            let (next_doc, tx) = regs
                .commands
                .execute(&doc, &cmd, params, &ctx)
                .map_err(|e| format!("{}: {}", e.code, e.message.en))?;
            write_json_out(
                rest,
                &json!({
                    "document": next_doc,
                    "transaction": tx,
                }),
            )?;
        }

        "undo" => {
            let input_str = read_input_arg_or_stdin(rest)?;
            let mut branch: DocumentBranch = serde_json::from_str(&input_str)
                .map_err(|e| format!("invalid branch JSON: {e}"))?;
            let outcome = if let Some(run_id) = flag_val(rest, "--run") {
                let by = flag_val(rest, "--by").unwrap_or_else(|| "user:cli".into());
                branch.undo_run(&run_id, &by)
            } else {
                let author = flag_val(rest, "--author")
                    .ok_or_else(|| "undo requires --author <ID> or --run <RUN_ID>".to_string())?;
                branch.undo_author(&author)
            };
            write_json_out(rest, &json!({ "branch": branch, "outcome": outcome }))?;
        }

        "solve" => {
            let mode = flag_val(rest, "--mode").unwrap_or_else(|| "clearance".into());
            let req_str = flag_val(rest, "--request")
                .ok_or_else(|| "missing --request <JSON>".to_string())?;
            let input_str = read_input_arg_or_stdin(rest)?;
            let doc: CanonicalDocument = serde_json::from_str(&input_str)
                .map_err(|e| format!("invalid document JSON: {e}"))?;
            if mode == "redesign" {
                let prob: MultiWallRedesignProblem = serde_json::from_str(&req_str)
                    .map_err(|e| format!("invalid redesign request: {e}"))?;
                let sol = solve_multi_wall_redesign(&doc, &prob);
                write_json_out(rest, &serde_json::to_value(sol).unwrap())?;
            } else {
                let req: ClearanceRequest = serde_json::from_str(&req_str)
                    .map_err(|e| format!("invalid clearance request: {e}"))?;
                let sol = solve_clearance(&doc, &req);
                write_json_out(rest, &serde_json::to_value(sol).unwrap())?;
            }
        }

        "export-glb" => {
            let storey = flag_val(rest, "--storey");
            let input_str = read_input_arg_or_stdin(rest)?;
            let doc: CanonicalDocument = serde_json::from_str(&input_str)
                .map_err(|e| format!("invalid document JSON: {e}"))?;
            let glb = export_glb(&doc, storey.as_deref());
            write_bytes_out(rest, "glb", &glb)?;
        }

        "export-obj" => {
            let storey = flag_val(rest, "--storey");
            let input_str = read_input_arg_or_stdin(rest)?;
            let doc: CanonicalDocument = serde_json::from_str(&input_str)
                .map_err(|e| format!("invalid document JSON: {e}"))?;
            let obj = export_obj(&doc, storey.as_deref());
            write_bytes_out(rest, "obj", obj.as_bytes())?;
        }

        "export-stl" => {
            let storey = flag_val(rest, "--storey");
            let input_str = read_input_arg_or_stdin(rest)?;
            let doc: CanonicalDocument = serde_json::from_str(&input_str)
                .map_err(|e| format!("invalid document JSON: {e}"))?;
            let stl = export_stl(&doc, storey.as_deref());
            write_bytes_out(rest, "stl", &stl)?;
        }

        "display-list" | "compile-display-list" => {
            let input_str = read_input_arg_or_stdin(rest)?;
            let doc: CanonicalDocument = serde_json::from_str(&input_str)
                .map_err(|e| format!("invalid document JSON: {e}"))?;
            let dl = compile_display_list(&doc);
            write_json_out(rest, &serde_json::to_value(dl).unwrap())?;
        }

        "to-measure-model" => {
            let input_str = read_input_arg_or_stdin(rest)?;
            let doc: CanonicalDocument = serde_json::from_str(&input_str)
                .map_err(|e| format!("invalid document JSON: {e}"))?;
            let mm = project_to_measure_model(&doc);
            write_json_out(rest, &mm)?;
        }

        "validate-gates" => {
            let default_intent = r#"{"target_finding_key":null,"allowed_scope_ids":null,"ai_decided_finding_keys":[],"ai_reverified":false}"#;
            let (base_doc, cand_doc, txs, intent): (
                CanonicalDocument,
                CanonicalDocument,
                Vec<Transaction>,
                GateIntent,
            ) = match (flag_val(rest, "--base"), flag_val(rest, "--candidate")) {
                (Some(base_path), Some(cand_path)) => {
                    let txs_str = flag_val(rest, "--txs").unwrap_or_else(|| "[]".into());
                    let intent_str =
                        flag_val(rest, "--intent").unwrap_or_else(|| default_intent.into());
                    let base_doc = serde_json::from_str(
                        &fs::read_to_string(&base_path)
                            .map_err(|e| format!("read {base_path}: {e}"))?,
                    )
                    .map_err(|e| format!("parse base: {e}"))?;
                    let cand_doc = serde_json::from_str(
                        &fs::read_to_string(&cand_path)
                            .map_err(|e| format!("read {cand_path}: {e}"))?,
                    )
                    .map_err(|e| format!("parse candidate: {e}"))?;
                    let txs =
                        serde_json::from_str(&txs_str).map_err(|e| format!("parse txs: {e}"))?;
                    let intent = serde_json::from_str(&intent_str)
                        .map_err(|e| format!("parse intent: {e}"))?;
                    (base_doc, cand_doc, txs, intent)
                }
                (Some(_), None) => return Err("missing --candidate <FILE>".to_string()),
                (None, Some(_)) => return Err("missing --base <FILE>".to_string()),
                (None, None) => {
                    let input_str = read_input_arg_or_stdin(rest)?;
                    let env: Value = serde_json::from_str(&input_str)
                        .map_err(|e| format!("invalid validate-gates input JSON: {e}"))?;
                    let base_val = env
                        .get("base")
                        .ok_or_else(|| "validate-gates input JSON missing 'base'".to_string())?;
                    let cand_val = env.get("candidate").ok_or_else(|| {
                        "validate-gates input JSON missing 'candidate'".to_string()
                    })?;
                    let base_doc = serde_json::from_value(base_val.clone())
                        .map_err(|e| format!("parse base: {e}"))?;
                    let cand_doc = serde_json::from_value(cand_val.clone())
                        .map_err(|e| format!("parse candidate: {e}"))?;
                    let txs = if let Some(txs_str) = flag_val(rest, "--txs") {
                        serde_json::from_str(&txs_str).map_err(|e| format!("parse txs: {e}"))?
                    } else if let Some(txs_val) = env.get("txs") {
                        serde_json::from_value(txs_val.clone())
                            .map_err(|e| format!("parse txs: {e}"))?
                    } else {
                        Vec::new()
                    };
                    let intent = if let Some(intent_str) = flag_val(rest, "--intent") {
                        serde_json::from_str(&intent_str)
                            .map_err(|e| format!("parse intent: {e}"))?
                    } else if let Some(intent_val) = env.get("intent") {
                        serde_json::from_value(intent_val.clone())
                            .map_err(|e| format!("parse intent: {e}"))?
                    } else {
                        serde_json::from_str(default_intent)
                            .map_err(|e| format!("parse default intent: {e}"))?
                    };
                    (base_doc, cand_doc, txs, intent)
                }
            };
            let report = validate_five_gates(&base_doc, &cand_doc, &txs, &intent);
            write_json_out(rest, &serde_json::to_value(report).unwrap())?;
        }

        "registries" => {
            let regs = EngineRegistries::new_with_builtins();
            let formats: Vec<Value> = regs
                .formats
                .list()
                .into_iter()
                .map(|f| json!({ "id": f.id, "version": f.version, "label": f.label, "capabilities": f.capabilities }))
                .collect();
            let commands: Vec<Value> = regs
                .commands
                .list()
                .into_iter()
                .map(|c| json!({ "name": c.name, "aliases": c.aliases, "category": c.category, "label": c.label, "permission_tier": c.permission_tier }))
                .collect();
            let checks: Vec<Value> = regs
                .checks
                .list()
                .into_iter()
                .map(|ch| json!({ "id": ch.id, "clause": ch.clause, "label": ch.label, "depends_on": ch.depends_on }))
                .collect();
            write_json_out(
                rest,
                &json!({
                    "formats": formats,
                    "entity_types": regs.entity_types.list(),
                    "commands_count": commands.len(),
                    "commands": commands,
                    "tools": regs.tools.list(),
                    "render_passes": regs.render_passes.list_passes(),
                    "render_styles": regs.render_passes.list_styles(),
                    "checks": checks,
                }),
            )?;
        }

        "generate-bindings" => {
            let out_dir = flag_val(rest, "--out-dir").unwrap_or_else(|| "bindings".into());
            let ts_dir = Path::new(&out_dir).join("typescript");
            let py_dir = Path::new(&out_dir).join("python");
            fs::create_dir_all(&ts_dir).map_err(|e| e.to_string())?;
            fs::create_dir_all(&py_dir).map_err(|e| e.to_string())?;
            let ts_path = ts_dir.join("types.ts");
            let py_path = py_dir.join("types.py");
            fs::write(&ts_path, generate_typescript_bindings()).map_err(|e| e.to_string())?;
            fs::write(&py_path, generate_python_bindings()).map_err(|e| e.to_string())?;
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "typescript": ts_path.to_string_lossy(),
                    "python": py_path.to_string_lossy(),
                }))
                .unwrap()
            );
        }

        other => {
            return Err(format!(
                "unknown subcommand '{other}'; run --help for usage"
            ));
        }
    }

    Ok(())
}

fn flag_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn read_input_arg_or_stdin(args: &[String]) -> Result<String, String> {
    if let Some(path) = flag_val(args, "--input") {
        fs::read_to_string(&path).map_err(|e| format!("failed to read {path}: {e}"))
    } else {
        let mut s = String::new();
        io::stdin()
            .read_to_string(&mut s)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        Ok(s)
    }
}

fn write_bytes_out(args: &[String], format: &str, bytes: &[u8]) -> Result<(), String> {
    if let Some(out_path) = flag_val(args, "--output") {
        fs::write(&out_path, bytes).map_err(|e| format!("failed to write {out_path}: {e}"))?;
        if has_flag(args, "--json") {
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "status": "ok",
                    "format": format,
                    "bytes": bytes.len(),
                    "output": out_path
                }))
                .unwrap()
            );
        }
    } else {
        let mut stdout = io::stdout().lock();
        stdout
            .write_all(bytes)
            .map_err(|e| format!("failed to write stdout: {e}"))?;
        stdout
            .flush()
            .map_err(|e| format!("failed to flush stdout: {e}"))?;
    }
    Ok(())
}

fn write_json_out(args: &[String], val: &Value) -> Result<(), String> {
    let formatted = if has_flag(args, "--pretty") {
        serde_json::to_string_pretty(val)
    } else {
        serde_json::to_string(val)
    }
    .map_err(|e| e.to_string())?;

    if let Some(out_path) = flag_val(args, "--output") {
        fs::write(&out_path, formatted.as_bytes())
            .map_err(|e| format!("failed to write {out_path}: {e}"))?;
    } else {
        println!("{formatted}");
    }
    Ok(())
}

fn print_usage() {
    println!(
        "nimer-geom {} — Exact 2D/3D Geometry Kernel, Parametric Building & Clearance Solver\n\
         Usage: nimer-geom <subcommand> [options]\n\n\
         Subcommands:\n\
           reconstruct        Reconstruct parametric Building from 2D CAD drafting lines/blocks/texts\n\
           exec               Execute any registered 2D, 3D, building, or legacy whatif command\n\
           undo               Author-scoped undo (--author ID) or full assistant run undo (--run ID)\n\
           solve              1D interval clearance solver (--mode clearance) or multi-wall LP (--mode redesign)\n\
           export-glb            Export binary glTF 2.0 (.glb) turning Z-up to Y-up (--storey ID optional; stdout if no --output)\n\
           export-obj            Export Wavefront OBJ mesh (stdout if no --output)\n\
           export-stl            Export binary Stereolithography (.stl) mesh (stdout if no --output)\n\
           compile-display-list  Compile batched 2D/3D DisplayList buffers & pick index (alias: display-list)\n\
           to-measure-model      Project CanonicalDocument to MrFix measure.Model JSON\n\
           validate-gates        Run the 5 deterministic proposal compliance & preservation gates\n\
           registries         Inspect all 6 extensible registries and built-in commands/checks\n\
           generate-bindings  Generate TypeScript and Python canonical schema definitions",
        nimer_geom::document::ENGINE_VERSION
    );
}
