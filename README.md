# `nimer-geom`

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Exact 2D curve kernel, decomposed damped-Newton constraint solver, Weiler radial-edge 3D modeller, canonical parametric building document, 6 extensible registries, author/run-scoped operation log, multi-evidence wall judge, and 1D/LP clearance solver in clean-room Rust and WebAssembly.**

`nimer-geom` is the open-source geometry, topology, and parametric building core of the Nimer CAD & 3D Engine Suite. One deterministic Rust crate compiles natively (for high-throughput server checks and isolated CLI subprocesses) and to compact `wasm32-unknown-unknown` WebAssembly (`< 200 KB` gzipped) for interactive browser and mobile studio editors.

---

## Key Capabilities

1. **Canonical Document & Provenance Model (`document`)**
   - Persistent UUID `Id`s, provenance-wrapped `Val<T>` (`source`, `confidence`, `basis: Vec<Ref>`, `reasons: Vec<Reason>`, `confirmed`), explicit `Lock` reasons, and lossless `UnknownOpaque` preservation (kept bit-for-bit, drawn from proxy wireframes, locked as `foreign`).
   - Three linked layers in one document:
     - **Drafting**: exact curves (`Line2`, `Arc2`, `Circle2`, `Ellipse2`, `NurbsCurve2`, `Polyline2` with arc bulges — **never flattened** in the document), dimensions, hatches, blocks, tables, layouts, viewports, wipeouts, and opaque foreign records.
     - **Free 3D Shapes & Components**: Weiler **Radial-Edge `FaceSet`** allowing 0, 1, 2, 3, or $N$ incident faces per edge (essential for non-manifold free-form sketching), planar faces with inner hole loops, per-face UV projections (so push/pull never smears textures), `SmartRecipe` analytic provenance (`Box`, `Cylinder`, `ArcExtrusion`, `PolygonExtrusion`, `Sweep`), plus `ComponentDefinition` & `ComponentInstance` (`make_unique`, glue-to-face hole cutting).
     - **Parametric Building Elements**: `Storey`, `Wall` (with L/T/X joins and multi-evidence `WallRole`), hosted `Opening` (`host` + parametric `offset`, keeping nominal `width` strictly distinct from `clear_width`), `Slab` with holes, `Roof`, `Stair`, `Railing`, `Fixture`, and `Space` (`boundary: Vec<{ wall, side }>` so room polygons and areas recompute automatically whenever any bounding wall moves).
2. **Six Extensible Registries & Deterministic Op Log (`registries`, `oplog`)**
   - `FormatRegistry`, `EntityTypeRegistry`, `CommandRegistry` (70+ built-in 2D drafting, 2D modify, 3D modelling, component, parametric building, and legacy `whatif` commands with bilingual `he`/`en` labels, aliases, permission tiers, atomic `Op`s + exact `inverse_ops`, and topological `Consequences`), `ToolRegistry`, `RenderPassRegistry`, and `CheckRegistry` (declaring property dependencies for `< 16 ms` incremental live checking during interactive drag).
   - **Author-Scoped Undo & Run Undo**: `undo_author(author_id)` reverses only that author's latest transaction without undoing concurrent assistant work; `undo_run(run_id)` reverses an entire multi-step assistant run in one new version while preserving subsequent user edits (or reporting exact entity conflicts).
3. **2D Exact Curve Kernel, Spatial Snapping & Constraint Solver (`kernel2d`, `constraints2d`)**
   - Range-checked Shewchuk adaptive exact predicates (`orient2d`, `orient3d`, `incircle`) + indirect intersection predicates, software-deterministic `libm` trigonometry, and `-0.0` normalization for bit-identical native & WASM outputs.
   - Exact curve intersections reporting `Point`, `Tangent`, and `Overlap` separately; exact offsets; pick-side `trim`, `extend`, `fillet`, `chamfer`, `break`, and `join`; planar half-edge arrangement face & island finder with tolerance gap closing; `< 8 ms` spatial grid/R-tree snapping with **rule-aware minimum corridor/door clear-width snaps**; and a graph-decomposed Levenberg-Marquardt damped-Newton 2D constraint solver diagnosing degrees of freedom and over-constrained conflicts.
4. **Line-to-Building Reconstructor, Wall Role Judge, Clearance Solvers & Exporters (`reconstruct`, `solver`, `export`)**
   - Pairs parallel CAD lines into walls, heals L/T/X corners, hosts door/window blocks, closes room loops, aligns storeys (`grid -> core -> outline`), and judges wall roles (`partition | load_bearing | shaft_or_core | protected_room | unknown`) across thickness, Hebrew/English layer conventions, hatch patterns, room envelopes, vertical alignment, and notes (explicitly disclosing `thin_evidence`).
   - 1D Interval Clearance Solver (`how_far_can_move`, `what_blocks`, `solve_clearance`), clean-room **Two-Phase Simplex Linear Programming Solver** (`solve_multi_wall_redesign`) for multi-wall room/apartment redesign, and the **5 Deterministic Proposal Gates** (`Validity`, `Intent`, `Dependency`, `Preservation`, `Compliance`).
   - Compiles batched 2D/3D `DisplayList` buffers, exports binary **glTF 2.0 (`.glb`)** (converting Z-up building metres to Y-up glTF coordinates in one place), Wavefront **OBJ**, binary **STL**, and projects back to `measure.Model` JSON.

---

## Architecture Overview

```text
TypeScript Studio UI (WebGPU / WebGL2)      AI Fix Assistant         Python Review Engine
                  \                                |                        /
                   +------ Coarse JSON / Binary Command & Buffer API ------+
                                                   |
         Registries: Formats | EntityTypes | Commands | Tools | RenderPasses | Checks
                                                   |
   nimer-geom Core: CanonicalDocument + OpLog + Kernel2D + Constraints2D + Radial3D + Solvers
                                     /                           \
                     DisplayList / GLB / OBJ / STL         measure.Model JSON
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for deep technical details on data structures, exact predicates, topology, and solvers.

---

## Installation & Quick Start

### Rust Library

```toml
[dependencies]
nimer-geom = { git = "https://github.com/roeehrl/nimer-geom" }
```

```rust
use nimer_geom::document::{CanonicalDocument, Units};
use nimer_geom::oplog::ExecutionContext;
use nimer_geom::registries::EngineRegistries;
use serde_json::json;

let doc = CanonicalDocument::new(Units::M);
let regs = EngineRegistries::new_with_builtins();
let (doc, tx) = regs.commands.execute(
    &doc,
    "building.place_wall",
    json!({ "id": "W1", "start": [0.0, 0.0], "end": [5.0, 0.0], "thickness_m": 0.10 }),
    &ExecutionContext::default(),
).unwrap();
assert_eq!(tx.consequences.moved, vec!["W1"]);
```

### CLI Usage

Build the optimized release CLI:

```bash
cargo build --release
```

```bash
# Reconstruct parametric walls, hosted openings, and closed spaces from 2D CAD entities
./target/release/nimer-geom reconstruct --input plan_drafting.json --output building_doc.json

# Move a partition wall with full topological consequences (openings, rooms, dimensions follow)
./target/release/nimer-geom exec \
  --input building_doc.json \
  --command building.move_wall \
  --params '{"wall_id":"W_CORR","offset_m":-0.15}' \
  --output moved_doc.json

# Run the multi-wall LP Simplex redesign solver
./target/release/nimer-geom solve \
  --input building_doc.json \
  --mode redesign \
  --request '{"candidate_walls":["W1","W2"],"room_targets":[{"space_id":"R_BATH","min_width_m":1.55,"min_area_m2":null}],"wall_weights":{}}'

# Export Z-up building storey to Y-up binary glTF 2.0 (.glb)
./target/release/nimer-geom export-glb --input building_doc.json --storey F0 --output F0.glb --json

# Compile GPU DisplayList or project to measure.Model JSON
./target/release/nimer-geom display-list --input building_doc.json > display_list.json
./target/release/nimer-geom to-measure-model --input building_doc.json > measure_model.json

# Regenerate TypeScript and Python canonical schema bindings
./target/release/nimer-geom generate-bindings --out-dir bindings
```

### WebAssembly Build & Size Target

`nimer-geom` targets `<= 500 KB` compressed `.wasm` for instant editor startup on desktop, tablet, and mobile WebViews:

```bash
cargo build --release --target wasm32-unknown-unknown --features wasm
gzip -9 -c target/wasm32-unknown-unknown/release/nimer_geom.wasm | wc -c
```

---

## Clean-Room & Licensing Notice

- Licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE)).
- 100% clean-room Rust implementation relying exclusively on permissive (`MIT` / `Apache-2.0`) dependencies (`libm`, `robust`, `serde`, `serde_json`, `sha2`, `uuid`, `wasm-bindgen`). Zero GPL, AGPL, or LGPL code or dependencies.
- All test drawings and building models in `tests/` are synthetically generated by our own test code.
- Third-party CAD file extensions (`.dwg`, `.dxf`, `.ifc`, `.glb`) are referenced strictly for factual interoperability descriptions; this project is independent and unaffiliated with any proprietary CAD vendor.

---

## Safety & Warranty Notice

This software is provided **"AS IS"** without warranty of any kind. It is not licensed architectural, structural, fire-safety, shelter, or building-code compliance software, and outputs must not be used for construction, permitting, or life-safety decisions without independent verification by a licensed professional. Always keep backups and verify results in your target software. See [NOTICE](NOTICE) and [DISCLAIMER.md](DISCLAIMER.md) for full terms.
