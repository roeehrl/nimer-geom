# `nimer-geom` Architecture

This document explains the mathematical, topological, and software-engineering invariants of `nimer-geom`.

---

## 1. Determinism Across Native & WebAssembly (`src/math.rs`)

Because `nimer-geom` powers interactive browser previews (`wasm32-unknown-unknown`), mobile WebViews, assistant sandboxes, and deterministic geometric constraint checks (`aarch64` / `x86_64`), **identical inputs must yield value-identical and hash-identical outputs everywhere**:

1. **Software Trigonometry (`libm`)**: Hardware `FSIN`/`FCOS` instructions can differ by 1 ULP across CPU vendors and WASM runtimes. Every trigonometric evaluation (`d_sin`, `d_cos`, `d_atan2`, `d_acos`, `d_sqrt`) delegates to pure-Rust IEEE-754 `libm`.
2. **Ordered Collections Only**: All entity maps, radial edge tables, variable sets, and spatial index cells use `BTreeMap` and `BTreeSet`. No `HashMap` or `HashSet` iteration order exists anywhere in the crate.
3. **Canonical Zero Normalization**: `normalize_zero(x)` maps `-0.0` and sub-`1e-15` denormal noise to `+0.0` (`0x0000_0000_0000_0000`), ensuring JSON serialization and SHA-256 document hashes (`CanonicalDocument::version_hash`) never diverge on sign of zero.
4. **Exact Predicates vs. Human Tolerance**:
   - Sign and topological orientation decisions (`orient2d_exact`, `orient3d_raw`, `incircle_raw`) use Shewchuk's adaptive exact expansion arithmetic (`robust`), range-checked to `|coord| <= 1e18` so intermediate products cannot overflow IEEE-754 double precision.
   - `orient2d_indirect_intersection` evaluates line-intersection orientation directly from the four original segment endpoints without intermediate coordinate rounding.
   - Survey coordinates are stored apart in `CanonicalDocument::survey_offset` so all kernel arithmetic operates near `(0, 0, 0)`.
   - Human intent ("are these two drawn endpoints meant to meet?") uses a single explicit document tolerance `tolerance_m` (default `0.001 m`).

---

## 2. Canonical Three-Layer Document & Provenance (`src/document.rs`)

One `CanonicalDocument` holds three linked representations:

| Layer | Records | Key Invariant |
| --- | --- | --- |
| **1. Drafting** | `Line`, `Polyline` (with exact arc `bulge = tan(θ/4)`), `Arc`, `Circle`, `Ellipse`, `NurbsSpline`, `Text`, `MText`, `Dimension`, `Leader`, `Hatch`, `BlockDef`, `BlockInsert`, `Table`, `RevisionCloud`, `Wipeout`, `Layout`, `Viewport`, `UnknownOpaque` | Curves stay exact mathematical curves in the document's own units; polygons are derived only for display or area measurement. `UnknownOpaque` records carry `LockReason::Foreign` and refuse silent coordinate transforms. |
| **2. Free 3D Shapes & Components** | `FreeShape` (`FaceSet` + optional `SmartRecipe`), `ComponentDefinition`, `ComponentInstance`, `SectionPlaneRecord` | Non-manifold Weiler radial-edge topology with per-face UV basis and optional analytic recipe (`Box`, `Cylinder`, `ArcExtrusion`, `PolygonExtrusion`, `Sweep`). Components support `make_unique` and glue-to-face opening cuts. |
| **3. Parametric Building** | `Storey`, `Wall`, `Opening`, `Slab`, `Roof`, `Stair`, `Railing`, `Fixture`, `Space` | Metres, Z-up. `Opening`s are hosted on a `Wall` by parametric `offset`; `Space`s are bound to `{ wall, side: Left | Right }` loops. |

### Provenance (`Val<T>`) Rules
Every measured or judged parameter is wrapped in `Val<T>`:
- **Default heights never carry a compliance finding**: `Val::may_support_finding()` returns `false` whenever `source == Source::Default` and `confirmed.is_none()`, turning ceiling-height checks into `"missing information (section required)"` gaps rather than false passes or false failures.
- **Clear width is distinct from nominal width**: `Opening::clear_width` is `Option<Val<f64>>`. Without explicit drawing or schedule evidence it remains `None` and is never silently equated to nominal structural opening width.

### Topological Consequence Propagation
When `Wall` $W$ moves or stretches (`CanonicalDocument::propagate_wall_change`):
1. **Wall Joins**: L- and T-joined neighbor walls re-intersect their centerlines with $W$'s updated axis so corners stay watertight.
2. **Hosted Openings**: Every `Opening` with `host == W` recomputes its world 2D/3D center and rotation from its parametric `offset`.
3. **Bound Spaces**: Every `Space` referencing $W$ in `boundary` offsets each bounding wall inward by $\pm \text{thickness}/2$, intersects consecutive corner lines, and updates `polygon`, `area_m2`, and `min_width_m`.
4. **Associative Dimensions**: Attached `Dimension` records update `drawn_value`. If `written_override` holds manual text, `flagged_manual_override` is raised rather than silently overwriting the architect's text.

---

## 3. Exact 2D Kernel, Arrangement & Constraint Solver (`src/kernel2d.rs`, `src/constraints2d.rs`)

- **Intersections (`intersect_curves`)**: Closed-form analytic solvers for `Line`-`Line`, `Line`-`Arc`/`Circle`, and `Arc`/`Circle`-`Arc`/`Circle`, plus adaptive subdivision + damped 2×2 Newton refinement for `Ellipse` and Cox-de Boor `NurbsCurve2`. Always distinguishes transversal `Point`, `Tangent`, and `Overlap` intervals.
- **Planar Arrangement (`PlanarArrangement`)**: Optionally bridges hanging endpoint gaps within `gap_tol`, splits all segment crossings, sorts outgoing half-edges angularly around each vertex, extracts minimal left-turning faces, and assigns inner clockwise cycles as `islands` for cursor hatch picking and room-loop closing.
- **Spatial & Rule-Aware Snapping (`SnapIndex`)**: Uniform spatial cell grid delivering `< 8 ms` ranked snap queries (`Endpoint`, `Intersection`, `Midpoint`, `Center`, `RuleMinimumWidth`, `Perpendicular`, `Tangent`, `Quadrant`, `Nearest`), including **rule-aware snaps** that catch parallel wall/corridor positions at target minimum clear widths.
- **2D Constraint Solver (`ConstraintSystem2D`)**: Partitions the entity-constraint bipartite graph into connected components, solves each via Levenberg-Marquardt damped Newton steps (`(J^T J + λI) Δx = -J^T r`) with backtracking line search, and performs Gaussian row-echelon pivot rank analysis on the Jacobian to report `degrees_of_freedom`, `over_constrained` redundant constraints, and `conflicting` inconsistent constraints.

---

## 4. Weiler Radial-Edge 3D Modeller & BSP Solid Booleans (`src/radial3d.rs`)

Free-form architectural modelling (direct push/pull style) frequently creates non-manifold states: open single sheets, interior partition planes meeting a floor edge (3 faces on 1 edge), or X-crossings (4 faces on 1 edge). Half-edge data structures cannot represent valence $> 2$.

- **`RadialEdge`**: Stores `uses: Vec<RadialFaceUse>` sorted by dihedral `radial_angle` in $[0, 2\pi)$ around the edge axis `(v1 -> v2)`. `edges_with_valence(k)` queries open borders (`k == 1`), manifold edges (`k == 2`), and non-manifold junctions (`k >= 3`) in $O(|E|)$.
- **`push_pull` with Push-Through Hole Cutting & Coplanar Merge**:
  - When an inner sub-face drawn via `draw_on_face` on face $A$ is pushed inward (`distance < 0`) so its destination plane lands on an opposite parallel face $B$ (`normal_B ≈ -normal_A`) enclosing the loop, `push_pull` deletes the pushed cap, cuts an inner hole loop into $B$, and stitches inward-facing tunnel walls between the holes on $A$ and $B$, producing a genuine closed 2-manifold opening!
  - `merge_coplanar_faces` splices outer loops across shared manifold edges whenever two adjacent faces without holes share the same plane and material, stripping collinear degree-2 vertices.
- **Hole-Bridging Ear-Clipping Triangulator**: Bridges arbitrary inner `holes` into `outer_loop` in descending rightmost-$X$ order (Eberly's visibility-ray bridge) and triangulates with exact `orient2d_raw` ear tests.
- **BSP Solid Booleans**: Clean-room Binary Space Partitioning (`boolean_union`, `boolean_subtract`, `boolean_intersect`) splits polygons across face planes, clips interior/exterior fragments, and merges coplanar faces—used both by `model3d.boolean_*` commands and to cut 3D door/window voids out of parametric walls.

---

## 5. Extensible Registries & Author/Run-Scoped OpLog (`src/registries.rs`, `src/oplog.rs`)

- **The 6 Registries**: `FormatRegistry`, `EntityTypeRegistry`, `CommandRegistry`, `ToolRegistry` (tools emit commands and never mutate the document directly), `RenderPassRegistry`, and `CheckRegistry` (each check declares `depends_on: Vec<PropertyDep>` so live drag runs only affected checks).
- **Immutable-History Undo**:
  - Every `Transaction` records `author_id`, `author_kind`, optional `run_id`, forward atomic `ops`, and exact algebraic `inverse_ops`.
  - `DocumentBranch::undo_author(author_id)` finds the latest active transaction by `author_id`, verifies that no later active transaction touched overlapping entity IDs, and appends a new undo transaction—leaving concurrent assistant or peer transactions untouched.
  - `DocumentBranch::undo_run(run_id, by)` reverses every transaction of an assistant run in reverse chronological order in a single atomic version while keeping subsequent independent user edits intact (or returning `UndoOutcome::Conflict` with exact conflicting entity IDs when later user work depends on a run entity).

---

## 6. Reconstructor, Wall Judge, Solvers, 5 Gates & Exporters (`src/reconstruct.rs`, `src/solver.rs`, `src/export.rs`)

- **Multi-Evidence Wall Judge (`judge_wall`)**: Weighs thickness, exterior exposure, Hebrew/English layer names (`מחיצות`/`גבס`/`PARTITION` vs. `קונסטרוקציה`/`בטון`/`STRUCT` vs. `ממ"ד`/`MAMAD` vs. `פיר`/`SHAFT`), hatch patterns, adjacent room classifications, vertical continuity across aligned storeys, and drawing notes. Sets `thin_evidence = true` with an explicit bilingual warning whenever lower-storey and structural plans are absent, and respects architect overrulings (`Source::User`) unconditionally.
- **1D Interval & Multi-Wall Two-Phase Simplex LP Solvers**:
  - `how_far_can_move` / `solve_clearance` compute exact 1 mm-rounded feasible intervals bounded by wall locks/roles, adjacent room legal minimum widths & areas, fixture clearances, and perpendicular door jambs.
  - `solve_multi_wall_redesign` formulates coupled multi-partition displacements $\delta_i = x_i^+ - x_i^-$ ($x_i^\pm \ge 0$) minimizing weighted total movement $\sum w_i (x_i^+ + x_i^-)$ (penalizing thin-evidence walls) subject to linearized room-area and directional room-width inequalities, solves via a clean-room Two-Phase Simplex tableau with Bland's anti-cycling rule, executes the moves through `CommandRegistry`, and verifies exact non-linear room metrics.
- **The 5 Deterministic Gates (`validate_five_gates`)**:
  1. *Validity* (openings hosted inside wall bounds, spaces closed & positive area),
  2. *Intent* (change occurred; deleting or reclassifying rooms to game findings is rejected),
  3. *Dependency* (openings and space polygons match updated wall positions),
  4. *Preservation* (zero edits outside `moved ∪ followed`; `UnknownOpaque` records byte-identical),
  5. *Compliance* (target finding resolved, zero new findings introduced, `@ai` findings blocked until AI re-verifies).
- **Exporters**: `compile_display_list` builds GPU-ready 2D/3D batches and pick buffers; `export_glb` writes binary `glTF 2.0` converting Z-up `(x, y, z)` to Y-up `(x, z, -y)` with `+1` determinant right-handed winding; `export_obj` & `export_stl` emit mesh files; `project_to_measure_model` emits `measure.Model` JSON.
