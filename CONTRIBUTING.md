# Contributing to `nimer-geom`

Thank you for your interest in contributing to `nimer-geom`! Because `nimer-geom` is a clean-room **Apache-2.0** geometry, modelling, and parametric building kernel designed to run in browsers, mobile apps, and servers without copyleft or proprietary contamination, every contributor must follow the rules below.

---

## 1. Clean-Room Contributor Agreement

By submitting a pull request, issue patch, or commit to this repository, you affirm and agree that:

1. **Apache-2.0 Grant**: Your contribution is your original work and is licensed to the project and all recipients under the [Apache License, Version 2.0](LICENSE).
2. **Strict Clean-Room Isolation from Copyleft & Proprietary Code**:
   - You have **not** copied, translated, adapted, or inspected GPL, AGPL, LGPL, or proprietary source code, internal documentation, or test expectations (including, without limitation, `LibreDWG`, `libdxfrw`, `SolveSpace`, `planegcs`, `PyMuPDF`, `Chili3D`, `xeokit`, `CGAL` GPL/LGPL packages, or proprietary CAD SDKs) while designing or writing your contribution.
   - If you use an AI coding assistant, you must include this clean-room rule in its instructions and never point it at copyleft or proprietary repositories.
3. **Permissive Dependencies Only**: New Cargo dependencies require maintainer approval, must carry a permissive OSI-approved licence (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, or `Zlib`), and must compile cleanly on `wasm32-unknown-unknown` without bloating the compressed `.wasm` budget (`<= 500 KB`).
4. **Synthetic Test Fixtures Only**: Never commit customer drawings, real project plans, or unlicensed drawings downloaded from the web into `tests/`. Every test fixture in this repository must be synthetically constructed by our own test code.
5. **Neutral Interoperability Descriptions**: Never use third-party trademarks as crate names, module titles, or product branding, and never write proprietary watermarks. Describe capabilities factually (e.g., *"exports binary glTF 2.0 (`.glb`)"*).

---

## 2. Determinism & Code Quality Checklist

Before opening a pull request, verify all of the following locally:

1. **Determinism**:
   - Use `BTreeMap` and `BTreeSet` rather than `HashMap` / `HashSet` anywhere iteration order can affect output arrays, IDs, logs, meshes, or JSON keys.
   - Route trigonometric calls through `crate::math::{d_sin, d_cos, d_atan2, d_acos, d_sqrt}` (`libm`) and normalize floating-point outputs with `normalize_zero` so native (`aarch64` / `x86_64`) and WebAssembly (`wasm32-unknown-unknown`) remain bit/value identical.
2. **Bilingual Commands & Checks**:
   - Every registered command, tool, render style, check, and diagnostic message must provide both Hebrew (`he`, written first as natural Hebrew) and English (`en`).
3. **Schema Bindings**:
   - If you change public `CanonicalDocument`, `DisplayList`, or command registry schemas, regenerate bindings and commit them:
     ```bash
     cargo run -- generate-bindings --out-dir bindings
     ```
4. **Formatting, Lints, Tests & WASM**:
   ```bash
   cargo fmt --all -- --check
   cargo clippy --all-targets --features wasm -- -D warnings
   cargo test --all-targets
   cargo check --target wasm32-unknown-unknown --features wasm
   ```
