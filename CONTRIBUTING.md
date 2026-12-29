# Contributing to `nimer-geom`

Contributions to `nimer-geom` are accepted under the Apache License, Version 2.0
(`LICENSE`). By submitting a contribution, you certify the following Developer
Certificate of Origin (DCO 1.1).

## Developer Certificate of Origin (Version 1.1)

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I have the right
    to submit it under the open source license indicated in the file; or

(b) The contribution is based upon previous work that, to the best of my
    knowledge, is covered under an appropriate open source license and I have
    the right under that license to submit that work with modifications, whether
    created in whole or in part by me, under the same open source license
    (unless I am permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other person who
    certified (a), (b) or (c) and I have not modified it.

(d) I understand and agree that this project and the contribution are public and
    that a record of the contribution (including all personal information I
    submit with it, including my sign-off line) is maintained indefinitely and
    may be redistributed consistent with this project's open source license(s)
    and the open source license(s) of the open source software included in the
    project.

Sign commits with `git commit -s` (`Signed-off-by: Name <email>`).

## Dependency Policy

- All direct and transitive Cargo dependencies must use permissive licenses
  compatible with Apache-2.0 (`Apache-2.0`, `MIT`, `BSD-2-Clause`,
  `BSD-3-Clause`, `ISC`, or `Zlib`).
- Dependencies with copyleft or reciprocal source-sharing terms are not
  accepted.
- Dependencies must compile on `wasm32-unknown-unknown` and stay within the
  repository's compressed WebAssembly size budget.

## Test Fixtures Policy

- Only **synthetic test fixtures** constructed programmatically in code are
  permitted.
- Do not commit customer drawings, real-world project plans, or unlicensed web
  assets.

## Pre-Submission Checks

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --features wasm -- -D warnings
cargo test --all-targets
cargo check --target wasm32-unknown-unknown --features wasm
```
