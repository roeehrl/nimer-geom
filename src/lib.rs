//! `nimer-geom`: Exact 2D curve kernel, decomposed damped-Newton constraint
//! solver, Weiler radial-edge 3D modeller, canonical parametric building
//! document, 6 extensible registries, deterministic author/run-scoped operation
//! log, multi-evidence wall judge, and 1D/LP clearance solver.
//!
//! Clean-room Apache-2.0 implementation running identically on native targets
//! and `wasm32-unknown-unknown`.

pub mod constraints2d;
pub mod document;
pub mod export;
pub mod kernel2d;
pub mod math;
pub mod oplog;
pub mod radial3d;
pub mod reconstruct;
pub mod registries;
#[cfg(not(target_arch = "wasm32"))]
pub mod schema_gen;
pub mod solver;

#[cfg(feature = "wasm")]
pub mod wasm;
