//! gtbench: synthetic degradations with exact known parameters, ground-truth
//! sequences, and temporal stability checks. The rules every module follows
//! are in `docs/SPEC.md`.

pub mod card;
pub mod cli;
pub mod compare;
pub mod dataset;
pub mod error;
pub mod filter;
pub mod harness;
pub mod heatmap;
pub mod image;
pub mod kernel;
mod letters;
pub mod likeness;
pub mod manifest;
pub mod npy;
pub mod ops;
pub mod pngio;
pub mod quality;
pub mod recipe;
pub mod render;
pub mod resample;
pub mod rng;
pub mod scene;
pub mod sha256;
pub mod split;
pub mod suite;
pub mod sut;
pub mod temporal;
pub mod timing;
pub mod truth;

pub use error::{Error, Result};
