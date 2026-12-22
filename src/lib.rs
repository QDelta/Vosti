//! Vosti verifies that serving decisions preserve logits and sampled tokens.
//!
//! The public specification is in `spec` and its proof is in `proof`.
//! `exec` implements the engine and `boundary` describes its external calls.
//! `types` defines shared identifiers and `model_config` holds model settings.

// Ordinary Rust erases Verus ghost bindings. Keep dead_code warnings
// enabled so unused executable code still shows up.
#![allow(unused_imports)]
#![allow(unused_variables)]
#![allow(unused_assignments)]

pub mod boundary;
pub mod exec;
pub mod model_config;
pub mod proof;
pub mod spec;
pub mod types;
