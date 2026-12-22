//! Identifiers and cache page sizes shared by the engine and proofs.

use vstd::prelude::*;

verus! {

// The engine and kernels share one fixed page size. The Python definition
// is `PAGE_SIZE` in `kernels/triton_kernels/constants.py`. A change affects
// cache layout, scheduler arithmetic, kernel specializations, proofs and
// deployment bundles.
#[verifier::inline]
pub const BLOCK_SIZE: u64 = 64;

// Inline the derived value so page arithmetic retains literal-constant simplification.
#[verifier::inline]
pub spec const BLOCK_SIZE_SPEC: nat = BLOCK_SIZE as nat;

// Use `u64` so executable vectors and maps can store these IDs directly.
// In specifications they lift to nonnegative integers.
pub type RequestId = u64;

pub type TokenId = u64;

pub type BlockId = u64;

pub type SlotId = u64;

} // verus!
