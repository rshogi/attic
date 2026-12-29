//! Evaluation-layer NNUE support for the SFNN-1536 architecture: loading and
//! validating the `nn.bin` network file, feature extraction, the accumulator,
//! the forward pass and the SIMD kernels.
//!
//! It also carries two evaluators that are not NNUE, selected by shape like the
//! rest: `manaka` for the `synn_*` shapes and `hce` for the hand-crafted ones.
//! Neither loads an `nn.bin`. `p2nnue` (p2shogi v9), `threat32` and `aonly` are
//! ports of those engines' own evaluators, each with its own file format.
//!
//! It may import State and Storage, never Protocol or Search.

mod aligned;
// The hand-crafted shapes count pieces and attacks straight off the `Position`
// and number nothing in BonaPiece's space, so there is no feature index for
// this module to hand them. Manaka's own token space is numbered in a space
// that is not BonaPiece's either, and takes `tokens` in its place: the two
// modules offer the search the same names.
#[cfg(not(any(
    feature = "hce",
    feature = "sym_token",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly",
    feature = "threat16"
)))]
mod features;
mod scale;
#[cfg(feature = "sym_token")]
mod tokens;
mod types;

// Sirius's network: the threat features and the game-phase stack choice. Public because the
// tests outside the crate check the lists and the choice against their own oracles.
#[cfg(feature = "sfnn_threat")]
pub mod gp;
#[cfg(feature = "sfnn_threat")]
pub mod threat;
// Rijin 1.0's threat features: which piece attacks which, and whether the target is defended,
// summed afresh at every evaluation. Public for the tests outside the crate.
#[cfg(feature = "sfnn_txd")]
pub mod threat_txd;

#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly",
    feature = "threat16"
)))]
mod finny;
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly",
    feature = "threat16"
)))]
mod loader;
// The load-time lane renumbering that makes fc_0's sparse input sparser (every SFNN shape but
// Sirius's, whose threat rows span all lanes).
#[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
mod lane_order;
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly",
    feature = "threat16"
)))]
mod network;
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly",
    feature = "threat16"
)))]
pub mod progress;
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly",
    feature = "threat16"
)))]
mod simd;
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly",
    feature = "threat16"
)))]
mod transformer;

#[cfg(feature = "sym")]
pub mod manaka;

#[cfg(feature = "hce")]
pub mod hce;

#[cfg(feature = "p2nnue")]
pub mod p2nnue;

#[cfg(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8")]
pub mod threat32;

#[cfg(feature = "aonly")]
pub mod aonly;

#[cfg(feature = "threat16")]
pub mod threat16;

// Under a Manaka shape these are what the search binds to. The names are
// NNUE's because the search is written against them and the two evaluators
// are interchangeable at this surface — which is the point: a shape swap is
// a feature flag, not an edit to `qsearch`.
#[cfg(feature = "sym")]
pub use manaka::{
    Accumulator, FinnyCache, SymNetwork as NnueNetwork, evaluate, evaluate_with, load_network,
    load_network_with_warnings,
};

// And the same names again for the hand-crafted shapes. `Accumulator`,
// `FinnyCache` and the deltas carry nothing there, which the search never has
// to know.
#[cfg(feature = "hce")]
pub use hce::{
    Accumulator, FinnyCache, HceNetwork as NnueNetwork, MoveDelta, PerspectiveDelta, evaluate,
    evaluate_with, load_network, load_network_with_warnings,
};

// Threat32's evaluation, behind the same names again. Its accumulator is derived from an
// ancestor's by the two positions' difference (see `threat32::incremental`); the deltas
// carry nothing.
#[cfg(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8")]
pub use threat32::{
    Accumulator, FinnyCache, MoveDelta, PerspectiveDelta, Threat32Network as NnueNetwork, evaluate,
    evaluate_with, load_network, load_network_with_warnings,
};

// The A-only evaluation, behind the same names again. Its deltas are the atoms a move
// changes, replayed only when a node evaluates.
#[cfg(feature = "aonly")]
pub use aonly::{
    AOnlyNetwork as NnueNetwork, Accumulator, FinnyCache, MoveDelta, PerspectiveDelta, evaluate,
    evaluate_with, layer_stack_index, load_network, load_network_with_warnings,
};

// HalfKaHmMerged + Full Threat DenseConcat 1024x16x64 (11-bucket) evaluation.
#[cfg(feature = "threat16")]
pub use threat16::{
    Accumulator, FinnyCache, MoveDelta, PerspectiveDelta, Threat16Network as NnueNetwork, evaluate,
    evaluate_with, layer_stack_index, load_network, load_network_with_warnings,
};

// p2shogi v9's evaluation, behind the same names again.
#[cfg(feature = "p2nnue")]
pub use p2nnue::{
    Accumulator, FinnyCache, MoveDelta, P2Network as NnueNetwork, PerspectiveDelta, evaluate,
    evaluate_with, load_network, load_network_with_warnings,
};

#[cfg(all(feature = "clip_stats", not(feature = "sym")))]
compile_error!(
    "`clip_stats` counts the head of a SYNN shape (`synn_*`); this shape has no counters"
);

pub use aligned::Aligned64;
#[cfg(not(any(
    feature = "hce",
    feature = "sym_token",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly",
    feature = "threat16"
)))]
pub use features::{
    FeatureIndex, MAX_ACTIVE_FEATURES, active_features, active_features_both, requires_full_refresh,
};
#[cfg(feature = "sym_token")]
pub use tokens::{
    FeatureIndex, MAX_ACTIVE_FEATURES, active_features, active_features_both, requires_full_refresh,
};
// The scale is what the network evaluators divide their fixed-point output by,
// and the USI layer drives it from the `FV_SCALE` option whichever shape is
// loaded. The hand-crafted shapes were fitted in internal units and never
// consult it, but the option stays accepted so that one driver serves every
// shape.
pub use scale::{FV_SCALE_DEFAULT, fv_scale, set_fv_scale};
pub use types::{NUM_FEATURES, NnueError};

// The SFNN feature-space size, before transformation.
#[cfg(feature = "sfnn")]
pub use features::FEATURE_DIMENSION;

#[cfg(not(any(
    feature = "hce",
    feature = "sym_token",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly",
    feature = "threat16"
)))]
pub use features::{MoveDelta, PerspectiveDelta};
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly",
    feature = "threat16"
)))]
pub use finny::FinnyCache;
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly",
    feature = "threat16"
)))]
pub use loader::{load_network, load_network_with_dims, load_network_with_warnings};
#[cfg(any(feature = "sfnn_threat", feature = "sfnn_txd"))]
pub use network::SCORE_LIMIT;
#[cfg(feature = "sfnn_txd")]
pub use network::evaluate_with_txd_rows;
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly",
    feature = "threat16"
)))]
pub use network::{evaluate, evaluate_with, layer_stack_index};
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly",
    feature = "threat16"
)))]
pub use simd::{Backend, active_backend};
#[cfg(feature = "sym_token")]
pub use tokens::{MoveDelta, PerspectiveDelta};
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly",
    feature = "threat16"
)))]
pub use transformer::{Accumulator, FT_OUTPUT_DIMS};
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly",
    feature = "threat16"
)))]
pub use types::{
    FC_0_INPUT_DIMS, FC_0_OUTPUT_DIMS, FC_0_PADDED_INPUT_DIMS, FC_1_INPUT_DIMS, FC_1_OUTPUT_DIMS,
    FC_1_PADDED_INPUT_DIMS, FC_2_INPUT_DIMS, FC_2_OUTPUT_DIMS, FC_2_PADDED_INPUT_DIMS, HIDDEN_SIZE,
    HIDDEN1_DIMS, HIDDEN2_DIMS, LAYER_STACKS, NetDims, NetHeader, NetworkStack, NnueNetwork,
    NnueNetworkBuilder,
};
