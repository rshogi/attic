//! Dimensions, shared network types, and the loader error type for SFNN-1536.
//!
//! ## Layer naming
//!
//! Prose in this crate follows the upstream naming: the **FT layer** is the
//! feature transformer, and **L1 / L2 / L3** are the dense layers after it. The
//! FT layer is never called "L1". In the identifiers below, L1 = `fc_0`,
//! L2 = `fc_1`, L3 = `fc_2`.

use std::fmt;

// Only the quantised shapes lay their weights out in an arena.
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
use attic_storage::{ArenaLayout, ArenaSlice, LargePageArena, Section};

// Exactly one shape is selected at build time. `cfg` cannot count, so the
// exclusion is spelled as a chain: each guard names one shape against every
// shape declared after it, which is one guard per shape rather than one for
// every pair. The internal features (`sfnn`, `sfnn_progress`, `nnue_standard`, ...)
// are not shapes and are left out of every list below: each is switched on by
// the shapes that share it, so counting it would reject the builds it exists to
// describe, and enabling one alone still falls into the first guard.
//
// Two families are spelled differently, because each has several shapes that
// would otherwise widen every guard above it. `hce` and `sym` stand for all of
// theirs in the pairwise lists: an HCE or a Manaka shape is exactly what the
// feature being on means. The first guard names the HCE shapes, but for Manaka
// `sym` itself: it alone selects nothing, and the count in `manaka/shape.rs`
// reports that. What separates the shapes *within* a family is counted by a
// `const` assertion there, beside the table of their dimensions: it does not grow
// with the square of the shapes the way a pairwise chain does, and Manaka alone
// has eight. And `hce_fit_qsearched` is a qualifier on a shape, not a
// shape, so it is in no list at all.
#[cfg(not(any(
    feature = "sfnn_halfkahm2_1536_15_32_k3k3",
    feature = "sfnn_ka2_2048_8_64_progress8x",
    feature = "sfnn_ka2_4096_8_64_progress8x",
    feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs",
    feature = "sfnn_halfkahm2_1024_15_64_progress8ek",
    feature = "sfnn_halfkahm2_2304_15_64_progress8ek",
    feature = "sfnn_halfkahm2_threat_1024_15_64_8gp",
    feature = "sfnn_halfkahm2txd_768_15_32_k3k3",
    feature = "nnue_kp_256x2_32_32",
    feature = "nnue_kp_128x2_32_32",
    feature = "nnue_halfkp_256x2_32_32",
    feature = "nnue_halfkp_128x2_32_32",
    feature = "nnue_halfkp_768x2_16_64",
    feature = "sym",
    feature = "hce_material_17",
    feature = "hce_mobility_107_57",
    feature = "p2nnue_halfkahm_1024_15_32_opn_kh",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
compile_error!(
    "select a network: --features sfnn_halfkahm2_1536_15_32_k3k3, \
     sfnn_halfkahm2_1024_15_64_progress8kpabs, sfnn_halfkahm2_1024_15_64_progress8ek, \
     sfnn_halfkahm2_2304_15_64_progress8ek, sfnn_halfkahm2_threat_1024_15_64_8gp, \
     sfnn_halfkahm2txd_768_15_32_k3k3, \
     sfnn_ka2_2048_8_64_progress8x, sfnn_ka2_4096_8_64_progress8x, \
     nnue_kp_256x2_32_32, nnue_kp_128x2_32_32, nnue_halfkp_256x2_32_32, nnue_halfkp_128x2_32_32, nnue_halfkp_768x2_16_64, one of the synn_* shapes listed in \
     attic-eval's Cargo.toml, hce_material_17, hce_mobility_107_57, p2nnue_halfkahm_1024_15_32_opn_kh or sfnn_halfkahm2_threat_1024_32_32_progress8"
);

// A checking build of the threat shape's update; any other shape has nothing for it to force.
#[cfg(all(
    feature = "threat_force_refresh",
    not(any(feature = "sfnn_threat", feature = "sfnn_txd"))
))]
compile_error!(
    "`threat_force_refresh` rebuilds the accumulator of a threat shape \
     (sfnn_halfkahm2_threat_1024_15_64_8gp, sfnn_halfkahm2txd_768_15_32_k3k3); no other shape \
     has an incremental update to check"
);

#[cfg(all(
    feature = "sfnn_ka2",
    any(
        all(
            feature = "sfnn_ka2_2048_8_64_progress8x",
            feature = "sfnn_ka2_4096_8_64_progress8x"
        ),
        feature = "sfnn_halfkahm2_1536_15_32_k3k3",
        feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs",
        feature = "sfnn_halfkahm2_1024_15_64_progress8ek",
        feature = "sfnn_halfkahm2_2304_15_64_progress8ek",
        feature = "sfnn_threat",
        feature = "sfnn_txd",
        feature = "nnue_standard",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("the K-A2 SFNN shapes must be selected individually");

#[cfg(all(
    feature = "sfnn_halfkahm2_1536_15_32_k3k3",
    any(
        feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs",
        feature = "sfnn_halfkahm2_1024_15_64_progress8ek",
        feature = "sfnn_halfkahm2_2304_15_64_progress8ek",
        feature = "sfnn_halfkahm2_threat_1024_15_64_8gp",
        feature = "sfnn_halfkahm2txd_768_15_32_k3k3",
        feature = "nnue_kp_256x2_32_32",
        feature = "nnue_kp_128x2_32_32",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("sfnn_halfkahm2_1536_15_32_k3k3 is a different network from the rest; select one");

#[cfg(all(
    feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs",
    any(
        feature = "sfnn_halfkahm2_1024_15_64_progress8ek",
        feature = "sfnn_halfkahm2_2304_15_64_progress8ek",
        feature = "sfnn_halfkahm2_threat_1024_15_64_8gp",
        feature = "sfnn_halfkahm2txd_768_15_32_k3k3",
        feature = "nnue_kp_256x2_32_32",
        feature = "nnue_kp_128x2_32_32",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!(
    "sfnn_halfkahm2_1024_15_64_progress8kpabs is a different network from the rest; select one"
);

#[cfg(all(
    feature = "sfnn_halfkahm2_1024_15_64_progress8ek",
    any(
        feature = "sfnn_halfkahm2_2304_15_64_progress8ek",
        feature = "sfnn_halfkahm2_threat_1024_15_64_8gp",
        feature = "sfnn_halfkahm2txd_768_15_32_k3k3",
        feature = "nnue_kp_256x2_32_32",
        feature = "nnue_kp_128x2_32_32",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!(
    "sfnn_halfkahm2_1024_15_64_progress8ek is a different network from the rest; select one"
);

#[cfg(all(
    feature = "sfnn_halfkahm2_2304_15_64_progress8ek",
    any(
        feature = "sfnn_halfkahm2_threat_1024_15_64_8gp",
        feature = "sfnn_halfkahm2txd_768_15_32_k3k3",
        feature = "nnue_kp_256x2_32_32",
        feature = "nnue_kp_128x2_32_32",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!(
    "sfnn_halfkahm2_2304_15_64_progress8ek is a different network from the rest; select one"
);

#[cfg(all(
    feature = "sfnn_halfkahm2_threat_1024_15_64_8gp",
    any(
        feature = "sfnn_halfkahm2txd_768_15_32_k3k3",
        feature = "nnue_kp_256x2_32_32",
        feature = "nnue_kp_128x2_32_32",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!(
    "sfnn_halfkahm2_threat_1024_15_64_8gp is a different network from the rest; select one"
);

#[cfg(all(
    feature = "sfnn_halfkahm2txd_768_15_32_k3k3",
    any(
        feature = "nnue_kp_256x2_32_32",
        feature = "nnue_kp_128x2_32_32",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("sfnn_halfkahm2txd_768_15_32_k3k3 is a different network from the rest; select one");

#[cfg(all(
    feature = "nnue_kp_256x2_32_32",
    any(
        feature = "nnue_kp_128x2_32_32",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("nnue_kp_256x2_32_32 is a different network from the rest; select one");

#[cfg(all(
    feature = "nnue_kp_128x2_32_32",
    any(
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("nnue_kp_128x2_32_32 is a different network from the rest; select one");

#[cfg(all(
    feature = "nnue_halfkp_256x2_32_32",
    any(
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("nnue_halfkp_256x2_32_32 is a different network from the rest; select one");

#[cfg(all(
    feature = "nnue_halfkp_128x2_32_32",
    any(
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("nnue_halfkp_128x2_32_32 is a different network from the rest; select one");

#[cfg(all(
    feature = "nnue_halfkp_768x2_16_64",
    any(
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("nnue_halfkp_768x2_16_64 is a different network from the rest; select one");

#[cfg(all(
    feature = "p2nnue",
    any(
        feature = "sym",
        feature = "hce",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!(
    "p2nnue_halfkahm_1024_15_32_opn_kh is a different evaluation from the rest; select one"
);

#[cfg(all(
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    any(feature = "sym", feature = "hce")
))]
compile_error!(
    "sfnn_halfkahm2_threat_1024_32_32_progress8 is a different evaluation from the rest; select one"
);

#[cfg(all(feature = "sym", feature = "hce"))]
compile_error!("a Manaka shape is a different evaluation from a hand-crafted one; select one");

#[cfg(all(feature = "hce_material_17", feature = "hce_mobility_107_57"))]
compile_error!("the two hand-crafted evaluations have different weights; select one");

// Manaka's own shapes carry power sums where NNUE has a single sum, in
// f32 or quantised on their own scales, so none of the dimensions below apply
// to them. The hand-crafted shapes have no network file at all. Both are gated
// off individually rather than by a guard here, and `crate::manaka` and
// `crate::hce` hold what they use instead.

/// One perspective's transformed width, before the two halves are joined.
///
/// A build-time switch rather than a runtime one because the kernels in
/// [`crate::simd`] use these as array lengths and chunk counts. Every width is a
/// multiple of 32, so the SIMD chunking stays exact.
#[cfg(feature = "sfnn_halfkahm2_1536_15_32_k3k3")]
pub const HIDDEN_SIZE: usize = 1_536;
#[cfg(any(
    feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs",
    feature = "sfnn_halfkahm2_1024_15_64_progress8ek",
    feature = "sfnn_halfkahm2_threat_1024_15_64_8gp"
))]
pub const HIDDEN_SIZE: usize = 1_024;
#[cfg(feature = "sfnn_halfkahm2_2304_15_64_progress8ek")]
pub const HIDDEN_SIZE: usize = 2_304;
#[cfg(any(feature = "nnue_kp_256x2_32_32", feature = "nnue_halfkp_256x2_32_32"))]
pub const HIDDEN_SIZE: usize = 256;
#[cfg(any(feature = "nnue_kp_128x2_32_32", feature = "nnue_halfkp_128x2_32_32"))]
pub const HIDDEN_SIZE: usize = 128;
#[cfg(feature = "sfnn_ka2_2048_8_64_progress8x")]
pub const HIDDEN_SIZE: usize = 2_048;
#[cfg(feature = "sfnn_ka2_4096_8_64_progress8x")]
pub const HIDDEN_SIZE: usize = 4_096;
#[cfg(any(
    feature = "nnue_halfkp_768x2_16_64",
    feature = "sfnn_halfkahm2txd_768_15_32_k3k3"
))]
pub const HIDDEN_SIZE: usize = 768;

/// Rows of the feature transformer.
///
/// Most SFNN shapes use `FeatureSet<HalfKA_hm2<Side::kFriend>>`. The
/// TuyouraOu shapes use `FeatureSet<K, A2>`. The standard ones are YaneuraOu's own `FeatureSet<K, P>` and
/// `HalfKP<Side::kFriend>`. HalfKP is 125,388 here and not the 125,389 Manaka
/// trains against: Manaka appends a padding row and points both kings at it so
/// that every position keeps forty tokens, and YaneuraOu never numbered one.
#[cfg(all(feature = "sfnn", not(feature = "sfnn_ka2")))]
pub const NUM_FEATURES: usize = 73_305;
#[cfg(feature = "sfnn_ka2")]
pub const NUM_FEATURES: usize = 1_791;
#[cfg(any(feature = "nnue_kp", feature = "sym_kp"))]
pub const NUM_FEATURES: usize = 1_710;
#[cfg(feature = "nnue_halfkp")]
pub const NUM_FEATURES: usize = 125_388;
/// Manaka's HalfKP carries the padding row YaneuraOu's does not.
#[cfg(feature = "sym_halfkp")]
pub const NUM_FEATURES: usize = 125_389;
/// Manaka's own space: 14 kinds x 2 owners x 81 squares on the board, then
/// 2 x 38 unary hand slots. Smaller than HalfKP and larger than KP, because KP
/// folds the four minor promotions into gold and numbers the hands in ninety
/// slots where this spends a kind for each and a slot for every copy.
#[cfg(feature = "sym_token")]
pub const NUM_FEATURES: usize = 2_344;
/// The hand-crafted shapes have no feature transformer, so for them this is
/// simply how many coefficients the shape was fitted with: see `crate::hce`.
#[cfg(feature = "hce")]
pub const NUM_FEATURES: usize = crate::hce::DIM;
/// p2shogi's `HalfKA_hm(Friend)`: 45 king buckets of 1,629 rows.
#[cfg(feature = "p2nnue")]
pub const NUM_FEATURES: usize = 73_305;
/// Threat32's `HalfKA_hm2` transformer: the same 45 king buckets of 1,629 rows. Its
/// 216,720 auxiliary attack rows are separate, see `crate::threat32`.
#[cfg(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8")]
pub const NUM_FEATURES: usize = 73_305;

/// Dense stacks in the file. The SFNN shapes bucket — by king rank at 1536, by
/// game progress at 1024 and 2304 — and the standard ones have one stack and no
/// bucket.
#[cfg(all(
    feature = "sfnn",
    not(any(feature = "sfnn_threat", feature = "sfnn_ka2"))
))]
pub const LAYER_STACKS: usize = if cfg!(all(feature = "yo10", feature = "sfnn_progress")) {
    8
} else {
    9
};
/// Sirius's file carries eight stacks, picked by an integer game-phase sum.
#[cfg(any(feature = "sfnn_threat", feature = "sfnn_ka2"))]
pub const LAYER_STACKS: usize = 8;

/// Rows of the threat block: 216,720 edge rows (36 blocks of the 6,020 attacks a piece
/// can make on an empty board) and 1,296 king-count rows. Only the threat shape has them.
#[cfg(feature = "sfnn_threat")]
pub const THREAT_ROWS: usize = 218_016;
/// Rows of Rijin's threat block: `ThreatProfile 10` (the 96,320 attacks of a piece on one of
/// the other side's, of another class) twice over, undefended then defended. Only the first 128
/// lanes of each half of a row are read (`NNUE_THREAT_WIDTH 256`), see `crate::threat_txd`.
#[cfg(feature = "sfnn_txd")]
pub const THREAT_ROWS: usize = 192_640;
/// Only a shape that has a `NetDims` reads it; the Manaka and hand-crafted ones have none.
#[cfg(not(any(
    feature = "sfnn_threat",
    feature = "sfnn_txd",
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
pub const THREAT_ROWS: usize = 0;
#[cfg(feature = "nnue_standard")]
pub const LAYER_STACKS: usize = 1;

// fc_0 has 16 outputs: the 16th feeds only the post-fc_2 shortcut, while the
// first 15 feed both activations. K-A2 feeds all eight outputs to both.
#[cfg(all(feature = "sfnn", not(feature = "sfnn_ka2")))]
pub const HIDDEN1_DIMS: usize = 15;
#[cfg(feature = "sfnn_ka2")]
pub const HIDDEN1_DIMS: usize = 8;
// The standard shapes have no shortcut, so all of fc_0's outputs go on to the
// next layer and there is no split for this to be one side of. Thirty-two wide
// in every one but the 768, whose name says sixteen.
#[cfg(any(
    feature = "nnue_kp",
    feature = "nnue_halfkp_256x2_32_32",
    feature = "nnue_halfkp_128x2_32_32"
))]
pub const HIDDEN1_DIMS: usize = 32;
#[cfg(feature = "nnue_halfkp_768x2_16_64")]
pub const HIDDEN1_DIMS: usize = 16;

#[cfg(any(
    feature = "sfnn_halfkahm2_1536_15_32_k3k3",
    feature = "sfnn_txd",
    feature = "nnue_kp",
    feature = "nnue_halfkp_256x2_32_32",
    feature = "nnue_halfkp_128x2_32_32"
))]
pub const HIDDEN2_DIMS: usize = 32;
#[cfg(any(
    feature = "sfnn_progress",
    feature = "sfnn_threat",
    feature = "nnue_halfkp_768x2_16_64"
))]
pub const HIDDEN2_DIMS: usize = 64;

#[cfg(feature = "sfnn")]
pub const FC_0_OUTPUT_DIMS: usize = HIDDEN1_DIMS + (!cfg!(feature = "sfnn_ka2") as usize);
#[cfg(feature = "nnue_standard")]
pub const FC_0_OUTPUT_DIMS: usize = HIDDEN1_DIMS;

/// What fc_0 reads.
///
/// The SFNN shapes multiply the two perspectives element-wise and hand on a
/// single width; the standard ones lay them side by side, so fc_0 sees both.
#[cfg(feature = "sfnn")]
pub const FC_0_INPUT_DIMS: usize = HIDDEN_SIZE;
#[cfg(feature = "nnue_standard")]
pub const FC_0_INPUT_DIMS: usize = 2 * HIDDEN_SIZE;
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
pub const FC_0_PADDED_INPUT_DIMS: usize = FC_0_INPUT_DIMS;

#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
pub const FC_1_OUTPUT_DIMS: usize = HIDDEN2_DIMS;
#[cfg(feature = "sfnn")]
pub const FC_1_INPUT_DIMS: usize = HIDDEN1_DIMS * 2;
#[cfg(feature = "nnue_standard")]
pub const FC_1_INPUT_DIMS: usize = HIDDEN1_DIMS;
// fc_1 reads fc_0's output, padded out to a multiple of 32 with zeros. That is
// the whole of it for every shape but the 768, whose sixteen outputs leave half
// of the padded row unused.
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
pub const FC_1_PADDED_INPUT_DIMS: usize = 32;

#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
pub const FC_2_OUTPUT_DIMS: usize = 1;
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
pub const FC_2_INPUT_DIMS: usize = HIDDEN2_DIMS;
// fc_2's input is fc_1's output, which is already a multiple of 32 in every
// shape, so there is nothing to pad out to.
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
pub const FC_2_PADDED_INPUT_DIMS: usize = HIDDEN2_DIMS;

#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
#[derive(Clone, Debug)]
pub struct NetHeader {
    pub version: u32,
    pub hash: u32,
    pub arch_id: String,
}

/// The dimensions of one SFNN network, driving both the arena layout and the
/// loader's read sizes.
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
#[derive(Clone, Copy, Debug)]
pub struct NetDims {
    pub hidden_size: usize,
    pub num_features: usize,
    pub layer_stacks: usize,
    pub fc_0_output: usize,
    pub fc_0_padded_input: usize,
    pub fc_1_output: usize,
    pub fc_1_padded_input: usize,
    pub fc_2_output: usize,
    pub fc_2_padded_input: usize,
    /// Rows of the int8 threat block that follows the feature transformer; zero in every
    /// shape but the threat one.
    pub threat_rows: usize,
}

#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
impl NetDims {
    /// The shipped SFNN-1536 dimensions.
    #[cfg(not(any(
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )))]
    pub const STANDARD: NetDims = NetDims {
        hidden_size: HIDDEN_SIZE,
        num_features: NUM_FEATURES,
        layer_stacks: LAYER_STACKS,
        fc_0_output: FC_0_OUTPUT_DIMS,
        fc_0_padded_input: FC_0_PADDED_INPUT_DIMS,
        fc_1_output: FC_1_OUTPUT_DIMS,
        fc_1_padded_input: FC_1_PADDED_INPUT_DIMS,
        fc_2_output: FC_2_OUTPUT_DIMS,
        fc_2_padded_input: FC_2_PADDED_INPUT_DIMS,
        threat_rows: THREAT_ROWS,
    };

    /// `SFNN_HALFKAHM2_2304_15_64` — the shape NAGISA V4 ships
    /// (`ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->2304x2]`).
    ///
    /// The feature set is the same `HalfKA_hm2` as [`STANDARD`](NetDims::STANDARD),
    /// so nothing in `features.rs` changes. What differs is the transformer
    /// width (1536 -> 2304) and L2's output (32 -> 64); L1 is still 15+1 wide
    /// with eight stacks in 10.00beta and nine in 9.96. Progress bucketing is external to
    /// `nn.bin` (`NNUE_SFNN_PROGRESS_EXTERNAL`), so the read sizes here are
    /// unaffected by it.
    pub const HALFKA2304: NetDims = NetDims {
        hidden_size: 2_304,
        num_features: 73_305,
        layer_stacks: if cfg!(feature = "yo10") { 8 } else { 9 },
        fc_0_output: 16,
        fc_0_padded_input: 2_304,
        fc_1_output: 64,
        fc_1_padded_input: FC_1_PADDED_INPUT_DIMS,
        fc_2_output: FC_2_OUTPUT_DIMS,
        fc_2_padded_input: 64,
        threat_rows: 0,
    };

    /// `SFNN_HALFKAHM2_1024_15_64` — the shape NAGISA V3 ships
    /// (`ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->1024x2]`).
    ///
    /// [`HALFKA2304`](NetDims::HALFKA2304) with a narrower transformer, and
    /// nothing else: `hidden_size` and, with it, `fc_0_padded_input` are the only
    /// two numbers that move, so each layer stack occupies
    /// 18,824 bytes as there. Which stack a position reads is not a file-format
    /// matter — it comes from `progress.bin` and the bucket rule in
    /// [`crate::progress`] — so none of that shows up here either.
    ///
    /// Spelled out in literals rather than built from this build's constants, so
    /// the value is the same whichever shape the crate was compiled for; a test
    /// below holds it equal to them in the one build where they describe it.
    pub const HALFKA1024: NetDims = NetDims {
        hidden_size: 1_024,
        num_features: 73_305,
        layer_stacks: if cfg!(feature = "yo10") { 8 } else { 9 },
        fc_0_output: 16,
        fc_0_padded_input: 1_024,
        fc_1_output: 64,
        fc_1_padded_input: 32,
        fc_2_output: 1,
        fc_2_padded_input: 64,
        threat_rows: 0,
    };

    /// `SFNN_HALFKAHM2_THREAT_1024_15_64_8GP` -- Sirius's network
    /// (`ModelType=SFNNWithoutPsqt;Features=HalfKA2_hm(Friend)[73305->1024x2],Threat=218016,
    /// ThreatProfile=23,Network=SFNN_HALFKA2_1024_15_64_8GP`).
    ///
    /// [`HALFKA1024`](NetDims::HALFKA1024) with eight stacks instead of nine and the threat
    /// block after the transformer: 218,016 rows of 1,024 `i8`. Spelled out in literals for
    /// the reason the others are.
    pub const SIRIUS_THREAT1024: NetDims = NetDims {
        hidden_size: 1_024,
        num_features: 73_305,
        layer_stacks: 8,
        fc_0_output: 16,
        fc_0_padded_input: 1_024,
        fc_1_output: 64,
        fc_1_padded_input: 32,
        fc_2_output: 1,
        fc_2_padded_input: 64,
        threat_rows: 218_016,
    };

    /// `NNUE_kp_256x2_32_32` — YaneuraOu's `FeatureSet<K, P>` at 256.
    ///
    /// Spelled out rather than built from the constants above, the same way
    /// [`HALFKA2304`](NetDims::HALFKA2304) is, so that the value is the same
    /// whichever shape the crate was compiled for.
    ///
    /// Two things differ from every SFNN shape and both are visible here: one
    /// dense stack instead of nine, and `fc_0_padded_input` at twice
    /// `hidden_size` because the perspectives are concatenated rather than
    /// multiplied together. The layout these produce consumes a real
    /// `nn.bin` — 893,917 bytes — to the byte.
    pub const KP256: NetDims = NetDims {
        hidden_size: 256,
        num_features: 1_710,
        layer_stacks: 1,
        fc_0_output: 32,
        fc_0_padded_input: 512,
        fc_1_output: 32,
        fc_1_padded_input: 32,
        fc_2_output: 1,
        fc_2_padded_input: 32,
        threat_rows: 0,
    };

    /// `NNUE_halfkp_256x2_32_32` — `HalfKP<Side::kFriend>` at 256.
    ///
    /// [`KP256`](NetDims::KP256) with a wider transformer and nothing else
    /// changed. 125,388 rows, which is one short of what Manaka trains: see
    /// [`NUM_FEATURES`]. Checked against `halfkp256/hao/nn.bin` at 64,217,066
    /// bytes.
    pub const HALFKP256: NetDims = NetDims {
        hidden_size: 256,
        num_features: 125_388,
        layer_stacks: 1,
        fc_0_output: 32,
        fc_0_padded_input: 512,
        fc_1_output: 32,
        fc_1_padded_input: 32,
        fc_2_output: 1,
        fc_2_padded_input: 32,
        threat_rows: 0,
    };

    /// `NNUE_halfkp_128x2_32_32` — [`HALFKP256`](NetDims::HALFKP256) at half the
    /// transformer width, so fc_0 reads 256 and nothing else changes.
    ///
    /// Checked against `halfkp128/kiouai/nn.bin` at 32,109,309 bytes: the
    /// transformer's 125,388 rows and 128 biases, then 9,508 bytes of dense
    /// layers behind the two hashes.
    pub const HALFKP128: NetDims = NetDims {
        hidden_size: 128,
        num_features: 125_388,
        layer_stacks: 1,
        fc_0_output: 32,
        fc_0_padded_input: 256,
        fc_1_output: 32,
        fc_1_padded_input: 32,
        fc_2_output: 1,
        fc_2_padded_input: 32,
        threat_rows: 0,
    };

    /// `NNUE_halfkp_768x2_16_64` — the AobaNNUE shape.
    ///
    /// Two things move against the 256 shape besides the width. fc_0 has sixteen
    /// outputs, not thirty-two, so fc_1 reads sixteen bytes of a row that is
    /// still padded to thirty-two. And fc_1 has sixty-four outputs, so fc_2 reads
    /// sixty-four. Checked against `halfkp768/aoba/nn.bin` at 192,624,720
    /// bytes: 27,012 bytes of dense layers behind the two hashes. The file's
    /// architecture string still says `256x2`; its hashes and its size say 768.
    pub const HALFKP768: NetDims = NetDims {
        hidden_size: 768,
        num_features: 125_388,
        layer_stacks: 1,
        fc_0_output: 16,
        fc_0_padded_input: 1_536,
        fc_1_output: 64,
        fc_1_padded_input: 32,
        fc_2_output: 1,
        fc_2_padded_input: 64,
        threat_rows: 0,
    };
}

#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
/// The arena [`Section`]s of one layer stack's six FC arrays.
#[derive(Clone, Copy, Debug)]
struct StackSections {
    fc_0_biases: Section<i32>,
    fc_0_weights: Section<i8>,
    fc_1_biases: Section<i32>,
    fc_1_weights: Section<i8>,
    fc_2_biases: Section<i32>,
    fc_2_weights: Section<i8>,
}

#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
/// The full arena layout of one network. Recorded once, so that a NUMA replica
/// can be rebuilt from the same sections without re-deriving anything.
#[derive(Clone, Debug)]
struct NetLayout {
    ft_biases: Section<i16>,
    ft_weights: Section<i16>,
    /// The int8 threat block, `threat_rows * hidden_size`, in file-row order.
    #[cfg(feature = "sfnn_threat")]
    threat_weights: Section<i8>,
    /// Rijin's threat block, `threat_rows * THREAT_WIDTH`: of each row only the lanes it is
    /// read at, as bytes. See `crate::threat_txd`.
    #[cfg(feature = "sfnn_txd")]
    threat_weights: Section<i8>,
    stacks: Vec<StackSections>,
    total_bytes: usize,
}

#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
impl NetLayout {
    /// Pack every parameter array into one 64-byte-aligned layout, in file order
    /// (ft_biases, ft_weights, then each stack's fc arrays).
    fn compute(dims: &NetDims) -> Self {
        let mut l = ArenaLayout::new();
        let ft_biases = l.reserve::<i16>(dims.hidden_size);
        let ft_weights = l.reserve::<i16>(dims.hidden_size * dims.num_features);
        #[cfg(feature = "sfnn_threat")]
        let threat_weights = l.reserve::<i8>(dims.hidden_size * dims.threat_rows);
        #[cfg(feature = "sfnn_txd")]
        let threat_weights = l.reserve::<i8>(crate::threat_txd::THREAT_WIDTH * dims.threat_rows);
        let mut stacks = Vec::with_capacity(dims.layer_stacks);
        for _ in 0..dims.layer_stacks {
            stacks.push(StackSections {
                fc_0_biases: l.reserve::<i32>(dims.fc_0_output),
                fc_0_weights: l.reserve::<i8>(dims.fc_0_output * dims.fc_0_padded_input),
                fc_1_biases: l.reserve::<i32>(dims.fc_1_output),
                fc_1_weights: l.reserve::<i8>(dims.fc_1_output * dims.fc_1_padded_input),
                fc_2_biases: l.reserve::<i32>(dims.fc_2_output),
                fc_2_weights: l.reserve::<i8>(dims.fc_2_output * dims.fc_2_padded_input),
            });
        }
        Self {
            ft_biases,
            ft_weights,
            #[cfg(any(feature = "sfnn_threat", feature = "sfnn_txd"))]
            threat_weights,
            stacks,
            total_bytes: l.total_bytes(),
        }
    }
}

#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
/// One layer stack's parameter arrays, each a 64-byte-aligned view into the
/// network's single arena.
///
/// The arrays are read through the accessors ([`fc_0_weights`] and the five
/// like it) and written only by [`NnueNetworkBuilder`], before
/// [`build`](NnueNetworkBuilder::build). That is a safety property, not just
/// tidiness: the standard shapes' AVX2 kernels load by pointer and trust the
/// layer sizes, and fc_0's `i16` accumulation trusts a property of its weights,
/// both proven once when the stack is built and kept in `fc_kernels`. A field
/// that code outside the crate could overwrite -- by writing through the
/// view's `DerefMut`, or by replacing it with a shorter one -- would leave
/// that proof describing arrays that are no longer there.
///
/// Outside the crate the fields cannot be written, borrowed mutably or
/// replaced (`E0616`, private field):
///
/// ```compile_fail,E0616
/// fn overwrite(net: &mut attic_eval::NnueNetwork) {
///     net.stacks[0].fc_0_weights.fill(127);
/// }
/// ```
///
/// ```compile_fail,E0616
/// fn replace(net: &mut attic_eval::NnueNetwork) {
///     let _slot = &mut net.stacks[0].fc_1_weights;
/// }
/// ```
///
/// [`fc_0_weights`]: NetworkStack::fc_0_weights
#[derive(Debug)]
pub struct NetworkStack {
    pub(crate) fc_0_biases: ArenaSlice<i32>,
    pub(crate) fc_0_weights: ArenaSlice<i8>,
    /// Column-major `[in_chunk_4][out_dim][4]` transpose of `fc_0_weights` for
    /// sparse-input AVX2/VNNI `fc_0` (`find_nnz` skips ~70-80% zero 4-byte
    /// chunks after EWM / ClippedReLU).
    pub(crate) fc_0_weights_col: Box<[i8]>,
    /// `fc_0_weights` widened to `i16` and laid out `[input pair][output][2]`, for the standard
    /// shapes' WASM SIMD128 fc_0, which reads the clamped accumulator as `i16` pairs
    /// ([`crate::simd::wasm_post_ft::affine_u7_pairs`]). Empty on every other build and
    /// whenever the dimensions do not fit that kernel.
    #[cfg(all(
        feature = "nnue_standard",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    pub(crate) fc_0_weights_pairs: Box<[i16]>,
    pub(crate) fc_1_biases: ArenaSlice<i32>,
    pub(crate) fc_1_weights: ArenaSlice<i8>,
    pub(crate) fc_2_biases: ArenaSlice<i32>,
    pub(crate) fc_2_weights: ArenaSlice<i8>,
    /// Which kernels the dense chain may use on this stack, decided once when
    /// the network is built. See [`FcKernels`].
    ///
    /// A cache of properties of the arrays, so it is only valid while they are
    /// unchanged. Nothing outside this crate can replace or write them (the
    /// fields above are `pub(crate)`, and no code in the crate writes them
    /// after `NnueNetworkBuilder::build`, the one place this is computed), and
    /// a stack is only ever made by `NetworkStack::from_sections`, which
    /// computes this alongside. The AVX2 kernels re-check what they rely on in
    /// debug builds.
    pub(crate) fc_kernels: FcKernels,
}

#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
impl NetworkStack {
    /// fc_0's bias vector.
    #[inline]
    pub fn fc_0_biases(&self) -> &[i32] {
        &self.fc_0_biases
    }

    /// fc_0's weights, row-major `[output][padded input]`.
    #[inline]
    pub fn fc_0_weights(&self) -> &[i8] {
        &self.fc_0_weights
    }

    /// fc_1's bias vector.
    #[inline]
    pub fn fc_1_biases(&self) -> &[i32] {
        &self.fc_1_biases
    }

    /// fc_1's weights, row-major `[output][padded input]`.
    #[inline]
    pub fn fc_1_weights(&self) -> &[i8] {
        &self.fc_1_weights
    }

    /// fc_2's bias vector.
    #[inline]
    pub fn fc_2_biases(&self) -> &[i32] {
        &self.fc_2_biases
    }

    /// fc_2's weights, row-major `[output][padded input]`.
    #[inline]
    pub fn fc_2_weights(&self) -> &[i8] {
        &self.fc_2_weights
    }
}

/// Which kernels the standard shapes' dense chain (`network::per_layer_flow`)
/// may run on a [`NetworkStack`].
///
/// The AVX2 kernels load by pointer and trust the layer sizes, so the sizes are
/// proven once at build time instead of on every evaluation.
#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FcKernels {
    /// An array of the stack is not the size this build's shape needs (only a
    /// hand-built network with other dimensions can be). Nothing may evaluate
    /// with it.
    Mismatched,
    /// The sizes are right: the AVX2 kernels apply, with fc_0 widening every
    /// `maddubs` result to `i32` before adding.
    Plain,
    /// As [`Plain`](FcKernels::Plain), and fc_0's weights also pass
    /// `scalar_post_ft::pair_sums_fit_i16`, so fc_0 may add eight `maddubs`
    /// results in `i16` before widening.
    WideFc0,
}

#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
impl NetworkStack {
    /// Build the six views for stack `sections` against `arena`.
    fn from_sections(arena: &LargePageArena, sections: &StackSections) -> Self {
        let fc_0_biases = arena.view(sections.fc_0_biases);
        let fc_0_weights = arena.view(sections.fc_0_weights);
        let fc_1_biases = arena.view(sections.fc_1_biases);
        let fc_1_weights = arena.view(sections.fc_1_weights);
        let fc_2_biases = arena.view(sections.fc_2_biases);
        let fc_2_weights = arena.view(sections.fc_2_weights);
        let fc_kernels = {
            let sizes_match = fc_0_biases.len() == FC_0_OUTPUT_DIMS
                && fc_0_weights.len() == FC_0_OUTPUT_DIMS * FC_0_PADDED_INPUT_DIMS
                && fc_1_biases.len() == FC_1_OUTPUT_DIMS
                && fc_1_weights.len() == FC_1_OUTPUT_DIMS * FC_1_PADDED_INPUT_DIMS
                && fc_2_biases.len() == FC_2_OUTPUT_DIMS
                && fc_2_weights.len() == FC_2_OUTPUT_DIMS * FC_2_PADDED_INPUT_DIMS;
            if !sizes_match {
                FcKernels::Mismatched
            } else if crate::simd::scalar_post_ft::pair_sums_fit_i16(
                &fc_0_weights,
                FC_0_OUTPUT_DIMS,
                FC_0_INPUT_DIMS,
                FC_0_PADDED_INPUT_DIMS,
            ) {
                FcKernels::WideFc0
            } else {
                FcKernels::Plain
            }
        };
        let fc_0_weights_col = if fc_kernels != FcKernels::Mismatched
            && FC_0_INPUT_DIMS.is_multiple_of(32)
            && FC_0_INPUT_DIMS <= 4096
            && FC_0_OUTPUT_DIMS.is_multiple_of(8)
            && FC_0_OUTPUT_DIMS <= 64
        {
            let chunks = FC_0_INPUT_DIMS / 4;
            let mut col = vec![0i8; chunks * FC_0_OUTPUT_DIMS * 4];
            for c in 0..chunks {
                for o in 0..FC_0_OUTPUT_DIMS {
                    let src = o * FC_0_PADDED_INPUT_DIMS + c * 4;
                    let dst = (c * FC_0_OUTPUT_DIMS + o) * 4;
                    col[dst..dst + 4].copy_from_slice(&fc_0_weights[src..src + 4]);
                }
            }
            col.into_boxed_slice()
        } else {
            Box::new([])
        };
        #[cfg(all(
            feature = "nnue_standard",
            target_arch = "wasm32",
            target_feature = "simd128"
        ))]
        let fc_0_weights_pairs = if fc_kernels != FcKernels::Mismatched
            && FC_0_INPUT_DIMS.is_multiple_of(16)
            && FC_0_INPUT_DIMS <= 2048
            && FC_0_OUTPUT_DIMS.is_multiple_of(4)
        {
            let pairs = FC_0_INPUT_DIMS / 2;
            let mut packed = vec![0i16; pairs * FC_0_OUTPUT_DIMS * 2];
            for p in 0..pairs {
                for o in 0..FC_0_OUTPUT_DIMS {
                    for k in 0..2 {
                        packed[(p * FC_0_OUTPUT_DIMS + o) * 2 + k] =
                            i16::from(fc_0_weights[o * FC_0_PADDED_INPUT_DIMS + p * 2 + k]);
                    }
                }
            }
            packed.into_boxed_slice()
        } else {
            Box::new([])
        };
        Self {
            fc_0_biases,
            fc_0_weights,
            fc_0_weights_col,
            #[cfg(all(
                feature = "nnue_standard",
                target_arch = "wasm32",
                target_feature = "simd128"
            ))]
            fc_0_weights_pairs,
            fc_1_biases,
            fc_1_weights,
            fc_2_biases,
            fc_2_weights,
            fc_kernels,
        }
    }
}

#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
/// A loaded SFNN network.
///
/// Every parameter array — `ft_biases`, the ~215 MiB `ft_weights`, and all nine
/// stacks' FC weights and biases — lives in **one** large-page allocation, as
/// the reference's long-lived network copy does. The loader decodes the file
/// straight into this allocation, so there is no intermediate network buffer;
/// the reference reads into an ordinary aligned temporary instead, keeping
/// short-lived allocations off large pages. The public parameter fields are
/// 64-byte-aligned views into it, meeting what the AVX-512 kernels require.
#[derive(Debug)]
pub struct NnueNetwork {
    pub header: NetHeader,
    /// The single backing allocation, never mutated after build except by
    /// [`Self::reorder_ft_lanes`], which consumes the network and drops every view first.
    arena: LargePageArena,
    /// The section table, replayed to rebuild views for a replica.
    layout: NetLayout,
    pub ft_biases: ArenaSlice<i16>,
    pub ft_weights: ArenaSlice<i16>,
    /// The threat block: `THREAT_ROWS` rows of `HIDDEN_SIZE` signed bytes, in the order of
    /// the file's rows (which is the order `crate::threat` numbers them in).
    #[cfg(feature = "sfnn_threat")]
    pub threat_weights: ArenaSlice<i8>,
    /// Rijin's threat block: `THREAT_ROWS` rows of `crate::threat_txd::THREAT_WIDTH` signed
    /// bytes, the weights as the file holds them (before the transformer's doubling).
    #[cfg(feature = "sfnn_txd")]
    pub threat_weights: ArenaSlice<i8>,
    pub stacks: Vec<NetworkStack>,
    pub sha256: [u8; 32],
}

#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
impl NnueNetwork {
    /// The same network with its transformer lanes renumbered: new lane pair `j` (lanes `j`
    /// and `j + HIDDEN_SIZE / 2` of each half) is old pair `order[j]`, and each stack's fc_0
    /// input columns follow, for both perspectives' halves of its input. The accumulator, the
    /// element-wise multiply and fc_0 see the same numbers in another order, and fc_0 sums in
    /// wrapping `i32`, so every evaluation is unchanged bit for bit. See [`crate::lane_order`].
    ///
    /// Under Rijin's shape the threat rows' columns follow as well; their pairs
    /// (`0..HALF_WIDTH`) must stay among themselves, as the kernel adds threats to those
    /// alone.
    ///
    /// # Panics
    /// Panics unless `order` is a permutation of `0..HIDDEN_SIZE / 2` (that, under Rijin's
    /// shape, maps the threat pairs onto themselves).
    #[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
    pub(crate) fn reorder_ft_lanes(self, order: &[usize]) -> Self {
        const HALF: usize = HIDDEN_SIZE / 2;
        assert_eq!(order.len(), HALF);
        let mut seen = [false; HALF];
        for &j in order {
            assert!(!std::mem::replace(&mut seen[j], true), "not a permutation");
        }
        #[cfg(feature = "sfnn_txd")]
        {
            use crate::threat_txd::HALF_WIDTH;
            assert!(
                order[..HALF_WIDTH].iter().all(|&j| j < HALF_WIDTH),
                "a threat pair moved out of the threat lanes"
            );
        }
        // Old lane of new lane `j` within a half.
        let lane = |j: usize| {
            if j < HALF {
                order[j]
            } else {
                HALF + order[j - HALF]
            }
        };

        // Every view into the arena is dropped here, before the first `slice_mut`: a live
        // `ArenaSlice` overlapping a mutable slice would break `LargePageArena::view`'s
        // contract. `from_arena` carves fresh ones at the end.
        let NnueNetwork {
            header,
            mut arena,
            layout,
            sha256,
            ft_biases,
            ft_weights,
            #[cfg(feature = "sfnn_txd")]
            threat_weights,
            stacks,
        } = self;
        #[cfg(feature = "sfnn_txd")]
        drop((ft_biases, ft_weights, threat_weights, stacks));
        #[cfg(not(feature = "sfnn_txd"))]
        drop((ft_biases, ft_weights, stacks));
        let mut tmp = vec![0i16; HIDDEN_SIZE];
        let mut permute = |row: &mut [i16]| {
            tmp.copy_from_slice(row);
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = tmp[lane(j)];
            }
        };
        permute(arena.slice_mut(layout.ft_biases));
        arena
            .slice_mut(layout.ft_weights)
            .as_chunks_mut::<HIDDEN_SIZE>()
            .0
            .iter_mut()
            .for_each(|row| permute(row));
        // A threat row keeps lanes `0..HALF_WIDTH` of each half, as the `THREAT_WIDTH` bytes
        // `[first half's | second half's]`, which an AVX2 build has stored with the 8-byte
        // swap of `permute_threat_weights_avx2` (its own inverse) applied.
        #[cfg(feature = "sfnn_txd")]
        {
            use crate::threat_txd::{HALF_WIDTH, THREAT_WIDTH};
            let threat = arena.slice_mut(layout.threat_weights);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            crate::simd::avx2_post_ft::permute_threat_weights_avx2(threat);
            let mut tmp = [0i8; THREAT_WIDTH];
            for row in threat.as_chunks_mut::<THREAT_WIDTH>().0 {
                tmp.copy_from_slice(row);
                for (j, &old) in order[..HALF_WIDTH].iter().enumerate() {
                    row[j] = tmp[old];
                    row[HALF_WIDTH + j] = tmp[HALF_WIDTH + old];
                }
            }
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            crate::simd::avx2_post_ft::permute_threat_weights_avx2(threat);
        }
        // fc_0 reads `[stm half | other half]`, each `FC_0_INPUT_DIMS / 2` bytes, byte `j` of a
        // half being lane pair `j`.
        const _: () = assert!(FC_0_INPUT_DIMS == HIDDEN_SIZE);
        let mut tmp = vec![0i8; FC_0_PADDED_INPUT_DIMS];
        for stack in &layout.stacks {
            for row in arena
                .slice_mut(stack.fc_0_weights)
                .as_chunks_mut::<FC_0_PADDED_INPUT_DIMS>()
                .0
            {
                tmp.copy_from_slice(row);
                for (i, slot) in row[..FC_0_INPUT_DIMS].iter_mut().enumerate() {
                    *slot = tmp[lane(i)];
                }
            }
        }
        Self::from_arena(header, arena, layout, sha256)
    }

    /// Assemble a network from a filled `arena` and its `layout`, copying no
    /// data.
    fn from_arena(
        header: NetHeader,
        arena: LargePageArena,
        layout: NetLayout,
        sha256: [u8; 32],
    ) -> Self {
        let ft_biases = arena.view(layout.ft_biases);
        let ft_weights = arena.view(layout.ft_weights);
        #[cfg(any(feature = "sfnn_threat", feature = "sfnn_txd"))]
        let threat_weights = arena.view(layout.threat_weights);
        let stacks = layout
            .stacks
            .iter()
            .map(|s| NetworkStack::from_sections(&arena, s))
            .collect();
        Self {
            header,
            arena,
            layout,
            ft_biases,
            ft_weights,
            #[cfg(any(feature = "sfnn_threat", feature = "sfnn_txd"))]
            threat_weights,
            stacks,
            sha256,
        }
    }

    /// A byte-identical deep copy of the whole network in a freshly allocated
    /// arena, so the two instances evaluate any position to the same score.
    ///
    /// The copy runs on the calling thread, so performing it inside a
    /// NUMA-node-bound one first-touches every page on that node — the
    /// in-process analogue of the reference's
    /// `LazyNumaReplicatedSystemWide<Networks>`, minus its POSIX shared-memory
    /// layer.
    pub fn replicate(&self) -> Self {
        let arena = self.arena.clone_backing();
        Self::from_arena(self.header.clone(), arena, self.layout.clone(), self.sha256)
    }

    /// The number of large-page allocations backing this network, always 1, and
    /// the reserved byte size.
    pub fn allocation_disclosure(&self) -> (usize, usize) {
        (1, self.arena.reserved_bytes())
    }
}

#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
/// In-place builder for a [`NnueNetwork`]: allocate the arena up front, fill
/// each parameter array through a mutable view, then [`build`](Self::build).
/// Filling in place avoids a large temporary for the ~215 MiB `ft_weights`.
pub struct NnueNetworkBuilder {
    header: NetHeader,
    sha256: [u8; 32],
    arena: LargePageArena,
    layout: NetLayout,
}

#[cfg(not(any(
    feature = "sym",
    feature = "hce",
    feature = "p2nnue",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
)))]
impl NnueNetworkBuilder {
    /// A zeroed builder for the shipped SFNN-1536 dimensions.
    pub fn new(header: NetHeader, sha256: [u8; 32]) -> Self {
        Self::with_dims(header, sha256, &NetDims::STANDARD)
    }

    /// A zeroed builder for arbitrary `dims`.
    pub fn with_dims(header: NetHeader, sha256: [u8; 32], dims: &NetDims) -> Self {
        let layout = NetLayout::compute(dims);
        let arena = LargePageArena::with_capacity(layout.total_bytes);
        Self {
            header,
            sha256,
            arena,
            layout,
        }
    }

    /// Mutable view of `ft_biases` (`hidden_size` i16).
    pub fn ft_biases_mut(&mut self) -> &mut [i16] {
        self.arena.slice_mut(self.layout.ft_biases)
    }

    /// Mutable view of `ft_weights` (`hidden_size * num_features` i16).
    pub fn ft_weights_mut(&mut self) -> &mut [i16] {
        self.arena.slice_mut(self.layout.ft_weights)
    }

    /// Mutable view of the threat block (`threat_rows * hidden_size` i8).
    #[cfg(any(feature = "sfnn_threat", feature = "sfnn_txd"))]
    pub fn threat_weights_mut(&mut self) -> &mut [i8] {
        self.arena.slice_mut(self.layout.threat_weights)
    }

    /// Mutable view of stack `i`'s `fc_0_biases`.
    pub fn fc_0_biases_mut(&mut self, i: usize) -> &mut [i32] {
        self.arena.slice_mut(self.layout.stacks[i].fc_0_biases)
    }
    /// Mutable view of stack `i`'s `fc_0_weights`.
    pub fn fc_0_weights_mut(&mut self, i: usize) -> &mut [i8] {
        self.arena.slice_mut(self.layout.stacks[i].fc_0_weights)
    }
    /// Mutable view of stack `i`'s `fc_1_biases`.
    pub fn fc_1_biases_mut(&mut self, i: usize) -> &mut [i32] {
        self.arena.slice_mut(self.layout.stacks[i].fc_1_biases)
    }
    /// Mutable view of stack `i`'s `fc_1_weights`.
    pub fn fc_1_weights_mut(&mut self, i: usize) -> &mut [i8] {
        self.arena.slice_mut(self.layout.stacks[i].fc_1_weights)
    }
    /// Mutable view of stack `i`'s `fc_2_biases`.
    pub fn fc_2_biases_mut(&mut self, i: usize) -> &mut [i32] {
        self.arena.slice_mut(self.layout.stacks[i].fc_2_biases)
    }
    /// Mutable view of stack `i`'s `fc_2_weights`.
    pub fn fc_2_weights_mut(&mut self, i: usize) -> &mut [i8] {
        self.arena.slice_mut(self.layout.stacks[i].fc_2_weights)
    }

    /// Number of layer stacks the layout carries.
    pub fn layer_stacks(&self) -> usize {
        self.layout.stacks.len()
    }

    /// Consume the filled arena and produce the network, copying nothing.
    pub fn build(self) -> NnueNetwork {
        NnueNetwork::from_arena(self.header, self.arena, self.layout, self.sha256)
    }
}

/// Errors returned by the network-file loader, which never panics on malformed
/// input.
#[derive(Debug)]
pub enum NnueError {
    Io {
        path: String,
        source: std::io::Error,
    },
    SizeMismatch {
        expected: usize,
        got: usize,
    },
    InvalidFormat {
        reason: String,
    },
    NotLoaded,
}

impl fmt::Display for NnueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NnueError::Io { path, source } => {
                write!(f, "failed to open NNUE file {path}: {source}")
            }
            NnueError::SizeMismatch { expected, got } => write!(
                f,
                "NNUE file has unexpected size: expected {expected} bytes, got {got}"
            ),
            NnueError::InvalidFormat { reason } => {
                write!(f, "NNUE file is malformed: {reason}")
            }
            NnueError::NotLoaded => write!(
                f,
                "no NNUE network loaded; point the EvalDir USI option at a directory containing nn.bin"
            ),
        }
    }
}

impl std::error::Error for NnueError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            NnueError::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

#[cfg(all(
    test,
    not(any(
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    ))
))]
mod tests {
    use super::*;
    use std::mem::size_of;

    /// A small but multi-stack synthetic net: two stacks and a tiny feature
    /// transformer, at standard FC shapes.
    fn small_net() -> NnueNetwork {
        let dims = NetDims {
            layer_stacks: 2,
            num_features: 3,
            ..NetDims::STANDARD
        };
        let header = NetHeader {
            version: 0,
            hash: 0,
            arch_id: "layout-test".to_string(),
        };
        NnueNetworkBuilder::with_dims(header, [0u8; 32], &dims).build()
    }

    /// Every parameter sub-array's `(start_addr, byte_len)`.
    fn sub_arrays(net: &NnueNetwork) -> Vec<(usize, usize)> {
        let mut v = vec![
            (net.ft_biases.as_ptr() as usize, net.ft_biases.len() * 2),
            (net.ft_weights.as_ptr() as usize, net.ft_weights.len() * 2),
        ];
        for s in &net.stacks {
            v.push((s.fc_0_biases.as_ptr() as usize, s.fc_0_biases.len() * 4));
            v.push((s.fc_0_weights.as_ptr() as usize, s.fc_0_weights.len()));
            v.push((s.fc_1_biases.as_ptr() as usize, s.fc_1_biases.len() * 4));
            v.push((s.fc_1_weights.as_ptr() as usize, s.fc_1_weights.len()));
            v.push((s.fc_2_biases.as_ptr() as usize, s.fc_2_biases.len() * 4));
            v.push((s.fc_2_weights.as_ptr() as usize, s.fc_2_weights.len()));
        }
        v
    }

    #[test]
    fn every_sub_array_is_64_byte_aligned() {
        let net = small_net();
        for (addr, _) in sub_arrays(&net) {
            assert_eq!(addr % 64, 0, "sub-array at {addr:#x} is not 64-aligned");
        }
    }

    #[test]
    fn sub_arrays_are_disjoint_and_inside_one_arena() {
        let net = small_net();
        let mut spans = sub_arrays(&net);
        spans.sort_by_key(|&(addr, _)| addr);
        for w in spans.windows(2) {
            let (start_a, len_a) = w[0];
            let (start_b, _) = w[1];
            assert!(
                start_b >= start_a + len_a,
                "sub-arrays overlap: [{start_a:#x}, +{len_a}) then {start_b:#x}",
            );
        }
        let (first, _) = *spans.first().unwrap();
        let (last, last_len) = *spans.last().unwrap();
        let (allocs, reserved) = net.allocation_disclosure();
        assert_eq!(allocs, 1, "exactly one large-page allocation per net");
        assert!(
            (last + last_len) - first <= reserved,
            "sub-array span exceeds the reserved arena",
        );
    }

    #[test]
    fn builder_fills_are_visible_through_the_views() {
        let dims = NetDims {
            layer_stacks: 2,
            num_features: 3,
            ..NetDims::STANDARD
        };
        let mut b = NnueNetworkBuilder::with_dims(
            NetHeader {
                version: 1,
                hash: 2,
                arch_id: "fill".to_string(),
            },
            [7u8; 32],
            &dims,
        );
        b.ft_biases_mut()[0] = -321;
        b.ft_weights_mut()[dims.hidden_size] = 99; // second feature column, lane 0
        b.fc_0_biases_mut(1)[3] = 77;
        b.fc_2_weights_mut(0)[1] = -5;
        let net = b.build();
        assert_eq!(net.ft_biases[0], -321);
        assert_eq!(net.ft_weights[dims.hidden_size], 99);
        assert_eq!(net.stacks[1].fc_0_biases[3], 77);
        assert_eq!(net.stacks[0].fc_2_weights[1], -5);
        assert_eq!(net.header.version, 1);
        assert_eq!(net.sha256, [7u8; 32]);
    }

    #[test]
    fn replicate_is_byte_equal_and_allocation_distinct() {
        let dims = NetDims {
            layer_stacks: 2,
            num_features: 3,
            ..NetDims::STANDARD
        };
        let mut b = NnueNetworkBuilder::with_dims(
            NetHeader {
                version: 0,
                hash: 0,
                arch_id: "rep".to_string(),
            },
            [0xCD; 32],
            &dims,
        );
        for (i, s) in b.ft_weights_mut().iter_mut().enumerate() {
            *s = (i as i16) % 61 - 30;
        }
        b.fc_1_weights_mut(1)[7] = 42;
        let net = b.build();
        let copy = net.replicate();

        assert_eq!(&*copy.ft_biases, &*net.ft_biases);
        assert_eq!(&*copy.ft_weights, &*net.ft_weights);
        for (a, b) in copy.stacks.iter().zip(net.stacks.iter()) {
            assert_eq!(&*a.fc_0_weights, &*b.fc_0_weights);
            assert_eq!(&*a.fc_1_weights, &*b.fc_1_weights);
            assert_eq!(&*a.fc_2_biases, &*b.fc_2_biases);
        }
        assert_ne!(copy.ft_weights.as_ptr(), net.ft_weights.as_ptr());
        assert_ne!(
            copy.stacks[1].fc_1_weights.as_ptr(),
            net.stacks[1].fc_1_weights.as_ptr(),
        );
        assert_eq!(net.allocation_disclosure().0, 1);
        assert_eq!(copy.allocation_disclosure().0, 1);
        // The arrays must be non-trivial and the type sizes as assumed.
        assert_eq!(size_of::<i16>(), 2);
    }

    /// The transformed width, per shape. Every arm is asserted so the feature
    /// cannot silently select the wrong one.
    #[test]
    fn hidden_size_matches_shape() {
        #[cfg(feature = "sfnn_halfkahm2_1536_15_32_k3k3")]
        assert_eq!(HIDDEN_SIZE, 1536);
        #[cfg(any(
            feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs",
            feature = "sfnn_halfkahm2_1024_15_64_progress8ek",
            feature = "sfnn_halfkahm2_threat_1024_15_64_8gp"
        ))]
        assert_eq!(HIDDEN_SIZE, 1024);
        #[cfg(feature = "sfnn_halfkahm2_2304_15_64_progress8ek")]
        assert_eq!(HIDDEN_SIZE, 2304);
        #[cfg(any(feature = "nnue_kp_256x2_32_32", feature = "nnue_halfkp_256x2_32_32"))]
        assert_eq!(HIDDEN_SIZE, 256);
        #[cfg(any(feature = "nnue_kp_128x2_32_32", feature = "nnue_halfkp_128x2_32_32"))]
        assert_eq!(HIDDEN_SIZE, 128);
        #[cfg(feature = "nnue_halfkp_768x2_16_64")]
        assert_eq!(HIDDEN_SIZE, 768);
    }

    /// The feature space, per shape. `HalfKA_hm2` crosses every piece with the
    /// canonicalized king square; KP appends one king plane to BonaPiece's
    /// 1548 and crosses nothing; HalfKP crosses with all 81 king squares.
    #[test]
    fn num_features_matches_shape() {
        #[cfg(all(feature = "sfnn", not(feature = "sfnn_ka2")))]
        assert_eq!(NUM_FEATURES, 5 * 9 * 1629);
        #[cfg(feature = "sfnn_ka2")]
        assert_eq!(NUM_FEATURES, 1791);
        #[cfg(feature = "nnue_kp")]
        assert_eq!(NUM_FEATURES, 1_710);
        #[cfg(feature = "nnue_halfkp")]
        assert_eq!(NUM_FEATURES, 125_388);
    }

    /// Bucketing is an SFNN thing. YaneuraOu's standard shapes have one dense
    /// stack and pick nothing at run time.
    #[test]
    fn layer_stacks_matches_shape() {
        #[cfg(all(
            feature = "sfnn",
            not(any(feature = "sfnn_threat", feature = "sfnn_ka2"))
        ))]
        assert_eq!(
            LAYER_STACKS,
            if cfg!(all(feature = "yo10", feature = "sfnn_progress")) {
                8
            } else {
                9
            }
        );
        #[cfg(any(feature = "sfnn_threat", feature = "sfnn_ka2"))]
        assert_eq!(LAYER_STACKS, 8);
        #[cfg(feature = "nnue_standard")]
        assert_eq!(LAYER_STACKS, 1);
    }

    /// L1 takes the transformer's output. SFNN multiplies the two perspectives
    /// element-wise, so its input is one width; the standard shapes concatenate
    /// them, so theirs is two. SFNN's extra output is the shortcut.
    #[test]
    fn fc_0_shapes_match_spec() {
        assert_eq!(FC_0_PADDED_INPUT_DIMS, FC_0_INPUT_DIMS);
        #[cfg(feature = "sfnn")]
        {
            assert_eq!(
                FC_0_OUTPUT_DIMS,
                if cfg!(feature = "sfnn_ka2") { 8 } else { 16 }
            );
            assert_eq!(FC_0_INPUT_DIMS, HIDDEN_SIZE);
        }
        #[cfg(feature = "nnue_standard")]
        {
            #[cfg(not(feature = "nnue_halfkp_768x2_16_64"))]
            assert_eq!(FC_0_OUTPUT_DIMS, 32);
            #[cfg(feature = "nnue_halfkp_768x2_16_64")]
            assert_eq!(FC_0_OUTPUT_DIMS, 16);
            assert_eq!(FC_0_INPUT_DIMS, 2 * HIDDEN_SIZE);
        }
    }

    /// L2's input is L1's 15 outputs per perspective, padded to 32, in both
    /// SFNN shapes; only its *output* width moves. The standard shapes carry
    /// L1's outputs straight across: 32 of them, or 16 in the 768 shape, whose
    /// row is still padded to 32.
    #[test]
    fn fc_1_shapes_match_spec() {
        assert_eq!(FC_1_OUTPUT_DIMS, HIDDEN2_DIMS);
        assert_eq!(FC_1_PADDED_INPUT_DIMS, 32);
        #[cfg(feature = "sfnn")]
        assert_eq!(
            FC_1_INPUT_DIMS,
            if cfg!(feature = "sfnn_ka2") { 16 } else { 30 }
        );
        #[cfg(all(feature = "nnue_standard", not(feature = "nnue_halfkp_768x2_16_64")))]
        assert_eq!(FC_1_INPUT_DIMS, 32);
        #[cfg(feature = "nnue_halfkp_768x2_16_64")]
        assert_eq!(FC_1_INPUT_DIMS, 16);

        #[cfg(not(any(
            feature = "sfnn_progress",
            feature = "sfnn_threat",
            feature = "nnue_halfkp_768x2_16_64"
        )))]
        assert_eq!(HIDDEN2_DIMS, 32);
        #[cfg(any(
            feature = "sfnn_progress",
            feature = "sfnn_threat",
            feature = "nnue_halfkp_768x2_16_64"
        ))]
        assert_eq!(HIDDEN2_DIMS, 64);
    }

    #[cfg(any(feature = "sfnn_progress", feature = "sfnn_threat"))]
    fn assert_same_dims(a: &NetDims, b: &NetDims) {
        assert_eq!(a.hidden_size, b.hidden_size, "hidden_size");
        assert_eq!(a.num_features, b.num_features, "num_features");
        assert_eq!(a.layer_stacks, b.layer_stacks, "layer_stacks");
        assert_eq!(a.fc_0_output, b.fc_0_output, "fc_0_output");
        assert_eq!(
            a.fc_0_padded_input, b.fc_0_padded_input,
            "fc_0_padded_input"
        );
        assert_eq!(a.fc_1_output, b.fc_1_output, "fc_1_output");
        assert_eq!(
            a.fc_1_padded_input, b.fc_1_padded_input,
            "fc_1_padded_input"
        );
        assert_eq!(a.fc_2_output, b.fc_2_output, "fc_2_output");
        assert_eq!(
            a.fc_2_padded_input, b.fc_2_padded_input,
            "fc_2_padded_input"
        );
        assert_eq!(a.threat_rows, b.threat_rows, "threat_rows");
    }

    /// The threat shape's constants and its spelled-out [`NetDims::SIRIUS_THREAT1024`] say
    /// the same thing, for the reason the progress shapes' do.
    #[cfg(feature = "sfnn_threat")]
    #[test]
    fn standard_dims_equal_the_named_dims_of_the_threat_shape() {
        assert_same_dims(&NetDims::STANDARD, &NetDims::SIRIUS_THREAT1024);
    }

    /// Sirius's stack is the 1024 stack, 18,824 bytes, and the file holds eight of them.
    #[cfg(feature = "sfnn_threat")]
    #[test]
    fn threat_dense_stacks_are_the_1024_ones() {
        assert_eq!(dense_stack_bytes(&NetDims::SIRIUS_THREAT1024), 18_824);
        assert_eq!(NetDims::SIRIUS_THREAT1024.layer_stacks, 8);
        assert_eq!(NetDims::SIRIUS_THREAT1024.threat_rows, 216_720 + 1_296);
    }

    /// The constants a progress build is compiled against and its spelled-out
    /// [`NetDims`] say the same thing. The kernels index with the first and the
    /// loader reads the file against the second, so a disagreement would be a
    /// network that loads and then evaluates garbage. It is also what lets the
    /// search load every progress shape through [`NetDims::STANDARD`] instead of
    /// naming its dims.
    #[cfg(feature = "sfnn_progress")]
    #[test]
    fn standard_dims_equal_the_named_dims_of_a_progress_shape() {
        #[cfg(any(
            feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs",
            feature = "sfnn_halfkahm2_1024_15_64_progress8ek"
        ))]
        assert_same_dims(&NetDims::STANDARD, &NetDims::HALFKA1024);
        #[cfg(feature = "sfnn_halfkahm2_2304_15_64_progress8ek")]
        assert_same_dims(&NetDims::STANDARD, &NetDims::HALFKA2304);
    }

    #[cfg(feature = "sfnn_ka2")]
    #[test]
    fn tuyoura_dimensions_match_the_distributed_layout() {
        let (width, stack_bytes) = if cfg!(feature = "sfnn_ka2_2048_8_64_progress8x") {
            (2048, 18_792)
        } else {
            (4096, 35_176)
        };
        let expected = NetDims {
            hidden_size: width,
            num_features: 1_791,
            layer_stacks: 8,
            fc_0_output: 8,
            fc_0_padded_input: width,
            fc_1_output: 64,
            fc_1_padded_input: 32,
            fc_2_output: 1,
            fc_2_padded_input: 64,
            threat_rows: 0,
        };
        assert_same_dims(&NetDims::STANDARD, &expected);
        assert_eq!(dense_stack_bytes(&NetDims::STANDARD), stack_bytes);
    }

    /// One layer stack as it sits in a plain file, hash word included: the
    /// biases are `i32`, the weights `i8`.
    #[cfg(any(feature = "sfnn_progress", feature = "sfnn_threat"))]
    fn dense_stack_bytes(d: &NetDims) -> usize {
        4 + 4 * d.fc_0_output
            + d.fc_0_output * d.fc_0_padded_input
            + 4 * d.fc_1_output
            + d.fc_1_output * d.fc_1_padded_input
            + 4 * d.fc_2_output
            + d.fc_2_output * d.fc_2_padded_input
    }

    /// The 1024 stack is 18,824 bytes — nine of them, 169,416, follow the
    /// transformer in `halfka1024/nn.bin` — and narrowing the transformer moves
    /// only fc_0's row length, so the 2304 stack is wider by exactly the 16 rows
    /// of (2304 - 1024) columns.
    #[cfg(feature = "sfnn_progress")]
    #[test]
    fn sfnn_progress_dense_stacks_have_the_reference_sizes() {
        assert_eq!(dense_stack_bytes(&NetDims::HALFKA1024), 18_824);
        assert_eq!(
            dense_stack_bytes(&NetDims::HALFKA2304) - dense_stack_bytes(&NetDims::HALFKA1024),
            16 * (2_304 - 1_024)
        );
    }

    #[test]
    fn fc_2_shapes_match_spec() {
        assert_eq!(FC_2_OUTPUT_DIMS, 1);
        assert_eq!(FC_2_INPUT_DIMS, HIDDEN2_DIMS);
        assert_eq!(FC_2_PADDED_INPUT_DIMS, HIDDEN2_DIMS);
    }

    #[test]
    fn not_loaded_has_human_readable_message() {
        let msg = format!("{}", NnueError::NotLoaded);
        assert!(!msg.is_empty());
        assert!(msg.contains("EvalDir"));
        assert!(msg.contains("nn.bin"));
    }

    #[test]
    fn invalid_format_carries_reason() {
        let msg = format!(
            "{}",
            NnueError::InvalidFormat {
                reason: "bad magic".to_string()
            }
        );
        assert!(msg.contains("bad magic"));
    }
}
