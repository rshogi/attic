//! The A-only evaluation (`aonly_1024_i8_progress8`).
//!
//! `EvalDir/nn.bin` is one `RSNNPKG` v1 container of the recipe `aonly1024_i8_progress8_v1`,
//! the format of `rsshogi-nnue-mini` (MIT), which this module is ported from. [`package`]
//! checks all of it, digests and numeric ranges included, before a weight is used.
//!
//! The network, per perspective: 1024 `i16` sums of `i8` rows and eight PSQT sums, one row
//! for every piece on the board and every copy in a hand (2,344 rows, see [`schema`]).
//! No row depends on a king's square, so no move ever rebuilds a perspective. The two
//! halves of each are clipped to `[0, 255]` and multiplied (`/ 512`), side to move first,
//! into 1024 bytes. An integer progress sum over a king-piece table picks one of eight
//! dense stacks (`1024 -> 32`, squared and linear activations, `64 -> 32`, the same again,
//! `128 -> 1` with a shortcut from the first layer), the PSQT difference is added, and the
//! result is divided by 16. The arithmetic is integer throughout, so every backend in
//! [`simd`] gives the same score.
//!
//! The search carries an [`Accumulator`] down the tree and brings it up to date only when a
//! node evaluates (see [`accumulator`]); [`evaluate`] rebuilds everything and is the oracle.

mod accumulator;
mod network;
mod package;
mod schema;
mod simd;

#[cfg(test)]
mod accumulator_tests;
#[cfg(test)]
mod network_tests;
#[cfg(test)]
mod schema_tests;

use std::io::Read;
use std::path::Path;

use attic_state::Position;

use crate::NnueError;

pub use accumulator::{Accumulator, FinnyCache, MoveDelta, PerspectiveDelta};
pub use network::AOnlyNetwork;

/// Lanes of one perspective's transformer, and bytes the first dense layer reads.
pub const WIDTH: usize = 1_024;
/// Dense stacks, and PSQT columns.
pub const BUCKETS: usize = 8;
/// Outputs of the first two dense layers.
pub const HIDDEN: usize = 32;
/// Inputs of the second dense layer: the first one's outputs, squared and linear.
pub const FC1_INPUTS: usize = 64;
/// Inputs of the last layer: the activations of both layers before it.
pub const FC2_INPUTS: usize = 128;
/// Transformer rows.
pub const BASE_INPUTS: usize = 2_344;
/// The most rows a position turns on.
pub const BASE_MAX_ACTIVE: usize = 40;
/// Rows of the king-piece progress table.
pub const PROGRESS_INPUTS: usize = 124_254;
/// The king square of a side that has none.
pub const KING_NONE: u8 = 81;
/// The fixed scale the reference divides by. The `FV_SCALE` option does not reach it, in
/// the reference or here.
pub const OUTPUT_SCALE: i32 = 16;
/// The score is clamped to this magnitude.
pub const SCORE_LIMIT: i32 = 31_753;

/// No package of this shape comes near this size; a longer file is refused unread.
const MAX_FILE_LEN: u64 = 32 << 20;

/// One transformer row as stored: widened when it is added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
pub(crate) struct CompactColumn(pub(crate) [i8; WIDTH]);

/// One perspective's transformer sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
pub(crate) struct Column(pub(crate) [i16; WIDTH]);

impl Column {
    pub(crate) const ZERO: Self = Self([0; WIDTH]);
}

/// Loads and checks the package at `path` (the driver passes `EvalDir/nn.bin`).
pub fn load_network(path: &Path) -> Result<AOnlyNetwork, NnueError> {
    let io = |source| NnueError::Io {
        path: path.display().to_string(),
        source,
    };
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .map_err(io)?
        .take(MAX_FILE_LEN + 1)
        .read_to_end(&mut bytes)
        .map_err(io)?;
    if bytes.len() as u64 > MAX_FILE_LEN {
        return Err(NnueError::InvalidFormat {
            reason: format!("the file is longer than an A-only package can be ({MAX_FILE_LEN})"),
        });
    }
    AOnlyNetwork::from_bytes(&bytes)
}

/// [`load_network`]. A package either passes every check or fails to load, so there is
/// never a warning.
pub fn load_network_with_warnings(path: &Path) -> Result<(AOnlyNetwork, Vec<String>), NnueError> {
    Ok((load_network(path)?, Vec::new()))
}

/// The static evaluation of `pos` from the side to move's point of view, rebuilt from the
/// position alone.
///
/// Zero for a position no game reaches: more than forty pieces, or more copies in a hand
/// than the set has. A missing king only leaves its side out of the progress sum.
pub fn evaluate(net: &AOnlyNetwork, pos: &Position) -> i32 {
    let mut acc = Accumulator::new();
    acc.refresh(net, pos);
    evaluate_with(net, &acc, pos)
}

/// [`evaluate`] through `acc`, the materialized accumulator of `pos` (or of `pos` with the
/// turn passed: the side to move is read from `pos`).
#[inline]
pub fn evaluate_with(net: &AOnlyNetwork, acc: &Accumulator, pos: &Position) -> i32 {
    acc.evaluate(net, pos.side_to_move())
}

/// The dense stack the evaluation of `pos` uses, in `0..8`; 0 where the evaluation is the
/// zero of a position no game reaches.
pub fn layer_stack_index(net: &AOnlyNetwork, pos: &Position) -> usize {
    net.progress_of(pos).map_or(0, network::bucket)
}
