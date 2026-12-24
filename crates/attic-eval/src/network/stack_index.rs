//! Which layer stack a position is evaluated with, one rule per shape.

use attic_state::Position;
#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
use attic_state::{Color, Square};

#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
use crate::features::king_square;
#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
use crate::types::LAYER_STACKS;

/// `k*ToIndex` tables from `stack_index_for_nnue`: the own-king rank contributes
/// the coarse third `{0,3,6}`, the enemy-king rank the fine third `{0,1,2}`.
#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
pub(super) const F_RANK_TO_INDEX: [usize; 9] = [0, 0, 0, 3, 3, 3, 6, 6, 6];
#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
pub(super) const E_RANK_TO_INDEX: [usize; 9] = [0, 0, 0, 1, 1, 1, 2, 2, 2];

/// Layer-stack selection for the progress shapes, which bucket by game progress
/// rather than by the kings' ranks — see [`crate::progress`], which also holds
/// the one place the 1024 and 2304 shapes part ways.
#[cfg(feature = "sfnn_progress")]
pub fn layer_stack_index(pos: &Position) -> usize {
    crate::progress::bucket_index(pos)
}

/// Sirius's shape picks its stack by the integer game-phase sum and the king code, see
/// [`crate::gp`]. This is the stack the position itself falls in; a position near a boundary
/// is also mixed with its neighbour, which [`evaluate_with`] does.
#[cfg(feature = "sfnn_threat")]
pub fn layer_stack_index(pos: &Position) -> usize {
    crate::gp::choose(pos).stack
}

/// The standard shapes carry one stack and choose nothing.
///
/// `kLayerStacks` is 1 for `NNUE_kp_256x2_32_32` and its HalfKP twin, so the
/// file has a single set of dense weights and there is no bucket to pick. The
/// position is still taken, so that callers need not know which shape they
/// were built for.
#[cfg(feature = "nnue_standard")]
pub fn layer_stack_index(_pos: &Position) -> usize {
    0
}

/// Select the layer-stack (bucket) index for `pos`.
///
/// `stack_index_for_nnue`: the own-king rank is taken in the side-to-move's
/// forward frame and the enemy-king rank in the opposite one, then combined
/// through the `k*ToIndex` tables and clamped to `[0, LAYER_STACKS)`.
///
/// Rijin's 768 shape picks its stack by the same rule (`NNUE_SFNN_KING_BUCKET_TYPE_K3K3`).
///
/// # Panics
/// Panics if either king is missing.
#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
pub fn layer_stack_index(pos: &Position) -> usize {
    let stm = pos.side_to_move();
    let f_king = king_square(pos, stm);
    let e_king = king_square(pos, stm.flip());

    // White flips ranks, so that both colours reason in an own-side-forward
    // frame.
    let flip = |sq: Square| (Square::RANKS - 1 - sq.rank()) as usize;
    let f_rank = match stm {
        Color::Black => f_king.rank() as usize,
        Color::White => flip(f_king),
    };
    let e_rank = match stm {
        Color::Black => flip(e_king),
        Color::White => e_king.rank() as usize,
    };

    (F_RANK_TO_INDEX[f_rank] + E_RANK_TO_INDEX[e_rank]).min(LAYER_STACKS - 1)
}

/// The stack of `net` that `pos` reads: [`layer_stack_index`], except that a `progress8ek`
/// network an embedded host loaded without its ninth stack is picked from by progress alone.
#[cfg(not(any(feature = "sfnn_threat", feature = "sfnn_txd")))]
#[inline]
pub(super) fn stack_index_in(net: &crate::types::NnueNetwork, pos: &Position) -> usize {
    #[cfg(all(feature = "embedded", feature = "sfnn_progress_ek"))]
    if net.stacks.len() < crate::progress::PROGRESS_BUCKETS {
        return crate::progress::bucket_index_without_ninth(pos);
    }
    let bucket = layer_stack_index(pos);
    debug_assert!(bucket < net.stacks.len());
    bucket
}
