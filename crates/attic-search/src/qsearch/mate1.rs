//! Which one-ply mate detector the search asks.

use attic_state::{Move, Position};

/// The side to move's mate in one, if the shape's reference build would find it. It must not
/// be in check.
///
/// YaneuraOu picks its detector at build time, and `LONG_EFFECT_LIBRARY`, which its HalfKPE9
/// edition needs for the features, brings the one over attack counts with it. The two find
/// different mates, so the wrong one makes a different search.
#[inline]
pub(super) fn mate_1ply(pos: &Position) -> Option<Move> {
    #[cfg(feature = "nnue_halfkpe9")]
    {
        pos.mate_1ply_with_effect()
    }
    #[cfg(not(feature = "nnue_halfkpe9"))]
    {
        pos.mate_1ply()
    }
}
