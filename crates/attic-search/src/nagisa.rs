//! The search changes of NAGISA v5 (YaneuraOu 10.00beta `YANEURAOU_ENGINE_NAGISA_V5`, its
//! `USE_NAGISA_SHOGI_TT` and the `SCRATCH NAGISA` edits of `yaneuraou-search.cpp`), and the
//! seam every transposition-table access of the search goes through.
//!
//! Every item here compiles in every build. Without `nagisa-v5` each one is the identity or the
//! plain 64-bit table call the search made before, so no other build searches differently.
//!
//! What NAGISA v5 changes in the search:
//! - The table is keyed by the 128-bit position key salted by the shuffle counter
//!   (`nagisa_tt_key`, `Position::nagisa_tt_key`), for every probe, store, prefetch, and the PV
//!   and ponder extraction.
//! - An immediate mate, a declaration win and a mated node store a *proven* entry, which cuts a
//!   non-PV node regardless of its depth and node type.
//! - The corrected static evaluation is damped once the shuffle counter reaches 17
//!   ([`damp`]).
//! - Captures are valued by the native table and a promotion adds its gain ([`capture_gain`]),
//!   in the capture futility of both searches and in the capture `statScore`.
//! - qsearch's capture SEE threshold moves with the capture history ([`QS_SEE_HIST_DIV`]).
//! - The singular extension starts a ply shallower ([`SE_DEPTH_BASE`]), and the null move is
//!   harder to try where the table entry would qualify for it ([`NMP_TT_BONUS`]).

#[cfg(not(feature = "nagisa-v5"))]
use attic_state::piece_value;
use attic_state::{Move, Piece, Position};
use attic_storage::{Bound, Depth, TTData, TranspositionTable, TtSlot, Value};

/// Whether this build is NAGISA v5's.
pub(crate) const ENABLED: bool = cfg!(feature = "nagisa-v5");

/// The key the search hands the transposition table: NAGISA v5's salted 128-bit key, the
/// 64-bit Zobrist key elsewhere.
#[cfg(feature = "nagisa-v5")]
pub(crate) type TtKey = u128;
/// See the NAGISA v5 [`TtKey`].
#[cfg(not(feature = "nagisa-v5"))]
pub(crate) type TtKey = u64;

/// The singular extension's minimum depth is `SE_DEPTH_BASE + ss->ttPv`: 5 in NAGISA v5
/// (`0x10030ad38`), 6 elsewhere.
pub(crate) const SE_DEPTH_BASE: i32 = if ENABLED { 5 } else { 6 };

/// NAGISA v5 (`0x10030a35c`): the null-move threshold rises by this much at a node whose TT
/// entry would also qualify it for a singular extension.
pub(crate) const NMP_TT_BONUS: i32 = 300;

/// NAGISA v5 (`0x100308c54`): qsearch skips a capture unless
/// `see_ge(move, qs_see + captureHistory[..] / QS_SEE_HIST_DIV)`.
pub(crate) const QS_SEE_HIST_DIV: i32 = -48;

/// `nagisa_damp`: from a shuffle counter of 17 on, the corrected static evaluation is scaled
/// by `(24 - n) / 8` (truncating), so a long run of quiet piece moves drifts toward a draw.
#[inline(always)]
pub(crate) fn damp(v: Value, pos: &Position) -> Value {
    #[cfg(feature = "nagisa-v5")]
    {
        let n = pos.nagisa_shuffle() as i32;
        if n >= 17 {
            return v * (24 - n) / 8;
        }
    }
    #[cfg(not(feature = "nagisa-v5"))]
    let _ = pos;
    v
}

/// The material a capture (or a promoting non-capture) is credited with by the futility
/// margins and the capture `statScore`.
///
/// NAGISA v5: `NagisaCapValue[captured & 15]` plus, for a promotion, `NagisaPromoGain` of the
/// moving piece's base kind. Elsewhere: `PieceValue[captured]`, a promotion adding nothing.
#[inline(always)]
pub(crate) fn capture_gain(victim: Option<Piece>, mv: Move) -> i32 {
    #[cfg(feature = "nagisa-v5")]
    {
        let cap = victim.map_or(0, crate::movepick::victim_value);
        let promo = if mv.is_promote() {
            attic_state::nagisa_promo_gain(mv.moved_piece_after().kind)
        } else {
            0
        };
        cap + promo
    }
    #[cfg(not(feature = "nagisa-v5"))]
    {
        let _ = mv;
        victim.map_or(0, piece_value)
    }
}

/// Whether a hit is a proven sentinel entry (TT value 31999 or -32000 stored as proven).
#[inline(always)]
pub(crate) fn proven(data: &TTData) -> bool {
    #[cfg(feature = "nagisa-v5")]
    {
        data.proven
    }
    #[cfg(not(feature = "nagisa-v5"))]
    {
        let _ = data;
        false
    }
}

/// [`TranspositionTable::locate`] for `pos` under `key`, a stored move counting when it
/// rebuilds in `pos`.
#[inline(always)]
pub(crate) fn locate(
    tt: &TranspositionTable,
    key: TtKey,
    pos: &Position,
) -> (bool, TTData, TtSlot) {
    let side = pos.side_to_move().index() as u8;
    #[cfg(feature = "nagisa-v5")]
    {
        tt.locate_nagisa(key, side, |m| pos.to_move(m).is_some())
    }
    #[cfg(not(feature = "nagisa-v5"))]
    {
        tt.locate(key, side, |m| pos.to_move(m).is_some())
    }
}

/// [`TranspositionTable::probe`] for `pos` under `key`, for the PV and ponder extraction
/// (the writer is dropped).
#[inline(always)]
pub(crate) fn probe(tt: &TranspositionTable, key: TtKey, pos: &Position) -> (bool, TTData) {
    let side = pos.side_to_move().index() as u8;
    #[cfg(feature = "nagisa-v5")]
    let (found, data, _writer) = tt.probe_nagisa(key, side, |m| pos.to_move(m).is_some());
    #[cfg(not(feature = "nagisa-v5"))]
    let (found, data, _writer) = tt.probe(key, side, |m| pos.to_move(m).is_some());
    (found, data)
}

/// Hint the cluster a probe of `pos` under `key` would select.
#[inline(always)]
pub(crate) fn prefetch(tt: &TranspositionTable, key: TtKey, pos: &Position) {
    let side = pos.side_to_move().index() as u8;
    #[cfg(feature = "nagisa-v5")]
    tt.prefetch_nagisa(key, side);
    #[cfg(not(feature = "nagisa-v5"))]
    tt.prefetch(key, side);
}

/// [`TranspositionTable::write_at`]. `proven` asks NAGISA v5's table to store the value as a
/// proven sentinel (it only takes for the TT values 31999 and -32000); other builds ignore it.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_at(
    tt: &TranspositionTable,
    slot: TtSlot,
    key: TtKey,
    value: Value,
    pv: bool,
    bound: Bound,
    depth: Depth,
    mv: u16,
    eval: Value,
    proven: bool,
) {
    let generation = tt.generation();
    #[cfg(feature = "nagisa-v5")]
    tt.write_at_nagisa(
        slot, key, value, pv, bound, depth, mv, eval, generation, proven,
    );
    #[cfg(not(feature = "nagisa-v5"))]
    {
        let _ = proven;
        tt.write_at(slot, key, value, pv, bound, depth, mv, eval, generation);
    }
}
