//! p2shogi's game progress: the `progress.bin` NAGISA V3.1 ships (`f64[81][1548]`,
//! no header), read as `f32`, summed per position, and cut into eight buckets at
//! the logits of `1/8 .. 7/8`.
//!
//! This is not `crate::progress` (`progress8kpabs`): that one rounds the
//! coefficients to Q16 and maps the sum through a sigmoid to `0..=255`. p2shogi
//! keeps them as `f32`, adds them in `f32`, and compares the sum with the logit
//! thresholds directly, so the order of the additions is part of the value.
//!
//! ## The order, and the path
//!
//! The reference adds one coefficient per `EvalList` slot, slot by slot, the
//! Black-king term and then the White-king term of each, skipping the empty slots
//! and the kings. A slot number depends on how the position was reached; for a
//! position set up from an SFEN it is: the pieces of each raw kind in the order
//! pawn, lance, knight, silver, gold, bishop, rook; within a kind the board pieces
//! in SFEN scan order (rank 1 to 9, file 9 to 1 within a rank), then Black's held
//! ones, then White's. This module always adds in that order, which makes the sum
//! a function of the position and equal to the reference's for a position given
//! as an SFEN. (The reference's search instead accumulates the differences move by
//! move along the path, so the last bits of its sum depend on the path.)
//!
//! During a search the reference does not recompute the sum: a node takes its
//! parent's and, for each piece the move changed, subtracts the two old
//! coefficients and adds the two new ones (`ensure_progress`); only a king move
//! starts again from the whole list, in slot order. So does this module, through
//! [`EvalList`] (YaneuraOu's piece slots, carried move by move) and
//! [`Progress::step`]. The last bits of the result depend on the path, and they
//! matter: the opening network's seam (-1.946) lies within a few units in the last
//! place of the first bucket boundary (-1.9459101), where real positions land.
//!
//! Ported from `p2nnue.cpp` (`load_progress`, `progress_full`, `ensure_progress`,
//! `progress_bucket`) and YaneuraOu's `EvalList`.

use std::path::Path;

use attic_state::{Color, PieceKind, Position, Square};

use super::accumulator::{Item, MoveDelta};
use super::features::{FE_OLD_END, HAND_KINDS, board_bona, hand_bona, king};
use crate::types::NnueError;

/// Coefficients in a `progress.bin`.
pub(super) const WEIGHTS: usize = Square::COUNT * FE_OLD_END;

/// The bucket thresholds: `ln(k / (8 - k))` for `k = 1..7`, as the reference spells them.
const THRESHOLDS: [f32; 7] = [
    -1.945_910_1,
    -1.098_612_3,
    -0.510_825_6,
    0.0,
    0.510_825_6,
    1.098_612_3,
    1.945_910_1,
];

pub(super) struct Progress {
    /// `[king square][BonaPiece]`.
    weights: Box<[f32]>,
}

impl Progress {
    pub(super) fn load(path: &Path) -> Result<Self, NnueError> {
        let bytes = std::fs::read(path).map_err(|source| NnueError::Io {
            path: path.display().to_string(),
            source,
        })?;
        if bytes.len() != WEIGHTS * 8 {
            return Err(NnueError::SizeMismatch {
                expected: WEIGHTS * 8,
                got: bytes.len(),
            });
        }
        let mut weights = Vec::with_capacity(WEIGHTS);
        for c in bytes.as_chunks::<8>().0 {
            let v = f64::from_le_bytes(*c) as f32;
            if !v.is_finite() {
                return Err(NnueError::InvalidFormat {
                    reason: format!("{}: non-finite progress weight", path.display()),
                });
            }
            weights.push(v);
        }
        Ok(Progress {
            weights: weights.into_boxed_slice(),
        })
    }

    /// Coefficients given directly (`[king square][BonaPiece]`, [`WEIGHTS`] of
    /// them), for synthetic networks.
    pub(super) fn from_weights(weights: Box<[f32]>) -> Self {
        assert_eq!(weights.len(), WEIGHTS);
        Progress { weights }
    }

    pub(super) fn replicate(&self) -> Self {
        Progress {
            weights: self.weights.clone(),
        }
    }

    /// The coefficient rows of `pos`'s two kings.
    #[inline]
    fn rows(&self, pos: &Position) -> (&[f32], &[f32]) {
        let wb = king(pos, Color::Black).index() as usize * FE_OLD_END;
        let ww = (80 - king(pos, Color::White).index() as usize) * FE_OLD_END;
        (
            &self.weights[wb..wb + FE_OLD_END],
            &self.weights[ww..ww + FE_OLD_END],
        )
    }

    /// `progress_full`: the whole list, slot by slot.
    pub(super) fn full(&self, pos: &Position, el: &EvalList) -> f32 {
        let (wb, ww) = self.rows(pos);
        let mut sum = 0.0f32;
        for i in 0..40 {
            let (b, w) = (el.fb[i] as usize, el.fw[i] as usize);
            if b != 0 && b < FE_OLD_END {
                sum += wb[b];
            }
            if w != 0 && w < FE_OLD_END {
                sum += ww[w];
            }
        }
        sum
    }

    /// `ensure_progress` one move on: `parent`'s sum, less the old coefficients
    /// and plus the new ones of each piece the move changed, in the order the
    /// reference applies them. `pos` is the position after the move, which must
    /// not have been a king move.
    #[inline]
    pub(super) fn step(&self, pos: &Position, parent: f32, delta: &MoveDelta) -> f32 {
        let (wb, ww) = self.rows(pos);
        let mut sum = parent;
        for (old, new) in delta.removed.iter().zip(&delta.added) {
            let (Some(old), Some(new)) = (old, new) else {
                continue;
            };
            let (ob, ow) = EvalList::bona(*old);
            let (nb, nw) = EvalList::bona(*new);
            for (v, row, sign) in [
                (ob, wb, -1.0f32),
                (ow, ww, -1.0),
                (nb, wb, 1.0),
                (nw, ww, 1.0),
            ] {
                let v = v as usize;
                if v != 0 && v < FE_OLD_END {
                    if sign < 0.0 {
                        sum -= row[v];
                    } else {
                        sum += row[v];
                    }
                }
            }
        }
        sum
    }

    /// The progress sum of `pos` set up on its own, in the set-up slot order.
    pub(super) fn sum(&self, pos: &Position) -> f32 {
        self.full(pos, &EvalList::from_position(pos, None))
    }
}

/// YaneuraOu's `EvalList`: forty piece slots, each the `BonaPiece` of one piece
/// from Black's and from White's point of view (`0` for an unused slot). A slot
/// is numbered by the piece's raw kind when the position is set up (pawns 0 to 17,
/// lances 18 to 21, knights 22 to 25, silvers 26 to 29, golds 30 to 33, bishops 34
/// and 35, rooks 36 and 37, the kings 38 and 39) and follows the piece from then
/// on: a captured piece keeps its slot in its captor's hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvalList {
    fb: [u16; 40],
    fw: [u16; 40],
}

/// The first slot of each raw kind, in `PieceKind` order.
const SLOT_BASE: [usize; 7] = [0, 18, 22, 26, 30, 34, 36];

impl Default for EvalList {
    fn default() -> Self {
        EvalList {
            fb: [0; 40],
            fw: [0; 40],
        }
    }
}

impl EvalList {
    /// The slots of a position set up from an SFEN whose hand field lists its
    /// pieces in `hand_order` (`(owner, kind, count)` in the order the field gives
    /// them; the standard order is Black's then White's, rook to pawn).
    pub fn from_position(pos: &Position, hand_order: Option<&[(Color, PieceKind, u8)]>) -> Self {
        let mut el = EvalList::default();
        let mut next = SLOT_BASE;
        let board = pos.board();
        for rank in 0..9u8 {
            for file in (0..9u8).rev() {
                let sq = Square::new(file, rank).expect("file and rank are below 9");
                let Some(piece) = board.get(sq) else {
                    continue;
                };
                let i = sq.index() as usize;
                let slot = if piece.kind == PieceKind::King {
                    38 + piece.color as usize
                } else {
                    let k = piece.kind.index();
                    next[k] += 1;
                    next[k] - 1
                };
                el.fb[slot] = board_bona(piece, i, Color::Black);
                el.fw[slot] = board_bona(piece, i, Color::White);
            }
        }
        let standard: Vec<(Color, PieceKind, u8)>;
        let order = match hand_order {
            Some(o) => o,
            None => {
                standard = [Color::Black, Color::White]
                    .into_iter()
                    .flat_map(|c| {
                        HAND_KINDS
                            .iter()
                            .rev()
                            .map(move |&k| (c, k, pos.hand(c).count(k)))
                    })
                    .filter(|&(_, _, n)| n > 0)
                    .collect();
                &standard
            }
        };
        for &(owner, kind, n) in order {
            let k = kind.index();
            for i in 1..=n {
                let slot = next[k];
                next[k] += 1;
                el.fb[slot] = hand_bona(kind, owner, i, Color::Black);
                el.fw[slot] = hand_bona(kind, owner, i, Color::White);
            }
        }
        el
    }

    #[inline]
    fn bona(item: Item) -> (u16, u16) {
        match item {
            Item::Board(p, sq) => (
                board_bona(p, sq.index() as usize, Color::Black),
                board_bona(p, sq.index() as usize, Color::White),
            ),
            Item::Hand(kind, owner, k) => (
                hand_bona(kind, owner, k, Color::Black),
                hand_bona(kind, owner, k, Color::White),
            ),
        }
    }

    /// Move the pieces `delta` changes to where they now are.
    #[inline]
    pub fn apply(&mut self, delta: &MoveDelta) {
        for (old, new) in delta.removed.iter().zip(&delta.added) {
            if let (Some(old), Some(new)) = (old, new) {
                let (ob, _) = Self::bona(*old);
                let (nb, nw) = Self::bona(*new);
                if let Some(slot) = self.fb.iter().position(|&b| b == ob) {
                    self.fb[slot] = nb;
                    self.fw[slot] = nw;
                }
            }
        }
    }
}

/// The bucket of a progress sum, `0..8`.
#[inline]
pub(super) fn bucket(sum: f32) -> usize {
    THRESHOLDS.iter().filter(|&&t| sum >= t).count()
}
