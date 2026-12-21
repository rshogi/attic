//! Threat32's accumulator, kept incrementally along the search path.
//!
//! The reference rebuilds everything at every evaluation; [`super::eval`] still does,
//! and stays the oracle. This module reaches the same two `i16` sums by difference,
//! the way Attic's Sirius threat shape keeps its threat rows: every state holds, per
//! perspective, the sorted list of transformer rows (`HalfKA_hm2`) and the sorted list
//! of auxiliary rows (one per attack between two non-king pieces) its sum was built
//! from. A child is derived from an ancestor (its parent, or one several plies up when
//! the search deferred the plies between) and its own position: both lists are rebuilt
//! from the position, and the multiset difference of each against the ancestor's is
//! subtracted from and added to a copy of the ancestor's sums.
//!
//! The sums wrap, as the reference's do, and wrapping addition is associative and
//! commutative, so a derived sum is bit for bit a rebuilt one whatever the order of the
//! rows. The progress sum is `f32`, and is not: it is recomputed from the position in
//! the reference's order (the canonical piece list, before any list is sorted) on every
//! derive, never carried by difference.
//!
//! A perspective is rebuilt instead when its own king has moved (every transformer row
//! is keyed by that square, and the auxiliary rows by its mirror side) or the parent is
//! not a valid state (fresh, or one the reference evaluates to zero). The search passes
//! a cache ([`super::finny`]) that turns most such rebuilds into a difference from the
//! last sum built with the king on the same square.
//!
//! The sums themselves are summed by [`super::simd::update`], every added and
//! subtracted row in one pass over the accumulator.
//!
//! The attack list has no cap. A position can hold far more attacks than Sirius's 128
//! (`k8/9/1+P+P+P+P+P+P2/.../1GGGG+R+R2/8K b 2B 1` has 170), but every non-king piece
//! reaches at most eight occupied squares (a dragon or horse: four ray ends and four
//! steps) and there are at most [`NON_KING`] of them, so [`MAX_ATTACKS`] = 304 holds all.

use attic_state::{Bitboard, Color, Position};

use super::eval::{attacks_of, inv, piece_code, piece_list, primary_index, score};
use super::finny::{Diff, Finny};
use super::model::{AUX_ROWS, Model, PIECE_DIMS, SQ_NB, WIDTH};
use super::simd::{self, Delta};

/// Non-king pieces the reference's piece list has room for (`PIECE_NUMBER_KING`).
pub(super) const NON_KING: usize = 38;
/// Transformer rows a perspective has: every non-king piece and the two kings.
pub(super) const MAX_PRIMARY: usize = NON_KING + 2;
/// Attacks a position can have: eight occupied squares reached by each non-king piece.
pub(super) const MAX_ATTACKS: usize = NON_KING * 8;

/// A fixed-capacity list of row numbers, sorted once it is complete.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Rows<const N: usize> {
    len: usize,
    rows: [u32; N],
}

impl<const N: usize> Rows<N> {
    pub(super) const EMPTY: Rows<N> = Rows {
        len: 0,
        rows: [0; N],
    };

    #[inline]
    pub(super) fn as_slice(&self) -> &[u32] {
        &self.rows[..self.len]
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// Makes `self` a copy of `other`, copying only the rows in use.
    #[inline]
    pub(super) fn copy_from(&mut self, other: &Rows<N>) {
        self.rows[..other.len].copy_from_slice(other.as_slice());
        self.len = other.len;
    }

    #[inline]
    fn push(&mut self, row: u32) {
        self.rows[self.len] = row;
        self.len += 1;
    }
}

/// What a state's sums stand for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Status {
    /// Never filled: evaluate from the position.
    Empty,
    /// A position the reference evaluates to zero (a king missing, more than 38
    /// non-king pieces, an auxiliary row out of range).
    Invalid,
    /// The sums, lists and progress of the position it was built for.
    Valid,
}

/// The accumulator's contents. Boxed by [`super::Accumulator`]; about 7.5 KiB.
#[derive(Clone, Debug)]
pub(super) struct State {
    pub(super) status: Status,
    /// The [`Model::id`] the sums were built from.
    pub(super) model_id: u64,
    /// Each perspective's own king square: Black's, then White's (not inverted).
    pub(super) kings: [usize; 2],
    /// The reference's progress sum, in its order.
    pub(super) progress: f32,
    /// Black's sum, then White's.
    pub(super) accs: [[i16; WIDTH]; 2],
    pub(super) primary: [Rows<MAX_PRIMARY>; 2],
    pub(super) attacks: [Rows<MAX_ATTACKS>; 2],
}

/// How a derive reached each perspective, for the tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    /// The perspective was rebuilt from the bias.
    pub(super) rebuilt: [bool; 2],
    /// Transformer rows subtracted or added.
    pub(super) primary: [usize; 2],
    /// Auxiliary rows subtracted or added.
    pub(super) attacks: [usize; 2],
}

impl State {
    pub(super) const EMPTY: State = State {
        status: Status::Empty,
        model_id: 0,
        kings: [0; 2],
        progress: 0.0,
        accs: [[0; WIDTH]; 2],
        primary: [Rows::EMPTY, Rows::EMPTY],
        attacks: [Rows::EMPTY, Rows::EMPTY],
    };

    /// Fills the lists, kings and progress for `pos` (not the sums). `false` where
    /// the reference evaluates to zero.
    pub(super) fn build_lists(&mut self, model: &Model, pos: &Position) -> bool {
        for p in 0..2 {
            self.primary[p].len = 0;
            self.attacks[p].len = 0;
        }
        let (Some(bk), Some(wk)) = (pos.king_square(Color::Black), pos.king_square(Color::White))
        else {
            return false;
        };
        let (black_king, white_king) = (bk.index() as usize, wk.index() as usize);
        let Some((black, white, non_king, count)) = piece_list(pos) else {
            return false;
        };
        let white_inverse = inv(white_king);
        // The progress sum in the reference's order: piece by piece, Black's term first.
        let mut progress = 0.0f32;
        for i in 0..count {
            let (bp, wp) = (usize::from(black[i]), usize::from(white[i]));
            self.primary[0].push(primary_index(black_king, bp) as u32);
            self.primary[1].push(primary_index(white_inverse, wp) as u32);
            if i < non_king {
                progress += model.king_piece[black_king * PIECE_DIMS + bp];
                progress += model.king_piece[white_inverse * PIECE_DIMS + wp];
            }
        }

        let black_shift = if black_king > 44 { 16 } else { 0 };
        let white_shift = if white_king < 36 { 16 } else { 0 };
        let board = pos.board();
        let occupied = board.occupied();
        // Kings neither attack nor are attacked here: drop them from both walks
        // up front rather than reading and skipping them square by square.
        let pieces = occupied.and_not(Bitboard::from_square(bk) | Bitboard::from_square(wk));
        for origin in pieces.squares() {
            let attacker = board.get(origin).expect("occupied square");
            let attacker_code = piece_code(attacker);
            let class = model.attack_class[attacker_code] as usize;
            let rel_row = (class * SQ_NB + origin.index() as usize) * SQ_NB;
            for destination in (attacks_of(attacker, origin, occupied) & pieces).squares() {
                let target = board.get(destination).expect("occupied square");
                let relation = model.relations[rel_row + destination.index() as usize];
                let base = (attacker_code * 32 + piece_code(target)) * 2;
                let b =
                    i64::from(model.bases[base]) + i64::from((relation >> black_shift) & 0xffff);
                let w = i64::from(model.bases[base + 1])
                    - i64::from((relation >> white_shift) & 0xffff);
                let range = 0..AUX_ROWS as i64;
                if !range.contains(&b) || !range.contains(&w) {
                    return false;
                }
                self.attacks[0].push(b as u32);
                self.attacks[1].push(w as u32);
            }
        }

        for p in 0..2 {
            let n = self.primary[p].len;
            self.primary[p].rows[..n].sort_unstable();
            let n = self.attacks[p].len;
            self.attacks[p].rows[..n].sort_unstable();
        }
        self.kings = [black_king, white_king];
        self.model_id = model.id;
        self.progress = progress;
        true
    }

    /// Perspective `p`'s sum from the bias and every row of its two lists.
    pub(super) fn rebuild(&mut self, model: &Model, p: usize) {
        let bias: &[i16; WIDTH] = model.bias.as_slice().try_into().expect("the bias");
        let rows = Delta {
            add_primary: self.primary[p].as_slice(),
            add_aux: self.attacks[p].as_slice(),
            ..Delta::default()
        };
        simd::update(&mut self.accs[p], bias, model, &rows);
    }

    /// Builds everything for `pos` from scratch.
    pub(super) fn refresh(&mut self, model: &Model, pos: &Position) {
        if !self.build_lists(model, pos) {
            self.status = Status::Invalid;
            return;
        }
        self.rebuild(model, 0);
        self.rebuild(model, 1);
        self.status = Status::Valid;
    }

    /// Writes `post_pos`'s state into `dst`, by difference from `src` where it can.
    /// `src` is not touched.
    pub(super) fn derive(
        src: &State,
        dst: &mut State,
        model: &Model,
        post_pos: &Position,
    ) -> Stats {
        State::derive_with(src, dst, model, post_pos, None)
    }

    /// [`Self::derive`], a perspective whose own king moved (or whose parent is not
    /// valid) going through `cache` when there is one instead of being rebuilt from
    /// the bias. The sums come out the same either way.
    pub(super) fn derive_with(
        src: &State,
        dst: &mut State,
        model: &Model,
        post_pos: &Position,
        mut cache: Option<&mut Finny>,
    ) -> Stats {
        let mut stats = Stats::default();
        if !dst.build_lists(model, post_pos) {
            dst.status = Status::Invalid;
            return stats;
        }
        dst.status = Status::Valid;
        for p in 0..2 {
            if src.status != Status::Valid
                || src.model_id != model.id
                || src.kings[p] != dst.kings[p]
            {
                match cache.as_deref_mut() {
                    Some(cache) => cache.rebuild(model, dst, p),
                    None => dst.rebuild(model, p),
                }
                stats.rebuilt[p] = true;
                continue;
            }
            let diff = Diff::between(
                (&src.primary[p], &src.attacks[p]),
                (&dst.primary[p], &dst.attacks[p]),
            );
            stats.primary[p] = diff.primary.len();
            stats.attacks[p] = diff.attacks.len();
            simd::update(&mut dst.accs[p], &src.accs[p], model, &diff.delta());
        }
        stats
    }

    /// The evaluation of `pos`, which must be the position this state was built for
    /// (or that position with the turn passed: the sums do not depend on the side to
    /// move, which is read from `pos`).
    pub(super) fn evaluate(&self, model: &Model, pos: &Position) -> i32 {
        match self.status {
            Status::Valid if self.model_id == model.id => {
                score(model, &self.accs, self.progress, pos.side_to_move()).1
            }
            Status::Invalid => 0,
            Status::Valid | Status::Empty => super::eval::evaluate_position(model, pos),
        }
    }
}

/// Walks two sorted lists and reports the multiset difference: `f(row, false)` for each
/// row of `old` not matched in `new`, `f(row, true)` for each row of `new` not matched
/// in `old`. Returns how many rows it reported.
pub(super) fn difference(old: &[u32], new: &[u32], mut f: impl FnMut(u32, bool)) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < old.len() && j < new.len() {
        match old[i].cmp(&new[j]) {
            std::cmp::Ordering::Less => {
                f(old[i], false);
                i += 1;
                n += 1;
            }
            std::cmp::Ordering::Greater => {
                f(new[j], true);
                j += 1;
                n += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    for &row in &old[i..] {
        f(row, false);
    }
    for &row in &new[j..] {
        f(row, true);
    }
    n + (old.len() - i) + (new.len() - j)
}
