//! The rows that move one position's sums to another's, read off the two positions'
//! [`Snapshot`]s alone: no row list is kept, sorted or diffed.
//!
//! Let `D` be the squares whose piece differs between the old position `A` and the new
//! one `B` (empty counts as a piece). A perspective whose own king stands on the same
//! square in both keys every row the same way in both, so its sum moves by:
//!
//! * transformer rows: the old piece's row off every square of `D`, the new one's on;
//!   the other king's row when it moved; and each hand count's change, the held pieces
//!   past the smaller count (a held piece's BonaPiece is its kind's base plus how many
//!   of that kind came before it);
//! * auxiliary rows: every attack `s -> t` between two non-king pieces such that
//!   `s` is in `D`, or `t` is, or a square strictly between them is. Any other attack
//!   is in `A` exactly when it is in `B`, with the same two pieces: its ends hold the
//!   same pieces, and a slider's way between them is equally clear. So `A`'s attacks of
//!   that kind come off and `B`'s go on. No attack is on both lists (`D` names only
//!   squares that changed, and an attack through a square needs it empty while an
//!   attack from or onto it needs it occupied), so nothing cancels.
//!
//! 変化升からの利き、不動の駒から変化升への短い利き、不動の駒からの
//! 長い利きの3群を処理する。長い利きは端点の変更と遮蔽の変更を同時に扱う。
//!
//! The position is a whole, not a move: `A` may be any number of plies up. A sum is
//! wrapping `i16` arithmetic, so the order of the rows does not matter.

use std::mem::MaybeUninit;

use attic_state::Board;
use attic_state::bitboard::{
    bishop_attacks, bishop_step_effect, dragon_attacks, gold_attacks, horse_attacks, king_attacks,
    knight_attacks, lance_attacks, pawn_attacks, rook_attacks, rook_step_effect, silver_attacks,
};
use attic_state::board::pat;
use attic_state::{Bitboard, Color, Square};

use super::eval::{HAND_INDEX, mir, primary_board_index, primary_index};
use super::model::{ATTACK_CLASSES, AUX_ROWS, Model, SQ_NB};
use super::simd::Delta;
use super::snapshot::{Snapshot, counted, king_bona, own_king};

/// Changed squares past which a derive does not take the difference (the perspectives
/// are rebuilt, through the king-square cache when there is one).
pub(super) const MAX_CHANGED: u32 = 16;
/// Transformer rows one perspective may subtract, or add, before the difference gives up.
const PRIMARY_CAP: usize = 64;
/// Auxiliary rows likewise.
const AUX_CAP: usize = 192;

/// A list of rows that is never read past what was written.
struct List<const N: usize> {
    len: usize,
    rows: [MaybeUninit<u32>; N],
}

impl<const N: usize> List<N> {
    const NEW: List<N> = List {
        len: 0,
        rows: [const { MaybeUninit::uninit() }; N],
    };

    #[inline(always)]
    fn push(&mut self, row: u32) -> bool {
        if self.len == N {
            return false;
        }
        self.rows[self.len] = MaybeUninit::new(row);
        self.len += 1;
        true
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u32] {
        unsafe { std::slice::from_raw_parts(self.rows.as_ptr().cast(), self.len) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fail {
    Invalid,
    Overflow,
}

/// What each perspective subtracts and adds: `[perspective][0 subtract, 1 add]`.
pub(super) struct Dirty {
    primary: [[List<PRIMARY_CAP>; 2]; 2],
    aux: [[List<AUX_CAP>; 2]; 2],
}

const SUB: usize = 0;
const ADD: usize = 1;

impl Dirty {
    pub(super) fn new() -> Dirty {
        Dirty {
            primary: [[List::NEW, List::NEW], [List::NEW, List::NEW]],
            aux: [[List::NEW, List::NEW], [List::NEW, List::NEW]],
        }
    }

    #[inline]
    pub(super) fn delta(&self, p: usize) -> Delta<'_> {
        Delta {
            sub_primary: self.primary[p][SUB].as_slice(),
            add_primary: self.primary[p][ADD].as_slice(),
            sub_aux: self.aux[p][SUB].as_slice(),
            add_aux: self.aux[p][ADD].as_slice(),
        }
    }

    pub(super) fn counts(&self, p: usize) -> (usize, usize) {
        let d = self.delta(p);
        (
            d.sub_primary.len() + d.add_primary.len(),
            d.sub_aux.len() + d.add_aux.len(),
        )
    }

    /// Lists the rows moving `a` to `b` for each kept perspective; returns `changed`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn between(
        &mut self,
        model: &Model,
        board: &Board,
        a: &Snapshot,
        b: &Snapshot,
        a_kings: [usize; 2],
        b_kings: [usize; 2],
        keep: [bool; 2],
        max_changed: u32,
    ) -> Result<Bitboard, Fail> {
        let changed = a.changed(b);
        if changed.popcount() > max_changed {
            return Err(Fail::Overflow);
        }
        assert!(
            model.attack_class.len() >= 32
                && model.bases.len() >= 32 * 32 * 2
                && model.relations.len() >= ATTACK_CLASSES * SQ_NB * SQ_NB
        );
        for p in (0..2).filter(|&p| keep[p]) {
            debug_assert_eq!(a_kings[p], b_kings[p]);
            self.primary_rows(p, a, b, a_kings, b_kings, changed)?;
        }
        let shifts = [
            if b_kings[0] > 44 { 16 } else { 0 },
            if b_kings[1] < 36 { 16 } else { 0 },
        ];
        let mut emit = Emit {
            dirty: self,
            model,
            shifts,
            keep,
        };
        emit.affected(board, a, b, changed)?;
        Ok(changed)
    }

    fn primary_rows(
        &mut self,
        p: usize,
        a: &Snapshot,
        b: &Snapshot,
        a_kings: [usize; 2],
        b_kings: [usize; 2],
        changed: Bitboard,
    ) -> Result<(), Fail> {
        let king = own_king(b_kings, p);
        let mirror = king >= 45;
        let k_base = (if mirror { mir(king) } else { king }) * 1_629;
        let [sub, add] = &mut self.primary[p];
        let mut ok = true;
        for sq in changed.squares() {
            let sq = usize::from(sq.index());
            let (was, is) = (a.codes[sq], b.codes[sq]);
            if counted(was) {
                ok &= sub.push(primary_board_index(k_base, mirror, was, sq, p) as u32);
            }
            if counted(is) {
                ok &= add.push(primary_board_index(k_base, mirror, is, sq, p) as u32);
            }
        }
        let mut row = |list: &mut List<PRIMARY_CAP>, bona: usize| {
            ok &= list.push(primary_index(king, bona) as u32);
        };
        let other = 1 - p;
        if a_kings[other] != b_kings[other] {
            row(sub, king_bona(other, a_kings[other], p));
            row(add, king_bona(other, b_kings[other], p));
        }
        for c in 0..2 {
            if a.hands[c] == b.hands[c] {
                continue;
            }
            for &(kind, f, e) in &HAND_INDEX {
                let base = usize::from(if c == p { f } else { e });
                let (was, is) = (a.hands[c].count(kind), b.hands[c].count(kind));
                for i in is..was {
                    row(sub, base + usize::from(i));
                }
                for i in was..is {
                    row(add, base + usize::from(i));
                }
            }
        }
        if ok { Ok(()) } else { Err(Fail::Overflow) }
    }
}

/// Lists affected attacks as rows, hoisting per-origin table bases.
struct Emit<'a> {
    dirty: &'a mut Dirty,
    model: &'a Model,
    shifts: [u32; 2],
    keep: [bool; 2],
}

impl Emit<'_> {
    #[inline(always)]
    fn origin(&self, ac: u8, s: usize) -> (usize, usize) {
        let ac = usize::from(ac);
        debug_assert!(ac < 32 && s < SQ_NB);
        let class = unsafe { *self.model.attack_class.get_unchecked(ac) } as usize;
        assert!(class < ATTACK_CLASSES);
        ((class * SQ_NB + s) * SQ_NB, ac * 64)
    }

    #[inline(always)]
    fn emit_rel<const IS_ADD: bool>(
        &mut self,
        relation: u32,
        ac_base: usize,
        tc: u8,
    ) -> Result<(), Fail> {
        let base = ac_base + usize::from(tc) * 2;
        debug_assert!(base + 1 < self.model.bases.len());
        let (b0, b1) = unsafe {
            (
                *self.model.bases.get_unchecked(base),
                *self.model.bases.get_unchecked(base + 1),
            )
        };
        let black = i64::from(b0) + i64::from((relation >> self.shifts[0]) & 0xffff);
        let white = i64::from(b1) - i64::from((relation >> self.shifts[1]) & 0xffff);
        if IS_ADD && ((black as u64) >= AUX_ROWS as u64 || (white as u64) >= AUX_ROWS as u64) {
            return Err(Fail::Invalid);
        }
        let side = usize::from(IS_ADD);
        if self.keep[0] {
            if !self.dirty.aux[0][side].push(black as u32) {
                return Err(Fail::Overflow);
            }
            super::simd::prefetch_aux_row(self.model.auxiliary.as_ptr(), black as usize);
        }
        if self.keep[1] && !self.dirty.aux[1][side].push(white as u32) {
            return Err(Fail::Overflow);
        }
        Ok(())
    }

    #[inline(always)]
    fn emit_target<const IS_ADD: bool>(
        &mut self,
        rel_row: usize,
        ac_base: usize,
        tc: u8,
        t: usize,
    ) -> Result<(), Fail> {
        debug_assert!(t < SQ_NB && rel_row + t < self.model.relations.len());
        let relation = unsafe { *self.model.relations.get_unchecked(rel_row + t) };
        self.emit_rel::<IS_ADD>(relation, ac_base, tc)
    }

    // 旧新で同一の発着升でも駒が変われば両方の行を出す。
    fn affected(
        &mut self,
        board: &Board,
        a: &Snapshot,
        b: &Snapshot,
        changed: Bitboard,
    ) -> Result<(), Fail> {
        let fixed = b.non_king.and_not(changed);
        let (mut diag, mut cross) = (Bitboard::EMPTY, Bitboard::EMPTY);
        for sq in changed.squares() {
            diag |= bishop_step_effect(sq);
            cross |= rook_step_effect(sq);
            let i = usize::from(sq.index());
            let (old, new) = (a.codes[i], b.codes[i]);
            // 変化升から出る利きはそのまま旧新で引き直す。玉は遮蔽にだけ使う。
            if counted(old) {
                let (rel_row, ac_base) = self.origin(old, i);
                for t in (attacks_by_code(old, sq, a.occupied) & a.non_king).squares() {
                    let j = usize::from(t.index());
                    self.emit_target::<false>(rel_row, ac_base, a.codes[j], j)?;
                }
            }
            if counted(new) {
                let (rel_row, ac_base) = self.origin(new, i);
                for t in (attacks_by_code(new, sq, b.occupied) & b.non_king).squares() {
                    let j = usize::from(t.index());
                    self.emit_target::<true>(rel_row, ac_base, b.codes[j], j)?;
                }
            }
            if !counted(old) && !counted(new) {
                continue;
            }
            // 変化升に届く短い利きは不動の駒だけを一度列挙する。
            for s in (short_attackers(board, sq) & fixed).squares() {
                let j = usize::from(s.index());
                let pc = b.codes[j];
                let (rel_row, ac_base) = self.origin(pc, j);
                let relation = unsafe { *self.model.relations.get_unchecked(rel_row + i) };
                if counted(old) {
                    self.emit_rel::<false>(relation, ac_base, old)?;
                }
                if counted(new) {
                    self.emit_rel::<true>(relation, ac_base, new)?;
                }
            }
        }
        let both =
            |k| board.pieces_pattern(Color::Black, k) | board.pieces_pattern(Color::White, k);
        let sliders = (diag & (both(pat::BISHOP) | both(pat::HORSE)))
            | (cross & (both(pat::ROOK) | both(pat::DRAGON) | both(pat::LANCE)));
        for s in (sliders & fixed).squares() {
            let i = usize::from(s.index());
            let pc = b.codes[i];
            // 馬・龍の短い利きは上で処理済み。長い利きは旧新の到達点を比較。
            let view = |x: &Snapshot| {
                let ray = match pc & 15 {
                    2 => lance_attacks(
                        if pc < 16 { Color::Black } else { Color::White },
                        s,
                        x.occupied,
                    ),
                    5 | 13 => bishop_attacks(s, x.occupied),
                    _ => rook_attacks(s, x.occupied),
                };
                ray & x.non_king
            };
            let old = view(a);
            let new = view(b);
            let (rel_row, ac_base) = self.origin(pc, i);
            for t in old.and_not(new.and_not(changed)).squares() {
                let j = usize::from(t.index());
                self.emit_target::<false>(rel_row, ac_base, a.codes[j], j)?;
            }
            for t in new.and_not(old.and_not(changed)).squares() {
                let j = usize::from(t.index());
                self.emit_target::<true>(rel_row, ac_base, b.codes[j], j)?;
            }
        }
        Ok(())
    }
}

/// What the piece of code `code` on `sq` attacks with `occ` on the board: the same
/// sets as [`super::eval::attacks_of`].
#[inline]
pub(super) fn attacks_by_code(code: u8, sq: Square, occ: Bitboard) -> Bitboard {
    let c = if code >= 16 {
        Color::White
    } else {
        Color::Black
    };
    match code & 15 {
        1 => pawn_attacks(c, sq),
        2 => lance_attacks(c, sq, occ),
        3 => knight_attacks(c, sq),
        4 => silver_attacks(c, sq),
        5 => bishop_attacks(sq, occ),
        6 => rook_attacks(sq, occ),
        8 => king_attacks(c, sq),
        13 => horse_attacks(sq, occ),
        14 => dragon_attacks(sq, occ),
        _ => gold_attacks(c, sq),
    }
}

#[inline]
fn short_attackers(board: &Board, sq: Square) -> Bitboard {
    let mut out = Bitboard::EMPTY;
    let ring = king_attacks(Color::Black, sq);
    for c in [Color::Black, Color::White] {
        let opp = c.flip();
        let of = |k| board.pieces_pattern(c, k);
        out = out
            | (pawn_attacks(opp, sq) & of(pat::PAWN))
            | (knight_attacks(opp, sq) & of(pat::KNIGHT))
            | (silver_attacks(opp, sq) & of(pat::SILVER))
            | (gold_attacks(opp, sq) & of(pat::GOLD))
            | (ring
                & ((rook_step_effect(sq) & of(pat::HORSE))
                    | (bishop_step_effect(sq) & of(pat::DRAGON))));
    }
    out
}
