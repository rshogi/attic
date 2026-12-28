//! Rows moving one position's sums to another's, read off two [`Snapshot`]s alone.
//!
//! For changed squares `D`, a perspective whose king stayed fixed updates:
//! * primary rows: old/new pieces on `D`, moved other king, and hand count diffs;
//! * auxiliary rows: attacks `s -> t` between non-king pieces where `s`, `t`, or an
//!   intervening square is in `D` (変化升からの利き、不動駒からの短い利き、長い利き).
//!
//! Wrapping `i16` arithmetic makes row order irrelevant.

use std::mem::MaybeUninit;

use attic_state::Board;
use attic_state::bitboard::{
    bishop_attacks, bishop_step_effect, gold_attacks, king_attacks, knight_attacks, lance_attacks,
    lance_step_effect, pawn_attacks, rook_attacks, rook_step_effect, silver_attacks,
};
use attic_state::board::pat;
use attic_state::{Bitboard, Color, Square};

use super::eval::{BOARD_INDEX, attacks_by_code, inv, mir, primary_index};
use super::model::{ATTACK_CLASSES, AUX_ROWS, Model, SQ_NB};
use super::simd::Delta;
use super::snapshot::{HAND_BY_KIND, Snapshot, counted, king_bona, own_king};

pub(super) const MAX_CHANGED: u32 = 16;
const PRIMARY_CAP: usize = 64;
const AUX_CAP: usize = 192;

struct List<const N: usize> {
    len: usize,
    rows: [MaybeUninit<u32>; N],
}

impl<const N: usize> List<N> {
    #[inline(always)]
    fn push(&mut self, row: u32) -> bool {
        if self.len >= N {
            return false;
        }
        unsafe { *self.rows.get_unchecked_mut(self.len) = MaybeUninit::new(row) };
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
    #[inline(always)]
    pub(super) fn new() -> Dirty {
        let mut d = MaybeUninit::<Dirty>::uninit();
        let ptr = d.as_mut_ptr();
        // SAFETY: `rows[..len]` is written before read; avoids `memset(0, 4160)`.
        unsafe {
            for p in 0..2 {
                for s in 0..2 {
                    core::ptr::addr_of_mut!((*ptr).primary[p][s].len).write(0);
                    core::ptr::addr_of_mut!((*ptr).aux[p][s].len).write(0);
                }
            }
            d.assume_init()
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
        pre_changed: Option<&Bitboard>,
    ) -> Result<Bitboard, Fail> {
        let changed = pre_changed.copied().unwrap_or_else(|| a.changed(b));
        debug_assert_eq!(changed, a.changed(b));
        if changed.popcount() > max_changed {
            return Err(Fail::Overflow);
        }
        let kings_ok =
            a_kings[0] < SQ_NB && a_kings[1] < SQ_NB && b_kings[0] < SQ_NB && b_kings[1] < SQ_NB;
        debug_assert!(kings_ok && model.attack_class.len() >= 32 && model.bases.len() >= 2048);
        unsafe { core::hint::assert_unchecked(kings_ok) };
        if keep[0] || keep[1] {
            self.primary_rows(a, b, a_kings, b_kings, keep, changed)?;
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
        a: &Snapshot,
        b: &Snapshot,
        a_kings: [usize; 2],
        b_kings: [usize; 2],
        keep: [bool; 2],
        changed: Bitboard,
    ) -> Result<(), Fail> {
        let (k0, k1) = (own_king(b_kings, 0), own_king(b_kings, 1));
        let (m0, m1) = (k0 >= 45, k1 >= 45);
        let kb0 = (if m0 { mir(k0) } else { k0 }) * 1_629;
        let kb1 = (if m1 { mir(k1) } else { k1 }) * 1_629;
        let mut ok = true;
        let mut push2 = |side: usize, r0: usize, r1: usize| {
            if keep[0] {
                ok &= self.primary[0][side].push(r0 as u32);
            }
            if keep[1] {
                ok &= self.primary[1][side].push(r1 as u32);
            }
        };
        for sq in changed.squares() {
            let sq = usize::from(sq.index());
            let (was, is) = (a.codes[sq], b.codes[sq]);
            let s0 = if m0 { mir(sq) } else { sq };
            let s1 = if m1 { mir(inv(sq)) } else { inv(sq) };
            if counted(was) {
                let (fb, fw) = BOARD_INDEX[usize::from(was)];
                push2(SUB, kb0 + usize::from(fb) + s0, kb1 + usize::from(fw) + s1);
            }
            if counted(is) {
                let (fb, fw) = BOARD_INDEX[usize::from(is)];
                push2(ADD, kb0 + usize::from(fb) + s0, kb1 + usize::from(fw) + s1);
            }
        }
        for c in 0..2 {
            let (ra, rb) = (a.hands[c].raw(), b.hands[c].raw());
            let mut diff = ra ^ rb;
            while diff != 0 {
                let k = (diff.trailing_zeros() >> 3) as usize;
                diff &= !(0xffu64 << (k * 8));
                let (f, e) = unsafe { *HAND_BY_KIND.get_unchecked(k) };
                let (b0, b1) = if c == 0 {
                    (kb0 + usize::from(f), kb1 + usize::from(e))
                } else {
                    (kb0 + usize::from(e), kb1 + usize::from(f))
                };
                let (was, is) = (
                    ((ra >> (k * 8)) & 0xff) as usize,
                    ((rb >> (k * 8)) & 0xff) as usize,
                );
                for i in is..was {
                    push2(SUB, b0 + i, b1 + i);
                }
                for i in was..is {
                    push2(ADD, b0 + i, b1 + i);
                }
            }
        }
        if keep[0] && a_kings[1] != b_kings[1] {
            ok &= self.primary[0][SUB].push(primary_index(k0, king_bona(1, a_kings[1], 0)) as u32);
            ok &= self.primary[0][ADD].push(primary_index(k0, king_bona(1, b_kings[1], 0)) as u32);
        }
        if keep[1] && a_kings[0] != b_kings[0] {
            ok &= self.primary[1][SUB].push(primary_index(k1, king_bona(0, a_kings[0], 1)) as u32);
            ok &= self.primary[1][ADD].push(primary_index(k1, king_bona(0, b_kings[0], 1)) as u32);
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
        debug_assert!(class < ATTACK_CLASSES);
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
        let pair =
            unsafe { core::ptr::read_unaligned(self.model.bases.as_ptr().add(base).cast::<u64>()) };
        let (b0, b1) = (pair as i32, (pair >> 32) as i32);
        let black = i64::from(b0) + i64::from((relation >> self.shifts[0]) & 0xffff);
        let white = i64::from(b1) - i64::from((relation >> self.shifts[1]) & 0xffff);
        if IS_ADD && (black as u64).max(white as u64) >= AUX_ROWS as u64 {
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
        let both =
            |k| board.pieces_pattern(Color::Black, k) | board.pieces_pattern(Color::White, k);
        let (both_horse, both_dragon) = (both(pat::HORSE), both(pat::DRAGON));
        let [mut diag, mut cross, mut lb, mut lw] = [Bitboard::EMPTY; 4];
        for sq in changed.squares() {
            let b_step = bishop_step_effect(sq);
            let r_step = rook_step_effect(sq);
            diag |= b_step;
            cross |= r_step;
            lb |= lance_step_effect(Color::White, sq);
            lw |= lance_step_effect(Color::Black, sq);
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
            let short = short_attackers(board, sq, r_step, b_step, both_horse, both_dragon);
            for s in (short & fixed).squares() {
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
        let sliders = (diag & (both(pat::BISHOP) | both_horse))
            | (cross & (both(pat::ROOK) | both_dragon))
            | (lb & board.pieces_pattern(Color::Black, pat::LANCE))
            | (lw & board.pieces_pattern(Color::White, pat::LANCE));
        for s in (sliders & fixed).squares() {
            let i = usize::from(s.index());
            let pc = b.codes[i];
            // 馬・龍の短い利きは上で処理済み。長い利きは旧新の到達点を比較。
            let (ra, rb) = match pc & 15 {
                2 => {
                    let c = if pc < 16 { Color::Black } else { Color::White };
                    (
                        lance_attacks(c, s, a.occupied),
                        lance_attacks(c, s, b.occupied),
                    )
                }
                5 | 13 => (bishop_attacks(s, a.occupied), bishop_attacks(s, b.occupied)),
                _ => (rook_attacks(s, a.occupied), rook_attacks(s, b.occupied)),
            };
            let (old, new) = (ra & a.non_king, rb & b.non_king);
            let (sub, add) = (
                old.and_not(new.and_not(changed)),
                new.and_not(old.and_not(changed)),
            );
            if (sub | add).is_empty() {
                continue;
            }
            let (rel_row, ac_base) = self.origin(pc, i);
            for t in sub.squares() {
                let j = usize::from(t.index());
                self.emit_target::<false>(rel_row, ac_base, a.codes[j], j)?;
            }
            for t in add.squares() {
                let j = usize::from(t.index());
                self.emit_target::<true>(rel_row, ac_base, b.codes[j], j)?;
            }
        }
        Ok(())
    }
}

#[inline]
fn short_attackers(
    board: &Board,
    sq: Square,
    r_step: Bitboard,
    b_step: Bitboard,
    both_horse: Bitboard,
    both_dragon: Bitboard,
) -> Bitboard {
    let ring = king_attacks(Color::Black, sq);
    let mut out = ring & ((r_step & both_horse) | (b_step & both_dragon));
    for c in [Color::Black, Color::White] {
        let opp = c.flip();
        let of = |k| board.pieces_pattern(c, k);
        out = out
            | (pawn_attacks(opp, sq) & of(pat::PAWN))
            | (knight_attacks(opp, sq) & of(pat::KNIGHT))
            | (silver_attacks(opp, sq) & of(pat::SILVER))
            | (gold_attacks(opp, sq) & of(pat::GOLD));
    }
    out
}
