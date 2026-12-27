//! Incremental Full Threat delta extraction between two board snapshots.

use std::mem::MaybeUninit;

use attic_state::bitboard::{
    bishop_attacks, bishop_step_effect, gold_attacks, king_attacks, knight_attacks, lance_attacks,
    pawn_attacks, rook_attacks, rook_step_effect, silver_attacks,
};
use attic_state::board::pat;
use attic_state::{Bitboard, Board, Color, Position, Square};

use super::simd::prefetch_one_row;
use super::snapshot::Snapshot;
use super::threat::{MAX_THREATS, attacks_by_code, tables};

/// Uninitialized incremental threat delta lists (avoids 8 KiB stack zeroing on every eval).
pub struct ThreatChanges {
    plus: [MaybeUninit<u32>; MAX_THREATS],
    minus: [MaybeUninit<u32>; MAX_THREATS],
    added: usize,
    removed: usize,
}

impl ThreatChanges {
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            plus: [const { MaybeUninit::uninit() }; MAX_THREATS],
            minus: [const { MaybeUninit::uninit() }; MAX_THREATS],
            added: 0,
            removed: 0,
        }
    }

    #[inline(always)]
    pub fn added_slice(&self) -> &[u32] {
        // SAFETY: first `self.added` elements were written by `changed_threats`.
        unsafe { std::slice::from_raw_parts(self.plus.as_ptr().cast(), self.added) }
    }

    #[inline(always)]
    pub fn removed_slice(&self) -> &[u32] {
        // SAFETY: first `self.removed` elements were written by `changed_threats`.
        unsafe { std::slice::from_raw_parts(self.minus.as_ptr().cast(), self.removed) }
    }
}

#[inline(always)]
fn short_attackers(
    board: &Board,
    sq: Square,
    r_step: Bitboard,
    b_step: Bitboard,
    both_horse: Bitboard,
    both_dragon: Bitboard,
) -> Bitboard {
    let ring = king_attacks(Color::Black, sq);
    let b = |k| board.pieces_pattern(Color::Black, k);
    let w = |k| board.pieces_pattern(Color::White, k);
    (pawn_attacks(Color::White, sq) & b(pat::PAWN))
        | (pawn_attacks(Color::Black, sq) & w(pat::PAWN))
        | (knight_attacks(Color::White, sq) & b(pat::KNIGHT))
        | (knight_attacks(Color::Black, sq) & w(pat::KNIGHT))
        | (silver_attacks(Color::White, sq) & b(pat::SILVER))
        | (silver_attacks(Color::Black, sq) & w(pat::SILVER))
        | (gold_attacks(Color::White, sq) & b(pat::GOLD))
        | (gold_attacks(Color::Black, sq) & w(pat::GOLD))
        | (ring & ((r_step & both_horse) | (b_step & both_dragon)))
}

/// Fast fixed-lance pruning matching `threat.cpp::lances` using 128-bit bitboard carry
/// propagation (with BMI2 `pext`/`pdep` for White lances when enabled).
#[inline(always)]
fn affected_lances(board: &Board, changed: Bitboard, fixed_occ: Bitboard) -> Bitboard {
    const FIRST_RANK: u128 = 0x0100_8040_2010_0804_0201;
    const LAST_RANK: u128 = FIRST_RANK << 8;
    const VALID_81: u128 = (1u128 << 81) - 1;

    let c = changed.raw();
    let f = fixed_occ.raw();

    let space = !(c | f | FIRST_RANK) & VALID_81;
    let start = (c & !LAST_RANK) << 1;
    let black_hit = space.wrapping_add(start) & f & !FIRST_RANK;

    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    let white_hit = {
        use std::arch::x86_64::{_pdep_u64, _pext_u64};
        const FIRST63: u64 = (u64::MAX >> 1) / 511;
        let lower = |c64: u64, f64: u64| unsafe {
            let keep = c64 | f64 | FIRST63;
            _pdep_u64(_pext_u64(c64 & !FIRST63, keep) >> 1, keep) & f64
        };
        let c_lo = (c as u64) & (u64::MAX >> 1);
        let f_lo = (f as u64) & (u64::MAX >> 1);
        let c_hi = (c >> 63) as u64;
        let f_hi = (f >> 63) as u64;
        u128::from(lower(c_lo, f_lo)) | (u128::from(lower(c_hi, f_hi)) << 63)
    };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    let white_hit = {
        let r_c = c.reverse_bits() >> (128 - 81);
        let r_f = f.reverse_bits() >> (128 - 81);
        let r_space = !(r_c | r_f | FIRST_RANK) & VALID_81;
        let r_start = (r_c & !LAST_RANK) << 1;
        let r_hit = r_space.wrapping_add(r_start) & r_f & !FIRST_RANK;
        (r_hit << (128 - 81)).reverse_bits()
    };

    let b_lances = fixed_occ & board.pieces_pattern(Color::Black, pat::LANCE);
    let w_lances = fixed_occ & board.pieces_pattern(Color::White, pat::LANCE);
    (b_lances & Bitboard::from_raw(black_hit)) | (w_lances & Bitboard::from_raw(white_hit))
}

/// Computes the exact threat row delta moving from `old` to `cur` (`pos`), given `changed`
/// squares. Populates both perspectives simultaneously and prefetches side-0 threat rows early.
pub fn changed_threats(
    pos: &Position,
    old: &Snapshot,
    cur: &Snapshot,
    kings: [usize; 2],
    changed: Bitboard,
    threats_ptr: *const i8,
    diff: &mut [ThreatChanges; 2],
) {
    diff[0].added = 0;
    diff[0].removed = 0;
    diff[1].added = 0;
    diff[1].removed = 0;
    if changed.is_empty() {
        return;
    }

    let tbl = tables();
    let shift_b = if kings[0] >= 45 { 16 } else { 0 };
    let shift_w = if (80 - kings[1]) >= 45 { 16 } else { 0 };
    let board = pos.board();
    let cur_occ = cur.occupied;
    let cur_non_king = cur.non_king;
    let cur_codes = &cur.codes;
    let fixed_occ = cur_occ.and_not(changed);
    let fixed = cur_non_king.and_not(changed);

    let mut added = 0usize;
    let mut removed = 0usize;

    macro_rules! push_row {
        ($add:expr, $pc:expr, $target:expr, $packed:expr) => {{
            let base = tbl.bases[$pc][$target];
            let b = base.black + (($packed >> shift_b) & 0xffff);
            let w = base.white - (($packed >> shift_w) & 0xffff);
            prefetch_one_row(threats_ptr, b);
            if $add {
                diff[0].plus[added].write(b);
                diff[1].plus[added].write(w);
                added += 1;
            } else {
                diff[0].minus[removed].write(b);
                diff[1].minus[removed].write(w);
                removed += 1;
            }
        }};
    }

    let both = |k| board.pieces_pattern(Color::Black, k) | board.pieces_pattern(Color::White, k);
    let both_horse = both(pat::HORSE);
    let both_dragon = both(pat::DRAGON);

    let mut diag = Bitboard::EMPTY;
    let mut straight = Bitboard::EMPTY;

    for sq in changed.squares() {
        let b_step = bishop_step_effect(sq);
        let r_step = rook_step_effect(sq);
        diag |= b_step;
        straight |= r_step;
        let i = usize::from(sq.index());
        let mut before = old.codes[i];
        let mut after = cur_codes[i];
        if (before & 15) == 8 {
            before = 0;
        }
        if (after & 15) == 8 {
            after = 0;
        }
        if before == 0 && after == 0 {
            continue;
        }
        if before != 0 {
            let pc = usize::from(before);
            let row = &tbl.attack_offsets[usize::from(tbl.pattern[pc])][i];
            let targets = attacks_by_code(before, sq, old.occupied) & old.non_king;
            for to_sq in targets.squares() {
                let to = usize::from(to_sq.index());
                push_row!(false, pc, usize::from(old.codes[to]), row[to]);
            }
        }
        if after != 0 {
            let pc = usize::from(after);
            let row = &tbl.attack_offsets[usize::from(tbl.pattern[pc])][i];
            let targets = attacks_by_code(after, sq, cur_occ) & cur_non_king;
            for to_sq in targets.squares() {
                let to = usize::from(to_sq.index());
                push_row!(true, pc, usize::from(cur_codes[to]), row[to]);
            }
        }

        let attackers = short_attackers(board, sq, r_step, b_step, both_horse, both_dragon) & fixed;
        for from_sq in attackers.squares() {
            let from = usize::from(from_sq.index());
            let pc = usize::from(cur_codes[from]);
            let packed = tbl.attack_offsets[usize::from(tbl.pattern[pc])][from][i];
            let b_off = (packed >> shift_b) & 0xffff;
            let w_off = (packed >> shift_w) & 0xffff;
            let prev = tbl.bases[pc][usize::from(if before != 0 { before } else { after })];
            let next = tbl.bases[pc][usize::from(if after != 0 { after } else { before })];
            let pb = prev.black + b_off;
            let nb = next.black + b_off;
            diff[0].minus[removed].write(pb);
            diff[1].minus[removed].write(prev.white - w_off);
            diff[0].plus[added].write(nb);
            diff[1].plus[added].write(next.white - w_off);
            if before != 0 {
                prefetch_one_row(threats_ptr, pb);
                removed += 1;
            }
            if after != 0 {
                prefetch_one_row(threats_ptr, nb);
                added += 1;
            }
        }
    }

    let sliders = (fixed
        & ((diag & (both(pat::BISHOP) | both_horse))
            | (straight & (both(pat::ROOK) | both_dragon))))
        | affected_lances(board, changed, fixed_occ);
    for from_sq in sliders.squares() {
        let from = usize::from(from_sq.index());
        let pc_u8 = cur_codes[from];
        let pc = usize::from(pc_u8);
        let row = &tbl.attack_offsets[usize::from(tbl.pattern[pc])][from];
        let ray = |occupied: Bitboard| -> Bitboard {
            match pc_u8 & 15 {
                2 => lance_attacks(
                    if pc_u8 < 16 {
                        Color::Black
                    } else {
                        Color::White
                    },
                    from_sq,
                    occupied,
                ),
                5 | 13 => bishop_attacks(from_sq, occupied),
                _ => rook_attacks(from_sq, occupied),
            }
        };
        let a = ray(old.occupied) & old.non_king;
        let b = ray(cur_occ) & cur_non_king;
        let sub_targets = a & (changed | !b);
        for to_sq in sub_targets.squares() {
            let to = usize::from(to_sq.index());
            push_row!(false, pc, usize::from(old.codes[to]), row[to]);
        }
        let add_targets = b & (changed | !a);
        for to_sq in add_targets.squares() {
            let to = usize::from(to_sq.index());
            push_row!(true, pc, usize::from(cur_codes[to]), row[to]);
        }
    }

    diff[0].added = added;
    diff[0].removed = removed;
    diff[1].added = added;
    diff[1].removed = removed;
}
