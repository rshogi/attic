//! What a materialized state remembers of its position: every square's piece (as the
//! reference's piece code), the occupied and non-king sets, and both hands. That is
//! enough to name every row the position's sums hold, so a later position is reached
//! from it by difference ([`super::dirty`]) without either keeping row lists.
//!
//! The progress sum is read off a snapshot too, in the reference's order: the board's
//! non-king pieces by ascending square, then Black's hand, then White's, each in
//! `kpp_hand_index` order, every piece's Black term before its White term.

use attic_state::board::pat;
use attic_state::{Bitboard, Color, Hand, Position};

use super::eval::{BOARD_INDEX, HAND_INDEX, inv};
use super::model::{Model, PIECE_DIMS, SQ_NB};

const CODES: usize = 88;
/// `(friend_base, enemy_base)` indexed by `PieceKind::index()` (Pawn..=Rook).
pub(super) const HAND_BY_KIND: [(u16, u16); 7] = [
    (1, 20),
    (39, 44),
    (49, 54),
    (59, 64),
    (69, 74),
    (79, 82),
    (85, 88),
];

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon")
)))]
#[inline]
pub(super) fn square(index: usize) -> attic_state::Square {
    attic_state::Square::from_index(index as u8).expect("a board index")
}

/// Whether a piece code names a piece the features count (not empty, not a king).
#[inline]
pub(super) fn counted(code: u8) -> bool {
    code != 0 && code & 15 != 8
}

/// The BonaPiece of the piece `code` on `sq` as perspective `p` (0 Black, 1 White)
/// sees it (`kpp_board_index`).
#[inline]
pub(super) fn board_bona(code: u8, sq: usize, p: usize) -> usize {
    let (fb, fw) = BOARD_INDEX[usize::from(code)];
    if p == 0 {
        usize::from(fb) + sq
    } else {
        usize::from(fw) + inv(sq)
    }
}

/// The BonaPiece of colour `c`'s king on `sq` as perspective `p` sees it.
#[inline]
pub(super) fn king_bona(c: usize, sq: usize, p: usize) -> usize {
    board_bona(8 + 16 * c as u8, sq, p)
}

/// The square perspective `p`'s transformer rows are keyed by: Black's king, or
/// White's turned around.
#[inline]
pub(super) fn own_king(kings: [usize; 2], p: usize) -> usize {
    if p == 0 { kings[0] } else { inv(kings[1]) }
}

/// Each perspective's king square (not inverted), or `None` with a king missing.
#[inline]
pub(super) fn kings_of(pos: &Position) -> Option<[usize; 2]> {
    let black = pos.king_square(Color::Black)?.index();
    let white = pos.king_square(Color::White)?.index();
    Some([usize::from(black), usize::from(white)])
}

/// A position's pieces, as the features read them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Snapshot {
    /// The piece code on every square, 0 where it is empty; the padding stays 0.
    pub(super) codes: [u8; CODES],
    pub(super) occupied: Bitboard,
    /// The occupied squares without the kings (every king, not only the two the
    /// features key on: the reference skips each one).
    pub(super) non_king: Bitboard,
    /// Black's hand, then White's.
    pub(super) hands: [Hand; 2],
}

impl Snapshot {
    pub(super) const EMPTY: Snapshot = Snapshot {
        codes: [0; CODES],
        occupied: Bitboard::EMPTY,
        non_king: Bitboard::EMPTY,
        hands: [Hand::empty(); 2],
    };

    /// Reads `pos` and returns how many non-king pieces it has, board and hands.
    pub(super) fn observe(&mut self, pos: &Position) -> usize {
        let board = pos.board();
        let occupied = board.occupied();
        let kings = board.pieces_pattern(Color::Black, pat::KING)
            | board.pieces_pattern(Color::White, pat::KING);
        self.codes = *board.threat_codes();
        self.occupied = occupied;
        self.non_king = occupied.and_not(kings);
        self.hands = [*pos.hand(Color::Black), *pos.hand(Color::White)];
        let held = self.hands[0].total() + self.hands[1].total();
        self.non_king.popcount() as usize + held
    }

    #[inline]
    pub(super) fn changed(&self, other: &Snapshot) -> Bitboard {
        self.changed_codes(&other.codes)
    }

    /// The squares whose piece differs between `self` and `other`, empty included.
    #[inline]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    pub(super) fn changed_codes(&self, other: &[u8; CODES]) -> Bitboard {
        use std::arch::x86_64::*;
        // 末尾は56〜87。重なる8升はORで統合し、盤外は常に一致する。
        let diff = |i: usize| unsafe {
            // 各配列は88バイトあり、3回の読み出しはすべてその範囲内。
            let a = _mm256_loadu_si256(self.codes.as_ptr().add(i).cast());
            let b = _mm256_loadu_si256(other.as_ptr().add(i).cast());
            !_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) as u32 as u128
        };
        Bitboard::from_raw(diff(0) | diff(32) << 32 | diff(56) << 56)
    }

    #[inline]
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    pub(super) fn changed_codes(&self, other: &[u8; CODES]) -> Bitboard {
        use std::arch::aarch64::*;
        const MASK_BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        unsafe {
            let mask = vld1q_u8(MASK_BITS.as_ptr());
            let (sp, op) = (self.codes.as_ptr(), other.as_ptr());
            let diff =
                |i: usize| vbicq_u8(mask, vceqq_u8(vld1q_u8(sp.add(i)), vld1q_u8(op.add(i))));
            let p01 = vpaddq_u8(diff(0), diff(16));
            let p23 = vpaddq_u8(diff(32), diff(48));
            let p45 = vpaddq_u8(diff(64), diff(72));
            let q0123 = vpaddq_u8(p01, p23);
            let q45 = vpaddq_u8(p45, p45);
            let packed = vreinterpretq_u64_u8(vpaddq_u8(q0123, q45));
            let lo = vgetq_lane_u64::<0>(packed) as u128;
            let hi = vgetq_lane_u64::<1>(packed) as u128;
            Bitboard::from_raw(lo | ((hi & 0xffff) << 64) | (((hi >> 16) & 0xffff) << 72))
        }
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    pub(super) fn changed_codes(&self, other: &[u8; CODES]) -> Bitboard {
        const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
        const HIGH: u64 = 0x8080_8080_8080_8080;
        let mut changed = Bitboard::EMPTY;
        let words = self.codes.as_chunks::<8>().0.iter();
        for (w, (a, b)) in words.zip(other.as_chunks::<8>().0).enumerate() {
            let x = u64::from_le_bytes(*a) ^ u64::from_le_bytes(*b);
            if x == 0 {
                continue;
            }
            // The top bit of every byte that is not zero.
            let mut bytes = (((x & LOW) + LOW) | x) & HIGH;
            while bytes != 0 {
                let index = 8 * w + bytes.trailing_zeros() as usize / 8;
                changed |= Bitboard::from_square(square(index));
                bytes &= bytes - 1;
            }
        }
        changed
    }

    // 玉が同じ視点は前後で変化した駒と持駒に限って加減算する。
    // old がない視点は空盤との差を取る。両視点とも反転前の升を使う。
    pub(super) fn units(
        &self,
        model: &Model,
        kings: [usize; 2],
        old: Option<(&Self, [i32; 2], Bitboard, [bool; 2])>,
    ) -> [i32; 2] {
        assert!(model.units.len() >= SQ_NB * PIECE_DIMS);
        let black = unsafe {
            model
                .units
                .get_unchecked(kings[0] * PIECE_DIMS..(kings[0] + 1) * PIECE_DIMS)
        };
        let white = unsafe {
            let wk = inv(kings[1]);
            model
                .units
                .get_unchecked(wk * PIECE_DIMS..(wk + 1) * PIECE_DIMS)
        };
        let (a, sb, sw, changed) = match old {
            Some((a, [sb, sw], changed, [true, true])) => (a, sb, sw, changed),
            Some((a, prev, changed, keep)) => {
                let b = if keep[0] {
                    self.units_one(black, false, a, prev[0], changed)
                } else {
                    self.units_one(black, false, &Self::EMPTY, 0, self.non_king)
                };
                let w = if keep[1] {
                    self.units_one(white, true, a, prev[1], changed)
                } else {
                    self.units_one(white, true, &Self::EMPTY, 0, self.non_king)
                };
                return [b, w];
            }
            None => (&Self::EMPTY, 0, 0, self.non_king),
        };
        self.units_both_inner(black, white, a, sb, sw, changed)
    }

    /// Fast path when both kings are unchanged between `a` and `self`.
    #[inline(always)]
    pub(super) fn units_both_keep(
        &self,
        model: &Model,
        kings: [usize; 2],
        a: &Self,
        prev: [i32; 2],
        changed: Bitboard,
    ) -> [i32; 2] {
        debug_assert!(model.units.len() >= SQ_NB * PIECE_DIMS);
        let black = unsafe {
            model
                .units
                .get_unchecked(kings[0] * PIECE_DIMS..(kings[0] + 1) * PIECE_DIMS)
        };
        let white = unsafe {
            let wk = inv(kings[1]);
            model
                .units
                .get_unchecked(wk * PIECE_DIMS..(wk + 1) * PIECE_DIMS)
        };
        self.units_both_inner(black, white, a, prev[0], prev[1], changed)
    }

    #[inline(always)]
    fn units_both_inner(
        &self,
        black: &[i16],
        white: &[i16],
        a: &Self,
        mut sb: i32,
        mut sw: i32,
        changed: Bitboard,
    ) -> [i32; 2] {
        for sq in changed.squares() {
            let i = sq.index() as usize;
            let was = a.codes[i];
            if counted(was) {
                let (fb, fw) = unsafe { *BOARD_INDEX.get_unchecked(was as usize) };
                sb -= unsafe { i32::from(*black.get_unchecked(fb as usize + i)) };
                sw -= unsafe { i32::from(*white.get_unchecked(fw as usize + inv(i))) };
            }
            let is = self.codes[i];
            if counted(is) {
                let (fb, fw) = unsafe { *BOARD_INDEX.get_unchecked(is as usize) };
                sb += unsafe { i32::from(*black.get_unchecked(fb as usize + i)) };
                sw += unsafe { i32::from(*white.get_unchecked(fw as usize + inv(i))) };
            }
        }
        for c in 0..2 {
            let ra = a.hands[c].raw();
            let rb = self.hands[c].raw();
            let mut diff = ra ^ rb;
            while diff != 0 {
                let k = (diff.trailing_zeros() >> 3) as usize;
                diff &= !(0xffu64 << (k * 8));
                let (f, e) = unsafe { *HAND_BY_KIND.get_unchecked(k) };
                let (fb, fw) = if c == 0 { (f, e) } else { (e, f) };
                let was = ((ra >> (k * 8)) & 0xff) as u8;
                let is = ((rb >> (k * 8)) & 0xff) as u8;
                for i in is..was {
                    sb -= unsafe { i32::from(*black.get_unchecked((fb + i as u16) as usize)) };
                    sw -= unsafe { i32::from(*white.get_unchecked((fw + i as u16) as usize)) };
                }
                for i in was..is {
                    sb += unsafe { i32::from(*black.get_unchecked((fb + i as u16) as usize)) };
                    sw += unsafe { i32::from(*white.get_unchecked((fw + i as u16) as usize)) };
                }
            }
        }
        [sb, sw]
    }

    #[inline]
    fn units_one(
        &self,
        table: &[i16],
        is_white: bool,
        a: &Self,
        mut sum: i32,
        changed: Bitboard,
    ) -> i32 {
        for sq in changed.squares() {
            let i = sq.index() as usize;
            let s = if is_white { inv(i) } else { i };
            let was = a.codes[i];
            if counted(was) {
                let (fb, fw) = unsafe { *BOARD_INDEX.get_unchecked(was as usize) };
                let base = if is_white { fw } else { fb } as usize;
                sum -= unsafe { i32::from(*table.get_unchecked(base + s)) };
            }
            let is = self.codes[i];
            if counted(is) {
                let (fb, fw) = unsafe { *BOARD_INDEX.get_unchecked(is as usize) };
                let base = if is_white { fw } else { fb } as usize;
                sum += unsafe { i32::from(*table.get_unchecked(base + s)) };
            }
        }
        for c in 0..2 {
            if self.hands[c] == a.hands[c] {
                continue;
            }
            for &(kind, f, e) in &HAND_INDEX {
                let base = if (c == 0) != is_white { f } else { e };
                let (was, is) = (a.hands[c].count(kind), self.hands[c].count(kind));
                for i in is..was {
                    sum -= unsafe { i32::from(*table.get_unchecked((base + i as u16) as usize)) };
                }
                for i in was..is {
                    sum += unsafe { i32::from(*table.get_unchecked((base + i as u16) as usize)) };
                }
            }
        }
        sum
    }

    /// Converts quantized `units` to `f32` progress when safely away from any
    /// bucket threshold, falling back to exact `f32` summation near boundaries.
    #[inline(always)]
    pub(super) fn progress_from_units(
        &self,
        model: &Model,
        kings: [usize; 2],
        units: [i32; 2],
    ) -> f32 {
        let sum = units[0] + units[1];
        let au = sum.abs();
        if au > 64
            && (au - 16_739).abs() > 65
            && (au - 35_999).abs() > 65
            && (au - 63_764).abs() > 65
        {
            let p = sum as f32 * (1.0 / 32_768.0);
            #[cfg(test)]
            {
                let exact = self.progress(model, kings);
                for &th in &super::eval::THRESHOLDS {
                    assert_eq!(exact >= th, p >= th);
                }
            }
            return p;
        }
        self.progress(model, kings)
    }

    /// The reference's progress sum for this position with the kings on `kings`.
    pub(super) fn progress(&self, model: &Model, kings: [usize; 2]) -> f32 {
        let black = &model.king_piece[kings[0] * PIECE_DIMS..][..PIECE_DIMS];
        let white = &model.king_piece[inv(kings[1]) * PIECE_DIMS..][..PIECE_DIMS];
        let mut sum = 0.0f32;
        for sq in self.non_king.squares() {
            let sq = usize::from(sq.index());
            let (fb, fw) = BOARD_INDEX[usize::from(self.codes[sq])];
            sum += black[usize::from(fb) + sq];
            sum += white[usize::from(fw) + inv(sq)];
        }
        for (c, hand) in self.hands.iter().enumerate() {
            for &(kind, f, e) in &HAND_INDEX {
                let (fb, fw) = if c == 0 { (f, e) } else { (e, f) };
                for i in 0..usize::from(hand.count(kind)) {
                    sum += black[usize::from(fb) + i];
                    sum += white[usize::from(fw) + i];
                }
            }
        }
        sum
    }
}

const _: () = assert!(CODES >= SQ_NB && CODES.is_multiple_of(8));
