//! Board snapshot (piece codes, occupancy, hands, and entering-king counts)
//! used for position-to-position incremental feature differencing.

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    target_arch = "aarch64"
)))]
use attic_state::Square;
use attic_state::board::pat;
use attic_state::{Bitboard, Color, Hand, Position};

use super::model::SQ_NB;
use super::pieces::{EkCounts, count_ek};

pub const CODES: usize = 88;

/// Rotate square 180 degrees (`SQ_NB - 1 - sq`).
#[inline]
pub const fn inv(sq: usize) -> usize {
    SQ_NB - 1 - sq
}

/// Mirror square horizontally (`file -> 8 - file`, rank unchanged).
#[inline]
pub const fn mir(sq: usize) -> usize {
    (8 - sq / 9) * 9 + sq % 9
}

/// Each perspective's king square (uninverted), or `None` if a king is missing.
#[inline]
pub fn kings_of(pos: &Position) -> Option<[usize; 2]> {
    let black = pos.king_square(Color::Black)?.index();
    let white = pos.king_square(Color::White)?.index();
    Some([usize::from(black), usize::from(white)])
}

/// Packed king-pair identifier (`black * 81 + white`).
#[inline]
pub const fn king_pair_id(kings: [usize; 2]) -> u16 {
    (kings[0] * SQ_NB + kings[1]) as u16
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    /// YaneuraOu piece code on each square (`0..81`), zero-padded to 88 bytes.
    pub codes: [u8; CODES],
    pub occupied: Bitboard,
    pub non_king: Bitboard,
    pub hands: [Hand; 2],
    pub ek_state: EkCounts,
}

impl Snapshot {
    pub const EMPTY: Self = Self {
        codes: [0; CODES],
        occupied: Bitboard::EMPTY,
        non_king: Bitboard::EMPTY,
        hands: [Hand::empty(); 2],
        ek_state: EkCounts(0),
    };

    /// Captures `pos` into `self` (without recomputing `ek_state` unless `record_ek` is set).
    #[inline]
    pub fn record(&mut self, pos: &Position, record_ek: bool) {
        let board = pos.board();
        let occupied = board.occupied();
        let kings = board.pieces_pattern(Color::Black, pat::KING)
            | board.pieces_pattern(Color::White, pat::KING);
        self.codes = *board.threat_codes();
        self.occupied = occupied;
        self.non_king = occupied.and_not(kings);
        self.hands = [*pos.hand(Color::Black), *pos.hand(Color::White)];
        if record_ek {
            self.ek_state = count_ek(pos);
        }
    }

    #[inline]
    pub fn changed(&self, other: &Self) -> Bitboard {
        self.changed_codes(&other.codes)
    }

    /// Bitboard of squares whose piece code differs between `self` and `other`.
    #[inline]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    pub fn changed_codes(&self, other: &[u8; CODES]) -> Bitboard {
        use std::arch::x86_64::*;
        let diff = |i: usize| unsafe {
            let a = _mm256_loadu_si256(self.codes.as_ptr().add(i).cast());
            let b = _mm256_loadu_si256(other.as_ptr().add(i).cast());
            !_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) as u32 as u128
        };
        Bitboard::from_raw(diff(0) | (diff(32) << 32) | (diff(56) << 56))
    }

    #[inline]
    #[cfg(target_arch = "aarch64")]
    pub fn changed_codes(&self, other: &[u8; CODES]) -> Bitboard {
        use std::arch::aarch64::*;
        const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        unsafe {
            let bits = vld1q_u8(BITS.as_ptr());
            let sp = self.codes.as_ptr();
            let op = other.as_ptr();
            let diff16 = |i: usize| -> u128 {
                let a = vld1q_u8(sp.add(i));
                let b = vld1q_u8(op.add(i));
                let m = vandq_u8(vmvnq_u8(vceqq_u8(a, b)), bits);
                u128::from(vaddv_u8(vget_low_u8(m))) | (u128::from(vaddv_u8(vget_high_u8(m))) << 8)
            };
            Bitboard::from_raw(
                diff16(0)
                    | (diff16(16) << 16)
                    | (diff16(32) << 32)
                    | (diff16(48) << 48)
                    | (diff16(64) << 64)
                    | (diff16(72) << 72),
            )
        }
    }

    #[inline]
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        target_arch = "aarch64"
    )))]
    pub fn changed_codes(&self, other: &[u8; CODES]) -> Bitboard {
        const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
        const HIGH: u64 = 0x8080_8080_8080_8080;
        let mut changed = Bitboard::EMPTY;
        let a_chunks = self.codes.as_chunks::<8>().0;
        let b_chunks = other.as_chunks::<8>().0;
        for (w, (a, b)) in a_chunks.iter().zip(b_chunks.iter()).enumerate() {
            let x = u64::from_le_bytes(*a) ^ u64::from_le_bytes(*b);
            if x == 0 {
                continue;
            }
            let mut bytes = (((x & LOW) + LOW) | x) & HIGH;
            while bytes != 0 {
                let index = 8 * w + (bytes.trailing_zeros() as usize / 8);
                changed |=
                    Bitboard::from_square(Square::from_index(index as u8).expect("valid sq"));
                bytes &= bytes - 1;
            }
        }
        changed
    }
}
