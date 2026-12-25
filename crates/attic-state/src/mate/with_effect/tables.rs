//! The 3x3 neighbourhood of a king as eight bits, and the tables over it
//! (`extra/long_effect.cpp`, `init_mate_1ply`).
//!
//! Bit order is the reference's `Effect8::Direct`: right-up, right, right-down, up, down,
//! left-up, left, left-down, "right" being toward file 1 and "up" toward rank 1. That is also
//! ascending square order, so walking the bits up walks the squares up.

use std::sync::LazyLock;

use crate::bitboard::{self, Bitboard};
use crate::board::{PATTERN_COUNT, pat};
use crate::color::Color;
use crate::square::Square;

/// A set of the eight directions.
pub(super) type Dirs = u8;

pub(super) const DIAGONALS: Dirs = 0b1010_0101;
pub(super) const ORTHOGONALS: Dirs = 0b0101_1010;
pub(super) const UP: usize = 3;
pub(super) const DOWN: usize = 4;

/// `(file, rank)` steps of the eight directions, then of the four knight jumps
/// (`DIRECT_RUU`, `LUU`, `RDD`, `LDD`).
const STEPS: [(i8, i8); 12] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
    (-1, -2),
    (1, -2),
    (-1, 2),
    (1, 2),
];

fn step(sq: Square, (df, dr): (i8, i8)) -> Option<Square> {
    let file = u8::try_from(sq.file() as i8 + df).ok()?;
    let rank = u8::try_from(sq.rank() as i8 + dr).ok()?;
    Square::new(file, rank)
}

/// The neighbour of `sq` in direction `dir`, which must be on the board.
#[inline]
pub(super) fn neighbour(sq: Square, dir: usize) -> Square {
    step(sq, STEPS[dir]).expect("a masked direction stays on the board")
}

/// The direction of `to` from `from` as one bit, or none if no queen line joins them
/// (`directions_of`).
#[inline]
pub(super) fn direction(from: Square, to: Square) -> Dirs {
    match bitboard::ray_dir(from, to) {
        Some((df, dr)) => {
            let cell = 3 * (df + 1) + dr + 1;
            // Cell 4 is the centre, which has no bit.
            1 << (cell - i8::from(cell > 4))
        }
        None => 0,
    }
}

/// The squares of `bb` around `sq` as eight bits. A direction off the board reads as zero.
#[inline]
pub(super) fn around8(bb: Bitboard, sq: Square) -> Dirs {
    let ring = (bb & bitboard::king_attacks(Color::Black, sq)).raw();
    let index = u32::from(sq.index());
    // The right-up neighbour is ten squares down; bring it to bit 0.
    let window = if index >= 10 {
        (ring >> (index - 10)) as u32
    } else {
        (ring << (10 - index)) as u32
    };
    ((window & 7)
        | (window >> 6 & 0b1000)
        | (window >> 7 & 0b1_0000)
        | (window >> 13 & 0b1110_0000)) as Dirs
}

/// The bits of `dirs`, lowest first.
#[inline]
pub(super) fn each(mut dirs: Dirs) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let dir = dirs.trailing_zeros() as usize;
        dirs &= dirs.wrapping_sub(1);
        (dir < 8).then_some(dir)
    })
}

/// What a piece of `color` with attack pattern `pattern` attacks from `sq` (`attacks_bb`).
pub(super) fn attacks(color: Color, pattern: usize, sq: Square, occ: Bitboard) -> Bitboard {
    match pattern {
        pat::PAWN => bitboard::pawn_attacks(color, sq),
        pat::LANCE => bitboard::lance_attacks(color, sq, occ),
        pat::KNIGHT => bitboard::knight_attacks(color, sq),
        pat::SILVER => bitboard::silver_attacks(color, sq),
        pat::GOLD => bitboard::gold_attacks(color, sq),
        pat::BISHOP => bitboard::bishop_attacks(sq, occ),
        pat::ROOK => bitboard::rook_attacks(sq, occ),
        pat::HORSE => bitboard::horse_attacks(sq, occ),
        pat::DRAGON => bitboard::dragon_attacks(sq, occ),
        _ => bitboard::king_attacks(color, sq),
    }
}

/// The directions a piece slides in; horses and dragons as bishops and rooks
/// (`long_effect_of`).
#[inline]
pub(super) fn slides(color: Color, pattern: usize) -> Dirs {
    match pattern {
        pat::LANCE if color == Color::Black => 1 << UP,
        pat::LANCE => 1 << DOWN,
        pat::BISHOP | pat::HORSE => DIAGONALS,
        pat::ROOK | pat::DRAGON => ORTHOGONALS,
        _ => 0,
    }
}

/// Everything here is seen from the king.
pub(super) struct Tables {
    /// `[colour][pattern][dir]`: neighbours a piece standing in direction `dir` leaves alone
    /// (`piece_effect_not`).
    pub(super) unattacked: [[[Dirs; 8]; PATTERN_COUNT]; Color::COUNT],
    /// `[colour][pattern]`: neighbours from which a piece checks (`piece_check_around8`).
    pub(super) checks: [[Dirs; PATTERN_COUNT]; Color::COUNT],
    /// `[colour][pattern][free]`: neighbours where a piece attacks all of the king's `free`
    /// squares. This is the reference's `mate1ply_drop_tbl`, one row per piece in place of
    /// one entry per pair of masks: its `hand_kind` has a piece's bit when this row meets
    /// the squares open to a drop.
    pub(super) seals: [[[Dirs; 256]; PATTERN_COUNT]; Color::COUNT],
    /// `[place][dirs]`: neighbours a slider running in `dirs` stops reaching when a piece is
    /// put on `place`, one of the eight directions or four knight jumps (`cutoff_directions`).
    pub(super) cutoff: [[Dirs; 256]; 12],
}

pub(super) static TABLES: LazyLock<Box<Tables>> = LazyLock::new(build);

fn build() -> Box<Tables> {
    let mut t = Box::new(Tables {
        unattacked: [[[0; 8]; PATTERN_COUNT]; Color::COUNT],
        checks: [[0; PATTERN_COUNT]; Color::COUNT],
        seals: [[[0; 256]; PATTERN_COUNT]; Color::COUNT],
        cutoff: [[0; 256]; 12],
    });
    let king = Square::new(4, 4).expect("5e is a square");
    for color in [Color::Black, Color::White] {
        let c = color.index();
        for pattern in 0..PATTERN_COUNT {
            let from_king = attacks(color.flip(), pattern, king, Bitboard::EMPTY);
            t.checks[c][pattern] = around8(from_king, king);
            for dir in 0..8 {
                let reach = attacks(color, pattern, neighbour(king, dir), Bitboard::EMPTY);
                let unattacked = !around8(reach, king);
                t.unattacked[c][pattern][dir] = unattacked;
                for free in 0..256 {
                    let seals = unattacked & free as Dirs == 0;
                    t.seals[c][pattern][free] |= Dirs::from(seals) << dir;
                }
            }
        }
    }
    for (row, &place) in t.cutoff.iter_mut().zip(&STEPS) {
        let place = step(king, place).expect("two ranks from 5e is on the board");
        for (dirs, lost) in row.iter_mut().enumerate() {
            for dir in each(dirs as Dirs) {
                // Three steps cross the neighbourhood from any `place`.
                let ray =
                    std::iter::successors(step(place, STEPS[dir]), |&sq| step(sq, STEPS[dir]));
                for sq in ray.take(3) {
                    *lost |= around8(Bitboard::from_square(sq), king);
                }
            }
        }
    }
    t
}
