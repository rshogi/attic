//! The threat features of p2shogi's network (`ThreatProfile 0`, the full profile):
//! every pair of an attacker and a target, kings excluded on both sides, for both
//! perspectives, 216,720 rows of 64 `i8` columns, in four tables chosen by the
//! layer stack's group.
//!
//! An edge is a non-king piece and a non-king piece it attacks on the board as it
//! stands: a step piece by its steps, a slider along its rays up to and including
//! the first piece in the way. Nothing is excluded and nothing is capped, so both
//! perspectives see the same edges and differ only in how they number them:
//!
//! ```text
//! row = pair_base[as][ac][ds][dc] + from_offset[pattern][s'] + order[pattern][s'][t']
//! ```
//!
//! `as` / `ds` say whether the attacker / the target is the other side's, `ac` / `dc`
//! are the classes (pawn, lance, knight, silver, gold-like, bishop, rook, horse,
//! dragon), `s'` / `t'` the squares in the perspective's frame (turned for White,
//! then mirrored when its own king stands on files 6 to 9), and `pattern` is the
//! class's empty-board move set: for the five directional classes a separate one
//! when the attacker moves toward rank 9 in that frame, i.e. when it is the other
//! side's.
//!
//! Ported from `p2nnue_threat.h` (`Tables`, `attacks_empty_board`) and
//! `p2nnue.cpp` (`for_each_threat_feature`).

use std::sync::OnceLock;

use attic_state::bitboard::{
    bishop_attacks, dragon_attacks, gold_attacks, horse_attacks, knight_attacks, lance_attacks,
    pawn_attacks, rook_attacks, silver_attacks,
};
use attic_state::{Bitboard, Color, Piece, PieceKind, Position, Square};

use super::features::{mirror_file, orient};

/// Rows of one threat table.
pub(super) const THREAT_DIM: usize = 216_720;
/// Columns of a threat row (the width of the threat accumulator).
pub(super) const THREAT_OUT: usize = 64;
/// Edges a position can have at most: 38 attackers reaching at most 8 targets each.
pub(super) const MAX_EDGES: usize = 320;

const CLASSES: usize = 9;
const PATTERNS: usize = 14;
const ATTACKS_PER_CLASS: [usize; CLASSES] = [72, 324, 112, 328, 416, 816, 1296, 1104, 1552];

pub(super) struct Tables {
    pair_base: [u32; 2 * CLASSES * 2 * CLASSES],
    from_offset: [[u32; 81]; PATTERNS],
    order: Box<[[[u8; 81]; 81]; PATTERNS]>,
}

/// The squares a piece of class `tc` moving toward rank 1 (`black`) or rank 9
/// reaches from `from` on an empty board, in ascending square order.
fn attacks_empty_board(tc: usize, black: bool, from: usize) -> Vec<usize> {
    let file = (from / 9) as i32;
    let rank = (from % 9) as i32;
    let fwd = if black { -1 } else { 1 };
    let mut out = Vec::new();
    let push = |f: i32, r: i32, out: &mut Vec<usize>| {
        if (0..9).contains(&f) && (0..9).contains(&r) {
            out.push((f * 9 + r) as usize);
        }
    };
    let slide = |df: i32, dr: i32, out: &mut Vec<usize>| {
        let (mut f, mut r) = (file + df, rank + dr);
        while (0..9).contains(&f) && (0..9).contains(&r) {
            out.push((f * 9 + r) as usize);
            f += df;
            r += dr;
        }
    };
    match tc {
        0 => push(file, rank + fwd, &mut out),
        1 => slide(0, fwd, &mut out),
        2 => {
            push(file - 1, rank + 2 * fwd, &mut out);
            push(file + 1, rank + 2 * fwd, &mut out);
        },
        3 => {
            for df in -1..=1 {
                push(file + df, rank + fwd, &mut out);
            }
            push(file - 1, rank - fwd, &mut out);
            push(file + 1, rank - fwd, &mut out);
        },
        4 => {
            for df in -1..=1 {
                push(file + df, rank + fwd, &mut out);
            }
            push(file - 1, rank, &mut out);
            push(file + 1, rank, &mut out);
            push(file, rank - fwd, &mut out);
        },
        5 | 7 => {
            for (df, dr) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                slide(df, dr, &mut out);
            }
            if tc == 7 {
                for (df, dr) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    push(file + df, rank + dr, &mut out);
                }
            }
        },
        6 | 8 => {
            for (df, dr) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                slide(df, dr, &mut out);
            }
            if tc == 8 {
                for (df, dr) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                    push(file + df, rank + dr, &mut out);
                }
            }
        },
        _ => unreachable!("nine threat classes"),
    }
    out.sort_unstable();
    out
}

pub(super) fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut pair_base = [0u32; 2 * CLASSES * 2 * CLASSES];
        let mut cumulative = 0u32;
        for a_s in 0..2 {
            for ac in 0..CLASSES {
                for d_s in 0..2 {
                    for dc in 0..CLASSES {
                        pair_base[a_s * 162 + ac * 18 + d_s * 9 + dc] = cumulative;
                        cumulative += ATTACKS_PER_CLASS[ac] as u32;
                    }
                }
            }
        }
        assert_eq!(cumulative as usize, THREAT_DIM);
        let mut from_offset = [[0u32; 81]; PATTERNS];
        let mut order = Box::new([[[u8::MAX; 81]; 81]; PATTERNS]);
        for (tc, &per_class) in ATTACKS_PER_CLASS.iter().enumerate() {
            let mut build = |black: bool, pattern: usize| {
                let mut cum = 0u32;
                for from in 0..81 {
                    from_offset[pattern][from] = cum;
                    let targets = attacks_empty_board(tc, black, from);
                    for (i, &t) in targets.iter().enumerate() {
                        order[pattern][from][t] = i as u8;
                    }
                    cum += targets.len() as u32;
                }
                assert_eq!(cum as usize, per_class);
            };
            build(true, tc);
            if tc <= 4 {
                build(false, CLASSES + tc);
            }
        }
        Tables {
            pair_base,
            from_offset,
            order,
        }
    })
}

/// Build the numbering tables now rather than on the first evaluation.
pub(super) fn init() {
    tables();
}

/// The class of a non-king piece.
#[inline(always)]
fn class_of(piece: Piece) -> u32 {
    match (piece.kind, piece.promoted) {
        (PieceKind::Pawn, false) => 0,
        (PieceKind::Lance, false) => 1,
        (PieceKind::Knight, false) => 2,
        (PieceKind::Silver, false) => 3,
        (PieceKind::Gold, _)
        | (PieceKind::Pawn | PieceKind::Lance | PieceKind::Knight | PieceKind::Silver, true) => 4,
        (PieceKind::Bishop, false) => 5,
        (PieceKind::Rook, false) => 6,
        (PieceKind::Bishop, true) => 7,
        (PieceKind::Rook, true) => 8,
        (PieceKind::King, _) => unreachable!("a king is neither an attacker nor a target"),
    }
}

/// What `piece` on `sq` attacks with `occ` on the board, blockers included.
#[inline(always)]
pub(super) fn attacks_of(piece: Piece, sq: Square, occ: Bitboard) -> Bitboard {
    let c = piece.color;
    match (piece.kind, piece.promoted) {
        (PieceKind::Pawn, false) => pawn_attacks(c, sq),
        (PieceKind::Lance, false) => lance_attacks(c, sq, occ),
        (PieceKind::Knight, false) => knight_attacks(c, sq),
        (PieceKind::Silver, false) => silver_attacks(c, sq),
        (PieceKind::Gold, _)
        | (PieceKind::Pawn | PieceKind::Lance | PieceKind::Knight | PieceKind::Silver, true) => {
            gold_attacks(c, sq)
        },
        (PieceKind::Bishop, false) => bishop_attacks(sq, occ),
        (PieceKind::Rook, false) => rook_attacks(sq, occ),
        (PieceKind::Bishop, true) => horse_attacks(sq, occ),
        (PieceKind::Rook, true) => dragon_attacks(sq, occ),
        (PieceKind::King, _) => attic_state::bitboard::king_attacks(c, sq),
    }
}

/// One edge: `(from << 17) | (to << 10) | ac << 6 | acolor << 5 | dc << 1 | dcolor`.
/// The key in the high bits makes a position's list ascending in the order it is
/// enumerated, so two lists diff by a merge, and unpacks without division.
pub(super) type Edge = u32;

/// A position's edges, ascending.
#[derive(Clone)]
pub(super) struct EdgeList {
    pub(super) len: usize,
    pub(super) edges: [Edge; MAX_EDGES],
}

impl EdgeList {
    pub(super) const fn new() -> Self {
        EdgeList {
            len: 0,
            edges: [0; MAX_EDGES],
        }
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[Edge] {
        &self.edges[..self.len]
    }

    /// Enumerate the edges of `pos`.
    pub(super) fn build(&mut self, pos: &Position) {
        let board = pos.board();
        let occ = board.occupied();
        let mut nonking = occ;
        for c in [Color::Black, Color::White] {
            if let Some(k) = pos.king_square(c) {
                nonking.clear(k);
            }
        }
        self.len = 0;
        for from in nonking.squares() {
            let pc = board.get(from).expect("occupied square holds a piece");
            self.push_from(pos, pc, from, attacks_of(pc, from, occ) & nonking);
        }
    }

    /// The non-king pieces of `pos` on `targets`: the edges from `pc` on `from`,
    /// appended. Called in ascending order of `from`, it keeps the list ascending.
    #[inline(always)]
    pub(super) fn push_from(&mut self, pos: &Position, pc: Piece, from: Square, targets: Bitboard) {
        let board = pos.board();
        let a_bits = (class_of(pc) << 6) | ((pc.color as u32) << 5);
        let fk = (u32::from(from.index()) << 17) | a_bits;
        let mut n = self.len;
        for to in targets.squares() {
            let tp = board.get(to).expect("occupied square holds a piece");
            self.edges[n] =
                fk | (u32::from(to.index()) << 10) | (class_of(tp) << 1) | tp.color as u32;
            n += 1;
        }
        self.len = n;
    }
}

/// The row `edge` has for `persp` in the frame given by `mirror`, using a
/// caller-cached `Tables` reference to avoid repeated `OnceLock` checks.
#[inline(always)]
pub(super) fn row_with(t: &Tables, edge: Edge, persp: Color, mirror: bool) -> usize {
    let from = (edge >> 17) as usize;
    let to = ((edge >> 10) & 0x7f) as usize;
    let ac = ((edge >> 6) & 0xf) as usize;
    let acol = (edge >> 5) & 1;
    let dc = ((edge >> 1) & 0xf) as usize;
    let dcol = edge & 1;
    let p = persp as u32;
    let a_s = usize::from(acol != p);
    let d_s = usize::from(dcol != p);
    let pattern = if a_s == 1 && ac <= 4 {
        CLASSES + ac
    } else {
        ac
    };
    let mut f = orient(from, persp);
    let mut g = orient(to, persp);
    if mirror {
        f = mirror_file(f);
        g = mirror_file(g);
    }
    let order = t.order[pattern][f][g];
    debug_assert!(order != u8::MAX, "edge {from}->{to} outside its pattern");
    t.pair_base[a_s * 162 + ac * 18 + d_s * 9 + dc] as usize
        + t.from_offset[pattern][f] as usize
        + order as usize
}

/// The row `edge` has for `persp` in the frame given by `mirror`.
#[inline(always)]
pub(super) fn row(edge: Edge, persp: Color, mirror: bool) -> usize {
    row_with(tables(), edge, persp, mirror)
}

/// Call `f(edge, -1)` for each edge in `old` and not in `new` and `f(edge, 1)` for
/// each the other way round; both lists ascending.
#[inline]
pub(super) fn diff(old: &[Edge], new: &[Edge], mut f: impl FnMut(Edge, i16)) {
    let (mut i, mut j) = (0, 0);
    while i < old.len() && j < new.len() {
        let (a, b) = (old[i], new[j]);
        if a == b {
            i += 1;
            j += 1;
        } else if a < b {
            f(a, -1);
            i += 1;
        } else {
            f(b, 1);
            j += 1;
        }
    }
    old[i..].iter().for_each(|&e| f(e, -1));
    new[j..].iter().for_each(|&e| f(e, 1));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_cover_the_full_profile() {
        let t = tables();
        assert_eq!(t.pair_base[323] as usize + ATTACKS_PER_CLASS[8], THREAT_DIM);
    }
}
