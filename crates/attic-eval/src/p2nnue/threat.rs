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

mod numbering;
#[cfg(test)]
mod tests;

use attic_state::bitboard::{
    bishop_attacks, dragon_attacks, gold_attacks, horse_attacks, knight_attacks, lance_attacks,
    pawn_attacks, rook_attacks, silver_attacks,
};
use attic_state::board::pat;
use attic_state::{Bitboard, Color, Position};
#[cfg(test)]
use attic_state::{Piece, PieceKind, Square};

#[cfg(test)]
use numbering::{ATTACKS_PER_CLASS, CLASSES};
use numbering::{Tables, tables};

/// Rows of one threat table.
pub(super) const THREAT_DIM: usize = 216_720;
/// Columns of a threat row (the width of the threat accumulator).
pub(super) const THREAT_OUT: usize = 64;
/// Edges a position can have at most: 38 attackers reaching at most 8 targets each.
pub(super) const MAX_EDGES: usize = 320;

/// Build the numbering tables now rather than on the first evaluation.
pub(super) fn init() {
    tables();
}

/// The class of a non-king piece.
#[cfg(test)]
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
#[cfg(test)]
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
        }
        (PieceKind::Bishop, false) => bishop_attacks(sq, occ),
        (PieceKind::Rook, false) => rook_attacks(sq, occ),
        (PieceKind::Bishop, true) => horse_attacks(sq, occ),
        (PieceKind::Rook, true) => dragon_attacks(sq, occ),
        (PieceKind::King, _) => attic_state::bitboard::king_attacks(c, sq),
    }
}

/// Every piece's attack set, by square, with each non-king piece's code
/// `class << 1 | colour` (the threat class is the board's attack pattern, which
/// numbers the nine non-king classes the same way).
pub(super) struct BoardAttacks {
    pub(super) att: [Bitboard; 81],
    pub(super) code: [u8; 81],
    pub(super) nonking: Bitboard,
}

impl BoardAttacks {
    pub(super) const fn new() -> Self {
        BoardAttacks {
            att: [Bitboard::EMPTY; 81],
            code: [0; 81],
            nonking: Bitboard::EMPTY,
        }
    }

    /// Fill the attack sets of `pos`'s non-king pieces, and call `each(colour,
    /// attacks)` for every piece on the board, kings included, pattern by pattern
    /// (the order is not the squares'; what `each` makes of it must not depend on
    /// the order). Only the entries of the squares in `nonking` are written, and
    /// only those are ever read, so a reused value needs no clearing.
    #[inline(always)]
    pub(super) fn fill(&mut self, pos: &Position, mut each: impl FnMut(usize, Bitboard)) {
        let board = pos.board();
        let occ = board.occupied();
        let kings = board.pieces_pattern(Color::Black, pat::KING)
            | board.pieces_pattern(Color::White, pat::KING);
        self.nonking = occ.and_not(kings);
        for c in [Color::Black, Color::White] {
            let ci = c.index();
            macro_rules! run {
                ($pattern:expr, |$sq:ident| $attacks:expr) => {
                    for $sq in board.pieces_pattern(c, $pattern).squares() {
                        let a = $attacks;
                        let i = $sq.index() as usize;
                        self.att[i] = a;
                        self.code[i] = (($pattern as u8) << 1) | ci as u8;
                        each(ci, a);
                    }
                };
            }
            run!(pat::PAWN, |sq| pawn_attacks(c, sq));
            run!(pat::LANCE, |sq| lance_attacks(c, sq, occ));
            run!(pat::KNIGHT, |sq| knight_attacks(c, sq));
            run!(pat::SILVER, |sq| silver_attacks(c, sq));
            run!(pat::GOLD, |sq| gold_attacks(c, sq));
            run!(pat::BISHOP, |sq| bishop_attacks(sq, occ));
            run!(pat::ROOK, |sq| rook_attacks(sq, occ));
            run!(pat::HORSE, |sq| horse_attacks(sq, occ));
            run!(pat::DRAGON, |sq| dragon_attacks(sq, occ));
            for sq in board.pieces_pattern(c, pat::KING).squares() {
                each(ci, attic_state::bitboard::king_attacks(c, sq));
            }
        }
    }
}

const _: () = assert!(
    pat::PAWN == 0
        && pat::LANCE == 1
        && pat::KNIGHT == 2
        && pat::SILVER == 3
        && pat::GOLD == 4
        && pat::BISHOP == 5
        && pat::ROOK == 6
        && pat::HORSE == 7
        && pat::DRAGON == 8
);

/// One edge: `from << 17 | to << 10 | ac << 6 | acolor << 5 | dc << 1 | dcolor`.
/// The squares in the high bits make a position's list ascending in the order it
/// is enumerated, so two lists diff by a merge.
pub(super) type Edge = u32;

const TO_SHIFT: u32 = 10;
const FROM_SHIFT: u32 = 17;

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

    /// Make this list `other`, copying only its edges.
    #[inline]
    pub(super) fn copy_from(&mut self, other: &EdgeList) {
        self.edges[..other.len].copy_from_slice(other.as_slice());
        self.len = other.len;
    }

    /// Enumerate the edges of `pos`.
    pub(super) fn build(&mut self, pos: &Position) {
        let mut ba = BoardAttacks::new();
        ba.fill(pos, |_, _| {});
        self.build_from(&ba);
    }

    /// The edges of the attack sets `ba` holds, from square by square in
    /// ascending order.
    #[inline(always)]
    pub(super) fn build_from(&mut self, ba: &BoardAttacks) {
        let nonking = ba.nonking;
        let mut n = 0;
        for from in nonking.squares() {
            let fi = from.index() as usize;
            let hi = ((fi as u32) << FROM_SHIFT) | (u32::from(ba.code[fi]) << 5);
            for to in (ba.att[fi] & nonking).squares() {
                let ti = to.index() as usize;
                // At most 38 attackers reach at most 8 targets each.
                self.edges[n] = hi | ((ti as u32) << TO_SHIFT) | u32::from(ba.code[ti]);
                n += 1;
            }
        }
        self.len = n;
    }
}

/// `sq` in the frame of a perspective (`persp`, turned for White) and a mirror:
/// `XF[persp * 2 + mirror][sq]`.
static XF: [[u8; 128]; 4] = {
    let mut t = [[0u8; 128]; 4];
    let mut k = 0;
    while k < 4 {
        let mut sq = 0;
        while sq < 81 {
            let mut s = if k / 2 == 1 { 80 - sq } else { sq };
            if k % 2 == 1 {
                s = (8 - s / 9) * 9 + s % 9;
            }
            t[k][sq] = s as u8;
            sq += 1;
        }
        k += 1;
    }
    t
};

/// The numbering of the edges, ready for one perspective and frame: `row` needs
/// no more than this and the edge.
#[derive(Clone, Copy)]
pub(super) struct RowMap<'t> {
    t: &'t Tables,
    xf: &'static [u8; 128],
    /// XORed into an edge's low ten bits, so they read as `a_s`, `d_s`.
    flip: u32,
}

impl<'t> RowMap<'t> {
    #[inline(always)]
    pub(super) fn new(persp: Color, mirror: bool) -> RowMap<'static> {
        let p = persp as usize;
        RowMap {
            t: tables(),
            xf: &XF[p * 2 + mirror as usize],
            flip: if p == 1 { (1 << 5) | 1 } else { 0 },
        }
    }

    /// The row `edge` has in this perspective's frame.
    #[inline(always)]
    pub(super) fn row(self, edge: Edge) -> usize {
        let low = ((edge & 0x3ff) ^ self.flip) as usize;
        let pb = self.t.pair_pattern[low];
        let pattern = (pb >> 24) as usize;
        let from = (edge >> FROM_SHIFT) as usize;
        let to = ((edge >> TO_SHIFT) & 0x7f) as usize;
        let f = self.xf[from & 0x7f] as usize;
        let g = self.xf[to] as usize;
        let order = self.t.order[pattern][f][g];
        debug_assert!(order != u8::MAX, "edge {from}->{to} outside its pattern");
        (pb & 0xff_ffff) as usize + self.t.from_offset[pattern][f] as usize + order as usize
    }
}

/// The row `edge` has for `persp` in the frame given by `mirror`.
#[inline(always)]
pub(super) fn row(edge: Edge, persp: Color, mirror: bool) -> usize {
    RowMap::new(persp, mirror).row(edge)
}

/// The edges in `new` and not in `old` into `add`, and the other way round into
/// `sub`, both lists ascending; returns how many of each. Runs the lists share
/// are skipped eight edges at a time.
#[inline(always)]
pub(super) fn diff_into(
    old: &[Edge],
    new: &[Edge],
    add: &mut [Edge; MAX_EDGES],
    sub: &mut [Edge; MAX_EDGES],
) -> (usize, usize) {
    const B: usize = 8;
    let (mut i, mut j, mut na, mut ns) = (0, 0, 0, 0);
    while i < old.len() && j < new.len() {
        if i + B <= old.len() && j + B <= new.len() {
            let a: &[Edge; B] = old[i..i + B].try_into().expect("a block");
            let b: &[Edge; B] = new[j..j + B].try_into().expect("a block");
            if a == b {
                i += B;
                j += B;
                continue;
            }
        }
        let (a, b) = (old[i], new[j]);
        if a == b {
            i += 1;
            j += 1;
        } else if a < b {
            sub[ns] = a;
            ns += 1;
            i += 1;
        } else {
            add[na] = b;
            na += 1;
            j += 1;
        }
    }
    for &e in &old[i..] {
        sub[ns] = e;
        ns += 1;
    }
    for &e in &new[j..] {
        add[na] = e;
        na += 1;
    }
    (na, ns)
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
