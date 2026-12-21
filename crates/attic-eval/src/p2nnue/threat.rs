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
use attic_state::board::pat;
use attic_state::{Bitboard, Color, Position};
#[cfg(test)]
use attic_state::{Piece, PieceKind, Square};

/// Rows of one threat table.
pub(super) const THREAT_DIM: usize = 216_720;
/// Columns of a threat row (the width of the threat accumulator).
pub(super) const THREAT_OUT: usize = 64;
/// Edges a position can have at most: 38 attackers reaching at most 8 targets each.
pub(super) const MAX_EDGES: usize = 320;

const CLASSES: usize = 9;
const PATTERNS: usize = 14;
const ATTACKS_PER_CLASS: [usize; CLASSES] = [72, 324, 112, 328, 416, 816, 1296, 1104, 1552];

struct Tables {
    #[cfg_attr(not(test), allow(dead_code))]
    pair_base: [u32; 2 * CLASSES * 2 * CLASSES],
    /// By an edge's low ten bits as a perspective reads them (`a_s << 5 | d_s`
    /// in place of the colours): `pattern << 24 | pair_base`.
    pair_pattern: Box<[u32; 1024]>,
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
        }
        3 => {
            for df in -1..=1 {
                push(file + df, rank + fwd, &mut out);
            }
            push(file - 1, rank - fwd, &mut out);
            push(file + 1, rank - fwd, &mut out);
        }
        4 => {
            for df in -1..=1 {
                push(file + df, rank + fwd, &mut out);
            }
            push(file - 1, rank, &mut out);
            push(file + 1, rank, &mut out);
            push(file, rank - fwd, &mut out);
        }
        5 | 7 => {
            for (df, dr) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                slide(df, dr, &mut out);
            }
            if tc == 7 {
                for (df, dr) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    push(file + df, rank + dr, &mut out);
                }
            }
        }
        6 | 8 => {
            for (df, dr) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                slide(df, dr, &mut out);
            }
            if tc == 8 {
                for (df, dr) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                    push(file + df, rank + dr, &mut out);
                }
            }
        }
        _ => unreachable!("nine threat classes"),
    }
    out.sort_unstable();
    out
}

fn tables() -> &'static Tables {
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
        let mut pair_pattern = Box::new([0u32; 1024]);
        for (low, v) in pair_pattern.iter_mut().enumerate() {
            let ac = (low >> 6) & 0xf;
            let a_s = (low >> 5) & 1;
            let dc = (low >> 1) & 0xf;
            let d_s = low & 1;
            if ac >= CLASSES || dc >= CLASSES {
                continue;
            }
            let pattern = if a_s == 1 && ac <= 4 {
                CLASSES + ac
            } else {
                ac
            };
            *v = ((pattern as u32) << 24) | pair_base[a_s * 162 + ac * 18 + d_s * 9 + dc];
        }
        Tables {
            pair_base,
            pair_pattern,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p2nnue::features::{mirror_file, orient};

    #[test]
    fn tables_cover_the_full_profile() {
        let t = tables();
        assert_eq!(t.pair_base[323] as usize + ATTACKS_PER_CLASS[8], THREAT_DIM);
    }

    /// The edges as the reference enumerates them, square by square, as
    /// `(from, to, attacker, target)`.
    fn reference_edges(pos: &Position) -> Vec<(usize, usize, Piece, Piece)> {
        let board = pos.board();
        let occ = board.occupied();
        let mut nonking = occ;
        for c in [Color::Black, Color::White] {
            if let Some(k) = pos.king_square(c) {
                nonking.clear(k);
            }
        }
        let mut out = Vec::new();
        for from in nonking.squares() {
            let pc = board.get(from).unwrap();
            for to in (attacks_of(pc, from, occ) & nonking).squares() {
                let tp = board.get(to).unwrap();
                out.push((from.index() as usize, to.index() as usize, pc, tp));
            }
        }
        out
    }

    /// `row` as the reference spells it.
    fn reference_row(
        from: usize,
        to: usize,
        a: Piece,
        d: Piece,
        persp: Color,
        mirror: bool,
    ) -> usize {
        let t = tables();
        let ac = class_of(a) as usize;
        let dc = class_of(d) as usize;
        let a_s = usize::from(a.color != persp);
        let d_s = usize::from(d.color != persp);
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
        assert_ne!(order, u8::MAX);
        t.pair_base[a_s * 162 + ac * 18 + d_s * 9 + dc] as usize
            + t.from_offset[pattern][f] as usize
            + order as usize
    }

    #[test]
    fn edges_and_rows_match_the_reference() {
        for (pos, _) in crate::p2nnue::tests::sample_positions(400) {
            let want = reference_edges(&pos);
            let mut got = EdgeList::new();
            got.build(&pos);
            assert_eq!(got.len, want.len());
            assert!(got.as_slice().windows(2).all(|w| w[0] < w[1]));
            for (&e, &(from, to, a, d)) in got.as_slice().iter().zip(&want) {
                for persp in [Color::Black, Color::White] {
                    for mirror in [false, true] {
                        assert_eq!(
                            row(e, persp, mirror),
                            reference_row(from, to, a, d, persp, mirror)
                        );
                    }
                }
            }
        }
    }
}
