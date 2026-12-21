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
//! The attacks of a side are found in three disjoint groups: from a square of `D`;
//! from outside `D` onto a square of `D` (each target's attackers, through the same
//! reverse lookups as `attackers_to_both`); and from a slider outside `D` onto a piece
//! outside `D` across a square of `D`. A square outside `D` holds the same piece in both
//! positions, so its piece is read from `B`'s piece sets for either side.
//!
//! The position is a whole, not a move: `A` may be any number of plies up. A sum is
//! wrapping `i16` arithmetic, so the order of the rows does not matter.

use std::mem::MaybeUninit;

use attic_state::Board;
use attic_state::bitboard::{
    between, bishop_attacks, bishop_step_effect, dragon_attacks, gold_attacks, horse_attacks,
    king_attacks, knight_attacks, lance_attacks, lance_step_effect, pawn_attacks, rook_attacks,
    rook_step_effect, silver_attacks,
};
use attic_state::board::pat;
use attic_state::{Bitboard, Color, Square};

use super::eval::{HAND_INDEX, primary_index};
use super::model::{AUX_ROWS, Model, SQ_NB};
use super::simd::Delta;
use super::snapshot::{Snapshot, board_bona, counted, king_bona, own_king};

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

    /// `false` when full.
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
        // SAFETY: the first `len` entries were written by `push`.
        unsafe { std::slice::from_raw_parts(self.rows.as_ptr().cast(), self.len) }
    }
}

/// Why no difference came out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fail {
    /// `B` names an auxiliary row out of range: the reference's zero.
    Invalid,
    /// Too many rows to list; take another way.
    Overflow,
}

/// What each perspective subtracts and adds: `[perspective][0 subtract, 1 add]`.
pub(super) struct Dirty {
    primary: [[List<PRIMARY_CAP>; 2]; 2],
    aux: [[List<AUX_CAP>; 2]; 2],
}

/// The sides of a difference.
const SUB: usize = 0;
const ADD: usize = 1;

impl Dirty {
    pub(super) fn new() -> Dirty {
        Dirty {
            primary: [[List::NEW, List::NEW], [List::NEW, List::NEW]],
            aux: [[List::NEW, List::NEW], [List::NEW, List::NEW]],
        }
    }

    /// Perspective `p`'s rows.
    #[inline]
    pub(super) fn delta(&self, p: usize) -> Delta<'_> {
        Delta {
            sub_primary: self.primary[p][SUB].as_slice(),
            add_primary: self.primary[p][ADD].as_slice(),
            sub_aux: self.aux[p][SUB].as_slice(),
            add_aux: self.aux[p][ADD].as_slice(),
        }
    }

    /// Transformer and auxiliary rows `p` subtracts and adds.
    pub(super) fn counts(&self, p: usize) -> (usize, usize) {
        let d = self.delta(p);
        (
            d.sub_primary.len() + d.add_primary.len(),
            d.sub_aux.len() + d.add_aux.len(),
        )
    }

    /// Lists the rows that move `a` (a valid position, kings on `a_kings`) to `b`
    /// (whose board is `board`, kings on `b_kings`) for every perspective of `keep`,
    /// whose own king must be on the same square in both. Gives up with
    /// [`Fail::Overflow`] past `max_changed` changed squares or a full list. Every
    /// auxiliary row `b` gains is checked for range, for both perspectives, as the
    /// reference checks every row it builds.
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
    ) -> Result<(), Fail> {
        let changed = a.changed(b);
        if changed.popcount() > max_changed {
            return Err(Fail::Overflow);
        }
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
            side: SUB,
        };
        emit.affected(board, a, changed)?;
        emit.side = ADD;
        emit.affected(board, b, changed)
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
        let [sub, add] = &mut self.primary[p];
        let mut ok = true;
        let mut row = |list: &mut List<PRIMARY_CAP>, bona: usize| {
            ok &= list.push(primary_index(king, bona) as u32);
        };
        for sq in changed.squares() {
            let sq = usize::from(sq.index());
            let (was, is) = (a.codes[sq], b.codes[sq]);
            if counted(was) {
                row(sub, board_bona(was, sq, p));
            }
            if counted(is) {
                row(add, board_bona(is, sq, p));
            }
        }
        let other = 1 - p;
        if a_kings[other] != b_kings[other] {
            row(sub, king_bona(other, a_kings[other], p));
            row(add, king_bona(other, b_kings[other], p));
        }
        for c in 0..2 {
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

/// Lists one side's affected attacks as rows.
struct Emit<'a> {
    dirty: &'a mut Dirty,
    model: &'a Model,
    shifts: [u32; 2],
    keep: [bool; 2],
    side: usize,
}

impl Emit<'_> {
    /// The attack of `ac` on `s` against `tc` on `t`, as each kept perspective's row.
    #[inline]
    fn attack(&mut self, ac: u8, tc: u8, s: usize, t: usize) -> Result<(), Fail> {
        let m = self.model;
        let (ac, tc) = (usize::from(ac), usize::from(tc));
        let class = m.attack_class[ac] as usize;
        let relation = m.relations[(class * SQ_NB + s) * SQ_NB + t];
        let base = (ac * 32 + tc) * 2;
        let black = i64::from(m.bases[base]) + i64::from((relation >> self.shifts[0]) & 0xffff);
        let white = i64::from(m.bases[base + 1]) - i64::from((relation >> self.shifts[1]) & 0xffff);
        let range = 0..AUX_ROWS as i64;
        if self.side == ADD && !(range.contains(&black) && range.contains(&white)) {
            return Err(Fail::Invalid);
        }
        for (p, row) in [black, white].into_iter().enumerate() {
            if self.keep[p] && !self.dirty.aux[p][self.side].push(row as u32) {
                return Err(Fail::Overflow);
            }
        }
        Ok(())
    }

    /// Every attack of `x` with an end on `changed` or a slider's way across it.
    fn affected(&mut self, board: &Board, x: &Snapshot, changed: Bitboard) -> Result<(), Fail> {
        let (occupied, pieces) = (x.occupied, x.non_king);
        for s in (changed & pieces).squares() {
            let ac = x.codes[usize::from(s.index())];
            for t in (attacks_by_code(ac, s, occupied) & pieces).squares() {
                let t = usize::from(t.index());
                self.attack(ac, x.codes[t], usize::from(s.index()), t)?;
            }
        }
        for t in (changed & pieces).squares() {
            let tc = x.codes[usize::from(t.index())];
            for s in attackers_to(board, t, occupied).and_not(changed).squares() {
                let s = usize::from(s.index());
                self.attack(x.codes[s], tc, s, usize::from(t.index()))?;
            }
        }
        let sliders = [pat::LANCE, pat::BISHOP, pat::ROOK, pat::HORSE, pat::DRAGON]
            .into_iter()
            .fold(Bitboard::EMPTY, |bb, k| {
                bb | board.pieces_pattern(Color::Black, k) | board.pieces_pattern(Color::White, k)
            });
        for s in sliders.and_not(changed).squares() {
            if (changed & (rook_step_effect(s) | bishop_step_effect(s))).is_empty() {
                continue;
            }
            let ac = x.codes[usize::from(s.index())];
            let reach = attacks_by_code(ac, s, occupied);
            if (reach & changed).is_empty() {
                continue;
            }
            for t in (reach & pieces).and_not(changed).squares() {
                if !(between(s, t) & changed).is_empty() {
                    let t_index = usize::from(t.index());
                    self.attack(ac, x.codes[t_index], usize::from(s.index()), t_index)?;
                }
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

/// The non-king pieces of `board` that attack `sq` with `occ` on the board (the
/// reverse lookups of `attackers_to_both`, kings left out). Callers mask off squares
/// whose piece is not `board`'s.
#[inline]
fn attackers_to(board: &Board, sq: Square, occ: Bitboard) -> Bitboard {
    let bishop = bishop_attacks(sq, occ);
    let rook = rook_attacks(sq, occ);
    let ring = king_attacks(Color::Black, sq);
    let mut out = Bitboard::EMPTY;
    for color in [Color::Black, Color::White] {
        let opp = color.flip();
        let of = |k| board.pieces_pattern(color, k);
        out = out
            | (pawn_attacks(opp, sq) & of(pat::PAWN))
            | (rook & lance_step_effect(opp, sq) & of(pat::LANCE))
            | (knight_attacks(opp, sq) & of(pat::KNIGHT))
            | (silver_attacks(opp, sq) & of(pat::SILVER))
            | (gold_attacks(opp, sq) & of(pat::GOLD))
            | (bishop & of(pat::BISHOP))
            | ((bishop | ring) & of(pat::HORSE))
            | (rook & of(pat::ROOK))
            | ((rook | ring) & of(pat::DRAGON));
    }
    out
}
