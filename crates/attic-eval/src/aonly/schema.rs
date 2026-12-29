//! The A-only feature space and the atoms of a position and of a move.
//!
//! An atom is one active feature before a perspective is chosen: a piece on a square, or
//! one copy of a kind in a hand (the hands are unary: `n` copies are the slots `0..n`).
//! Every legal position has at most forty. [`base_index`] numbers an atom for the
//! transformer, where no king square enters, and [`progress_index`] numbers it for the
//! king-piece progress table, where the kings themselves are not features.
//!
//! Ported from `rsshogi-nnue-mini` (MIT). Unlike the reference, [`move_delta`] reads the
//! position before the move.

use std::ops::Deref;

use attic_state::{Color, Hand, Move, Piece, PieceKind, Position, Square};

use super::BASE_MAX_ACTIVE;

/// The most copies of each kind a hand has slots for, by [`PieceKind::index`].
const HAND_MAX: [u8; 7] = [18, 4, 4, 4, 4, 2, 2];
/// The first slot of each kind.
const HAND_PREFIX: [u8; 7] = [0, 18, 22, 26, 30, 34, 36];
/// Slots of one side's hand.
const HAND_SLOTS: usize = 38;

/// Board kinds, `[unpromoted, promoted]` by [`PieceKind::index`]. Gold and king have no
/// promoted form and repeat their own number.
const BOARD_KIND: [[u8; 2]; PieceKind::COUNT] = [
    [0, 8],  // pawn
    [1, 9],  // lance
    [2, 10], // knight
    [3, 11], // silver
    [4, 4],  // gold
    [5, 12], // bishop, horse
    [6, 13], // rook, dragon
    [KING, KING],
];
const KING: u8 = 7;
const BOARD_KINDS: usize = 14;
/// First hand row of the base space.
const BASE_HAND: usize = 2 * BOARD_KINDS * Square::COUNT;

/// The progress table's board kinds by board kind. The promoted minor pieces are golds,
/// and the horse comes before the rook. The king's entry is never read.
const PROGRESS_KIND: [u8; BOARD_KINDS] = [0, 1, 2, 3, 4, 5, 7, u8::MAX, 4, 4, 4, 4, 6, 8];
const PROGRESS_KINDS: usize = 9;
/// Rows of one king square of the progress table: the hands, then the board.
const PROGRESS_PLANES: usize = 2 * HAND_SLOTS + 2 * PROGRESS_KINDS * Square::COUNT;

const _: () = assert!(BASE_HAND + 2 * HAND_SLOTS == super::BASE_INPUTS);
const _: () = assert!(Square::COUNT * PROGRESS_PLANES == super::PROGRESS_INPUTS);
const _: () = assert!(super::KING_NONE as usize == Square::COUNT);

/// One active feature, of neither perspective yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SemanticAtom {
    owner: u8,
    kind: u8,
    /// The square, or the slot of the hand.
    place: u8,
    hand: bool,
}

impl SemanticAtom {
    #[inline]
    pub(crate) const fn board(piece: Piece, square: Square) -> Self {
        Self {
            owner: piece.color as u8,
            kind: BOARD_KIND[piece.kind.index()][piece.promoted as usize],
            place: square.index(),
            hand: false,
        }
    }

    /// `None` for a kind that is never held or a copy the schema has no slot for.
    #[inline]
    pub(crate) const fn hand(owner: Color, kind: PieceKind, slot: u8) -> Option<Self> {
        if kind.index() >= HAND_MAX.len() || slot >= HAND_MAX[kind.index()] {
            return None;
        }
        Some(Self {
            owner: owner as u8,
            kind: kind as u8,
            place: slot,
            hand: true,
        })
    }

    #[inline]
    const fn hand_slot(self) -> usize {
        HAND_PREFIX[self.kind as usize] as usize + self.place as usize
    }

    /// 0 for the perspective's own piece, 1 for the other side's.
    #[inline]
    const fn relative(self, perspective: Color) -> usize {
        (self.owner != perspective as u8) as usize
    }
}

/// `square` as `perspective` sees it: White's board is turned by 180 degrees.
#[inline]
const fn oriented(square: u8, perspective: Color) -> usize {
    match perspective {
        Color::Black => square as usize,
        Color::White => Square::COUNT - 1 - square as usize,
    }
}

/// The transformer row of `atom`, below [`super::BASE_INPUTS`].
#[inline]
pub(crate) fn base_index(atom: SemanticAtom, perspective: Color) -> usize {
    let relative = atom.relative(perspective);
    if atom.hand {
        BASE_HAND + relative * HAND_SLOTS + atom.hand_slot()
    } else {
        (relative * BOARD_KINDS + usize::from(atom.kind)) * Square::COUNT
            + oriented(atom.place, perspective)
    }
}

/// The progress row of `atom` with `perspective`'s king on `king`, below
/// [`super::PROGRESS_INPUTS`]. `None` for a king, and for every atom when `king` is
/// [`super::KING_NONE`].
#[inline]
pub(crate) fn progress_index(atom: SemanticAtom, perspective: Color, king: u8) -> Option<usize> {
    if king >= super::KING_NONE {
        return None;
    }
    let relative = atom.relative(perspective);
    let plane = if atom.hand {
        relative * HAND_SLOTS + atom.hand_slot()
    } else if atom.kind == KING {
        return None;
    } else {
        let kind = usize::from(PROGRESS_KIND[usize::from(atom.kind)]);
        2 * HAND_SLOTS
            + (relative * PROGRESS_KINDS + kind) * Square::COUNT
            + oriented(atom.place, perspective)
    };
    Some(oriented(king, perspective) * PROGRESS_PLANES + plane)
}

/// The active atoms of a position, at most [`BASE_MAX_ACTIVE`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct AtomList {
    atoms: [SemanticAtom; BASE_MAX_ACTIVE],
    len: usize,
}

impl AtomList {
    fn push(&mut self, atom: SemanticAtom) -> Result<(), &'static str> {
        let slot = self
            .atoms
            .get_mut(self.len)
            .ok_or("the position has more than 40 pieces")?;
        *slot = atom;
        self.len += 1;
        Ok(())
    }
}

impl Deref for AtomList {
    type Target = [SemanticAtom];

    #[inline]
    fn deref(&self) -> &[SemanticAtom] {
        &self.atoms[..self.len]
    }
}

const FILLER: SemanticAtom = SemanticAtom {
    owner: 0,
    kind: 0,
    place: 0,
    hand: true,
};

/// Every active atom of `pos`: the board, both kings included, then the hands.
///
/// An error for a position no game reaches: more than forty pieces, or more copies in a
/// hand than the set has.
pub(crate) fn position_atoms(pos: &Position) -> Result<AtomList, &'static str> {
    let mut list = AtomList {
        atoms: [FILLER; BASE_MAX_ACTIVE],
        len: 0,
    };
    let board = pos.board();
    for square in board.occupied() {
        if let Some(piece) = board.get(square) {
            list.push(SemanticAtom::board(piece, square))?;
        }
    }
    for owner in [Color::Black, Color::White] {
        let hand = pos.hand(owner);
        if *hand == Hand::empty() {
            continue;
        }
        for kind in HAND_KINDS {
            for slot in 0..hand.count(kind) {
                let atom = SemanticAtom::hand(owner, kind, slot)
                    .ok_or("a hand holds more copies than the set has")?;
                list.push(atom)?;
            }
        }
    }
    Ok(list)
}

const HAND_KINDS: [PieceKind; 7] = [
    PieceKind::Pawn,
    PieceKind::Lance,
    PieceKind::Knight,
    PieceKind::Silver,
    PieceKind::Gold,
    PieceKind::Bishop,
    PieceKind::Rook,
];

/// The atoms a move changes, as `[old, new]` pairs: the moved piece, then for a capture
/// the piece that goes from the board to the mover's hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BaseFeatureDelta {
    transitions: [[SemanticAtom; 2]; 2],
    len: u8,
}

impl BaseFeatureDelta {
    pub(crate) const EMPTY: Self = Self {
        transitions: [[FILLER; 2]; 2],
        len: 0,
    };

    /// The `len` of a move the schema cannot follow, see [`Self::is_incremental`].
    const REBUILD: u8 = u8::MAX;

    /// Whether [`Self::transitions`] is the whole difference between the two positions.
    /// It always is in a game. It is not when a hand has no slot for the piece captured,
    /// which only a position set up with too many copies allows; the position after such
    /// a move has to be read afresh.
    #[inline]
    pub(crate) const fn is_incremental(&self) -> bool {
        self.len != Self::REBUILD
    }

    #[inline]
    pub(crate) fn transitions(&self) -> &[[SemanticAtom; 2]] {
        debug_assert!(self.is_incremental());
        &self.transitions[..usize::from(self.len).min(2)]
    }

    const fn one(first: [SemanticAtom; 2]) -> Self {
        Self {
            transitions: [first; 2],
            len: 1,
        }
    }

    const fn rebuild() -> Self {
        Self {
            len: Self::REBUILD,
            ..Self::EMPTY
        }
    }
}

/// The atoms `mv` changes, read from `pre_pos`, the position before it.
///
/// # Panics
/// Panics if `mv` is not a well-formed move.
#[inline]
pub(crate) fn move_delta(pre_pos: &Position, mv: Move) -> BaseFeatureDelta {
    let mover = pre_pos.side_to_move();
    let to = mv.to_sq();
    if mv.is_drop() {
        // The last copy held leaves the hand.
        let kind = mv.dropped_piece_kind();
        let held = pre_pos.hand(mover).count(kind);
        let Some(old) = held
            .checked_sub(1)
            .and_then(|slot| SemanticAtom::hand(mover, kind, slot))
        else {
            return BaseFeatureDelta::rebuild();
        };
        return BaseFeatureDelta::one([old, SemanticAtom::board(Piece::new(kind, mover), to)]);
    }

    let from = mv.from_sq();
    let after = mv.moved_piece_after();
    let before = Piece {
        promoted: after.promoted && !mv.is_promote(),
        ..after
    };
    debug_assert_eq!(pre_pos.board().get(from), Some(before));
    let moved = [
        SemanticAtom::board(before, from),
        SemanticAtom::board(after, to),
    ];
    let Some(captured) = pre_pos.board().get(to) else {
        return BaseFeatureDelta::one(moved);
    };
    // The captured piece is held unpromoted, in the first free slot.
    let slot = pre_pos.hand(mover).count(captured.kind);
    match SemanticAtom::hand(mover, captured.kind, slot) {
        Some(held) => BaseFeatureDelta {
            transitions: [moved, [SemanticAtom::board(captured, to), held]],
            len: 2,
        },
        None => BaseFeatureDelta::rebuild(),
    }
}
