//! What a materialized state remembers of its position: every square's piece (as the
//! reference's piece code), the occupied and non-king sets, and both hands. That is
//! enough to name every row the position's sums hold, so a later position is reached
//! from it by difference ([`super::dirty`]) without either keeping row lists.
//!
//! The progress sum is read off a snapshot too, in the reference's order: the board's
//! non-king pieces by ascending square, then Black's hand, then White's, each in
//! `kpp_hand_index` order, every piece's Black term before its White term.

use attic_state::board::pat;
use attic_state::{Bitboard, Color, Hand, Piece, PieceKind, Position, Square};

use super::eval::{BOARD_INDEX, HAND_INDEX, inv};
use super::model::{Model, PIECE_DIMS, SQ_NB};

/// Bytes of [`Snapshot::codes`]: the 81 squares, padded to whole `u64` words.
const CODES: usize = 88;

/// YaneuraOu's piece code (`B_PAWN = 1 .. B_DRAGON = 14`, `+16` for White) by
/// [`Piece::code`]: the table form of [`super::eval::piece_code`].
static YO_CODE: [u8; Piece::CODES] = {
    let mut table = [0u8; Piece::CODES];
    let mut code = 0;
    while code < Piece::CODES {
        let piece = Piece::from_code(code);
        let base = match piece.kind {
            PieceKind::Pawn => 1,
            PieceKind::Lance => 2,
            PieceKind::Knight => 3,
            PieceKind::Silver => 4,
            PieceKind::Bishop => 5,
            PieceKind::Rook => 6,
            PieceKind::Gold => 7,
            PieceKind::King => 8,
        };
        let promoted = if piece.promoted && piece.kind.can_promote() {
            8
        } else {
            0
        };
        let white = if matches!(piece.color, Color::White) {
            16
        } else {
            0
        };
        table[code] = base + promoted + white;
        code += 1;
    }
    table
};

/// The square of a board index below 81.
#[inline]
pub(super) fn square(index: usize) -> Square {
    Square::from_index(index as u8).expect("a board index")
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
        self.codes = [0; CODES];
        for sq in occupied.squares() {
            let piece = board.get(sq).expect("occupied square");
            self.codes[usize::from(sq.index())] = YO_CODE[piece.code()];
        }
        self.occupied = occupied;
        self.non_king = occupied.and_not(kings);
        self.hands = [*pos.hand(Color::Black), *pos.hand(Color::White)];
        let held: usize = self
            .hands
            .iter()
            .flat_map(|h| {
                HAND_INDEX
                    .iter()
                    .map(|&(kind, _, _)| usize::from(h.count(kind)))
            })
            .sum();
        self.non_king.popcount() as usize + held
    }

    /// The squares whose piece differs between `self` and `other`, empty included.
    #[inline]
    pub(super) fn changed(&self, other: &Snapshot) -> Bitboard {
        const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
        const HIGH: u64 = 0x8080_8080_8080_8080;
        let mut changed = Bitboard::EMPTY;
        let words = self.codes.as_chunks::<8>().0.iter();
        for (w, (a, b)) in words.zip(other.codes.as_chunks::<8>().0).enumerate() {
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
