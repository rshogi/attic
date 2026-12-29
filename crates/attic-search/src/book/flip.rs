//! The colour-flipped image of a position, which `FlippedBook` probes with.

use attic_state::{Color, PackedSfen, Piece, Position, Square, sfen_pack};

use super::HAND_KINDS;

/// Pack the 180°-rotated, color-swapped image of `pos` — the Rust equivalent of
/// `PackedSfen::flipped()`. Board squares map by `Flip(sq) = 80 - sq` with the
/// piece's color inverted, the two hands swap, and the side to move flips.
pub(super) fn flipped_packed(pos: &Position) -> PackedSfen {
    sfen_pack(&flipped_position(pos))
}

/// The 180°-rotated, color-swapped image of `pos`. Its Zobrist keys are not maintained.
pub(super) fn flipped_position(pos: &Position) -> Position {
    let mut f = Position::empty();
    for idx in 0..Square::COUNT as u8 {
        let sq = Square::from_index(idx).expect("idx < COUNT");
        if let Some(p) = pos.board().get(sq) {
            let fsq = Square::from_index(80 - idx).expect("80 - idx < COUNT");
            f.board_mut().set(
                fsq,
                Some(Piece {
                    kind: p.kind,
                    color: p.color.flip(),
                    promoted: p.promoted,
                }),
            );
        }
    }
    for kind in HAND_KINDS {
        for _ in 0..pos.hand(Color::Black).count(kind) {
            f.hand_mut(Color::White).increment(kind);
        }
        for _ in 0..pos.hand(Color::White).count(kind) {
            f.hand_mut(Color::Black).increment(kind);
        }
    }
    f.set_side_to_move(pos.side_to_move().flip());
    f
}
