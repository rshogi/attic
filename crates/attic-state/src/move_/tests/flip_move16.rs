use super::super::flip_move16;
use crate::Color;
use crate::move_::Move;
use crate::piece::{Piece, PieceKind};
use crate::square::Square;

fn sq(file: u8, rank: u8) -> Square {
    Square::new(file, rank).unwrap()
}

/// `Flip(sq) = 80 - sq` — the 180° rotation the reference `Flip` applies.
fn flip_sq(s: Square) -> Square {
    Square::from_index(80 - s.index()).unwrap()
}

#[test]
fn normal_move_flips_from_and_to() {
    let m = Move::make(
        sq(6, 6),
        sq(6, 5),
        Piece::new(PieceKind::Pawn, Color::Black),
    );
    let f = flip_move16(m.move16());
    let expected = Move::make(
        flip_sq(sq(6, 6)),
        flip_sq(sq(6, 5)),
        Piece::new(PieceKind::Pawn, Color::Black),
    );
    assert_eq!(f, expected.move16());
}

#[test]
fn promote_move_flips_and_keeps_promote_flag() {
    let m = Move::make_promote(
        sq(7, 7),
        sq(1, 1),
        Piece::new(PieceKind::Bishop, Color::Black),
    );
    let f = flip_move16(m.move16());
    let expected = Move::make_promote(
        flip_sq(sq(7, 7)),
        flip_sq(sq(1, 1)),
        Piece::new(PieceKind::Bishop, Color::Black),
    );
    assert_eq!(f, expected.move16());
    assert_ne!(f & (1 << 15), 0);
}

#[test]
fn drop_flips_to_and_keeps_piece_code() {
    let m = Move::make_drop(PieceKind::Pawn, Color::Black, sq(4, 4));
    let f = flip_move16(m.move16());
    // The dropped-piece code and drop flag are color-independent, so the
    // flipped fragment equals a same-kind drop on the flipped square.
    let expected = Move::make_drop(PieceKind::Pawn, Color::White, flip_sq(sq(4, 4)));
    assert_eq!(f, expected.move16());
    assert_ne!(f & (1 << 14), 0);
}

#[test]
fn flip_is_an_involution() {
    for m in [
        Move::make(
            sq(0, 0),
            sq(8, 8),
            Piece::new(PieceKind::Rook, Color::Black),
        )
        .move16(),
        Move::make_promote(
            sq(2, 6),
            sq(2, 8),
            Piece::new(PieceKind::Lance, Color::White),
        )
        .move16(),
        Move::make_drop(PieceKind::Silver, Color::Black, sq(3, 3)).move16(),
    ] {
        assert_eq!(flip_move16(flip_move16(m)), m);
    }
}
