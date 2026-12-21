//! Unit checks of the index arithmetic and the dense head. The real model is hundreds of
//! megabytes and lives outside the repository; `tests/nagisa_v5_parity.rs` compares it
//! with the reference engine's evaluations when it is given one.

use attic_state::{Color, Piece, PieceKind};

use super::eval::{activate, neural_score, piece_code, primary_index};
use super::model::{Dense, PRIMARY_ROWS, WIDTH};

#[test]
fn piece_codes_follow_yaneuraou() {
    assert_eq!(piece_code(Piece::new(PieceKind::Pawn, Color::Black)), 1);
    assert_eq!(piece_code(Piece::new(PieceKind::Gold, Color::Black)), 7);
    assert_eq!(piece_code(Piece::new(PieceKind::King, Color::White)), 24);
    let dragon = Piece::promoted(PieceKind::Rook, Color::White).unwrap();
    assert_eq!(piece_code(dragon), 30);
    let tokin = Piece::promoted(PieceKind::Pawn, Color::Black).unwrap();
    assert_eq!(piece_code(tokin), 9);
}

#[test]
fn primary_index_mirrors_and_folds_the_kings() {
    // King on SQ_11, Black pawn on SQ_11 (f_pawn = 90): no mirroring.
    assert_eq!(primary_index(0, 90), 90);
    // King on SQ_61 (45) mirrors to SQ_41 (27); the pawn on 45 mirrors to 27 too.
    assert_eq!(primary_index(45, 90 + 45), 27 * 1629 + 90 + 27);
    // Hand pieces are never mirrored.
    assert_eq!(primary_index(80, 20), 8 * 1629 + 20);
    // e_king collapses onto f_king.
    assert_eq!(primary_index(0, 1629 + 7), 1548 + 7);
    assert_eq!(primary_index(0, 1548 + 7), 1548 + 7);
}

#[test]
fn every_primary_index_is_a_row() {
    for king in 0..81 {
        for piece in 0..1710 {
            assert!(
                primary_index(king, piece) < PRIMARY_ROWS,
                "king {king} piece {piece}"
            );
        }
    }
}

#[test]
fn activation_is_squared_and_linear() {
    let mut x = [0i32; 32];
    x[0] = 8192 * 2;
    x[1] = -100;
    x[2] = 2048;
    let y = activate(&x);
    assert_eq!((y[0], y[32]), (127, 127));
    assert_eq!((y[1], y[33]), (0, 0));
    assert_eq!((y[2], y[34]), (8, 32));
}

fn zero_dense() -> Dense {
    Dense {
        b0: [0; 32],
        w0: vec![0; WIDTH * 32],
        b1: [0; 32],
        w1: vec![0; 64 * 32],
        b2: 0,
        w2: [0; 128],
    }
}

#[test]
fn neural_score_divides_by_28_and_clips() {
    let mut net = zero_dense();
    net.b2 = 28 * 5 + 27;
    assert_eq!(neural_score(&net, &[0; WIDTH]), 5);
    net.b2 = -(28 * 5 + 27);
    assert_eq!(neural_score(&net, &[0; WIDTH]), -5);
    net.b2 = i32::MAX / 2;
    assert_eq!(neural_score(&net, &[0; WIDTH]), 31_753);
}

#[test]
fn neural_score_has_the_first_layer_shortcut() {
    let mut net = zero_dense();
    net.b0[30] = 28 * 3;
    net.b0[31] = 28;
    // The two biases also pass through the activations; zero the last layer's weights
    // (already zero) so only the shortcut `first[30] - first[31]` remains.
    assert_eq!(neural_score(&net, &[0; WIDTH]), 2);
    // An input group of four times weight 1 on output 30 adds to the shortcut.
    net.w0[30 * 4] = 1;
    let mut input = [0u8; WIDTH];
    input[0] = 28;
    assert_eq!(neural_score(&net, &input), 3);
}
