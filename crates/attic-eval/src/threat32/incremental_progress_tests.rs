//! The progress sum's order, checked against a sum written out by hand rather than one
//! from the same list builder.
//!
//! Two non-king pieces, both in Black's hand (pawn, then lance, the reference's hand
//! order), give four canonical terms, each piece's Black term before its White term:
//! `[2^24, 1.0, -2^24, -0.5]`. Summed in that order, `2^24 + 1` rounds back to `2^24`
//! (ties to even), so the result is `-0.5`. Summed perspective by perspective it would
//! be `(2^24 - 2^24) + (1.0 - 0.5) = +0.5`, which falls into another progress bucket.

use attic_state::{Color, Position, parse_sfen, parse_usi_move};

use super::super::incremental::{State, Status};
use super::super::model::PIECE_DIMS;
use super::super::{Threat32Network, evaluate, evaluate_with, layer_stack_index};
use super::{prime, refreshed, synthetic};

const BIG: f32 = 16_777_216.0;
/// The canonical terms, in the reference's order.
const TERMS: [f32; 4] = [BIG, 1.0, -BIG, -0.5];

/// BonaPieces of a Black-held pawn and lance (`kpp_hand_index`): as Black sees them,
/// then as White does.
const PAWN: (usize, usize) = (1, 20);
const LANCE: (usize, usize) = (39, 44);

/// A model whose king-piece table holds only the four terms, for `pos`'s king squares.
fn with_terms(pos: &Position) -> Threat32Network {
    let mut net = synthetic();
    let bk = pos.king_square(Color::Black).unwrap().index() as usize;
    let wi = 80 - pos.king_square(Color::White).unwrap().index() as usize;
    let table = &mut net.model.king_piece;
    table.iter_mut().for_each(|t| *t = 0.0);
    table[bk * PIECE_DIMS + PAWN.0] = TERMS[0];
    table[wi * PIECE_DIMS + PAWN.1] = TERMS[1];
    table[bk * PIECE_DIMS + LANCE.0] = TERMS[2];
    table[wi * PIECE_DIMS + LANCE.1] = TERMS[3];
    net.model.prepare_progress();
    prime(&mut net, pos);
    net
}

#[test]
fn the_terms_discriminate_the_two_orders() {
    let canonical = ((TERMS[0] + TERMS[1]) + TERMS[2]) + TERMS[3];
    let grouped = (TERMS[0] + TERMS[2]) + (TERMS[1] + TERMS[3]);
    assert_eq!(canonical.to_bits(), (-0.5f32).to_bits());
    assert_eq!(grouped.to_bits(), 0.5f32.to_bits());
}

#[test]
fn a_refresh_sums_progress_in_the_canonical_order() {
    let pos = parse_sfen("4k4/9/9/9/9/9/9/9/4K4 b PL 1").unwrap();
    let net = with_terms(&pos);
    let acc = refreshed(&net, &pos);
    assert_eq!(acc.state().status, Status::Valid);
    assert_eq!(acc.state().progress.to_bits(), (-0.5f32).to_bits());
    // -0.5 reaches three thresholds; +0.5 would reach four.
    assert_eq!(layer_stack_index(&net, &pos), Some(3));
    assert_eq!(evaluate_with(&net, &acc, &pos), evaluate(&net, &pos));
}

#[test]
fn a_derive_sums_progress_in_the_canonical_order() {
    // The parent's Black king stands elsewhere, so only White's terms reach it:
    // `0 + 1.0 + 0 - 0.5 = +0.5`. The child's is the four terms, -0.5, which the derive
    // must sum afresh rather than carry.
    let mut pos = parse_sfen("4k4/9/9/9/9/9/9/9/3K5 b PL 1").unwrap();
    let mv = parse_usi_move("6i5i", &pos).unwrap();
    let undo = pos.do_move(mv);
    let net = with_terms(&pos);
    pos.undo_move(mv, undo);
    let mut net = net;
    prime(&mut net, &pos);
    let parent = refreshed(&net, &pos);
    assert_eq!(parent.state().progress.to_bits(), 0.5f32.to_bits());
    assert_eq!(layer_stack_index(&net, &pos), Some(4));

    let child = parent.update_after_move(&net, &mut pos, mv);
    let _ = pos.do_move(mv);
    assert_eq!(child.state().progress.to_bits(), (-0.5f32).to_bits());
    let mut again = Box::new(State::EMPTY);
    let _ = State::derive(parent.state(), &mut again, &net.model, &pos);
    assert_eq!(again.progress.to_bits(), (-0.5f32).to_bits());
    assert_eq!(layer_stack_index(&net, &pos), Some(3));
    assert_eq!(evaluate_with(&net, &child, &pos), evaluate(&net, &pos));
}

#[test]
fn progress_fallback_at_each_boundary() {
    let pos = parse_sfen("4k4/9/9/9/9/9/9/9/4K4 b P 1").unwrap();
    let mut net = synthetic();
    let bk = pos.king_square(Color::Black).unwrap().index() as usize;
    let wi = 80 - pos.king_square(Color::White).unwrap().index() as usize;
    let m = &mut net.model;
    m.king_piece.fill(0.0);
    for t in super::super::eval::THRESHOLDS {
        for off in [-1e-7, 0.0, 1e-7] {
            m.king_piece[bk * PIECE_DIMS + PAWN.0] = t * 0.5;
            m.king_piece[wi * PIECE_DIMS + PAWN.1] = t * 0.5 + off;
            m.prepare_progress();
            assert!(!m.units.is_empty());
            let mut state = Box::new(State::EMPTY);
            state.refresh(m, &pos);
            let exact = state.snapshot.progress(m, state.kings);
            assert_eq!(state.progress.to_bits(), exact.to_bits());
        }
    }
}
