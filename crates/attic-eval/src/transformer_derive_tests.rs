//! [`Accumulator::derive_into`], the search's update, against a from-scratch refresh.

use super::tests::{STARTPOS, synthetic_net_covering, synthetic_net_for};
use super::*;
use crate::features::MoveDelta;
use attic_state::{Move, PieceKind, Position, format_usi_move, parse_sfen, parse_usi_move};

/// Drive [`Accumulator::derive_into`] as the search does — snapshot the
/// delta pre-move, apply the move, derive the child from the parent — and
/// assert bit-identity with both a from-scratch refresh and the scan-based
/// oracle.
fn assert_derive_matches_refresh(sfen: &str, usi: &str) {
    let mut pos = parse_sfen(sfen).unwrap();
    let mv: Move = parse_usi_move(usi, &pos).unwrap();

    let mut after_pos = pos.clone();
    after_pos.do_move(mv);
    let net = synthetic_net_covering(&[pos.clone(), after_pos]);

    let mut parent = Accumulator::new();
    parent.refresh(&net, &pos);

    let oracle = parent.update_after_move(&net, &mut pos, mv);

    let delta = MoveDelta::from_move(&pos, mv);
    let undo = pos.do_move(mv);
    let mut child = Accumulator::new();
    Accumulator::derive_into(&parent, &mut child, &net, &pos, &delta);

    let mut expected = Accumulator::new();
    expected.refresh(&net, &pos);
    pos.undo_move(mv, undo);

    // `derive_into` writes only `dst`, so a search "pop" that discards the
    // child trivially restores the parent.
    for color in [Color::Black, Color::White] {
        assert_eq!(
            child.perspective(color),
            expected.perspective(color),
            "{color:?}: derive_into != refresh for `{usi}` from `{sfen}`",
        );
        assert_eq!(
            child.perspective(color),
            oracle.perspective(color),
            "{color:?}: derive_into != update_after_move for `{usi}` from `{sfen}`",
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn derive_after_quiet_move_matches_refresh() {
    assert_derive_matches_refresh(STARTPOS, "7g7f");
}

#[test]
#[cfg_attr(miri, ignore)]
fn derive_after_capture_matches_refresh() {
    assert_derive_matches_refresh("4k4/1p7/9/9/9/9/9/1R7/4K4 b - 1", "8h8b");
}

#[test]
#[cfg_attr(miri, ignore)]
fn derive_after_drop_matches_refresh() {
    assert_derive_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 b P 1", "P*5e");
}

#[test]
#[cfg_attr(miri, ignore)]
fn derive_after_promotion_matches_refresh() {
    assert_derive_matches_refresh("4k4/9/9/1P7/9/9/9/9/4K4 b - 1", "8d8c+");
}

#[test]
#[cfg_attr(miri, ignore)]
fn derive_after_capture_promotion_matches_refresh() {
    // A capture-promotion: the two-add / two-sub shape, with a promoted
    // board plane.
    assert_derive_matches_refresh("4k4/2r6/9/9/9/9/9/1B7/4K4 b - 1", "8h7b+");
}

#[test]
#[cfg_attr(miri, ignore)]
fn derive_after_capturing_a_promoted_piece_matches_refresh() {
    // A captured dragon must revert to a bare rook in the capturer's hand,
    // its base kind rather than the promoted plane.
    assert_derive_matches_refresh("4k4/2+r6/9/9/9/9/9/1B7/4K4 b - 1", "8h7b+");
}

#[test]
#[cfg_attr(miri, ignore)]
fn derive_after_black_king_move_matches_refresh() {
    // Black's own king moves -> Black refreshes, White stays incremental.
    assert_derive_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 b - 1", "5i5h");
}

#[test]
#[cfg_attr(miri, ignore)]
fn derive_after_white_king_move_matches_refresh() {
    assert_derive_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 w - 1", "5a5b");
}

#[test]
#[cfg_attr(miri, ignore)]
fn derive_after_king_capture_matches_refresh() {
    // For the incrementally updated side, the mover is a king — the shared
    // king plane — and a capture happens at once.
    assert_derive_matches_refresh("4k4/9/9/9/9/9/9/4r4/4K4 b - 1", "5i5h");
}

#[test]
#[cfg_attr(miri, ignore)]
fn null_move_leaves_the_accumulator_unchanged() {
    // A null move changes no pieces and no king squares, so the search's
    // "reuse the parent accumulator" is exact.
    let mut pos = parse_sfen(STARTPOS).unwrap();
    let net = synthetic_net_for(&pos);
    let mut acc = Accumulator::new();
    acc.refresh(&net, &pos);

    pos.do_null_move();
    let mut expected = Accumulator::new();
    expected.refresh(&net, &pos);
    for color in [Color::Black, Color::White] {
        assert_eq!(
            acc.perspective(color),
            expected.perspective(color),
            "{color:?}: null move changed the accumulator",
        );
    }
}

/// A pure function of the ply and position, so that both passes below agree.
/// It rotates a preference for promotions and captures, so that the line is
/// guaranteed to exercise them.
pub(super) fn choose(ply: usize, pos: &Position, moves: &[Move]) -> Move {
    let idx = ((ply as u64).wrapping_mul(2_654_435_761) >> 13) as usize % moves.len();
    match ply % 4 {
        0 => moves.iter().copied().find(|m| m.is_promote()),
        1 => moves
            .iter()
            .copied()
            .find(|m| !m.is_drop() && pos.board().get(m.to_sq()).is_some()),
        _ => None,
    }
    .unwrap_or(moves[idx])
}

#[test]
#[cfg_attr(miri, ignore)]
fn derive_into_stays_bit_exact_over_a_long_playout() {
    const PLIES: usize = 48;

    // A first pass replays the line to collect every visited position, so
    // that the synthetic net seeds all the feature columns the deltas touch.
    let mut walk = parse_sfen(STARTPOS).unwrap();
    let mut visited = vec![walk.clone()];
    let mut line: Vec<Move> = Vec::new();
    for ply in 0..PLIES {
        let mut moves: Vec<Move> = Vec::new();
        walk.generate_legal_all(&mut moves);
        if moves.is_empty() {
            break;
        }
        let mv = choose(ply, &walk, &moves);
        line.push(mv);
        walk.do_move(mv);
        visited.push(walk.clone());
    }
    assert!(line.len() >= 30, "playout too short: {}", line.len());
    let net = synthetic_net_covering(&visited);

    let mut pos = parse_sfen(STARTPOS).unwrap();
    let mut base = Accumulator::new();
    base.refresh(&net, &pos);
    let mut stack: Vec<Accumulator> = vec![base];

    let mut saw_capture = false;
    let mut saw_promotion = false;
    let mut saw_drop = false;
    let mut saw_king_move = false;

    for (i, &mv) in line.iter().enumerate() {
        saw_capture |= !mv.is_drop() && pos.board().get(mv.to_sq()).is_some();
        saw_promotion |= mv.is_promote();
        saw_drop |= mv.is_drop();
        saw_king_move |= !mv.is_drop() && mv.moved_piece_after().kind == PieceKind::King;

        let delta = MoveDelta::from_move(&pos, mv);
        pos.do_move(mv);
        let mut child = Accumulator::new();
        Accumulator::derive_into(stack.last().unwrap(), &mut child, &net, &pos, &delta);

        let mut expected = Accumulator::new();
        expected.refresh(&net, &pos);
        for color in [Color::Black, Color::White] {
            assert_eq!(
                child.perspective(color),
                expected.perspective(color),
                "{color:?}: drift at ply {i} after `{}`",
                format_usi_move(mv),
            );
        }
        stack.push(child);
    }

    assert!(saw_capture, "playout exercised no capture");
    assert!(saw_promotion, "playout exercised no promotion");
    assert!(saw_drop, "playout exercised no drop");
    assert!(saw_king_move, "playout exercised no king move");
}
