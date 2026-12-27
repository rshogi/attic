//! The difference of [`super::super::dirty`] against the multiset difference of the two
//! positions' full row lists, and every king skipped wherever the reference skips it.

use attic_state::{
    Color, Move, Piece, PieceKind, Position, STARTPOS_SFEN, Square, format_sfen, parse_sfen,
};

use super::super::dirty::Dirty;
use super::super::incremental::{State, Status, sorted_rows};
use super::super::snapshot::{Snapshot, kings_of};
use super::super::{evaluate, evaluate_with};
use super::{CROWDED, assert_same, mix, prime, refreshed, synthetic};

/// `old - sub + add`, sorted.
fn apply(old: &[u32], sub: &[u32], add: &[u32]) -> Vec<u32> {
    let mut rows = old.to_vec();
    for r in sub {
        let at = rows
            .iter()
            .position(|x| x == r)
            .unwrap_or_else(|| panic!("subtracted row {r} is not in the old list"));
        rows.swap_remove(at);
    }
    rows.extend_from_slice(add);
    rows.sort_unstable();
    rows
}

/// Checks the difference from `a` to `b` for every perspective whose king stayed.
fn check_pair(net: &super::super::Threat32Network, a: &Position, b: &Position) -> bool {
    let model = &net.model;
    let (Some(old), Some(new)) = (sorted_rows(model, a), sorted_rows(model, b)) else {
        return false;
    };
    let (mut sa, mut sb) = (Snapshot::EMPTY, Snapshot::EMPTY);
    sa.observe(a);
    sb.observe(b);
    let (ka, kb) = (kings_of(a).unwrap(), kings_of(b).unwrap());
    let keep = [ka[0] == kb[0], ka[1] == kb[1]];
    if !keep.contains(&true) {
        return false;
    }
    let mut dirty = Dirty::new();
    if dirty
        .between(model, b.board(), &sa, &sb, ka, kb, keep, 81, None)
        .is_err()
    {
        return false;
    }
    for p in (0..2).filter(|&p| keep[p]) {
        let d = dirty.delta(p);
        let what = format!("{} -> {} ({p})", format_sfen(a), format_sfen(b));
        assert_eq!(
            apply(&old[p].0, d.sub_primary, d.add_primary),
            new[p].0,
            "{what}: transformer rows"
        );
        assert_eq!(
            apply(&old[p].1, d.sub_aux, d.add_aux),
            new[p].1,
            "{what}: auxiliary rows"
        );
    }
    true
}

/// Random walks, each position checked against the ones up to ten plies before it.
#[test]
fn the_difference_is_the_multiset_difference_of_the_row_lists() {
    let net = synthetic();
    let mut checked = 0;
    for (i, sfen) in [STARTPOS_SFEN, CROWDED].into_iter().enumerate() {
        for seed in 0..6u64 {
            let mut path = vec![parse_sfen(sfen).unwrap()];
            for ply in 0..100u64 {
                let pos = path.last().unwrap().clone();
                let mut moves = Vec::new();
                pos.generate_legal_all(&mut moves);
                if moves.is_empty() {
                    break;
                }
                let r = mix((i as u64) << 40 | seed << 20 | ply);
                let mut next = pos.clone();
                let _ = next.do_move(moves[r as usize % moves.len()]);
                for back in path.iter().rev().take(10) {
                    checked += usize::from(check_pair(&net, back, &next));
                }
                path.push(next);
            }
        }
    }
    assert!(checked > 3000, "{checked}");
}

/// A board with a second Black king: the reference skips every king as an attacker and
/// as a target, and keys the features on the first one only. Moving the second king,
/// capturing next to it and opening a line through it all derive to the oracle's score.
#[test]
fn duplicate_kings_are_skipped_on_every_path() {
    let mut net = synthetic();
    // Black kings on 5i and 5e, a Black lance on 5g below the second one and a White
    // rook on 5c above it: a slider line through a king, which no attack crosses.
    let sfen = "4k4/9/4r4/3p5/4K4/3P5/4L4/9/4K4 b G 1";
    let mut pos = parse_sfen(sfen).expect("two Black kings parse");
    let kings = pos
        .board()
        .pieces_pattern(Color::Black, attic_state::board::pat::KING);
    assert_eq!(kings.popcount(), 2, "the fixture keeps both kings");
    prime(&mut net, &pos);
    let root = refreshed(&net, &pos);
    assert_eq!(root.state().status, Status::Valid);
    assert_eq!(evaluate_with(&net, &root, &pos), evaluate(&net, &pos));

    let sq = |usi: &str| {
        let b = usi.as_bytes();
        Square::new(b[0] - b'1', b[1] - b'a').unwrap()
    };
    let king = Piece::new(PieceKind::King, Color::Black);
    // The second king steps aside (opening the lance's line to the rook), then takes
    // the pawn on 6d; then the lance runs up the opened file.
    let line = [
        Move::make(sq("5e"), sq("4e"), king),
        Move::make(sq("4e"), sq("4d"), king),
        Move::make(
            sq("5g"),
            sq("5d"),
            Piece::new(PieceKind::Lance, Color::Black),
        ),
        Move::make(sq("4d"), sq("5e"), king),
    ];
    let mut states = vec![root.state().clone()];
    for (ply, &mv) in line.iter().enumerate() {
        let _ = pos.do_move(mv);
        prime(&mut net, &pos);
        let want = refreshed(&net, &pos);
        assert_eq!(evaluate_with(&net, &want, &pos), evaluate(&net, &pos));
        // From the parent and from every ancestor.
        for (up, src) in states.iter().rev().enumerate() {
            let mut child = Box::new(State::EMPTY);
            State::derive(src, &mut child, &net.model, &pos);
            let what = format!("ply {ply} from {} up: {}", up + 1, format_sfen(&pos));
            assert_same(&child, want.state(), &what);
            assert_eq!(
                child.evaluate(&net.model, &pos),
                evaluate(&net, &pos),
                "{what}"
            );
        }
        states.push(want.state().clone());
    }
}
