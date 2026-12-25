use super::super::tests::{STARTPOS, expected_half, synthetic_net_covering};
use super::tests_only::PATHS;
use super::*;
use crate::features::FeatureSet;
use attic_state::{format_usi_move, parse_sfen};

/// The invariant of the module head, for a half that must hold `pos`.
fn assert_holds(acc: &Accumulator, net: &NnueNetwork, pos: &Position, what: &str) {
    for color in [Color::Black, Color::White] {
        let i = color.index();
        assert_eq!(
            acc.king_sq[i],
            pos.king_square(color).unwrap().index(),
            "{what}: {color:?} king"
        );
        let mut active = FeatureSet::new();
        active.fill(pos, color);
        assert_eq!(
            acc.active[i].as_slice(),
            active.as_slice(),
            "{what}: {color:?} features"
        );
        assert_eq!(
            acc.perspective(color),
            expected_half(net, pos, color),
            "{what}: {color:?} lanes"
        );
    }
}

/// How often each path was taken since the last call.
fn taken() -> [usize; 3] {
    let paths = PATHS.take();
    [Path::Diff, Path::Finny, Path::Rebuild]
        .map(|path| paths.iter().filter(|&&taken| taken == path).count())
}

/// Games of random moves with every sibling king move tried on the way, as `(position, moves)`.
fn games(count: u64, plies: usize) -> Vec<Vec<(Position, Vec<Move>)>> {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    (0..count)
        .map(|_| {
            let mut pos = parse_sfen(STARTPOS).unwrap();
            let mut game = Vec::new();
            for _ in 0..plies {
                let mut legal = Vec::new();
                pos.generate_legal_all(&mut legal);
                if legal.is_empty() {
                    break;
                }
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let played = legal[(seed % legal.len() as u64) as usize];
                let is_king = |mv: &Move| {
                    !mv.is_drop() && mv.moved_piece_after().kind == attic_state::PieceKind::King
                };
                let mut moves: Vec<Move> = legal.into_iter().filter(is_king).collect();
                moves.push(played);
                game.push((pos.clone(), moves));
                pos.do_move(played);
            }
            game
        })
        .collect()
}

fn after(pos: &Position, mv: Move) -> Position {
    let mut next = pos.clone();
    next.do_move(mv);
    next
}

/// All the writers over the same games: each keeps the invariant, and the updates are updates.
/// Were a half's king square ever left unset, every result would still be right and every
/// update a rebuild, which only the counts would show.
#[test]
#[cfg_attr(miri, ignore)]
fn every_writer_keeps_the_invariant_and_most_updates_are_differences() {
    let games = games(6, 50);
    let visited: Vec<Position> = games
        .iter()
        .flatten()
        .flat_map(|(pos, moves)| {
            let children = moves.iter().map(|&mv| after(pos, mv));
            std::iter::once(pos.clone()).chain(children)
        })
        .collect();
    let net = synthetic_net_covering(&visited);
    let mut cache = FinnyCache::new();
    let (mut plain, mut cached, mut single) = ([0; 3], [0; 3], [0; 3]);
    for game in &games {
        for (pos, moves) in game {
            let mut parent = Accumulator::new();
            assert!(!parent.can_restore(pos, &net), "a new accumulator is empty");
            parent.refresh(&net, pos);
            assert!(parent.can_restore(pos, &net));
            assert_holds(&parent, &net, pos, "refresh");
            taken();
            for &mv in moves {
                let next = after(pos, mv);
                let what = format_usi_move(mv);

                let mut child = Accumulator::new();
                Accumulator::derive_into(&parent, &mut child, &net, &next, &MoveDelta::EMPTY);
                assert_holds(&child, &net, &next, &format!("derive_into {what}"));
                add(&mut plain, taken());

                // Into a slot that still holds another position, as the search's do.
                Accumulator::derive_into_cached(
                    &parent,
                    &mut child,
                    &net,
                    &next,
                    &MoveDelta::EMPTY,
                    &mut cache,
                );
                assert_holds(&child, &net, &next, &format!("derive_into_cached {what}"));
                add(&mut cached, taken());

                let updated = parent.update_after_move(&net, &mut pos.clone(), mv);
                assert_holds(&updated, &net, &next, &format!("update_after_move {what}"));

                // And back up, as `restore_pending` does.
                let mut restored = Accumulator::new();
                Accumulator::derive_into(&child, &mut restored, &net, pos, &MoveDelta::EMPTY);
                assert_holds(&restored, &net, pos, &format!("back from {what}"));
                taken();

                for color in [Color::Black, Color::White] {
                    child.refresh_perspective_cached(&net, &next, color, &mut cache);
                }
                assert_holds(&child, &net, &next, &format!("one half at a time {what}"));
                add(&mut single, taken());
            }
        }
    }
    cache.assert_invariant(&net);

    let [diffs, finny, rebuilds] = cached;
    eprintln!("derive_into {plain:?}, derive_into_cached {cached:?}, one half {single:?}");
    if FORCE_REFRESH {
        assert_eq!([diffs, finny], [0, 0], "a checking build only rebuilds");
        return;
    }
    assert_eq!(plain[1], 0, "derive_into has no table");
    assert_eq!(plain[0], diffs, "both derive the same halves");
    assert!(rebuilds > 0 && finny > 0, "{cached:?}");
    assert!(diffs > 10 * rebuilds.min(finny), "{cached:?}");
    assert!(single[1] > 0 && single[0] == 0, "{single:?}");
}

fn add(total: &mut [usize; 3], more: [usize; 3]) {
    for (total, more) in total.iter_mut().zip(more) {
        *total += more;
    }
}

/// An ancestor that differs in most features costs more to update than to rebuild.
#[test]
#[cfg_attr(miri, ignore)]
fn a_distant_ancestor_is_not_updated_from() {
    let near = parse_sfen(STARTPOS).unwrap();
    let far = parse_sfen("4k4/9/2+R6/9/9/1n2s4/9/9/4K4 b GPl2p 1").unwrap();
    let net = synthetic_net_covering(&[near.clone(), far.clone()]);
    let mut src = Accumulator::new();
    src.refresh(&net, &near);
    taken();
    let mut dst = Accumulator::new();
    Accumulator::derive_into(&src, &mut dst, &net, &far, &MoveDelta::EMPTY);
    assert_eq!(taken(), [0, 0, 2]);
    assert_holds(&dst, &net, &far, "far");
}
