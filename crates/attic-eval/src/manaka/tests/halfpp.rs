//! `ATTIC_SYNN_HALFPP=3`: an hm net read without the pairs of two of the other side's pieces, through the
//! accumulator's lists by owner.

/// The accumulator's two lists, kept by every derive, against the sums a refresh gives, on a synthetic hm net
/// read as `ATTIC_SYNN_HALFPP=3` reads it, over games that walk the kings across the fifth file: the derive
/// keeps the lists (each removal out before its rows, each addition in after them) and the pair sums it moves
/// by them are the refresh's.
use attic_state::Color;

use super::super::halfpp::HalfMode;
use super::super::{Accumulator, FinnyCache};
use super::fixtures::{assert_close_relative, king_walk_game, synthetic};
use crate::MoveDelta;

#[test]
fn a_split_derive_is_a_refresh_when_the_kings_walk_across_the_line() {
    let mut net = synthetic().replicate();
    assert!(net.pair.use_halfpp(HalfMode::Split));
    let net = &net;
    let mut cache = FinnyCache::default();
    let mut moves = 0;
    for seed in 1..=12 {
        let game = king_walk_game(seed, 140, 0.30, 0.25);
        let mut acc = Accumulator::new();
        acc.refresh(net, &game[0].0);
        let mut derived = Accumulator::new();
        for (before, mv) in &game {
            let delta = MoveDelta::from_move(before, *mv);
            let mut after = before.clone();
            let _ = after.do_move(*mv);
            Accumulator::derive_into_cached(&acc, &mut derived, net, &after, &delta, &mut cache);
            let mut rebuilt = Accumulator::new();
            rebuilt.refresh(net, &after);
            for color in [Color::Black, Color::White] {
                assert_close_relative(
                    "pair",
                    &derived.pair(color),
                    &rebuilt.pair(color),
                    super::forward::PAIR_DRIFT,
                );
            }
            let (d, r) = (derived.split_for_test(), rebuilt.split_for_test());
            for side in 0..2 {
                let (mut a, mut b) = (d.same(side).to_vec(), r.same(side).to_vec());
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b, "seed {seed}: owner {side}'s list");
            }
            acc.clone_from(&derived);
            moves += 1;
        }
    }
    assert!(moves > 1000, "{moves} moves");
}

/// An accumulator refreshed against a split table and derived against a table of another mode would index S
/// as a square it is not, past the end of the tables. That stops at a check, in release as in debug, before
/// any load.
#[test]
#[should_panic(expected = "not split")]
fn a_split_accumulator_derived_against_a_table_of_another_mode_stops_before_it_reads() {
    let mut split = synthetic().replicate();
    assert!(split.pair.use_halfpp(HalfMode::Split));
    let mut lists = synthetic().replicate();
    assert!(lists.pair.use_halfpp(HalfMode::Lists));
    let mut cache = FinnyCache::default();
    let game = king_walk_game(1, 8, 0.0, 0.0);
    let (before, mv) = &game[0];
    let mut acc = Accumulator::new();
    acc.refresh(&split, before);
    let delta = MoveDelta::from_move(before, *mv);
    let mut after = before.clone();
    let _ = after.do_move(*mv);
    let mut derived = Accumulator::new();
    Accumulator::derive_into_cached(&acc, &mut derived, &lists, &after, &delta, &mut cache);
}

/// `ATTIC_SYNN_HALFPP` and `ATTIC_SYNN_PAIR` together: a halfpp request on a table rounded to bytes is a load
/// error and not the full table, and a table read through halfpp is not rounded after it, so that its
/// `precision` stays what is read.
#[test]
fn a_halfpp_request_the_table_cannot_carry_out_is_an_error() {
    use super::super::PairPrecision;
    use super::super::loader::use_halfpp;

    let mut rounded = synthetic().replicate();
    rounded.use_pair_precision(PairPrecision::I8);
    assert!(use_halfpp(&mut rounded, Some("3")).is_err());
    assert!(rounded.pair.half().is_none());

    let mut halfpp = synthetic().replicate();
    use_halfpp(&mut halfpp, Some("3")).expect("an hm table of halves");
    assert!(halfpp.pair.half().is_some_and(|half| half.is_split()));
    halfpp.use_pair_precision(PairPrecision::I8);
    assert_eq!(halfpp.pair.precision(), PairPrecision::F16);

    let mut full = synthetic().replicate();
    use_halfpp(&mut full, None).expect("no request");
    use_halfpp(&mut full, Some("0")).expect("not a mode");
    assert!(full.pair.half().is_none());
}

/// Every legal move of a node derived from the same parent, one after another, with one cache, as a search
/// derives the children of a node and goes back to the parent between them: each child is a refresh of its
/// position, its lists are the refresh's, and the parent is left as it was. A child whose king crosses the
/// fifth file reads and writes the fold entries the siblings before it left, so the siblings test what a
/// walk down one line does not.
#[test]
fn split_siblings_derived_from_one_parent_are_each_a_refresh() {
    let mut net = synthetic().replicate();
    assert!(net.pair.use_halfpp(HalfMode::Split));
    let net = &net;
    let mut cache = FinnyCache::default();
    let (mut children, mut crossings) = (0, 0);
    let mut legal = Vec::new();
    for seed in 1..=4 {
        let game = king_walk_game(seed, 60, 0.30, 0.25);
        let mut parent = Accumulator::new();
        parent.refresh(net, &game[0].0);
        for (before, line_move) in &game {
            let kept = parent.clone();
            legal.clear();
            before.generate_legal_all(&mut legal);
            for &mv in &legal {
                let delta = MoveDelta::from_move(before, mv);
                let mut after = before.clone();
                let _ = after.do_move(mv);
                let mut child = Accumulator::new();
                Accumulator::derive_into_cached(
                    &parent, &mut child, net, &after, &delta, &mut cache,
                );
                let mut rebuilt = Accumulator::new();
                rebuilt.refresh(net, &after);
                for color in [Color::Black, Color::White] {
                    assert_close_relative(
                        "pair",
                        &child.pair(color),
                        &rebuilt.pair(color),
                        super::forward::PAIR_DRIFT,
                    );
                }
                let (d, r) = (child.split_for_test(), rebuilt.split_for_test());
                for side in 0..2 {
                    let (mut a, mut b) = (d.same(side).to_vec(), r.same(side).to_vec());
                    a.sort_unstable();
                    b.sort_unstable();
                    assert_eq!(a, b, "seed {seed}: owner {side}'s list");
                }
                crossings += usize::from(child.folded_for_test() != parent.folded_for_test());
                children += 1;
            }
            for color in [Color::Black, Color::White] {
                assert_eq!(
                    parent.pair(color),
                    kept.pair(color),
                    "a derive moved its parent"
                );
            }
            // Down the game's line to the next node.
            let delta = MoveDelta::from_move(before, *line_move);
            let mut after = before.clone();
            let _ = after.do_move(*line_move);
            let mut next = Accumulator::new();
            Accumulator::derive_into_cached(&parent, &mut next, net, &after, &delta, &mut cache);
            parent = next;
        }
    }
    assert!(children > 5_000, "{children} children");
    assert!(
        crossings > 100,
        "{crossings} crossings among {children} children"
    );
}
