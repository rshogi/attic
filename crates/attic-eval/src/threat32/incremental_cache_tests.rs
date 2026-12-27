//! The king-square cache of [`super::super::finny`] against what it stands in for, a
//! rebuild.

use attic_state::{format_sfen, parse_sfen};

use super::super::evaluate;
use super::super::finny::Finny;
use super::super::incremental::State;
use super::{CROWDED, assert_same, prime, refreshed, synthetic, usi};

/// The kings stepping back and forth: every derive goes through the cache (a rebuild the
/// first time a king reaches a square, a difference from the cached sum when it comes
/// back), and comes out a rebuild.
#[test]
fn king_moves_through_the_cache_match_a_rebuild() {
    let mut net = synthetic();
    let mut pos = parse_sfen(CROWDED).unwrap();
    prime(&mut net, &pos);
    let mut cache = Finny::default();
    let mut state = refreshed(&net, &pos).state().clone();
    let line = [
        "1i2i", "9a8a", "2i1i", "8a9a", "1i2h", "9a8b", "2h1i", "8b9a", "1i2i", "9a8a",
    ];
    let mut through_cache = 0;
    for mv in line {
        let mv = usi(&pos, mv);
        let _ = pos.do_move(mv);
        prime(&mut net, &pos);
        let mut child = Box::new(State::EMPTY);
        let stats =
            State::derive_with(&state, &mut child, &net.model, &pos, Some(&mut cache), None);
        through_cache += stats.rebuilt.iter().filter(|&&r| r).count();
        assert_same(&child, refreshed(&net, &pos).state(), &format_sfen(&pos));
        assert_eq!(child.evaluate(&net.model, &pos), evaluate(&net, &pos));
        state = *child;
    }
    assert_eq!(through_cache, line.len());
    assert!(
        cache.hits > 0,
        "the cache never hit on a revisited king square"
    );
    // Another model empties the cache rather than reading sums built from this one.
    let other = synthetic();
    let mut child = Box::new(State::EMPTY);
    State::derive_with(
        &State::EMPTY,
        &mut child,
        &other.model,
        &pos,
        Some(&mut cache),
        None,
    );
    assert_same(&child, refreshed(&other, &pos).state(), "another model");
}

/// Replacing the model with a different one (even one a later allocation might put at
/// the same address) empties the cache and a state built from the old model is rebuilt,
/// so the score is the new model's exact one.
#[test]
fn replacing_the_model_invalidates_the_cache() {
    let mut net = synthetic();
    let mut pos = parse_sfen(CROWDED).unwrap();
    prime(&mut net, &pos);
    let mut cache = Finny::default();
    let state = refreshed(&net, &pos).state().clone();
    for mv in ["1i2i", "9a8a", "2i1i", "8a9a"] {
        let mv = usi(&pos, mv);
        let _ = pos.do_move(mv);
        prime(&mut net, &pos);
        let mut child = Box::new(State::EMPTY);
        State::derive_with(&state, &mut child, &net.model, &pos, Some(&mut cache), None);
    }
    let mut other = synthetic();
    other.model.id = net.model.id + 1000;
    prime(&mut other, &pos);
    let mut child = Box::new(State::EMPTY);
    State::derive_with(
        &state,
        &mut child,
        &other.model,
        &pos,
        Some(&mut cache),
        None,
    );
    assert_same(&child, refreshed(&other, &pos).state(), "replaced model");
    assert_eq!(child.evaluate(&other.model, &pos), evaluate(&other, &pos));
}
