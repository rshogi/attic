#![allow(unused_imports, dead_code)]
#[allow(unused_imports)]
use super::tests::*;
use super::transformer_derive_tests::choose;
use super::*;
#[allow(unused_imports)]
use crate::features::MoveDelta;
#[allow(unused_imports)]
use crate::finny::FinnyCache;
#[allow(unused_imports)]
use crate::types::{NetHeader, NnueNetworkBuilder};
#[allow(unused_imports)]
use attic_state::{Move, PieceKind, format_usi_move, parse_sfen, parse_usi_move};

#[test]
#[cfg_attr(miri, ignore)]
fn cached_refresh_absorbs_a_stale_entry_from_a_different_position() {
    // The same king square in both positions but wildly different piece
    // sets, so the second rebuild hits a warm entry belonging to the first.
    let a = parse_sfen(STARTPOS).unwrap();
    let b = parse_sfen("4k4/9/2+R6/9/9/1n2s4/9/9/4K4 b GPl2p 1").unwrap();
    assert_eq!(a.king_square(Color::Black), b.king_square(Color::Black));

    let net = synthetic_net_covering(&[a.clone(), b.clone()]);
    let mut cache = FinnyCache::new();

    assert_cached_refresh_matches(&mut cache, &net, &a, Color::Black, "cold entry");
    assert_cached_refresh_matches(
        &mut cache,
        &net,
        &b,
        Color::Black,
        "stale entry, same bucket",
    );
    assert_cached_refresh_matches(&mut cache, &net, &a, Color::Black, "stale entry, reversed");
}

#[test]
#[cfg_attr(miri, ignore)]
fn cached_refresh_invalidates_on_a_network_change() {
    let pos = parse_sfen(STARTPOS).unwrap();
    let net_a = synthetic_net_covering_salted(std::slice::from_ref(&pos), 0);
    let net_b = synthetic_net_covering_salted(std::slice::from_ref(&pos), 5);
    assert_ne!(
        net_a.ft_biases.to_vec(),
        net_b.ft_biases.to_vec(),
        "the two synthetic nets must actually differ",
    );

    let mut cache = FinnyCache::new();
    assert_cached_refresh_matches(&mut cache, &net_a, &pos, Color::Black, "net A, cold");

    // Rebuilding the same position against a different network must reset
    // the cache; reusing the entry would return the first net's half.
    assert_cached_refresh_matches(&mut cache, &net_b, &pos, Color::Black, "net B after net A");
    assert!(
        !cache.is_warm(Color::White, pos.king_square(Color::White).unwrap()),
        "the reset must clear every entry, not just the one rebuilt",
    );
    // And back again, which must reset a second time.
    assert_cached_refresh_matches(&mut cache, &net_a, &pos, Color::Black, "net A after net B");
}

#[test]
#[cfg_attr(miri, ignore)]
fn derive_into_cached_matches_derive_into_on_a_king_move() {
    // On a move that rebuilds, the cached entry point must agree with both
    // the uncached one and a from-scratch refresh.
    let mut pos = parse_sfen("4k4/9/9/9/9/9/9/9/4K4 b - 1").unwrap();
    let mv = parse_usi_move("5i5h", &pos).unwrap();
    let mut after_pos = pos.clone();
    after_pos.do_move(mv);
    let net = synthetic_net_covering(&[pos.clone(), after_pos]);

    let mut parent = Accumulator::new();
    parent.refresh(&net, &pos);

    let delta = MoveDelta::from_move(&pos, mv);
    // Only where the index embeds the own king; a KP king move is a delta.
    assert_eq!(
        delta.half(Color::Black).is_none(),
        !cfg!(any(
            feature = "nnue_kp",
            feature = "sym_kp",
            feature = "sfnn_ka2"
        )),
        "this fixture must exercise the rebuild arm",
    );
    pos.do_move(mv);

    let mut uncached = Accumulator::new();
    Accumulator::derive_into(&parent, &mut uncached, &net, &pos, &delta);

    let mut cache = FinnyCache::new();
    let mut cached = Accumulator::new();
    Accumulator::derive_into_cached(&parent, &mut cached, &net, &pos, &delta, &mut cache);

    let mut expected = Accumulator::new();
    expected.refresh(&net, &pos);

    for color in [Color::Black, Color::White] {
        assert_eq!(
            cached.perspective(color),
            expected.perspective(color),
            "{color:?}: derive_into_cached != refresh",
        );
        assert_eq!(
            cached.perspective(color),
            uncached.perspective(color),
            "{color:?}: derive_into_cached != derive_into",
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn derive_into_cached_stays_bit_exact_over_a_long_playout() {
    // The playout test re-run through one persistent cache, so that real
    // king moves and real warm-entry hits occur along the way.
    const PLIES: usize = 48;

    let mut walk = parse_sfen(STARTPOS).unwrap();
    let mut visited = vec![walk.clone()];
    let mut line: Vec<Move> = Vec::new();
    for ply in 0..PLIES {
        let mut moves: Vec<Move> = Vec::new();
        walk.generate_legal_all(&mut moves);
        if moves.is_empty() {
            break;
        }
        // The derive loop below visits sibling king-move successors, so
        // their feature columns must be seeded too.
        for &m in moves
            .iter()
            .filter(|m| !m.is_drop() && m.moved_piece_after().kind == PieceKind::King)
        {
            let mut side = walk.clone();
            side.do_move(m);
            visited.push(side);
        }
        let mv = choose(ply, &walk, &moves);
        line.push(mv);
        walk.do_move(mv);
        visited.push(walk.clone());
    }
    assert!(line.len() >= 30, "playout too short: {}", line.len());
    let net = synthetic_net_covering(&visited);

    let mut cache = FinnyCache::new();
    let mut king_moves = 0usize;
    let mut warm_hits = 0usize;

    // A single linear playout rarely revisits a king square, but a real
    // search does constantly. The sibling loop below models trying several
    // king moves at one node, the repeated pass re-searching one from many.
    for pass in 0..2 {
        let mut pos = parse_sfen(STARTPOS).unwrap();
        let mut base = Accumulator::new();
        base.refresh(&net, &pos);
        let mut stack: Vec<Accumulator> = vec![base];

        for (i, &mv) in line.iter().enumerate() {
            let mut siblings: Vec<Move> = Vec::new();
            pos.generate_legal_all(&mut siblings);
            siblings.retain(|m| {
                *m != mv && !m.is_drop() && m.moved_piece_after().kind == PieceKind::King
            });
            for &sib in siblings.iter().chain(std::iter::once(&mv)) {
                let delta = MoveDelta::from_move(&pos, sib);
                let undo = pos.do_move(sib);

                // Classified before the rebuild: an arm whose entry is
                // already initialised is exactly a warm hit.
                for color in [Color::Black, Color::White] {
                    if delta.half(color).is_none() {
                        king_moves += 1;
                        if cache.is_warm(color, pos.king_square(color).unwrap()) {
                            warm_hits += 1;
                        }
                    }
                }

                let mut child = Accumulator::new();
                Accumulator::derive_into_cached(
                    stack.last().unwrap(),
                    &mut child,
                    &net,
                    &pos,
                    &delta,
                    &mut cache,
                );

                let mut expected = Accumulator::new();
                expected.refresh(&net, &pos);
                for color in [Color::Black, Color::White] {
                    assert_eq!(
                        child.perspective(color),
                        expected.perspective(color),
                        "{color:?}: drift on pass {pass} at ply {i} after `{}`",
                        format_usi_move(sib),
                    );
                }
                cache.assert_invariant(&net);

                pos.undo_move(sib, undo);
                if sib == mv {
                    pos.do_move(mv);
                    stack.push(child);
                }
            }
        }
    }

    if cfg!(any(
        feature = "nnue_kp",
        feature = "sym_kp",
        feature = "sfnn_ka2"
    )) {
        // A KP index embeds no king: its king moves are plain deltas (the
        // drift check above still covered them) and never reach the cache.
        assert_eq!(king_moves, 0, "a KP king move must be a delta");
    } else {
        assert!(king_moves > 0, "playout exercised no king move");
        assert_eq!(
            warm_hits == 0,
            FORCE_REFRESH,
            "unexpected warm cache coverage"
        );
    }
}

#[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
#[test]
fn output_transform_lays_out_stm_then_other() {
    let mut acc = Accumulator::new();
    acc.perspectives[Color::Black.index()][0] = 200;
    acc.perspectives[Color::Black.index()][HALF] = 100;
    acc.perspectives[Color::White.index()][0] = 250;
    acc.perspectives[Color::White.index()][HALF] = 50;

    let mut out = [0u8; FT_OUTPUT_DIMS];
    acc.output_transform(Color::Black, &mut out);
    assert_eq!(out[0], 39);
    assert_eq!(out[HALF], 24);
    assert!(out[1..HALF].iter().all(|&x| x == 0));
    assert!(out[HALF + 1..].iter().all(|&x| x == 0));

    let mut out_w = [0u8; FT_OUTPUT_DIMS];
    acc.output_transform(Color::White, &mut out_w);
    assert_eq!(out_w[0], 24);
    assert_eq!(out_w[HALF], 39);
}

#[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
#[test]
fn output_transform_clamps_min_zero_and_max() {
    let mut acc = Accumulator::new();
    let black = &mut acc.perspectives[Color::Black.index()];
    black[0] = -1_000;
    black[HALF] = 200;
    black[1] = 254;
    black[HALF + 1] = 0;
    black[2] = 30_000;
    black[HALF + 2] = 30_000;
    black[3] = EWM_CLAMP as i16;
    black[HALF + 3] = EWM_CLAMP as i16;
    black[4] = 100;
    black[HALF + 4] = 50;

    let mut out = [0u8; FT_OUTPUT_DIMS];
    acc.output_transform(Color::Black, &mut out);
    assert_eq!(out[0], 0, "negative clamps to zero");
    assert_eq!(out[1], 0, "zero factor yields zero");
    assert_eq!(out[2], 126, "saturated pair");
    assert_eq!(out[3], 126, "exact ceiling pair");
    assert_eq!(out[4], 9, "mid-range pair");
}

#[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
#[test]
fn output_transform_full_row_matches_scalar_formula() {
    // Cross-checked against a direct transcription of the reference formula.
    let mut acc = Accumulator::new();
    for color in [Color::Black, Color::White] {
        let half = &mut acc.perspectives[color.index()];
        for i in 0..HIDDEN_SIZE {
            half[i] = ((i as i32 * 5 + color.index() as i32 * 3) % 400 - 50) as i16;
        }
    }

    for stm in [Color::Black, Color::White] {
        let mut out = [0u8; FT_OUTPUT_DIMS];
        acc.output_transform(stm, &mut out);

        let order = [stm, stm.flip()];
        for (p, persp) in order.iter().enumerate() {
            let half = acc.perspective(*persp);
            for j in 0..HALF {
                let s0 = (half[j] as i32).clamp(0, EWM_CLAMP);
                let s1 = (half[j + HALF] as i32).clamp(0, EWM_CLAMP);
                let expected = ((s0 * s1) >> EWM_SHIFT) as u8;
                assert_eq!(out[p * HALF + j], expected, "stm {stm:?} half {p} lane {j}");
            }
        }
    }
}

/// The threat shape's transform, laid out like the others but at the file's scale:
/// `(clamp(a, 0, 127) * clamp(b, 0, 127)) >> 7`.
#[cfg(feature = "sfnn_threat")]
#[test]
fn threat_output_transform_lays_out_stm_then_other() {
    let mut acc = Accumulator::new();
    acc.perspectives[Color::Black.index()][0] = 100;
    acc.perspectives[Color::Black.index()][HALF] = 50;
    acc.perspectives[Color::White.index()][0] = 125;
    acc.perspectives[Color::White.index()][HALF] = 25;

    let mut out = [0u8; FT_OUTPUT_DIMS];
    acc.output_transform(Color::Black, &mut out);
    assert_eq!(out[0], 39); // 100 * 50 >> 7
    assert_eq!(out[HALF], 24); // 125 * 25 >> 7
    assert!(out[1..HALF].iter().all(|&x| x == 0));
    assert!(out[HALF + 1..].iter().all(|&x| x == 0));

    let mut out_w = [0u8; FT_OUTPUT_DIMS];
    acc.output_transform(Color::White, &mut out_w);
    assert_eq!(out_w[0], 24);
    assert_eq!(out_w[HALF], 39);
}

#[cfg(feature = "sfnn_threat")]
#[test]
fn threat_output_transform_clamps_at_127_not_254() {
    let mut acc = Accumulator::new();
    let black = &mut acc.perspectives[Color::Black.index()];
    black[0] = -1_000;
    black[HALF] = 100;
    black[1] = 127;
    black[HALF + 1] = 0;
    black[2] = 30_000;
    black[HALF + 2] = 30_000;
    black[3] = 127;
    black[HALF + 3] = 127;
    black[4] = 200; // above 127: clamps to 127, unlike the doubled shapes' 254
    black[HALF + 4] = 64;

    let mut out = [0u8; FT_OUTPUT_DIMS];
    acc.output_transform(Color::Black, &mut out);
    assert_eq!(out[0], 0, "negative clamps to zero");
    assert_eq!(out[1], 0, "zero factor yields zero");
    assert_eq!(out[2], 126, "saturated pair");
    assert_eq!(out[3], 126, "exact ceiling pair");
    assert_eq!(out[4], 63, "127 * 64 >> 7");
}

#[cfg(feature = "sfnn_threat")]
#[test]
fn threat_output_transform_full_row_matches_the_formula() {
    let mut acc = Accumulator::new();
    for color in [Color::Black, Color::White] {
        let half = &mut acc.perspectives[color.index()];
        for i in 0..HIDDEN_SIZE {
            half[i] = ((i as i32 * 5 + color.index() as i32 * 3) % 400 - 50) as i16;
        }
    }
    for stm in [Color::Black, Color::White] {
        let mut out = [0u8; FT_OUTPUT_DIMS];
        acc.output_transform(stm, &mut out);
        let order = [stm, stm.flip()];
        for (p, persp) in order.iter().enumerate() {
            let half = acc.perspective(*persp);
            for j in 0..HALF {
                let a = (half[j] as i32).clamp(0, 127);
                let b = (half[j + HALF] as i32).clamp(0, 127);
                assert_eq!(
                    out[p * HALF + j] as i32,
                    (a * b) >> 7,
                    "stm {stm:?} half {p} lane {j}"
                );
            }
        }
    }
}
