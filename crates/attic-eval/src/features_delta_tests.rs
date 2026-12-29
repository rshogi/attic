#![allow(unused_imports, dead_code)]
use super::tests::*;
use super::*;
use attic_state::parse_sfen;

/// Every legal move of a spread of positions, not a hand-picked few: both
/// sides to move, hands full and empty, promoted pieces, drops, captures
/// (including a capture of a promoted piece), promotions and king moves.
/// Each is held against the `active_features` scan by the same invariant.
///
/// Every position must be legal for the side it names: with the other king
/// en prise the generator offers to capture it, and the shapes that read
/// the king square (HalfKP, SFNN) then panic on a position with no king.
#[cfg(not(feature = "nnue_halfkpe9"))]
#[test]
fn move_delta_reconstructs_after_for_every_legal_move() {
    let positions = [
        STARTPOS,
        DROP_HEAVY,
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
        "pnsg1k2l/l1rg2s2/+P1p3n1p/Pp2pp3/L2p2pp1/1B2P2P1/NP1PGPPRP/3S1K2L/3G1S1N1 b B 55",
        "pnsg1k2l/l1rg2s2/+P1p3n1p/Pp2pp3/L2p2pp1/1B2P2P1/NP1PGPPRP/3S1K2L/3G1S1N1 w B 56",
        "4k4/2pP5/9/3+r5/9/6+b2/9/1R1+B5/4K4 b 2G2S2N2L8Pgsnl 1",
        "4k4/2pP5/9/3+r5/9/6+b2/9/1R1+B5/4K4 w 2G2S2N2L8Pgsnl 1",
        "k8/9/9/9/9/9/9/9/8K b RB2G2S2N2L9Prb2g2s2n2l9p 1",
        "1k7/9/9/9/9/9/9/9/7K1 w 3P3p 1",
    ];
    let mut checked = 0;
    for sfen in positions {
        let pos = parse_sfen(sfen).unwrap();
        let mut moves = Vec::new();
        pos.generate_legal_all(&mut moves);
        assert!(!moves.is_empty(), "no legal moves in {sfen}");
        for mv in moves {
            check_move_delta_invariant(sfen, &attic_state::format_usi_move(mv));
            checked += 1;
        }
    }
    assert!(checked > 600, "only {checked} moves were checked");
}

/// The bitset difference is the sorted-merge difference, element for element
/// and in the same order -- on real games (full 40-piece positions, same
/// bucket revisited many times) and on sparse positions, where the padding
/// count differs between the two sides.
#[cfg(not(feature = "sym"))]
#[test]
fn feature_set_diff_equals_the_sorted_merge() {
    use std::collections::HashMap;

    fn check(persp: Color, before: &Position, after: &Position, what: &str) {
        let (kb, ka) = (before.king_square(persp), after.king_square(persp));
        assert_eq!(kb, ka, "test bug: not the same bucket");
        let (list_b, list_a) = (
            active_features(before, persp),
            active_features(after, persp),
        );
        let (want_removed, want_added) = changed_indices(&list_b, &list_a);

        let (mut set_b, mut set_a) = (FeatureSet::new(), FeatureSet::new());
        set_b.fill(before, persp);
        set_a.fill(after, persp);
        assert_eq!(set_b.to_indices(), sorted(&list_b), "{what}: before set");
        assert_eq!(set_a.to_indices(), sorted(&list_a), "{what}: after set");

        let (mut removed, mut added) = (Vec::new(), Vec::new());
        diff_feature_sets(&set_b, &set_a, &mut removed, &mut added);
        assert_eq!(removed, want_removed, "{what}: removed");
        assert_eq!(added, want_added, "{what}: added");
    }

    // 1. Random games: remember the last position seen per (perspective,
    // own-king square) and diff against it whenever the bucket recurs.
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut compared = 0;
    let mut last: HashMap<(usize, u8), Position> = HashMap::new();
    for _ in 0..30 {
        let mut pos = parse_sfen(STARTPOS).unwrap();
        for ply in 0..120 {
            for persp in [Color::Black, Color::White] {
                let king = pos.king_square(persp).unwrap().index();
                if let Some(prev) = last.get(&(persp.index(), king)) {
                    check(persp, prev, &pos, &format!("game ply {ply}"));
                    compared += 1;
                }
                last.insert((persp.index(), king), pos.clone());
            }
            let mut moves = Vec::new();
            pos.generate_legal_all(&mut moves);
            if moves.is_empty() {
                break;
            }
            let mv = moves[(next() % moves.len() as u64) as usize];
            let _ = pos.do_move(mv);
        }
    }
    assert!(
        compared > 500,
        "only {compared} same-bucket pairs were compared"
    );

    // 2. Sparse positions with the kings fixed: the padding count differs
    // (5 pieces vs 12 vs 2), pieces appear and vanish, hands change.
    let sparse = [
        "4k4/9/9/9/9/9/9/9/4K4 b - 1",
        "4k4/9/9/9/9/9/9/9/4K4 b P 1",
        "4k4/9/9/9/9/9/9/9/4K4 w 3P3p 1",
        "4k4/2p+P5/9/3+r5/9/6+b2/9/1R1+B5/4K4 w 2G2S2N2L8Pgsnl 1",
        "4k4/9/4p4/9/9/9/4P4/9/4K4 b 2G 1",
        "4k4/9/9/9/9/9/9/9/4K4 b RB2G2S2N2L9Prb2g2s2n2l9p 1",
    ];
    let positions: Vec<Position> = sparse.iter().map(|f| parse_sfen(f).unwrap()).collect();
    for persp in [Color::Black, Color::White] {
        for a in &positions {
            for b in &positions {
                check(persp, a, b, "sparse pair");
            }
        }
    }
}

#[cfg(not(feature = "nnue_halfkpe9"))]
#[test]
fn move_delta_holds_with_a_king_off_the_left_five_files() {
    // Black's king on 8i: file index 7, which is what `needs_mirror` fires
    // on. Under `HalfKA_hm2` the mirror is real and both sides of this
    // equality carry it; under K, P and HalfKP there is no mirror, and a
    // delta that applied one anyway would land on the wrong columns here
    // and nowhere else. Both kings are covered: White's is on 5a, a file
    // that mirrors from its own perspective too.
    check_move_delta_invariant("4k4/9/9/9/9/9/9/9/1K7 b P 1", "P*5e");
    check_move_delta_invariant("1k7/9/9/9/9/9/9/9/7K1 b P 1", "P*5e");

    // A real position from the KP256 divergence hunt, where the two engines
    // first disagreed.
    check_move_delta_invariant(
        "pnsg1k2l/l1rg2s2/+P1p3n1p/Pp2pp3/L2p2pp1/1B2P2P1/NP1PGPPRP/3S1K2L/3G1S1N1 b B 55",
        "2f2e",
    );
}

#[test]
fn changed_indices_of_identical_lists_is_empty() {
    let pos = parse_sfen(STARTPOS).unwrap();
    let feats = active_features(&pos, Color::Black);
    let (removed, added) = changed_indices(&feats, &feats);
    assert!(removed.is_empty() && added.is_empty());
}

#[cfg(all(feature = "sfnn", not(feature = "sfnn_ka2")))]
#[test]
fn mirror_property_needs_mirror_flag_actually_flips() {
    // Exactly one of the two positions must trigger the mirror path for each
    // perspective, so that the test above is not a trivial no-op.
    let sfen = "2k6/9/4+R4/8P/9/1n7/9/9/6K2 b B2Pgp 1";
    let pos = parse_sfen(sfen).unwrap();
    let mirrored = mirror_position(&pos);
    for persp in [Color::Black, Color::White] {
        let m_pos = needs_mirror(from_persp(king_square(&pos, persp), persp));
        let m_mir = needs_mirror(from_persp(king_square(&mirrored, persp), persp));
        assert_ne!(
            m_pos, m_mir,
            "perspective {persp:?}: mirror flag did not flip"
        );
    }
}
