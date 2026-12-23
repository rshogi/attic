#![allow(unused_imports, dead_code)]
use super::tests::*;
use super::*;
#[allow(unused_imports)]
use attic_eval::{NetHeader, NnueNetwork, NnueNetworkBuilder};
#[allow(unused_imports)]
use attic_state::{Piece, PieceKind, Square, parse_sfen};
#[allow(unused_imports)]
use attic_storage::{Bound, TTData, TranspositionTable};

/// The strict search-generated legal set — the moves `pseudo_legal(_, false)`
/// admits, i.e. the moves the search generators actually produce (and thus
/// the only moves that can ever be stored as a TT move). Evasions when in
/// check, else captures ∪ quiets, filtered by [`Position::is_legal`]. Unlike
/// [`Position::generate_legal_all`] (the lenient all-legal set) it prunes
/// the "useless" non-promotions and drops onto cannot-move squares.
fn strict_search_legal(p: &Position) -> Vec<Move> {
    let mut pseudo: Vec<attic_state::ExtMove> = Vec::new();
    if p.in_check() {
        p.generate_evasions(false, &mut pseudo);
    } else {
        p.generate_captures(false, &mut pseudo);
        p.generate_quiets(false, &mut pseudo);
    }
    pseudo
        .into_iter()
        .map(|e| e.mv)
        .filter(|&m| p.is_legal(m))
        .collect()
}

/// The round-trip oracle at one position: every strict search-legal move
/// (the only moves that reach the TT) round-trips through `to_move`, is
/// `pseudo_legal(all=false)`, and the widen chain accepts exactly it.
fn legal_move_chain_oracle(p: &Position, ctx: &str) {
    for m in strict_search_legal(p) {
        let f = move16_of(m);
        assert_eq!(
            p.to_move(f),
            Some(m),
            "{ctx}: to_move({f:#06x}) != its own move"
        );
        assert!(
            p.pseudo_legal(m, false),
            "{ctx}: strict-legal {m:?} is not pseudo_legal(all=false)"
        );
        assert!(
            p.pseudo_legal(m, true),
            "{ctx}: strict-legal {m:?} is not pseudo_legal(all=true)"
        );
        assert!(p.is_legal(m), "{ctx}: strict-legal {m:?} is not legal");
        // The widen chain (all=false) accepts exactly `m` for `f`.
        let accepted = p
            .to_move(f)
            .filter(|&mm| mm.is_ok() && p.pseudo_legal(mm, false) && p.is_legal(mm));
        assert_eq!(
            accepted,
            Some(m),
            "{ctx}: chain does not accept {m:?} for {f:#06x}"
        );
    }
}

/// The totality check plus the widen-oracle equivalence at one position.
fn widen_chain_full_gates(p: &Position, ctx: &str) {
    legal_move_chain_oracle(p, ctx);

    // The all-legal set is exactly what the generate-and-match widen oracle
    // accepts, and the strict set is what the widen chain admits.
    let mut perft_legal = Vec::new();
    p.generate_legal_all(&mut perft_legal);
    let perft_set: std::collections::HashSet<Move> = perft_legal.iter().copied().collect();
    let strict: std::collections::HashSet<Move> = strict_search_legal(p).into_iter().collect();

    // Drive every fragment through the chain, both `all` modes. The
    // loop completing proves totality (no panic); the `if` guard makes the
    // acceptance predicate pseudo-legal ∧ legal by construction. (A torn
    // drop fragment carrying a stray promote bit widens to the same clean
    // drop, so `move16` is not asserted to round-trip over the full sweep —
    // only over real moves, in `legal_move_chain_oracle`.) The count sanity
    // confirms the sweep actually reaches the real moves rather than
    // short-circuiting: every strict-legal move must be among the accepted.
    for all in [false, true] {
        let mut accepted = 0usize;
        for bits in 0u32..=0xFFFF {
            let m16 = bits as u16;
            if let Some(m) = p.to_move(m16)
                && m.is_ok()
                && p.pseudo_legal(m, all)
                && p.is_legal(m)
            {
                accepted += 1;
            }
        }
        assert!(
            accepted >= strict.len(),
            "{ctx}: {accepted} acceptances (all={all}) < {} strict-legal moves",
            strict.len()
        );
    }

    // Oracle equivalence: every fragment the widen oracle accepts (a
    // perft-legal move — lenient promotion rules, so compared under
    // `all == true`) is accepted by the chain with the SAME move.
    // `select_tt_move` over the generated list is the oracle without 65536
    // re-generations (tied to `widen_tt_move` by the sibling test).
    for bits in 0u32..=0xFFFF {
        let m16 = bits as u16;
        if let Some(old) = QSearch::select_tt_move(&perft_legal, m16) {
            let new = p
                .to_move(m16)
                .filter(|&m| m.is_ok() && p.pseudo_legal(m, true) && p.is_legal(m));
            assert_eq!(
                new,
                Some(old),
                "{ctx}: the widen oracle accepts {old:?} for {m16:#06x}, the chain gives {new:?}"
            );
        }
    }

    // `strict ⊆ perft` with NO exception: the all-legal set
    // (`generate_legal_all`) and the strict search set are both
    // repetition-blind, so the only reason `strict` is
    // smaller is its promotion / cannot-move pruning — every strict-legal
    // move is an all-legal move.
    let missing: Vec<Move> = strict.difference(&perft_set).copied().collect();
    assert!(
        missing.is_empty(),
        "{ctx}: strict search-legal moves absent from the all-legal set: {missing:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn to_move_widen_chain_totality_and_oracle() {
    for sfen in TORN_ENTRY_SFENS {
        let p = pos(sfen);
        widen_chain_full_gates(&p, sfen);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn to_move_widen_chain_oracle_over_playouts() {
    // The legal-move oracle must hold along a deterministic
    // playout of >= 30 plies from each fixture. The move choice rotates by
    // ply so the line advances rather than shuffling in place.
    for sfen in TORN_ENTRY_SFENS {
        let mut p = pos(sfen);
        for ply in 0..30usize {
            legal_move_chain_oracle(&p, &format!("{sfen} @ ply {ply}"));
            let mut legal = Vec::new();
            p.generate_legal_all(&mut legal);
            if legal.is_empty() {
                break; // terminal position (mate / stalemate)
            }
            let pick = legal[ply % legal.len()];
            let _ = p.do_move(pick);
        }
    }
}

// -----------------------------------------------------------------
// Aborted searches and PV reporting.
// -----------------------------------------------------------------

/// Three distinct root moves of the start position, scored.
fn scored_lines(scores: [Value; 3]) -> Vec<RootMove> {
    let p = pos("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
    legal_moves(&p)
        .into_iter()
        .take(3)
        .zip(scores)
        .map(|(m, score)| {
            let mut rm = RootMove::new(m);
            rm.score = score;
            rm.uci_score = score;
            rm
        })
        .collect()
}

#[test]
fn aborted_line_restores_an_exact_previous_score_no_better_than_the_line_before() {
    // Line 0 is a proven loss; the aborted line 1 claims a better score.
    let mut rms = scored_lines([mated_in(10), 100, -VALUE_INFINITE]);
    rms[1].previous_score = mated_in(8);
    rms[1].previous_score_exact = true;
    rms[1].previous_pv = vec![rms[1].mv, rms[0].mv];
    rms[1].inexact_lower = true;
    settle_aborted_line(&mut rms, 1, 3);
    assert_eq!(rms[1].score, mated_in(8));
    assert_eq!(rms[1].uci_score, mated_in(8));
    assert_eq!(rms[1].previous_score, -VALUE_INFINITE);
    assert_eq!(rms[1].pv, rms[1].previous_pv);
    assert!(!rms[1].is_inexact());
}

#[test]
fn aborted_line_without_a_usable_previous_score_is_capped_or_bounded() {
    // Behind a proven loss: capped at that loss, PV cut to the move, upper
    // bound.
    let mut rms = scored_lines([mated_in(10), 100, -VALUE_INFINITE]);
    let reply = rms[0].mv;
    rms[1].pv.push(reply);
    rms[1].previous_score = 50;
    rms[1].previous_score_exact = false;
    settle_aborted_line(&mut rms, 1, 3);
    assert_eq!(rms[1].score, mated_in(10));
    assert_eq!(rms[1].pv.len(), 1);
    assert!(rms[1].inexact_upper && !rms[1].inexact_lower);

    // Its own exact loss behind a normal line: a lower bound, score kept.
    let mut rms = scored_lines([30, mated_in(8), -VALUE_INFINITE]);
    settle_aborted_line(&mut rms, 1, 3);
    assert_eq!(rms[1].score, mated_in(8));
    assert!(rms[1].inexact_lower && !rms[1].inexact_upper);
    assert!(!rms[1].is_exact_loss());
}

#[test]
fn aborted_line_marks_later_exact_losses_inexact_and_leaves_others() {
    let mut rms = scored_lines([30, 20, mated_in(6)]);
    settle_aborted_line(&mut rms, 1, 3);
    assert!(!rms[1].is_inexact(), "a normal aborted line is left alone");
    assert!(rms[2].inexact_lower, "a later exact loss becomes a bound");
    // Beyond `multi_pv` nothing is touched.
    let mut rms = scored_lines([30, 20, mated_in(6)]);
    settle_aborted_line(&mut rms, 1, 2);
    assert!(!rms[2].is_inexact());
}

#[test]
#[cfg_attr(miri, ignore)]
fn pv_lines_report_previous_scores_with_their_own_pv() {
    let net = zero_net();
    let table = fresh_tt();
    let q = QSearch::new(&net, &table);
    let root = pos("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
    let mut rms = scored_lines([40, -VALUE_INFINITE, 10]);
    rms[0].inexact_lower = true;
    rms[0].uci_score = 35;
    rms[1].previous_score = 25;
    rms[1].previous_pv = vec![rms[1].mv, rms[0].mv];
    rms[2].inexact_upper = true;

    let infos = q.build_pv_infos(&root, &rms, 6, 3, 0);
    assert_eq!(infos.len(), 3);
    // A scored line carries its bound whatever its index.
    assert_eq!((infos[0].depth, infos[0].score), (6, 35));
    assert_eq!(infos[0].bound, PvBound::Lower);
    assert_eq!(infos[2].bound, PvBound::Upper);
    // An unscored line reports its previous score and PV, one ply
    // shallower and exact.
    assert_eq!((infos[1].depth, infos[1].score), (5, 25));
    assert_eq!(infos[1].bound, PvBound::Exact);
    assert_eq!(infos[1].pv, rms[1].previous_pv);

    // At depth 1 an unscored non-first line is skipped.
    assert_eq!(q.build_pv_infos(&root, &rms, 1, 3, 0).len(), 2);
}

#[test]
#[cfg_attr(miri, ignore)]
fn ponder_falls_back_to_the_candidate_on_a_moveless_tt_hit() {
    let net = zero_net();
    let mut table = fresh_tt();
    let root = pos("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
    let best = legal_moves(&root)[0];
    let mut child = root.clone();
    let _ = child.do_move(best);
    let candidate = legal_moves(&child)[0];
    // A score-only entry for the child position.
    prewrite(
        &mut table,
        &child,
        12,
        false,
        Bound::Lower,
        4,
        0,
        VALUE_NONE,
    );
    assert!(probe_root(&mut table, &child).0);

    let mut q = QSearch::new(&net, &table);
    let mut rm = RootMove::new(best);
    q.extract_ponder(&mut root.clone(), &mut rm, candidate);
    assert_eq!(rm.pv, vec![best, candidate]);
}
