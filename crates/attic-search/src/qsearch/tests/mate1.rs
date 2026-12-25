//! A mate in one ends the node before any move is made.

use super::*;

// Black to move with a 1-ply gold-drop mate (G*8a).
const MATE_IN_1: &str = "k8/9/G1N6/9/9/9/9/9/8K b G 1";

#[test]
#[cfg_attr(miri, ignore)]
fn mate_1ply_short_circuits_with_exact_tt_write() {
    let p = pos(MATE_IN_1);
    assert!(!p.in_check());
    assert!(mate_1ply(&p).is_some());

    let net = zero_net();
    let mut table = fresh_tt();
    let out = {
        let mut q = QSearch::new(&net, &table);
        q.run(&mut p.clone(), -VALUE_INFINITE, VALUE_INFINITE, true, true)
    };
    assert_eq!(out.value, mate_in(1)); // mate_in(ss->ply + 1) at ply 0
    assert_eq!(out.nodes, 0, "the mate is found before any do_move");

    let (found, data) = probe_root(&mut table, &p);
    assert!(found);
    assert_eq!(data.bound, Bound::Exact);
    assert_eq!(data.depth, DEPTH_QS);
    assert_eq!(data.value, mate_in(1), "raw mate score, not value_to_tt'd");
    assert_eq!(data.eval, VALUE_NONE, "unadjustedStaticEval is still NONE");
    assert_eq!(data.move16, move16_of(mate_1ply(&p).unwrap()));
}
