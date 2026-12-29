use super::*;
use crate::p2nnue::features::{mirror_file, orient};

#[test]
fn tables_cover_the_full_profile() {
    let t = tables();
    assert_eq!(t.pair_base[323] as usize + ATTACKS_PER_CLASS[8], THREAT_DIM);
}

/// The edges as the reference enumerates them, square by square, as
/// `(from, to, attacker, target)`.
fn reference_edges(pos: &Position) -> Vec<(usize, usize, Piece, Piece)> {
    let board = pos.board();
    let occ = board.occupied();
    let mut nonking = occ;
    for c in [Color::Black, Color::White] {
        if let Some(k) = pos.king_square(c) {
            nonking.clear(k);
        }
    }
    let mut out = Vec::new();
    for from in nonking.squares() {
        let pc = board.get(from).unwrap();
        for to in (attacks_of(pc, from, occ) & nonking).squares() {
            let tp = board.get(to).unwrap();
            out.push((from.index() as usize, to.index() as usize, pc, tp));
        }
    }
    out
}

/// `row` as the reference spells it.
fn reference_row(from: usize, to: usize, a: Piece, d: Piece, persp: Color, mirror: bool) -> usize {
    let t = tables();
    let ac = class_of(a) as usize;
    let dc = class_of(d) as usize;
    let a_s = usize::from(a.color != persp);
    let d_s = usize::from(d.color != persp);
    let pattern = if a_s == 1 && ac <= 4 {
        CLASSES + ac
    } else {
        ac
    };
    let mut f = orient(from, persp);
    let mut g = orient(to, persp);
    if mirror {
        f = mirror_file(f);
        g = mirror_file(g);
    }
    let order = t.order[pattern][f][g];
    assert_ne!(order, u8::MAX);
    t.pair_base[a_s * 162 + ac * 18 + d_s * 9 + dc] as usize
        + t.from_offset[pattern][f] as usize
        + order as usize
}

#[test]
fn edges_and_rows_match_the_reference() {
    for (pos, _) in crate::p2nnue::tests::sample_positions(400) {
        let want = reference_edges(&pos);
        let mut got = EdgeList::new();
        got.build(&pos);
        assert_eq!(got.len, want.len());
        assert!(got.as_slice().windows(2).all(|w| w[0] < w[1]));
        for (&e, &(from, to, a, d)) in got.as_slice().iter().zip(&want) {
            for persp in [Color::Black, Color::White] {
                for mirror in [false, true] {
                    assert_eq!(
                        row(e, persp, mirror),
                        reference_row(from, to, a, d, persp, mirror)
                    );
                }
            }
        }
    }
}
