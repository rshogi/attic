use super::*;
use crate::p2nnue::features::orient;
use crate::p2nnue::threat::attacks_of;

/// The features as the reference computes them, perspective by perspective.
fn reference(pos: &Position) -> [Vec<u16>; 2] {
    let board = pos.board();
    let occ = board.occupied();
    let mut kings = Bitboard::EMPTY;
    for c in [Color::Black, Color::White] {
        if let Some(k) = pos.king_square(c) {
            kings.set(k);
        }
    }
    let mut any = [Bitboard::EMPTY; 2];
    let mut cnt = [[0u16; 81]; 2];
    let mut own = [Bitboard::EMPTY; 2];
    for sq in occ.squares() {
        let pc = board.get(sq).unwrap();
        let c = pc.color.index();
        own[c].set(sq);
        let a = attacks_of(pc, sq, occ);
        any[c] |= a;
        for t in a.squares() {
            cnt[c][t.index() as usize] += 1;
        }
    }
    let mut out = [Vec::new(), Vec::new()];
    for p in [Color::Black, Color::White] {
        for kc in [Color::Black, Color::White] {
            let Some(k) = pos.king_square(kc) else {
                continue;
            };
            let side = u16::from(kc != p);
            let enemy = kc.flip().index();
            let ko = orient(k.index() as usize, p) as i32;
            let (kf, kr) = (ko / 9, ko % 9);
            for (d, &(df, dr)) in NEIGH.iter().enumerate() {
                let (tf, tr) = (kf + df, kr + dr);
                if !(0..9).contains(&tf) || !(0..9).contains(&tr) {
                    continue;
                }
                let t = orient((tf * 9 + tr) as usize, p);
                if occ.test(Square::from_index(t as u8).unwrap()) {
                    continue;
                }
                out[p.index()].push(side * 32 + d as u16 * 4 + cnt[enemy][t].min(3));
            }
        }
    }
    for c in [Color::Black, Color::White] {
        let ci = c.index();
        let hang = (own[ci] & any[1 - ci]).and_not(any[ci] | kings);
        let side_b = u16::from(c == Color::White);
        for sq in hang.squares() {
            let pc = board.get(sq).unwrap();
            let pt = piece_index(pc.kind, pc.promoted);
            let r = u16::from(sq.rank());
            out[0].push(K1_DIMS as u16 + side_b * 39 + pt * 3 + r / 3);
            out[1].push(K1_DIMS as u16 + (1 - side_b) * 39 + pt * 3 + (8 - r) / 3);
        }
    }
    out
}

#[test]
fn features_match_the_reference() {
    let net = crate::p2nnue::tests::net();
    assert!(net.kh.k_on && net.kh.h_on);
    for (pos, _) in crate::p2nnue::tests::sample_positions(600) {
        let mut want = reference(&pos);
        let (mut f, mut n) = ([[0u16; MAX_FEATURES]; 2], [0usize; 2]);
        net.kh.features(&pos, &mut f, &mut n);
        for p in 0..2 {
            let mut got = f[p][..n[p]].to_vec();
            got.sort_unstable();
            want[p].sort_unstable();
            assert_eq!(got, want[p]);
        }
    }
}
