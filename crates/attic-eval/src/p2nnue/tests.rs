//! Parity tests over [`super::synthetic_network`].

use attic_state::{Move, parse_sfen};

use super::forward::{propagate_main, transform};
use super::*;

pub(super) const FIXTURES: &[&str] = &[
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
    "3gk4/9/4p4/9/4r4/9/4P4/9/4K1B2 w RBG2S2N2L7Pgsnlp 1",
    "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
    "2k6/9/4+R4/8P/9/1n7/9/9/6K2 b B2Pgp 1",
];

pub(super) fn net() -> &'static P2Network {
    static NET: std::sync::OnceLock<P2Network> = std::sync::OnceLock::new();
    NET.get_or_init(|| synthetic_network(0x5EED))
}

#[test]
fn synthetic_breakdowns() {
    let net = net();
    for sfen in FIXTURES {
        let pos = parse_sfen(sfen).unwrap();
        let mut acc = Accumulator::new();
        acc.refresh(net, &pos);
        let b = breakdown(net, &acc, &pos);
        eprintln!("{sfen}: {b:?}");
    }
}

/// A seeded walk of random games, comparing the incremental accumulator with a
/// rebuild at every ply.
#[test]
fn incremental_matches_refresh_along_random_games() {
    let net = net();
    let mut x = 0x1234_5678_9abc_def0u64;
    let mut buckets = [0u32; BUCKETS];
    let mut lams = [0u32; 3];
    for sfen in FIXTURES {
        for _game in 0..6 {
            let mut pos = parse_sfen(sfen).unwrap();
            let mut acc = Accumulator::new();
            acc.refresh(net, &pos);
            let mut cache = FinnyCache::new();
            for _ply in 0..120 {
                let mut moves: Vec<Move> = Vec::new();
                pos.generate_legal_all(&mut moves);
                if moves.is_empty() {
                    break;
                }
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                // Prefer captures, so hands fill and progress moves on.
                let caps: Vec<Move> = moves
                    .iter()
                    .copied()
                    .filter(|m| !m.is_drop() && pos.board().get(m.to_sq()).is_some())
                    .collect();
                let mv = if !caps.is_empty() && x.is_multiple_of(3) {
                    caps[(x >> 8) as usize % caps.len()]
                } else {
                    moves[(x >> 8) as usize % moves.len()]
                };
                let delta = MoveDelta::from_move(&pos, mv);
                pos.do_move(mv);
                let mut child = Accumulator::new();
                Accumulator::derive_into_cached(&acc, &mut child, net, &pos, &delta, &mut cache);
                acc = child;
                buckets[acc.bucket as usize] += 1;
                lams[match acc.lam {
                    0 => 0,
                    256 => 2,
                    _ => 1,
                }] += 1;
                assert_eq!(
                    evaluate_with(net, &acc, &pos),
                    evaluate_refreshed(net, &acc, &pos),
                    "{}",
                    attic_state::format_sfen(&pos)
                );
            }
        }
    }
    eprintln!("buckets {buckets:?} lam {lams:?}");
}

/// Positions from seeded random games, with their complete accumulators.
pub(super) fn sample_positions(n: usize) -> Vec<(attic_state::Position, Accumulator)> {
    let net = net();
    let mut out = Vec::new();
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    'outer: for sfen in FIXTURES.iter().cycle() {
        let mut pos = parse_sfen(sfen).unwrap();
        for _ in 0..80 {
            let mut moves: Vec<Move> = Vec::new();
            pos.generate_legal_all(&mut moves);
            if moves.is_empty() {
                break;
            }
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            pos.do_move(moves[(x >> 8) as usize % moves.len()]);
            let mut acc = Accumulator::new();
            acc.refresh(net, &pos);
            out.push((pos.clone(), acc));
            if out.len() >= n {
                break 'outer;
            }
        }
    }
    out
}

/// `cargo test --release -p attic-eval --features p2nnue_halfkahm_1024_15_32_opn_kh --lib
/// p2nnue::tests::eval_parts -- --ignored --nocapture`
#[test]
#[ignore = "timing run"]
fn eval_parts() {
    use std::hint::black_box;
    use std::time::Instant;
    let net = net();
    let samples = sample_positions(2000);
    let reps = 200;
    let time = |name: &str, f: &mut dyn FnMut(&attic_state::Position, &Accumulator) -> i32| {
        let t = Instant::now();
        let mut s = 0i32;
        for _ in 0..reps {
            for (p, a) in &samples {
                s = s.wrapping_add(f(p, a));
            }
        }
        let ns = t.elapsed().as_nanos() as f64 / (reps * samples.len()) as f64;
        eprintln!("{name:>12}: {ns:8.1} ns ({s})");
    };
    time("evaluate", &mut |p, a| evaluate_with(net, black_box(a), p));
    time("kh", &mut |p, _| {
        let mut feats = [[0u16; kh::MAX_FEATURES]; 2];
        let mut count = [0usize; 2];
        net.kh.features(black_box(p), &mut feats, &mut count);
        count[0] as i32
    });
    time("transform", &mut |_, a| {
        let mut tr = AlignedI16([0i16; FT]);
        transform(&black_box(a).ft[0], Some(&a.threat[0]), &mut tr.0[..HALF]);
        transform(&a.ft[1], Some(&a.threat[1]), &mut tr.0[HALF..]);
        i32::from(tr.0[7])
    });
    let trs: Vec<AlignedI16<FT>> = samples
        .iter()
        .map(|(_, a)| {
            let mut tr = AlignedI16([0i16; FT]);
            transform(&a.ft[0], Some(&a.threat[0]), &mut tr.0[..HALF]);
            transform(&a.ft[1], Some(&a.threat[1]), &mut tr.0[HALF..]);
            tr
        })
        .collect();
    let nz: usize = trs
        .iter()
        .map(|t| t.0.chunks(2).filter(|c| c[0] != 0 || c[1] != 0).count())
        .sum();
    eprintln!(
        "non-zero pairs: {:.1}%",
        100.0 * nz as f64 / (trs.len() * FT / 2) as f64
    );
    let lists: Vec<Vec<u16>> = trs
        .iter()
        .map(|t| {
            (0..FT / 2)
                .filter(|&p| t.0[2 * p] != 0 || t.0[2 * p + 1] != 0)
                .map(|p| p as u16)
                .collect()
        })
        .collect();
    let mut i = 0;
    time("propagate", &mut |_, a| {
        i = (i + 1) % trs.len();
        // SAFETY: each list holds pairs `p < FT / 2` of its input.
        unsafe {
            propagate_main(
                &net.stacks[a.bucket as usize],
                black_box(&trs[i].0),
                &lists[i],
            )
        }
    });
    time("edges", &mut |p, _| {
        let mut e = threat::EdgeList::new();
        e.build(black_box(p));
        e.len as i32
    });
}

/// The fused scan gives the edge list and the KH features of the separate ones.
#[test]
fn fused_scan_matches_the_separate_ones() {
    let net = net();
    for (pos, _) in sample_positions(600) {
        let mut want = threat::EdgeList::new();
        want.build(&pos);
        let (mut f1, mut n1) = ([[0u16; kh::MAX_FEATURES]; 2], [0usize; 2]);
        net.kh.features(&pos, &mut f1, &mut n1);
        let mut got = threat::EdgeList::new();
        let (mut f2, mut n2) = ([[0u16; kh::MAX_FEATURES]; 2], [0usize; 2]);
        net.kh.features_and_edges(&pos, &mut f2, &mut n2, &mut got);
        assert_eq!(got.as_slice(), want.as_slice());
        assert_eq!(n1, n2);
        for p in 0..2 {
            assert_eq!(f1[p][..n1[p]], f2[p][..n2[p]]);
        }
    }
}
