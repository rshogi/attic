//! The threat shape under the search's lazy stack, on a synthetic network with pseudo-random
//! weights: no external file is needed.

use attic_eval::{NetDims, NetHeader, NnueNetworkBuilder};
use attic_state::{Undo, parse_sfen};

use super::*;

/// Quiet, drop-heavy, open-slider and king-exposed positions.
const FIXTURES: [&str; 4] = [
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
    "2k6/9/4+R4/8P/9/1n7/9/9/6K2 b B2Pgp 1",
    "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
];

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

fn random_net() -> NnueNetwork {
    let header = NetHeader {
        version: 0,
        hash: 0,
        arch_id: "synthetic".to_string(),
    };
    let dims = NetDims::SIRIUS_THREAT1024;
    let mut b = NnueNetworkBuilder::with_dims(header, [0u8; 32], &dims);
    let byte = |i: usize, salt: u32| ((i as u32).wrapping_mul(salt) >> 24) as u8 as i8;
    b.ft_biases_mut().fill(40);
    for (i, w) in b.ft_weights_mut().iter_mut().enumerate() {
        *w = i16::from(byte(i, 2_654_435_761) / 8);
    }
    for (i, w) in b.threat_weights_mut().iter_mut().enumerate() {
        *w = byte(i, 2_246_822_519) / 8;
    }
    for stack in 0..dims.layer_stacks {
        b.fc_0_biases_mut(stack).fill(1800);
        b.fc_1_biases_mut(stack).fill(1800);
        for (i, w) in b.fc_0_weights_mut(stack).iter_mut().enumerate() {
            *w = byte(i, 3_266_489_917) / 32;
        }
        for (i, w) in b.fc_1_weights_mut(stack).iter_mut().enumerate() {
            *w = byte(i, 668_265_263) / 8;
        }
        for (i, w) in b.fc_2_weights_mut(stack).iter_mut().enumerate() {
            *w = byte(i, 374_761_393) / 8;
        }
    }
    b.build()
}

fn table() -> TranspositionTable {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    tt
}

/// Materialize the current node and hold it, lists and all, against a refresh.
fn check(q: &mut QSearch, pos: &Position) {
    q.ensure_accumulator(pos);
    let mut want = Accumulator::new();
    want.refresh(q.net, pos);
    for color in [Color::Black, Color::White] {
        assert!(q.acc().perspective(color) == want.perspective(color));
        assert_eq!(q.acc().threat_list(color), want.threat_list(color));
    }
}

/// A random walk down and up the tree that evaluates only now and then, so that nodes are
/// derived across skipped plies, from half-materialized ancestors and over the leftovers of
/// their siblings.
#[test]
#[cfg_attr(miri, ignore)]
fn the_lazy_stack_equals_a_refresh_wherever_it_is_read() {
    let net = random_net();
    let tt = table();
    let (mut jumps, mut halves_apart, mut nulls, mut pop_backs) = (0, 0, 0, 0);
    for (i, sfen) in FIXTURES.iter().enumerate() {
        let mut pos = parse_sfen(sfen).unwrap();
        let mut q = QSearch::new(&net, &tt);
        q.seed_accumulator(&pos);
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (i as u64 + 1));
        let mut path: Vec<(Move, Undo)> = Vec::new();
        let mut popped = false;
        for _ in 0..3000 {
            match rng.below(100) {
                0..20 => {
                    let [black, white] = q.acc_nearest_valid[q.acc_depth].map(usize::from);
                    jumps += usize::from(black.min(white) + 2 <= q.acc_depth);
                    halves_apart += usize::from(black != white);
                    pop_backs += usize::from(popped && black.min(white) < q.acc_depth);
                    check(&mut q, &pos);
                }
                // A null move: the child reads the same slot.
                20..24 if !pos.in_check() => {
                    pos.do_null_move();
                    check(&mut q, &pos);
                    pos.undo_null_move();
                    nulls += 1;
                }
                24..64 if path.len() < 16 => {
                    let mut legal = Vec::new();
                    pos.generate_legal_all(&mut legal);
                    if legal.is_empty() {
                        continue;
                    }
                    let mv = legal[rng.below(legal.len() as u64) as usize];
                    let delta = MoveDelta::from_move(&pos, mv);
                    let undo = pos.do_move(mv);
                    q.push_accumulator(&pos, &delta);
                    path.push((mv, undo));
                    popped = false;
                }
                _ => {
                    if let Some((mv, undo)) = path.pop() {
                        pos.undo_move(mv, undo);
                        q.pop_accumulator();
                        popped = true;
                    }
                }
            }
        }
    }
    eprintln!("jumps {jumps}, halves apart {halves_apart}, nulls {nulls}, pop-backs {pop_backs}");
    assert!(nulls > 20);
    // The checking build rebuilds both halves at every push and so skips nothing.
    if !cfg!(feature = "threat_force_refresh") {
        assert!(jumps > 20 && halves_apart > 20 && pop_backs > 20);
    }
}

/// The search itself, with every evaluation held against one from a refresh.
#[test]
#[cfg_attr(miri, ignore)]
fn every_evaluation_of_a_search_equals_a_full_one() {
    let net = random_net();
    let tt = table();
    let mut values = std::collections::BTreeSet::new();
    for sfen in FIXTURES {
        let mut pos = parse_sfen(sfen).unwrap();
        values.insert(attic_eval::evaluate(&net, &pos));
        let mut q = QSearch::new(&net, &tt);
        q.set_verify_accumulator(true);
        q.run_search(&mut pos, -VALUE_INFINITE, VALUE_INFINITE, 5, false, true);
    }
    assert!(values.len() > 1, "the network tells no position apart");
}
