#![allow(unused_imports, dead_code)]
use super::tests::*;
use super::*;
#[allow(unused_imports)]
use crate::types::{LAYER_STACKS, NetDims, NetHeader, NnueNetworkBuilder};
#[allow(unused_imports)]
use attic_state::parse_sfen;

/// The 7-bit flow against the general one over the whole `i8` weight range
/// and the whole input range the output transform can reach, at the edges
/// where `maddubs` is closest to saturating: weights of `-128` and `127`
/// under inputs of `126`.
#[cfg(feature = "sfnn")]
#[test]
fn the_7_bit_flow_matches_the_unfused_one_over_the_whole_weight_range() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for round in 0..24 {
        let mut b = builder_1stack_std();
        for w in b.fc_0_weights_mut(0).iter_mut() {
            *w = match round % 4 {
                0 => next() as i8,
                1 => i8::MIN,
                2 => i8::MAX,
                _ => {
                    if next() & 1 == 0 {
                        i8::MIN
                    } else {
                        i8::MAX
                    }
                }
            };
        }
        for bias in b.fc_0_biases_mut(0).iter_mut() {
            *bias = (next() % 200_001) as i32 - 100_000;
        }
        for w in b.fc_1_weights_mut(0).iter_mut() {
            *w = next() as i8;
        }
        for bias in b.fc_1_biases_mut(0).iter_mut() {
            *bias = (next() % 20_001) as i32 - 10_000;
        }
        for w in b.fc_2_weights_mut(0).iter_mut() {
            *w = next() as i8;
        }
        for bias in b.fc_2_biases_mut(0).iter_mut() {
            *bias = (next() % 20_001) as i32 - 10_000;
        }
        let net = b.build();
        let stack = &net.stacks[0];

        let mut transformed = [0u8; FC_0_INPUT_DIMS];
        for slot in transformed.iter_mut() {
            *slot = match round % 3 {
                0 => (next() % 127) as u8,
                1 => 126,
                _ => {
                    if next() & 1 == 0 {
                        0
                    } else {
                        126
                    }
                }
            };
        }
        assert_eq!(
            per_layer_flow_u7(&transformed, stack),
            per_layer_flow_unfused(&transformed, stack),
            "the 7-bit flow disagrees with the unfused reference (round {round})",
        );
    }
}

/// The layer chain written out with the always-scalar kernels, as a
/// reference for whichever kernels `per_layer_flow` selects.
#[cfg(feature = "nnue_standard")]
fn scalar_reference_flow(transformed: &[u8; FC_0_INPUT_DIMS], stack: &NetworkStack) -> i32 {
    use crate::simd::scalar_post_ft as sc;
    let mut fc_0_out = [0i32; FC_0_OUTPUT_DIMS];
    sc::affine(
        &mut fc_0_out,
        &stack.fc_0_biases,
        &stack.fc_0_weights,
        transformed,
        FC_0_INPUT_DIMS,
        FC_0_PADDED_INPUT_DIMS,
    );
    let mut act_0 = [0u8; FC_1_INPUT_DIMS];
    sc::clipped_relu(&fc_0_out, &mut act_0);
    let mut fc_1_out = [0i32; FC_1_OUTPUT_DIMS];
    sc::affine(
        &mut fc_1_out,
        &stack.fc_1_biases,
        &stack.fc_1_weights,
        &act_0,
        FC_1_INPUT_DIMS,
        FC_1_PADDED_INPUT_DIMS,
    );
    let mut act_1 = [0u8; FC_2_INPUT_DIMS];
    sc::clipped_relu(&fc_1_out, &mut act_1);
    let mut fc_2_out = [0i32; FC_2_OUTPUT_DIMS];
    sc::affine(
        &mut fc_2_out,
        &stack.fc_2_biases,
        &stack.fc_2_weights,
        &act_1,
        FC_2_INPUT_DIMS,
        FC_2_PADDED_INPUT_DIMS,
    );
    fc_2_out[0]
}

/// Both fc_0 paths -- the `i16`-accumulating one that small weights qualify
/// for and the plain one that large weights fall back to -- agree with the
/// scalar chain, on random inputs and on the extreme all-127 / all-0 ones.
#[cfg(feature = "nnue_standard")]
#[test]
fn standard_flow_matches_the_scalar_chain_on_both_fc_0_paths() {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11
    };

    for (magnitude, expect_wide) in [(6i64, true), (127, false)] {
        let mut b = builder_1stack_std();
        let mut fill_i8 = |w: &mut [i8], m: i64| {
            for x in w.iter_mut() {
                *x = ((next() % (2 * m as u64 + 1)) as i64 - m) as i8;
            }
        };
        fill_i8(b.fc_0_weights_mut(0), magnitude);
        fill_i8(b.fc_1_weights_mut(0), 127);
        fill_i8(b.fc_2_weights_mut(0), 127);
        for bias in b.fc_0_biases_mut(0).iter_mut() {
            *bias = (next() as i64 - (1 << 52)) as i32;
        }
        for bias in b.fc_1_biases_mut(0).iter_mut() {
            *bias = (next() as i64 - (1 << 52)) as i32;
        }
        for bias in b.fc_2_biases_mut(0).iter_mut() {
            *bias = (next() as i64 - (1 << 52)) as i32;
        }
        let net = b.build();
        let stack = &net.stacks[0];
        let want_kernels = if expect_wide {
            FcKernels::WideFc0
        } else {
            FcKernels::Plain
        };
        assert_eq!(
            stack.fc_kernels, want_kernels,
            "magnitude {magnitude}: the build-time check decided differently"
        );

        let mut inputs: Vec<[u8; FC_0_INPUT_DIMS]> =
            vec![[0u8; FC_0_INPUT_DIMS], [127u8; FC_0_INPUT_DIMS]];
        for _ in 0..200 {
            let mut t = [0u8; FC_0_INPUT_DIMS];
            for x in t.iter_mut() {
                *x = match next() % 4 {
                    0 => 0,
                    1 => 127,
                    _ => (next() % 128) as u8,
                };
            }
            inputs.push(t);
        }
        for t in &inputs {
            assert_eq!(
                per_layer_flow(t, stack),
                scalar_reference_flow(t, stack),
                "magnitude {magnitude}"
            );
        }
    }
}

/// A network whose dense layers are not the build's sizes (the loader tests
/// build such networks, which is legitimate) must refuse to evaluate: the
/// AVX2 kernels load by pointer and trust the sizes `NetworkStack` proved.
#[cfg(feature = "nnue_standard")]
#[test]
#[should_panic(expected = "not the sizes")]
fn a_network_with_other_dense_sizes_refuses_to_evaluate() {
    let dims = NetDims {
        layer_stacks: 1,
        num_features: 1,
        fc_0_output: 2,
        fc_1_output: 2,
        ..NetDims::STANDARD
    };
    let net = NnueNetworkBuilder::with_dims(synthetic_header(), [0u8; 32], &dims).build();
    assert_eq!(net.stacks[0].fc_kernels, FcKernels::Mismatched);
    per_layer_flow(&[0u8; FC_0_INPUT_DIMS], &net.stacks[0]);
}

#[test]
fn evaluate_zero_network_is_zero_for_both_sides() {
    // Full-size zeroed FT weights, so that refresh's feature-column indexing
    // stays in bounds; the positions below are sparse enough that only a few
    // calloc pages are ever touched.
    let net = NnueNetworkBuilder::new(synthetic_header(), [0u8; 32]).build();
    for sfen in ["8K/9/9/9/9/9/9/9/8k b - 1", "8K/9/9/9/9/9/9/9/8k w - 1"] {
        let pos = parse_sfen(sfen).unwrap();
        assert_eq!(evaluate(&net, &pos), 0, "sfen `{sfen}`");
    }
}

/// An SFEN-parsing oracle for the bucket index, sharing no code with
/// [`layer_stack_index`].
#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
fn oracle_bucket(sfen: &str) -> usize {
    let mut parts = sfen.split_whitespace();
    let board = parts.next().unwrap();
    let stm = parts.next().unwrap();

    let mut bk = None;
    let mut wk = None;
    for (rank_idx, rank_str) in board.split('/').enumerate() {
        let mut chars = rank_str.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '1'..='9' => {}
                '+' => {
                    let _ = chars.next();
                }
                'K' => bk = Some(rank_idx),
                'k' => wk = Some(rank_idx),
                _ => {}
            }
        }
    }
    let bk = bk.unwrap();
    let wk = wk.unwrap();
    let (f_rank, e_rank) = match stm {
        "b" => (bk, 8 - wk),
        "w" => (8 - wk, bk),
        _ => unreachable!(),
    };
    (F_RANK_TO_INDEX[f_rank] + E_RANK_TO_INDEX[e_rank]).min(LAYER_STACKS - 1)
}

const BUCKET_FIXTURES: &[(usize, &str)] = &[
    (0, "8K/9/9/9/9/9/9/9/8k b - 1"),
    (1, "8K/9/9/9/9/8k/9/9/9 b - 1"),
    (2, "8K/9/k8/9/9/9/9/9/9 b - 1"),
    (3, "9/9/9/8K/9/9/9/9/8k b - 1"),
    (4, "9/9/9/8K/9/8k/9/9/9 b - 1"),
    (5, "9/9/k8/8K/9/9/9/9/9 b - 1"),
    (6, "9/9/9/9/9/9/8K/9/8k b - 1"),
    (7, "9/9/9/9/9/k8/8K/9/9 b - 1"),
    (8, "9/9/8k/9/9/9/8K/9/9 b - 1"),
];

// The three below pin `layer_stack_index` to the kings' ranks. That is the
// 1536 shape's rule; the progress shapes (1024 and 2304) bucket by game
// progress instead and never look at the kings, so these say nothing there. `oracle_bucket`
// itself stays valid as a statement about the reference's king rule — it is
// the *binding* to `layer_stack_index` that is shape-specific.
#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
#[test]
fn layer_stack_index_matches_oracle_on_each_bucket() {
    for (expected, sfen) in BUCKET_FIXTURES {
        let oracle = oracle_bucket(sfen);
        assert_eq!(oracle, *expected, "oracle disagrees on `{sfen}`");
        let pos = parse_sfen(sfen).unwrap();
        assert_eq!(
            layer_stack_index(&pos),
            *expected,
            "layer_stack_index mismatch on `{sfen}`"
        );
    }
}

#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
#[test]
fn layer_stack_index_white_to_move_mirrors_ranks() {
    let sfen = "8k/9/9/9/9/9/9/9/8K w - 1";
    assert_eq!(oracle_bucket(sfen), 8);
    assert_eq!(layer_stack_index(&parse_sfen(sfen).unwrap()), 8);
}

#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
#[test]
fn layer_stack_index_startpos_is_eight() {
    let startpos = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
    assert_eq!(oracle_bucket(startpos), 8);
    assert_eq!(layer_stack_index(&parse_sfen(startpos).unwrap()), 8);
}

#[test]
fn layer_stack_index_is_always_in_range() {
    for (_, sfen) in BUCKET_FIXTURES {
        let got = layer_stack_index(&parse_sfen(sfen).unwrap());
        assert!(got < LAYER_STACKS);
    }
}
