//! The standard shapes' dense chain against the scalar kernels.

use super::*;

/// The layer chain written out with the always-scalar kernels, as a
/// reference for whichever kernels `per_layer_flow` selects.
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
            // The WASM SIMD128 chain, whose fc_0 reads the same bytes as `i16` pairs.
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                assert!(!stack.fc_0_weights_pairs.is_empty());
                let wide = t.map(i16::from);
                let nnz: Vec<u16> = (0..FC_0_INPUT_DIMS / 2)
                    .filter(|&p| t[2 * p] != 0 || t[2 * p + 1] != 0)
                    .map(|p| p as u16)
                    .collect();
                assert_eq!(
                    per_layer_flow_pairs(&wide, &nnz, stack),
                    scalar_reference_flow(t, stack),
                    "pairs, magnitude {magnitude}"
                );
            }
        }
    }
}

/// A network whose dense layers are not the build's sizes (the loader tests
/// build such networks, which is legitimate) must refuse to evaluate: the
/// AVX2 kernels load by pointer and trust the sizes `NetworkStack` proved.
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

/// The columns of fc_1 past fc_0's outputs are padding. Whatever a file holds there must not
/// reach the score, on the kernels that read the padded width and on those that do not.
#[test]
fn fc_1_padding_columns_do_not_reach_the_score() {
    let build = |padding: Option<i8>| {
        let mut b = builder_1stack_std();
        for (i, w) in b.fc_0_weights_mut(0).iter_mut().enumerate() {
            *w = ((i * 7) % 61) as i8 - 20;
        }
        for (i, w) in b.fc_1_weights_mut(0).iter_mut().enumerate() {
            let is_padding = i % FC_1_PADDED_INPUT_DIMS >= FC_1_INPUT_DIMS;
            *w = match padding {
                Some(value) if is_padding => value,
                _ => ((i * 11) % 53) as i8 - 20,
            };
        }
        for (i, w) in b.fc_2_weights_mut(0).iter_mut().enumerate() {
            *w = ((i * 13) % 47) as i8 - 20;
        }
        b.build()
    };
    let mut transformed = [0u8; FC_0_INPUT_DIMS];
    for (i, x) in transformed.iter_mut().enumerate() {
        *x = (i * 5 % 128) as u8;
    }
    let want = per_layer_flow(&transformed, &build(None).stacks[0]);
    assert_ne!(want, 0, "the chain has to say something");
    for padding in [0, 127, -127, i8::MIN] {
        let net = build(Some(padding));
        assert_eq!(
            per_layer_flow(&transformed, &net.stacks[0]),
            want,
            "{padding}"
        );
    }
}
