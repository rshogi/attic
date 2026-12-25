use super::*;
use std::mem::size_of;

/// A small but multi-stack synthetic net: two stacks and a tiny feature
/// transformer, at standard FC shapes.
fn small_net() -> NnueNetwork {
    let dims = NetDims {
        layer_stacks: 2,
        num_features: 3,
        ..NetDims::STANDARD
    };
    let header = NetHeader {
        version: 0,
        hash: 0,
        arch_id: "layout-test".to_string(),
    };
    NnueNetworkBuilder::with_dims(header, [0u8; 32], &dims).build()
}

/// Every parameter sub-array's `(start_addr, byte_len)`.
fn sub_arrays(net: &NnueNetwork) -> Vec<(usize, usize)> {
    let mut v = vec![
        (net.ft_biases.as_ptr() as usize, net.ft_biases.len() * 2),
        (net.ft_weights.as_ptr() as usize, net.ft_weights.len() * 2),
    ];
    for s in &net.stacks {
        v.push((s.fc_0_biases.as_ptr() as usize, s.fc_0_biases.len() * 4));
        v.push((s.fc_0_weights.as_ptr() as usize, s.fc_0_weights.len()));
        v.push((s.fc_1_biases.as_ptr() as usize, s.fc_1_biases.len() * 4));
        v.push((s.fc_1_weights.as_ptr() as usize, s.fc_1_weights.len()));
        v.push((s.fc_2_biases.as_ptr() as usize, s.fc_2_biases.len() * 4));
        v.push((s.fc_2_weights.as_ptr() as usize, s.fc_2_weights.len()));
    }
    v
}

#[test]
fn every_sub_array_is_64_byte_aligned() {
    let net = small_net();
    for (addr, _) in sub_arrays(&net) {
        assert_eq!(addr % 64, 0, "sub-array at {addr:#x} is not 64-aligned");
    }
}

#[test]
fn sub_arrays_are_disjoint_and_inside_one_arena() {
    let net = small_net();
    let mut spans = sub_arrays(&net);
    spans.sort_by_key(|&(addr, _)| addr);
    for w in spans.windows(2) {
        let (start_a, len_a) = w[0];
        let (start_b, _) = w[1];
        assert!(
            start_b >= start_a + len_a,
            "sub-arrays overlap: [{start_a:#x}, +{len_a}) then {start_b:#x}",
        );
    }
    let (first, _) = *spans.first().unwrap();
    let (last, last_len) = *spans.last().unwrap();
    let (allocs, reserved) = net.allocation_disclosure();
    assert_eq!(allocs, 1, "exactly one large-page allocation per net");
    assert!(
        (last + last_len) - first <= reserved,
        "sub-array span exceeds the reserved arena",
    );
}

#[test]
fn builder_fills_are_visible_through_the_views() {
    let dims = NetDims {
        layer_stacks: 2,
        num_features: 3,
        ..NetDims::STANDARD
    };
    let mut b = NnueNetworkBuilder::with_dims(
        NetHeader {
            version: 1,
            hash: 2,
            arch_id: "fill".to_string(),
        },
        [7u8; 32],
        &dims,
    );
    b.ft_biases_mut()[0] = -321;
    b.ft_weights_mut()[dims.hidden_size] = 99; // second feature column, lane 0
    b.fc_0_biases_mut(1)[3] = 77;
    b.fc_2_weights_mut(0)[1] = -5;
    let net = b.build();
    assert_eq!(net.ft_biases[0], -321);
    assert_eq!(net.ft_weights[dims.hidden_size], 99);
    assert_eq!(net.stacks[1].fc_0_biases[3], 77);
    assert_eq!(net.stacks[0].fc_2_weights[1], -5);
    assert_eq!(net.header.version, 1);
    assert_eq!(net.sha256, [7u8; 32]);
}

#[test]
fn replicate_is_byte_equal_and_allocation_distinct() {
    let dims = NetDims {
        layer_stacks: 2,
        num_features: 3,
        ..NetDims::STANDARD
    };
    let mut b = NnueNetworkBuilder::with_dims(
        NetHeader {
            version: 0,
            hash: 0,
            arch_id: "rep".to_string(),
        },
        [0xCD; 32],
        &dims,
    );
    for (i, s) in b.ft_weights_mut().iter_mut().enumerate() {
        *s = (i as i16) % 61 - 30;
    }
    b.fc_1_weights_mut(1)[7] = 42;
    let net = b.build();
    let copy = net.replicate();

    assert_eq!(&*copy.ft_biases, &*net.ft_biases);
    assert_eq!(&*copy.ft_weights, &*net.ft_weights);
    for (a, b) in copy.stacks.iter().zip(net.stacks.iter()) {
        assert_eq!(&*a.fc_0_weights, &*b.fc_0_weights);
        assert_eq!(&*a.fc_1_weights, &*b.fc_1_weights);
        assert_eq!(&*a.fc_2_biases, &*b.fc_2_biases);
    }
    assert_ne!(copy.ft_weights.as_ptr(), net.ft_weights.as_ptr());
    assert_ne!(
        copy.stacks[1].fc_1_weights.as_ptr(),
        net.stacks[1].fc_1_weights.as_ptr(),
    );
    assert_eq!(net.allocation_disclosure().0, 1);
    assert_eq!(copy.allocation_disclosure().0, 1);
    // The arrays must be non-trivial and the type sizes as assumed.
    assert_eq!(size_of::<i16>(), 2);
}

/// The transformed width, per shape. Every arm is asserted so the feature
/// cannot silently select the wrong one.
#[test]
fn hidden_size_matches_shape() {
    #[cfg(feature = "sfnn_halfkahm2_1536_15_32_k3k3")]
    assert_eq!(HIDDEN_SIZE, 1536);
    #[cfg(any(
        feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs",
        feature = "sfnn_halfkahm2_1024_15_64_progress8ek",
        feature = "sfnn_halfkahm2_threat_1024_15_64_8gp",
        feature = "nnue_halfkp_1024x2_8_32"
    ))]
    assert_eq!(HIDDEN_SIZE, 1024);
    #[cfg(feature = "sfnn_halfkahm2_2304_15_64_progress8ek")]
    assert_eq!(HIDDEN_SIZE, 2304);
    #[cfg(any(
        feature = "nnue_kp_256x2_32_32",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkpe9_256x2_32_32"
    ))]
    assert_eq!(HIDDEN_SIZE, 256);
    #[cfg(feature = "nnue_halfkp_512x2_8_64")]
    assert_eq!(HIDDEN_SIZE, 512);
    #[cfg(any(feature = "nnue_kp_128x2_32_32", feature = "nnue_halfkp_128x2_32_32"))]
    assert_eq!(HIDDEN_SIZE, 128);
    #[cfg(feature = "nnue_halfkp_768x2_16_64")]
    assert_eq!(HIDDEN_SIZE, 768);
}

/// The feature space, per shape. `HalfKA_hm2` crosses every piece with the
/// canonicalized king square; KP appends one king plane to BonaPiece's
/// 1548 and crosses nothing; HalfKP crosses with all 81 king squares.
#[test]
fn num_features_matches_shape() {
    #[cfg(all(feature = "sfnn", not(feature = "sfnn_ka2")))]
    assert_eq!(NUM_FEATURES, 5 * 9 * 1629);
    #[cfg(feature = "sfnn_ka2")]
    assert_eq!(NUM_FEATURES, 1791);
    #[cfg(feature = "nnue_kp")]
    assert_eq!(NUM_FEATURES, 1_710);
    #[cfg(feature = "nnue_halfkp")]
    assert_eq!(NUM_FEATURES, 125_388);
    #[cfg(feature = "nnue_halfkpe9")]
    assert_eq!(NUM_FEATURES, 9 * 125_388);
}

/// Bucketing is an SFNN thing. YaneuraOu's standard shapes have one dense
/// stack and pick nothing at run time.
#[test]
fn layer_stacks_matches_shape() {
    #[cfg(all(
        feature = "sfnn",
        not(any(feature = "sfnn_threat", feature = "sfnn_ka2"))
    ))]
    assert_eq!(
        LAYER_STACKS,
        if cfg!(all(feature = "yo10", feature = "sfnn_progress")) && !ENTERING_KING_STACK {
            8
        } else {
            9
        }
    );
    #[cfg(any(feature = "sfnn_threat", feature = "sfnn_ka2"))]
    assert_eq!(LAYER_STACKS, 8);
    #[cfg(feature = "nnue_standard")]
    assert_eq!(LAYER_STACKS, 1);
}

/// L1 takes the transformer's output. SFNN multiplies the two perspectives
/// element-wise, so its input is one width; the standard shapes concatenate
/// them, so theirs is two. SFNN's extra output is the shortcut.
#[test]
fn fc_0_shapes_match_spec() {
    assert_eq!(FC_0_PADDED_INPUT_DIMS, FC_0_INPUT_DIMS);
    #[cfg(feature = "sfnn")]
    {
        assert_eq!(
            FC_0_OUTPUT_DIMS,
            if cfg!(feature = "sfnn_ka2") { 8 } else { 16 }
        );
        assert_eq!(FC_0_INPUT_DIMS, HIDDEN_SIZE);
    }
    #[cfg(feature = "nnue_standard")]
    {
        assert_eq!(FC_0_OUTPUT_DIMS, standard_fc_0_outputs());
        assert_eq!(FC_0_INPUT_DIMS, 2 * HIDDEN_SIZE);
    }
}

/// L2's input is L1's 15 outputs per perspective, padded to 32, in both
/// SFNN shapes; only its *output* width moves. The standard shapes carry
/// L1's outputs straight across: 32 of them, 16 in the 768 shape, or 8 in
/// the 1024 and 512 ones, whose rows are still padded to 32.
#[test]
fn fc_1_shapes_match_spec() {
    assert_eq!(FC_1_OUTPUT_DIMS, HIDDEN2_DIMS);
    assert_eq!(FC_1_PADDED_INPUT_DIMS, 32);
    #[cfg(feature = "sfnn")]
    assert_eq!(
        FC_1_INPUT_DIMS,
        if cfg!(feature = "sfnn_ka2") { 16 } else { 30 }
    );
    #[cfg(feature = "nnue_standard")]
    assert_eq!(FC_1_INPUT_DIMS, standard_fc_0_outputs());

    let wide = cfg!(any(
        feature = "sfnn_progress",
        feature = "sfnn_threat",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "nnue_halfkp_512x2_8_64"
    ));
    assert_eq!(HIDDEN2_DIMS, if wide { 64 } else { 32 });
}

/// fc_0's outputs in a standard shape, as its name says.
#[cfg(feature = "nnue_standard")]
fn standard_fc_0_outputs() -> usize {
    if cfg!(any(
        feature = "nnue_halfkp_1024x2_8_32",
        feature = "nnue_halfkp_512x2_8_64"
    )) {
        8
    } else if cfg!(feature = "nnue_halfkp_768x2_16_64") {
        16
    } else {
        32
    }
}

#[cfg(any(feature = "sfnn_progress", feature = "sfnn_threat"))]
fn assert_same_dims(a: &NetDims, b: &NetDims) {
    assert_eq!(a.hidden_size, b.hidden_size, "hidden_size");
    assert_eq!(a.num_features, b.num_features, "num_features");
    assert_eq!(a.layer_stacks, b.layer_stacks, "layer_stacks");
    assert_eq!(a.fc_0_output, b.fc_0_output, "fc_0_output");
    assert_eq!(
        a.fc_0_padded_input, b.fc_0_padded_input,
        "fc_0_padded_input"
    );
    assert_eq!(a.fc_1_output, b.fc_1_output, "fc_1_output");
    assert_eq!(
        a.fc_1_padded_input, b.fc_1_padded_input,
        "fc_1_padded_input"
    );
    assert_eq!(a.fc_2_output, b.fc_2_output, "fc_2_output");
    assert_eq!(
        a.fc_2_padded_input, b.fc_2_padded_input,
        "fc_2_padded_input"
    );
    assert_eq!(a.threat_rows, b.threat_rows, "threat_rows");
}

/// The threat shape's constants and its spelled-out [`NetDims::SIRIUS_THREAT1024`] say
/// the same thing, for the reason the progress shapes' do.
#[cfg(feature = "sfnn_threat")]
#[test]
fn standard_dims_equal_the_named_dims_of_the_threat_shape() {
    assert_same_dims(&NetDims::STANDARD, &NetDims::SIRIUS_THREAT1024);
}

/// Sirius's stack is the 1024 stack, 18,824 bytes, and the file holds eight of them.
#[cfg(feature = "sfnn_threat")]
#[test]
fn threat_dense_stacks_are_the_1024_ones() {
    assert_eq!(dense_stack_bytes(&NetDims::SIRIUS_THREAT1024), 18_824);
    assert_eq!(NetDims::SIRIUS_THREAT1024.layer_stacks, 8);
    assert_eq!(NetDims::SIRIUS_THREAT1024.threat_rows, 216_720 + 1_296);
}

/// The constants a progress build is compiled against and its spelled-out
/// [`NetDims`] say the same thing. The kernels index with the first and the
/// loader reads the file against the second, so a disagreement would be a
/// network that loads and then evaluates garbage. It is also what lets the
/// search load every progress shape through [`NetDims::STANDARD`] instead of
/// naming its dims.
#[cfg(feature = "sfnn_progress")]
#[test]
fn standard_dims_equal_the_named_dims_of_a_progress_shape() {
    #[cfg(any(
        feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs",
        feature = "sfnn_halfkahm2_1024_15_64_progress8ek"
    ))]
    assert_same_dims(&NetDims::STANDARD, &NetDims::HALFKA1024);
    #[cfg(feature = "sfnn_halfkahm2_2304_15_64_progress8ek")]
    assert_same_dims(&NetDims::STANDARD, &NetDims::HALFKA2304);
}

#[cfg(feature = "sfnn_ka2")]
#[test]
fn tuyoura_dimensions_match_the_distributed_layout() {
    let (width, stack_bytes) = if cfg!(feature = "sfnn_ka2_2048_8_64_progress8x") {
        (2048, 18_792)
    } else {
        (4096, 35_176)
    };
    let expected = NetDims {
        hidden_size: width,
        num_features: 1_791,
        layer_stacks: 8,
        fc_0_output: 8,
        fc_0_padded_input: width,
        fc_1_output: 64,
        fc_1_padded_input: 32,
        fc_2_output: 1,
        fc_2_padded_input: 64,
        threat_rows: 0,
    };
    assert_same_dims(&NetDims::STANDARD, &expected);
    assert_eq!(dense_stack_bytes(&NetDims::STANDARD), stack_bytes);
}

/// One layer stack as it sits in a plain file, hash word included: the
/// biases are `i32`, the weights `i8`.
#[cfg(any(feature = "sfnn_progress", feature = "sfnn_threat"))]
fn dense_stack_bytes(d: &NetDims) -> usize {
    4 + 4 * d.fc_0_output
        + d.fc_0_output * d.fc_0_padded_input
        + 4 * d.fc_1_output
        + d.fc_1_output * d.fc_1_padded_input
        + 4 * d.fc_2_output
        + d.fc_2_output * d.fc_2_padded_input
}

/// The 1024 stack is 18,824 bytes — nine of them, 169,416, follow the
/// transformer in `halfka1024/nn.bin` — and narrowing the transformer moves
/// only fc_0's row length, so the 2304 stack is wider by exactly the 16 rows
/// of (2304 - 1024) columns.
#[cfg(feature = "sfnn_progress")]
#[test]
fn sfnn_progress_dense_stacks_have_the_reference_sizes() {
    assert_eq!(dense_stack_bytes(&NetDims::HALFKA1024), 18_824);
    assert_eq!(
        dense_stack_bytes(&NetDims::HALFKA2304) - dense_stack_bytes(&NetDims::HALFKA1024),
        16 * (2_304 - 1_024)
    );
}

#[test]
fn fc_2_shapes_match_spec() {
    assert_eq!(FC_2_OUTPUT_DIMS, 1);
    assert_eq!(FC_2_INPUT_DIMS, HIDDEN2_DIMS);
    assert_eq!(FC_2_PADDED_INPUT_DIMS, HIDDEN2_DIMS);
}

#[test]
fn not_loaded_has_human_readable_message() {
    let msg = format!("{}", NnueError::NotLoaded);
    assert!(!msg.is_empty());
    assert!(msg.contains("EvalDir"));
    assert!(msg.contains("nn.bin"));
}

#[test]
fn invalid_format_carries_reason() {
    let msg = format!(
        "{}",
        NnueError::InvalidFormat {
            reason: "bad magic".to_string()
        }
    );
    assert!(msg.contains("bad magic"));
}
