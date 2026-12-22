//! Layer-stack forward pass, bucket selection, and the public `evaluate` entry
//! point, ported from the reference engine. The accumulator lives in
//! [`crate::transformer`], the kernels in [`crate::simd`].
//!
//! ## Layer naming
//!
//! Prose in this crate follows the upstream naming: the **FT layer** is the
//! feature transformer, and **L1 / L2 / L3** are the dense layers after it. The
//! FT layer is never called "L1". In the identifiers used here, L1 = `fc_0`,
//! L2 = `fc_1`, L3 = `fc_2`.
//!
//! ## Forward pass
//!
//! L1 is a sparse-input affine with 16 outputs. The first 15 feed two
//! activations, whose results concatenate `[sqr(15) | relu(15)]` into L2's
//! input; L2 (→ 32) is followed by a clipped ReLU, then L3 (→ 1). The 16th L1
//! output is raw, pre-ReLU, and is added to L3's output as the shortcut term.
//! K-A2 uses eight L1 outputs as inputs to both activations.
//! The result is divided by the live [`fv_scale`] to produce the score.

use attic_state::Position;
#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
use attic_state::{Color, Square};

#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
use crate::features::king_square;
use crate::scale::fv_scale;
use crate::simd::post_ft_kernel;
use crate::transformer::{Accumulator, FT_OUTPUT_DIMS};
use crate::types::FcKernels;
#[cfg(feature = "sfnn")]
use crate::types::HIDDEN1_DIMS;
#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
use crate::types::LAYER_STACKS;
use crate::types::{
    FC_0_INPUT_DIMS, FC_0_OUTPUT_DIMS, FC_0_PADDED_INPUT_DIMS, FC_1_INPUT_DIMS, FC_1_OUTPUT_DIMS,
    FC_1_PADDED_INPUT_DIMS, FC_2_INPUT_DIMS, FC_2_OUTPUT_DIMS, FC_2_PADDED_INPUT_DIMS,
    NetworkStack, NnueNetwork,
};

/// `k*ToIndex` tables from `stack_index_for_nnue`: the own-king rank contributes
/// the coarse third `{0,3,6}`, the enemy-king rank the fine third `{0,1,2}`.
#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
const F_RANK_TO_INDEX: [usize; 9] = [0, 0, 0, 3, 3, 3, 6, 6, 6];
#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
const E_RANK_TO_INDEX: [usize; 9] = [0, 0, 0, 1, 1, 1, 2, 2, 2];

/// Layer-stack selection for the progress shapes, which bucket by game progress
/// rather than by the kings' ranks — see [`crate::progress`], which also holds
/// the one place the 1024 and 2304 shapes part ways.
#[cfg(feature = "sfnn_progress")]
pub fn layer_stack_index(pos: &Position) -> usize {
    crate::progress::bucket_index(pos)
}

/// Sirius's shape picks its stack by the integer game-phase sum and the king code, see
/// [`crate::gp`]. This is the stack the position itself falls in; a position near a boundary
/// is also mixed with its neighbour, which [`evaluate_with`] does.
#[cfg(feature = "sfnn_threat")]
pub fn layer_stack_index(pos: &Position) -> usize {
    crate::gp::choose(pos).stack
}

/// The standard shapes carry one stack and choose nothing.
///
/// `kLayerStacks` is 1 for `NNUE_kp_256x2_32_32` and its HalfKP twin, so the
/// file has a single set of dense weights and there is no bucket to pick. The
/// position is still taken, so that callers need not know which shape they
/// were built for.
#[cfg(feature = "nnue_standard")]
pub fn layer_stack_index(_pos: &Position) -> usize {
    0
}

/// Select the layer-stack (bucket) index for `pos`.
///
/// `stack_index_for_nnue`: the own-king rank is taken in the side-to-move's
/// forward frame and the enemy-king rank in the opposite one, then combined
/// through the `k*ToIndex` tables and clamped to `[0, LAYER_STACKS)`.
///
/// Rijin's 768 shape picks its stack by the same rule (`NNUE_SFNN_KING_BUCKET_TYPE_K3K3`).
///
/// # Panics
/// Panics if either king is missing.
#[cfg(any(feature = "sfnn_halfkahm2_1536_15_32_k3k3", feature = "sfnn_txd"))]
pub fn layer_stack_index(pos: &Position) -> usize {
    let stm = pos.side_to_move();
    let f_king = king_square(pos, stm);
    let e_king = king_square(pos, stm.flip());

    // White flips ranks, so that both colours reason in an own-side-forward
    // frame.
    let flip = |sq: Square| (Square::RANKS - 1 - sq.rank()) as usize;
    let f_rank = match stm {
        Color::Black => f_king.rank() as usize,
        Color::White => flip(f_king),
    };
    let e_rank = match stm {
        Color::Black => flip(e_king),
        Color::White => e_king.rank() as usize,
    };

    (F_RANK_TO_INDEX[f_rank] + E_RANK_TO_INDEX[e_rank]).min(LAYER_STACKS - 1)
}

/// Static NNUE evaluation of `pos`, from the side-to-move perspective and
/// positive when that side is better (`ComputeScore(pos, refresh=true)`).
/// Rebuilds both accumulator halves from scratch.
///
/// The network is passed explicitly: there is no global registry, so the
/// Evaluation layer never reaches up to Protocol for it.
///
/// # Panics
/// Panics if `pos` is missing either king (via feature extraction and bucket
/// selection).
pub fn evaluate(net: &NnueNetwork, pos: &Position) -> i32 {
    let mut acc = Accumulator::new();
    acc.refresh(net, pos);
    evaluate_with(net, &acc, pos)
}

/// Static NNUE evaluation of `pos` from an already-computed accumulator, which
/// must be current for `pos` on both perspectives. The search's entry point,
/// threading an incrementally-updated accumulator through the tree.
///
/// # Panics
/// Panics if `pos` is missing either king (via bucket selection).
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    not(any(feature = "sfnn_threat", feature = "sfnn_txd")),
    not(all(
        feature = "sfnn_halfkahm2_1536_15_32_k3k3",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni"
    ))
))]
#[repr(align(64))]
struct AlignedTransformed([std::mem::MaybeUninit<u8>; FT_OUTPUT_DIMS]);

#[cfg(not(any(feature = "sfnn_threat", feature = "sfnn_txd")))]
pub fn evaluate_with(net: &NnueNetwork, acc: &Accumulator, pos: &Position) -> i32 {
    let bucket = layer_stack_index(pos);
    debug_assert!(bucket < net.stacks.len());

    #[cfg(all(
        any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ),
        not(all(
            feature = "sfnn_halfkahm2_1536_15_32_k3k3",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vnni"
        ))
    ))]
    let score = {
        let stack = &net.stacks[bucket];
        if !stack.fc_0_weights_col.is_empty() {
            let mut transformed_raw =
                AlignedTransformed([std::mem::MaybeUninit::<u8>::uninit(); FT_OUTPUT_DIMS]);
            let mut nnz_raw = [std::mem::MaybeUninit::<u16>::uninit(); FT_OUTPUT_DIMS / 4 + 8];
            let nnz_count = acc.output_transform_uninit_with_nnz(
                pos.side_to_move(),
                &mut transformed_raw.0,
                &mut nnz_raw,
            );
            // SAFETY: `output_transform_uninit_with_nnz` writes all `FT_OUTPUT_DIMS`
            // bytes of `transformed_raw.0` and the first `nnz_count` elements of `nnz_raw`,
            // each strictly `< FT_OUTPUT_DIMS / 4`.
            let (transformed, nnz) = unsafe {
                (
                    &*transformed_raw.0.as_ptr().cast::<[u8; FT_OUTPUT_DIMS]>(),
                    std::slice::from_raw_parts(nnz_raw.as_ptr().cast::<u16>(), nnz_count),
                )
            };
            per_layer_flow_with_nnz(transformed, nnz, stack)
        } else {
            let mut transformed = [0u8; FT_OUTPUT_DIMS];
            acc.output_transform(pos.side_to_move(), &mut transformed);
            per_layer_flow(&transformed, stack)
        }
    };

    #[cfg(not(all(
        any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ),
        not(all(
            feature = "sfnn_halfkahm2_1536_15_32_k3k3",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vnni"
        ))
    )))]
    let score = {
        let mut transformed = [0u8; FT_OUTPUT_DIMS];
        acc.output_transform(pos.side_to_move(), &mut transformed);
        per_layer_flow(&transformed, &net.stacks[bucket])
    };

    // The single FV_SCALE consumption site.
    score / fv_scale()
}

/// Sirius's evaluation from a current accumulator: the stack its game phase falls in, mixed
/// with the neighbouring one within a blend zone, divided by [`fv_scale`] and clamped to
/// `+-31753` (the range Sirius keeps its scores in).
///
/// # Panics
/// Panics if `pos` is missing either king (via the stack choice).
#[cfg(feature = "sfnn_threat")]
pub fn evaluate_with(net: &NnueNetwork, acc: &Accumulator, pos: &Position) -> i32 {
    let choice = crate::gp::choose(pos);
    debug_assert!(choice.stack < net.stacks.len());

    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    let raw = {
        let stack = &net.stacks[choice.stack];
        let blend_ok = choice
            .blend
            .is_none_or(|(other, _)| !net.stacks[other].fc_0_weights_col.is_empty());
        if !stack.fc_0_weights_col.is_empty() && blend_ok {
            let mut transformed = [std::mem::MaybeUninit::<u8>::uninit(); FT_OUTPUT_DIMS];
            let mut nnz_buf = [std::mem::MaybeUninit::<u16>::uninit(); FT_OUTPUT_DIMS / 4 + 8];
            let nnz_len = acc.output_transform_uninit_with_nnz(
                pos.side_to_move(),
                &mut transformed,
                &mut nnz_buf,
            );
            // SAFETY: `output_transform_uninit_with_nnz` writes all `FT_OUTPUT_DIMS`
            // bytes of `transformed` and `nnz_len` entries of `nnz_buf`.
            let transformed = unsafe { &*(&raw const transformed).cast::<[u8; FT_OUTPUT_DIMS]>() };
            let nnz =
                unsafe { std::slice::from_raw_parts(nnz_buf.as_ptr().cast::<u16>(), nnz_len) };
            let mut raw = per_layer_flow_with_nnz(transformed, nnz, stack);
            if let Some((other, weight)) = choice.blend {
                let raw_other = per_layer_flow_with_nnz(transformed, nnz, &net.stacks[other]);
                raw = crate::gp::blend(raw, raw_other, weight);
            }
            raw
        } else {
            let mut transformed = [0u8; FT_OUTPUT_DIMS];
            acc.output_transform(pos.side_to_move(), &mut transformed);
            let mut raw = per_layer_flow(&transformed, stack);
            if let Some((other, weight)) = choice.blend {
                let raw_other = per_layer_flow(&transformed, &net.stacks[other]);
                raw = crate::gp::blend(raw, raw_other, weight);
            }
            raw
        }
    };

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    let raw = {
        let mut transformed = [0u8; FT_OUTPUT_DIMS];
        acc.output_transform(pos.side_to_move(), &mut transformed);

        let mut raw = per_layer_flow(&transformed, &net.stacks[choice.stack]);
        if let Some((other, weight)) = choice.blend {
            let raw_other = per_layer_flow(&transformed, &net.stacks[other]);
            raw = crate::gp::blend(raw, raw_other, weight);
        }
        raw
    };

    // The single FV_SCALE consumption site.
    (raw / fv_scale()).clamp(-SCORE_LIMIT, SCORE_LIMIT)
}

/// Rijin's evaluation from a current accumulator: the HalfKA half the search keeps up to date,
/// with the threat rows of `pos` added onto it at the output transform
/// ([`Accumulator::output_transform_txd`]), then the stack of the kings' ranks. Divided by
/// [`fv_scale`] and clamped to `+-31753` (`VALUE_MAX_EVAL`), as `ComputeScore` does.
///
/// # Panics
/// Panics if `pos` is missing either king.
#[cfg(feature = "sfnn_txd")]
pub fn evaluate_with(net: &NnueNetwork, acc: &Accumulator, pos: &Position) -> i32 {
    let mut rows = crate::threat_txd::ThreatRows::new();
    crate::threat_txd::collect(pos, &mut rows);
    evaluate_with_txd_rows(net, acc, pos, &rows)
}

/// [`evaluate_with`] for Rijin's shape using threat rows collected (and
/// prefetched) ahead of lazy accumulator materialization.
#[cfg(feature = "sfnn_txd")]
#[inline]
pub fn evaluate_with_txd_rows(
    net: &NnueNetwork,
    acc: &Accumulator,
    pos: &Position,
    rows: &crate::threat_txd::ThreatRows,
) -> i32 {
    let bucket = layer_stack_index(pos);
    debug_assert!(bucket < net.stacks.len());

    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    let score = {
        let mut transformed = [std::mem::MaybeUninit::<u8>::uninit(); FT_OUTPUT_DIMS];
        let mut nnz_buf = [std::mem::MaybeUninit::<u16>::uninit(); FT_OUTPUT_DIMS / 4 + 8];
        let nnz_len = acc.output_transform_txd_with_rows_uninit_with_nnz(
            net,
            pos.side_to_move(),
            rows,
            &mut transformed,
            &mut nnz_buf,
        );
        // SAFETY: `output_transform_txd_with_rows_uninit_with_nnz` initializes
        // all `FT_OUTPUT_DIMS` bytes of `transformed` and `nnz_len` entries of `nnz_buf`.
        let transformed = unsafe { &*(transformed.as_ptr() as *const [u8; FT_OUTPUT_DIMS]) };
        let nnz = unsafe { std::slice::from_raw_parts(nnz_buf.as_ptr().cast::<u16>(), nnz_len) };
        per_layer_flow_with_nnz(transformed, nnz, &net.stacks[bucket])
    };
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    let score = {
        let mut transformed = [0u8; FT_OUTPUT_DIMS];
        acc.output_transform_txd_with_rows(net, pos.side_to_move(), rows, &mut transformed);
        per_layer_flow(&transformed, &net.stacks[bucket])
    };
    // The single FV_SCALE consumption site.
    (score / fv_scale()).clamp(-SCORE_LIMIT, SCORE_LIMIT)
}

/// The largest score magnitude Sirius lets the network produce (`VALUE_MAX_EVAL`, which
/// Rijin's `ComputeScore` clamps to as well).
#[cfg(any(feature = "sfnn_threat", feature = "sfnn_txd"))]
pub const SCORE_LIMIT: i32 = 31_753;

/// Layer-stack forward pass over the transformed byte buffer, returning the raw
/// network output before [`fv_scale`].
///
/// A 1536 build with AVX-512 F + BW + VNNI runs the whole chain through the
/// fused kernel; otherwise the per-layer flow below runs. The two are
/// byte-for-byte equivalent. The fused kernel exists for that shape alone: the
/// 64-wide shapes end their chain in a packed tail it has no port of.
#[cfg(all(
    feature = "sfnn_halfkahm2_1536_15_32_k3k3",
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
#[allow(dead_code)]
fn per_layer_flow(transformed: &[u8; FC_0_INPUT_DIMS], stack: &NetworkStack) -> i32 {
    // Scoped to this arm: a build without the features above compiles the arm
    // below instead, where the kernel module has no caller.
    use crate::simd::avx512_post_ft;

    // SAFETY: this arm is compiled only into a build enabling avx512f +
    // avx512bw + avx512vnni, exactly the features `fused_fc_chain` names, and
    // such a build only ever runs on a host providing them: `-C
    // target-cpu=native` means build and run happen on the same machine.
    unsafe {
        avx512_post_ft::fused_fc_chain(
            transformed,
            &stack.fc_0_biases,
            &stack.fc_0_weights,
            &stack.fc_1_biases,
            &stack.fc_1_weights,
            &stack.fc_2_biases,
            &stack.fc_2_weights,
        )
    }
}

/// Layer-stack forward pass, every other SFNN build.
#[cfg(all(
    feature = "sfnn",
    not(all(
        feature = "sfnn_halfkahm2_1536_15_32_k3k3",
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni"
    ))
))]
#[allow(dead_code)]
fn per_layer_flow(transformed: &[u8; FC_0_INPUT_DIMS], stack: &NetworkStack) -> i32 {
    per_layer_flow_u7(transformed, stack)
}

/// The SFNN layer-stack forward pass on the 7-bit kernels.
///
/// Every byte this chain feeds a layer is at most 127: fc_0 reads the
/// element-wise multiply, whose lane product `254 * 254 >> 9` tops out at 126,
/// and fc_1 and fc_2 read a clipped or squared-clipped ReLU, both clamped to
/// `[0, 127]`. That is the bound `affine_u7` needs (`maddubs` saturates above
/// it), so the chain can use the AVX2 and AVX-VNNI kernels instead of the
/// general scalar `affine` it was written against. The result is bit for bit
/// that of [`per_layer_flow_unfused`], which stays as the reference.
///
/// fc_1 is handed the padded width, as the standard shapes' flow does: the two
/// bytes between `FC_1_INPUT_DIMS` and the padded width are zero, so they add
/// nothing whatever the file holds in the padding columns of the weights, and
/// the kernel, which takes whole 32-byte chunks, still applies.
/// SFNN layer-stack forward pass using precomputed `nnz` indices from the
/// fused FT output transform (skipping the second pass over `transformed`).
#[cfg(all(
    feature = "sfnn",
    any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    not(all(
        feature = "sfnn_halfkahm2_1536_15_32_k3k3",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni"
    ))
))]
#[inline]
fn per_layer_flow_with_nnz(
    transformed: &[u8; FC_0_INPUT_DIMS],
    nnz: &[u16],
    stack: &NetworkStack,
) -> i32 {
    let mut fc_0_out = [0i32; FC_0_OUTPUT_DIMS];
    // SAFETY: `nnz` came from `output_transform_uninit_with_nnz`, so every index
    // is `< FC_0_INPUT_DIMS / 4`.
    unsafe {
        post_ft_kernel::affine_u7_sparse_with_nnz(
            &mut fc_0_out,
            &stack.fc_0_biases,
            &stack.fc_0_weights_col,
            transformed,
            nnz,
        );
    }
    let mut fc_1_in = [0u8; FC_1_PADDED_INPUT_DIMS];
    post_ft_kernel::sqr_and_clipped_relu_into(&fc_0_out, &mut fc_1_in, HIDDEN1_DIMS);

    const FC_1_ACTIVE_IN: usize = if FC_1_INPUT_DIMS == 16 {
        16
    } else {
        FC_1_PADDED_INPUT_DIMS
    };
    let mut fc_1_out = [0i32; FC_1_OUTPUT_DIMS];
    post_ft_kernel::affine_u7(
        &mut fc_1_out,
        &stack.fc_1_biases,
        &stack.fc_1_weights,
        &fc_1_in,
        FC_1_ACTIVE_IN,
        FC_1_PADDED_INPUT_DIMS,
    );
    let mut ac_1 = [0u8; FC_2_INPUT_DIMS];
    post_ft_kernel::clipped_relu(&fc_1_out, &mut ac_1);

    let mut fc_2_out = [0i32; FC_2_OUTPUT_DIMS];
    post_ft_kernel::affine_u7(
        &mut fc_2_out,
        &stack.fc_2_biases,
        &stack.fc_2_weights,
        &ac_1,
        FC_2_INPUT_DIMS,
        FC_2_PADDED_INPUT_DIMS,
    );
    #[cfg(feature = "sfnn_ka2")]
    {
        fc_2_out[0]
    }
    #[cfg(not(feature = "sfnn_ka2"))]
    {
        fc_2_out[0].wrapping_add(fc_0_out[HIDDEN1_DIMS])
    }
}

#[cfg(feature = "sfnn")]
#[allow(dead_code)]
fn per_layer_flow_u7(transformed: &[u8; FC_0_INPUT_DIMS], stack: &NetworkStack) -> i32 {
    let mut fc_0_out = [0i32; FC_0_OUTPUT_DIMS];
    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    let use_sparse = !stack.fc_0_weights_col.is_empty()
        && (!cfg!(target_arch = "wasm32") || FC_0_INPUT_DIMS >= 512);
    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    if use_sparse {
        post_ft_kernel::affine_u7_sparse(
            &mut fc_0_out,
            &stack.fc_0_biases,
            &stack.fc_0_weights_col,
            transformed,
        );
    } else {
        match stack.fc_kernels {
            FcKernels::WideFc0 => post_ft_kernel::affine_u7_wide(
                &mut fc_0_out,
                &stack.fc_0_biases,
                &stack.fc_0_weights,
                transformed,
                FC_0_INPUT_DIMS,
                FC_0_PADDED_INPUT_DIMS,
            ),
            FcKernels::Plain => post_ft_kernel::affine_u7(
                &mut fc_0_out,
                &stack.fc_0_biases,
                &stack.fc_0_weights,
                transformed,
                FC_0_INPUT_DIMS,
                FC_0_PADDED_INPUT_DIMS,
            ),
            FcKernels::Mismatched => {
                panic!("the network's dense layers are not the sizes this build's shape needs")
            },
        }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    match stack.fc_kernels {
        FcKernels::WideFc0 => post_ft_kernel::affine_u7_wide(
            &mut fc_0_out,
            &stack.fc_0_biases,
            &stack.fc_0_weights,
            transformed,
            FC_0_INPUT_DIMS,
            FC_0_PADDED_INPUT_DIMS,
        ),
        FcKernels::Plain => post_ft_kernel::affine_u7(
            &mut fc_0_out,
            &stack.fc_0_biases,
            &stack.fc_0_weights,
            transformed,
            FC_0_INPUT_DIMS,
            FC_0_PADDED_INPUT_DIMS,
        ),
        FcKernels::Mismatched => {
            panic!("the network's dense layers are not the sizes this build's shape needs")
        },
    }

    // The first HIDDEN1_DIMS outputs feed both activations; the next is reserved
    // for the post-fc_2 shortcut.
    let mut fc_1_in = [0u8; FC_1_PADDED_INPUT_DIMS];
    post_ft_kernel::sqr_clipped_relu(&fc_0_out[..HIDDEN1_DIMS], &mut fc_1_in[..HIDDEN1_DIMS]);
    post_ft_kernel::clipped_relu(
        &fc_0_out[..HIDDEN1_DIMS],
        &mut fc_1_in[HIDDEN1_DIMS..2 * HIDDEN1_DIMS],
    );

    const FC_1_ACTIVE_IN: usize = if FC_1_INPUT_DIMS == 16 {
        16
    } else {
        FC_1_PADDED_INPUT_DIMS
    };
    let mut fc_1_out = [0i32; FC_1_OUTPUT_DIMS];
    post_ft_kernel::affine_u7(
        &mut fc_1_out,
        &stack.fc_1_biases,
        &stack.fc_1_weights,
        &fc_1_in,
        FC_1_ACTIVE_IN,
        FC_1_PADDED_INPUT_DIMS,
    );

    let mut ac_1 = [0u8; FC_1_OUTPUT_DIMS];
    post_ft_kernel::clipped_relu(&fc_1_out, &mut ac_1);

    let mut fc_2_out = [0i32; FC_2_OUTPUT_DIMS];
    post_ft_kernel::affine_u7(
        &mut fc_2_out,
        &stack.fc_2_biases,
        &stack.fc_2_weights,
        &ac_1,
        FC_2_INPUT_DIMS,
        FC_2_PADDED_INPUT_DIMS,
    );

    // K-A2 uses all eight outputs as activations and has no shortcut.
    #[cfg(feature = "sfnn_ka2")]
    {
        fc_2_out[0]
    }
    #[cfg(not(feature = "sfnn_ka2"))]
    {
        fc_2_out[0].wrapping_add(fc_0_out[HIDDEN1_DIMS])
    }
}

/// The unfused layer-stack forward pass. Compiled unconditionally so that the
/// equivalence tests can hold it against the fused chain, which leaves it
/// caller-less outside `cfg(test)` on a VNNI build.
/// Standard NNUE layer-stack forward pass using precomputed `nnz` indices
/// from the fused FT output transform.
#[cfg(all(
    feature = "nnue_standard",
    any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
#[inline]
fn per_layer_flow_with_nnz(
    transformed: &[u8; FC_0_INPUT_DIMS],
    nnz: &[u16],
    stack: &NetworkStack,
) -> i32 {
    let mut fc_0_out = [0i32; FC_0_OUTPUT_DIMS];
    // SAFETY: `nnz` came from `output_transform_uninit_with_nnz`, so every index
    // is `< FC_0_INPUT_DIMS / 4`.
    unsafe {
        post_ft_kernel::affine_u7_sparse_with_nnz(
            &mut fc_0_out,
            &stack.fc_0_biases,
            &stack.fc_0_weights_col,
            transformed,
            nnz,
        );
    }
    let mut act_0 = [0u8; FC_1_PADDED_INPUT_DIMS];
    post_ft_kernel::clipped_relu(&fc_0_out, &mut act_0[..FC_1_INPUT_DIMS]);
    const FC_1_ACTIVE_IN: usize = if FC_1_INPUT_DIMS == 16 {
        16
    } else {
        FC_1_PADDED_INPUT_DIMS
    };
    let mut fc_1_out = [0i32; FC_1_OUTPUT_DIMS];
    post_ft_kernel::affine_u7(
        &mut fc_1_out,
        &stack.fc_1_biases,
        &stack.fc_1_weights,
        &act_0,
        FC_1_ACTIVE_IN,
        FC_1_PADDED_INPUT_DIMS,
    );
    let mut act_1 = [0u8; FC_2_INPUT_DIMS];
    post_ft_kernel::clipped_relu(&fc_1_out, &mut act_1);
    let mut fc_2_out = [0i32; FC_2_OUTPUT_DIMS];
    post_ft_kernel::affine_u7(
        &mut fc_2_out,
        &stack.fc_2_biases,
        &stack.fc_2_weights,
        &act_1,
        FC_2_INPUT_DIMS,
        FC_2_PADDED_INPUT_DIMS,
    );
    fc_2_out[0]
}

#[cfg(feature = "nnue_standard")]
#[allow(dead_code)]
fn per_layer_flow(transformed: &[u8; FC_0_INPUT_DIMS], stack: &NetworkStack) -> i32 {
    let mut fc_0_out = [0i32; FC_0_OUTPUT_DIMS];
    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    let use_sparse = !stack.fc_0_weights_col.is_empty()
        && (!cfg!(target_arch = "wasm32") || FC_0_INPUT_DIMS >= 512);
    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    if use_sparse {
        post_ft_kernel::affine_u7_sparse(
            &mut fc_0_out,
            &stack.fc_0_biases,
            &stack.fc_0_weights_col,
            transformed,
        );
    } else {
        match stack.fc_kernels {
            FcKernels::WideFc0 => post_ft_kernel::affine_u7_wide(
                &mut fc_0_out,
                &stack.fc_0_biases,
                &stack.fc_0_weights,
                transformed,
                FC_0_INPUT_DIMS,
                FC_0_PADDED_INPUT_DIMS,
            ),
            FcKernels::Plain => post_ft_kernel::affine_u7(
                &mut fc_0_out,
                &stack.fc_0_biases,
                &stack.fc_0_weights,
                transformed,
                FC_0_INPUT_DIMS,
                FC_0_PADDED_INPUT_DIMS,
            ),
            FcKernels::Mismatched => {
                panic!("the network's dense layers are not the sizes this build's shape needs")
            },
        }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    // The kernels below load by pointer and trust the layer sizes, which
    // `NetworkStack` proved once when it was built. The widest layer, fc_0,
    // adds eight chunks of `maddubs` results in `i16` when its weights were
    // also proven to keep every such sum inside it for any 7-bit input.
    match stack.fc_kernels {
        FcKernels::WideFc0 => post_ft_kernel::affine_u7_wide(
            &mut fc_0_out,
            &stack.fc_0_biases,
            &stack.fc_0_weights,
            transformed,
            FC_0_INPUT_DIMS,
            FC_0_PADDED_INPUT_DIMS,
        ),
        FcKernels::Plain => post_ft_kernel::affine_u7(
            &mut fc_0_out,
            &stack.fc_0_biases,
            &stack.fc_0_weights,
            transformed,
            FC_0_INPUT_DIMS,
            FC_0_PADDED_INPUT_DIMS,
        ),
        FcKernels::Mismatched => {
            panic!("the network's dense layers are not the sizes this build's shape needs")
        },
    }
    // fc_1 is handed the padded width, not the live one. The bytes between the
    // two stay zero, so they add nothing whatever the file holds in the padding
    // columns of the weights, and the AVX2 kernel, which only takes inputs that
    // are whole 32-byte chunks, still applies when fc_0 is narrower than that.
    // The two are the same number for every shape but the 768, whose fc_0 has
    // sixteen outputs.
    let mut act_0 = [0u8; FC_1_PADDED_INPUT_DIMS];
    post_ft_kernel::clipped_relu(&fc_0_out, &mut act_0[..FC_1_INPUT_DIMS]);
    const FC_1_ACTIVE_IN: usize = if FC_1_INPUT_DIMS == 16 {
        16
    } else {
        FC_1_PADDED_INPUT_DIMS
    };
    let mut fc_1_out = [0i32; FC_1_OUTPUT_DIMS];
    post_ft_kernel::affine_u7(
        &mut fc_1_out,
        &stack.fc_1_biases,
        &stack.fc_1_weights,
        &act_0,
        FC_1_ACTIVE_IN,
        FC_1_PADDED_INPUT_DIMS,
    );
    let mut act_1 = [0u8; FC_2_INPUT_DIMS];
    post_ft_kernel::clipped_relu(&fc_1_out, &mut act_1);
    let mut fc_2_out = [0i32; FC_2_OUTPUT_DIMS];
    post_ft_kernel::affine_u7(
        &mut fc_2_out,
        &stack.fc_2_biases,
        &stack.fc_2_weights,
        &act_1,
        FC_2_INPUT_DIMS,
        FC_2_PADDED_INPUT_DIMS,
    );
    fc_2_out[0]
}
#[cfg(feature = "sfnn")]
#[allow(dead_code)]
fn per_layer_flow_unfused(transformed: &[u8; FC_0_INPUT_DIMS], stack: &NetworkStack) -> i32 {
    let mut fc_0_out = [0i32; FC_0_OUTPUT_DIMS];
    post_ft_kernel::affine(
        &mut fc_0_out,
        &stack.fc_0_biases,
        &stack.fc_0_weights,
        transformed,
        FC_0_INPUT_DIMS,
        FC_0_PADDED_INPUT_DIMS,
    );

    // The first HIDDEN1_DIMS outputs feed both activations; the next is reserved
    // for the post-fc_2 shortcut.
    let mut ac_0 = [0u8; HIDDEN1_DIMS];
    post_ft_kernel::clipped_relu(&fc_0_out[..HIDDEN1_DIMS], &mut ac_0);
    let mut ac_sqr_0 = [0u8; HIDDEN1_DIMS];
    post_ft_kernel::sqr_clipped_relu(&fc_0_out[..HIDDEN1_DIMS], &mut ac_sqr_0);

    // fc_1 input layout: [SqrClippedReLU(15) | ClippedReLU(15) | 0_pad(2)].
    let mut fc_1_in = [0u8; FC_1_PADDED_INPUT_DIMS];
    fc_1_in[..HIDDEN1_DIMS].copy_from_slice(&ac_sqr_0);
    fc_1_in[HIDDEN1_DIMS..2 * HIDDEN1_DIMS].copy_from_slice(&ac_0);

    let mut fc_1_out = [0i32; FC_1_OUTPUT_DIMS];
    post_ft_kernel::affine(
        &mut fc_1_out,
        &stack.fc_1_biases,
        &stack.fc_1_weights,
        &fc_1_in,
        FC_1_INPUT_DIMS,
        FC_1_PADDED_INPUT_DIMS,
    );

    let mut ac_1 = [0u8; FC_1_OUTPUT_DIMS];
    post_ft_kernel::clipped_relu(&fc_1_out, &mut ac_1);

    let mut fc_2_out = [0i32; FC_2_OUTPUT_DIMS];
    post_ft_kernel::affine(
        &mut fc_2_out,
        &stack.fc_2_biases,
        &stack.fc_2_weights,
        &ac_1,
        FC_2_INPUT_DIMS,
        FC_2_PADDED_INPUT_DIMS,
    );

    // K-A2 uses all eight outputs as activations and has no shortcut.
    #[cfg(feature = "sfnn_ka2")]
    {
        fc_2_out[0]
    }
    #[cfg(not(feature = "sfnn_ka2"))]
    {
        fc_2_out[0].wrapping_add(fc_0_out[HIDDEN1_DIMS])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{LAYER_STACKS, NetDims, NetHeader, NnueNetworkBuilder};
    use attic_state::parse_sfen;

    fn synthetic_header() -> NetHeader {
        NetHeader {
            version: 0,
            hash: 0,
            arch_id: "synthetic".to_string(),
        }
    }

    /// A single-stack builder with the standard FC dims but a tiny feature
    /// transformer, so that the FC forward pass runs unchanged without a 215 MiB
    /// allocation.
    fn builder_1stack_std() -> NnueNetworkBuilder {
        let dims = NetDims {
            layer_stacks: 1,
            num_features: 1,
            ..NetDims::STANDARD
        };
        NnueNetworkBuilder::with_dims(synthetic_header(), [0u8; 32], &dims)
    }

    /// A single-stack, all-zero network with the standard FC dims (tiny FT).
    fn zero_net_1stack() -> NnueNetwork {
        builder_1stack_std().build()
    }

    #[test]
    fn replicate_is_byte_identical_deep_copy() {
        // A replica must be byte-for-byte identical to its source in a freshly
        // allocated arena, so that the two evaluate any position the same while
        // living on different NUMA nodes.
        let dims = NetDims {
            layer_stacks: 1,
            num_features: 1,
            hidden_size: 5,
            ..NetDims::STANDARD
        };
        let mut builder = NnueNetworkBuilder::with_dims(synthetic_header(), [0xAB; 32], &dims);
        builder.fc_0_biases_mut(0)[0] = 123;
        builder.fc_0_weights_mut(0)[1] = -7;
        builder.fc_1_biases_mut(0)[2] = 55;
        builder.fc_2_weights_mut(0)[0] = 9;
        builder.ft_biases_mut()[0] = 4242;
        builder
            .ft_weights_mut()
            .copy_from_slice(&[1i16, 2, 3, -4, 5]);
        let net = builder.build();

        let copy = net.replicate();

        assert_eq!(&*copy.ft_biases, &*net.ft_biases);
        assert_eq!(&*copy.ft_weights, &*net.ft_weights);
        assert_eq!(copy.sha256, net.sha256);
        assert_eq!(copy.header.arch_id, net.header.arch_id);
        assert_eq!(copy.stacks.len(), net.stacks.len());
        assert_eq!(&*copy.stacks[0].fc_0_biases, &*net.stacks[0].fc_0_biases);
        assert_eq!(&*copy.stacks[0].fc_0_weights, &*net.stacks[0].fc_0_weights);
        assert_eq!(&*copy.stacks[0].fc_2_weights, &*net.stacks[0].fc_2_weights);
        assert_ne!(copy.ft_weights.as_ptr(), net.ft_weights.as_ptr());
        assert_eq!(net.allocation_disclosure().0, 1);
        assert_eq!(copy.allocation_disclosure().0, 1);
    }

    #[test]
    fn zero_network_evaluates_to_zero() {
        let net = zero_net_1stack();
        let transformed = [0u8; FC_0_INPUT_DIMS];
        assert_eq!(per_layer_flow(&transformed, &net.stacks[0]), 0);
    }

    #[cfg(all(feature = "sfnn", not(feature = "sfnn_ka2")))]
    #[test]
    fn forward_wires_shortcut_and_chain() {
        // The reference's `classic_chain_with_ewm_and_shortcut` wiring:
        // `transformed[0]=39` drives `fc_0_out[0]=50+3*39=167` and the shortcut
        // `fc_0_out[15]=100+4*39=256`; `ac_0[0]=167>>6=2` and `ac_sqr_0` is all
        // zero, so `fc_1_out[0]=30+7*2=44`, `ac_1[0]=0`, and the output is
        // `1000 + 256`.
        let mut b = builder_1stack_std();
        b.fc_0_biases_mut(0)[0] = 50;
        b.fc_0_weights_mut(0)[0] = 3;
        b.fc_0_biases_mut(0)[HIDDEN1_DIMS] = 100;
        b.fc_0_weights_mut(0)[HIDDEN1_DIMS * FC_0_PADDED_INPUT_DIMS] = 4;
        b.fc_1_biases_mut(0)[0] = 30;
        b.fc_1_weights_mut(0)[15] = 7;
        b.fc_2_biases_mut(0)[0] = 1_000;
        let net = b.build();
        let stack = &net.stacks[0];

        let mut transformed = [0u8; FC_0_INPUT_DIMS];
        transformed[0] = 39;

        assert_eq!(per_layer_flow(&transformed, stack), 1_256);
        // Whole-pipeline division by the default FV_SCALE: 1_256 / 16 = 78 (1_256 / 26 = 48 for
        // the threat shape, whose default is Sirius's, and 1_256 / 24 = 52 for Rijin's).
        assert_eq!(
            per_layer_flow(&transformed, stack) / crate::scale::FV_SCALE_DEFAULT,
            if cfg!(feature = "sfnn_threat") {
                48
            } else if cfg!(feature = "sfnn_txd") {
                52
            } else {
                78
            }
        );
    }

    #[cfg(feature = "sfnn")]
    #[test]
    fn selected_forward_path_matches_the_unfused_reference() {
        // Whichever path this build compiled must agree bit-for-bit with the
        // per-layer flow. On a scalar build the two are the same code and the
        // check is a tautology, but it keeps the unfused form exercised.
        let mut b = builder_1stack_std();
        for (i, w) in b.fc_0_weights_mut(0).iter_mut().enumerate() {
            *w = ((i as i32 * 7) % 61 - 30) as i8;
        }
        for (i, bias) in b.fc_0_biases_mut(0).iter_mut().enumerate() {
            *bias = (i as i32 * 37) % 4_001 - 2_000;
        }
        for (i, w) in b.fc_1_weights_mut(0).iter_mut().enumerate() {
            *w = ((i as i32 * 11) % 53 - 26) as i8;
        }
        for (i, bias) in b.fc_1_biases_mut(0).iter_mut().enumerate() {
            *bias = (i as i32 * 101) % 3_001 - 1_500;
        }
        for (i, w) in b.fc_2_weights_mut(0).iter_mut().enumerate() {
            *w = ((i as i32 * 13) % 47 - 23) as i8;
        }
        for (i, bias) in b.fc_2_biases_mut(0).iter_mut().enumerate() {
            *bias = (i as i32 * 211) % 2_001 - 1_000;
        }
        let net = b.build();
        let stack = &net.stacks[0];

        for seed in [0u32, 1, 97] {
            // 0..=126 is what the output transform can produce: its lane
            // product `254 * 254 >> 9` is 126 at most. The selected path may
            // rely on that bound, so a byte above it is not a case it owes an
            // answer for.
            let mut transformed = [0u8; FC_0_INPUT_DIMS];
            for (i, slot) in transformed.iter_mut().enumerate() {
                *slot = ((i as u32).wrapping_mul(11).wrapping_add(seed) % 127) as u8;
            }
            assert_eq!(
                per_layer_flow(&transformed, stack),
                per_layer_flow_unfused(&transformed, stack),
                "selected path disagrees with the unfused reference (seed {seed})",
            );
        }
    }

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
                    },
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
                    },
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
                    '1'..='9' => {},
                    '+' => {
                        let _ = chars.next();
                    },
                    'K' => bk = Some(rank_idx),
                    'k' => wk = Some(rank_idx),
                    _ => {},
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
}
