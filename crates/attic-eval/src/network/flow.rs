//! The dense layers after the feature transformer: fc_0's input to the raw network output.
//!
//! The flows differ in how fc_0 reads its input and agree bit for bit. From fc_0's outputs on
//! they are one function, [`after_fc_0`].
//!
//! Every byte the chain feeds a layer is at most 127: fc_0 reads the element-wise multiply,
//! whose lane product `254 * 254 >> 9` tops out at 126, or a clamped accumulator, and fc_1 and
//! fc_2 read a clipped or squared-clipped ReLU, clamped to `[0, 127]`. That is the bound the
//! `affine_u7` kernels need (`maddubs` saturates above it).

use super::SPARSE_FC_0;
use crate::simd::post_ft_kernel;
#[cfg(feature = "sfnn")]
use crate::types::HIDDEN1_DIMS;
use crate::types::{
    FC_0_INPUT_DIMS, FC_0_OUTPUT_DIMS, FC_0_PADDED_INPUT_DIMS, FC_1_INPUT_DIMS, FC_1_OUTPUT_DIMS,
    FC_1_PADDED_INPUT_DIMS, FC_2_INPUT_DIMS, FC_2_OUTPUT_DIMS, FC_2_PADDED_INPUT_DIMS, FcKernels,
    NetworkStack,
};

/// Whether `stack` runs fc_0 on the sparse-input kernel in this build.
#[inline(always)]
#[allow(dead_code)]
pub(super) fn has_sparse_fc_0(stack: &NetworkStack) -> bool {
    SPARSE_FC_0 && !stack.fc_0_weights_col.is_empty()
}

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
pub(super) fn per_layer_flow(transformed: &[u8; FC_0_INPUT_DIMS], stack: &NetworkStack) -> i32 {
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

/// Layer-stack forward pass, every other build.
#[cfg(not(all(
    feature = "sfnn_halfkahm2_1536_15_32_k3k3",
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
)))]
pub(super) fn per_layer_flow(transformed: &[u8; FC_0_INPUT_DIMS], stack: &NetworkStack) -> i32 {
    per_layer_flow_u7(transformed, stack)
}

/// The forward pass on the 7-bit kernels. Its result is bit for bit that of
/// `per_layer_flow_unfused`, which stays as the SFNN shapes' reference.
// The fused AVX-512 chain leaves it to the tests.
#[allow(dead_code)]
pub(super) fn per_layer_flow_u7(transformed: &[u8; FC_0_INPUT_DIMS], stack: &NetworkStack) -> i32 {
    let mut fc_0_out = [0i32; FC_0_OUTPUT_DIMS];
    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128"),
        attic_neon
    ))]
    if has_sparse_fc_0(stack) {
        post_ft_kernel::affine_u7_sparse(
            &mut fc_0_out,
            &stack.fc_0_biases,
            &stack.fc_0_weights_col,
            transformed,
        );
        return after_fc_0(&fc_0_out, stack);
    }
    // The kernels load by pointer and trust the layer sizes, which `NetworkStack` proved once
    // when it was built. The wide one adds eight chunks of `maddubs` results in `i16`, for
    // weights also proven to keep every such sum inside it for any 7-bit input.
    let affine = match stack.fc_kernels {
        FcKernels::WideFc0 => post_ft_kernel::affine_u7_wide,
        FcKernels::Plain => post_ft_kernel::affine_u7,
        FcKernels::Mismatched => {
            panic!("the network's dense layers are not the sizes this build's shape needs")
        }
    };
    affine(
        &mut fc_0_out,
        &stack.fc_0_biases,
        &stack.fc_0_weights,
        transformed,
        FC_0_INPUT_DIMS,
        FC_0_PADDED_INPUT_DIMS,
    );
    after_fc_0(&fc_0_out, stack)
}

/// The forward pass over the non-zero 4-byte chunks `nnz` of `transformed`, as the fused output
/// transform lists them, for a stack that [`has_sparse_fc_0`].
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "wasm32", target_feature = "simd128", feature = "sfnn"),
    all(attic_neon, feature = "nnue_standard")
))]
#[inline]
pub(super) fn per_layer_flow_with_nnz(
    transformed: &[u8; FC_0_INPUT_DIMS],
    nnz: &[u16],
    stack: &NetworkStack,
) -> i32 {
    let mut fc_0_out = [0i32; FC_0_OUTPUT_DIMS];
    // SAFETY: `nnz` came from the output transform, so every index is `< FC_0_INPUT_DIMS / 4`.
    unsafe {
        post_ft_kernel::affine_u7_sparse_with_nnz(
            &mut fc_0_out,
            &stack.fc_0_biases,
            &stack.fc_0_weights_col,
            transformed,
            nnz,
        );
    }
    after_fc_0(&fc_0_out, stack)
}

/// The standard shapes' forward pass on WASM SIMD128, with fc_0 reading the clamped accumulator
/// as `i16` against the load-time `i16` copy of its weights. `nnz` lists the non-zero lane pairs.
#[cfg(all(
    feature = "nnue_standard",
    target_arch = "wasm32",
    target_feature = "simd128"
))]
#[inline]
pub(super) fn per_layer_flow_pairs(
    transformed: &[i16; FC_0_INPUT_DIMS],
    nnz: &[u16],
    stack: &NetworkStack,
) -> i32 {
    let mut fc_0_out = [0i32; FC_0_OUTPUT_DIMS];
    // SAFETY: `nnz` came from the output transform, so every index is `< FC_0_INPUT_DIMS / 2`.
    unsafe {
        post_ft_kernel::affine_u7_pairs(
            &mut fc_0_out,
            &stack.fc_0_biases,
            &stack.fc_0_weights_pairs,
            transformed,
            nnz,
        );
    }
    after_fc_0(&fc_0_out, stack)
}

/// The chain from fc_0's outputs to the raw score.
#[inline]
#[allow(dead_code)]
fn after_fc_0(fc_0_out: &[i32; FC_0_OUTPUT_DIMS], stack: &NetworkStack) -> i32 {
    // The bytes past `FC_1_INPUT_DIMS` stay zero, so they add nothing whatever the file holds
    // in the padding columns of the weights, and fc_1 can be handed the padded width: the AVX2
    // kernel takes whole 32-byte chunks. A sixteen-wide input has a kernel of its own, and on
    // NEON so has an eight-wide one.
    const FC_1_ACTIVE_IN: usize = if FC_1_INPUT_DIMS == 16 {
        16
    } else if FC_1_INPUT_DIMS == 8 && cfg!(attic_neon) {
        8
    } else {
        FC_1_PADDED_INPUT_DIMS
    };
    let mut fc_1_in = [0u8; FC_1_PADDED_INPUT_DIMS];
    // SFNN: the first HIDDEN1_DIMS outputs feed both activations; the next is the shortcut.
    #[cfg(feature = "sfnn")]
    post_ft_kernel::sqr_and_clipped_relu_into(fc_0_out, &mut fc_1_in, HIDDEN1_DIMS);
    #[cfg(feature = "nnue_standard")]
    post_ft_kernel::clipped_relu(fc_0_out, &mut fc_1_in[..FC_1_INPUT_DIMS]);

    let mut fc_1_out = [0i32; FC_1_OUTPUT_DIMS];
    post_ft_kernel::affine_u7(
        &mut fc_1_out,
        &stack.fc_1_biases,
        &stack.fc_1_weights,
        &fc_1_in,
        FC_1_ACTIVE_IN,
        FC_1_PADDED_INPUT_DIMS,
    );
    let mut fc_2_in = [0u8; FC_2_INPUT_DIMS];
    post_ft_kernel::clipped_relu(&fc_1_out, &mut fc_2_in);
    let mut fc_2_out = [0i32; FC_2_OUTPUT_DIMS];
    post_ft_kernel::affine_u7(
        &mut fc_2_out,
        &stack.fc_2_biases,
        &stack.fc_2_weights,
        &fc_2_in,
        FC_2_INPUT_DIMS,
        FC_2_PADDED_INPUT_DIMS,
    );

    // K-A2 uses all eight outputs as activations and has no shortcut, nor do the standard shapes.
    #[cfg(any(feature = "sfnn_ka2", feature = "nnue_standard"))]
    {
        fc_2_out[0]
    }
    #[cfg(not(any(feature = "sfnn_ka2", feature = "nnue_standard")))]
    {
        fc_2_out[0].wrapping_add(fc_0_out[HIDDEN1_DIMS])
    }
}

/// The unfused SFNN forward pass on the general kernels: the reference the tests hold the
/// others against.
#[cfg(feature = "sfnn")]
#[allow(dead_code)]
pub(super) fn per_layer_flow_unfused(
    transformed: &[u8; FC_0_INPUT_DIMS],
    stack: &NetworkStack,
) -> i32 {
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
