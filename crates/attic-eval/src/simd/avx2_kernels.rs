//! Safe wrappers over [`avx2_post_ft`] for an AVX2 build: the AVX2 arm of
//! [`post_ft_kernel`](super::post_ft_kernel), and what the AVX-512 arm borrows from it.
//!
//! This module is compiled only into a build that enables avx2, exactly what the callees'
//! `#[target_feature]`s name, and such a build only runs on a host providing it.

use super::avx2_post_ft;
// Used by the SFNN chains only.
#[allow(unused_imports)]
pub use super::scalar_post_ft::affine;

/// [`affine`] for inputs of at most 127 (`maddubs` saturates above that).
/// Every layer of the KP/HalfKP chain is fed `clamp(0, 127)` bytes; the SFNN
/// chains are not and keep the general kernel.
#[inline]
#[allow(dead_code)]
pub fn affine_u7(
    output: &mut [i32],
    biases: &[i32],
    weights: &[i8],
    input: &[u8],
    in_dims: usize,
    padded_in: usize,
) {
    // With AVX-VNNI in the build, `vpdpbusd` does `maddubs` + `madd` + `add`
    // in one instruction and has no saturation to bound the input for.
    // SAFETY: the build enables avxvnni (and avx2, which this module needs),
    // exactly the features the callee names, and such a build only runs on
    // a host providing them.
    #[cfg(target_feature = "avxvnni")]
    unsafe {
        avx2_post_ft::affine_u7_vnni(output, biases, weights, input, in_dims, padded_in)
    }
    // SAFETY: this module is compiled only into a build that enables avx2 —
    // exactly what the callee's `#[target_feature]` names — and such a build
    // only runs on a host providing it. The caller guarantees the 7-bit
    // input.
    #[cfg(not(target_feature = "avxvnni"))]
    unsafe {
        avx2_post_ft::affine_u7(output, biases, weights, input, in_dims, padded_in)
    }
}

/// [`affine_u7`] with `i16` accumulation across eight chunks, for weights
/// that passed `scalar_post_ft::pair_sums_fit_i16`.
#[inline]
#[allow(dead_code)]
pub fn affine_u7_wide(
    output: &mut [i32],
    biases: &[i32],
    weights: &[i8],
    input: &[u8],
    in_dims: usize,
    padded_in: usize,
) {
    // With AVX-VNNI there is no `i16` sum to keep in range, so the wide form
    // is just the VNNI kernel; the weights' `pair_sums_fit_i16` is moot.
    // SAFETY: see `affine_u7`.
    #[cfg(target_feature = "avxvnni")]
    unsafe {
        avx2_post_ft::affine_u7_vnni(output, biases, weights, input, in_dims, padded_in)
    }
    // SAFETY: see `affine_u7`.
    #[cfg(not(target_feature = "avxvnni"))]
    unsafe {
        avx2_post_ft::affine_u7_wide(output, biases, weights, input, in_dims, padded_in)
    }
}

/// Sparse-input `fc_0` kernel over column-major `weights_col`.
#[inline]
#[allow(dead_code)]
pub fn affine_u7_sparse(output: &mut [i32], biases: &[i32], weights_col: &[i8], input: &[u8]) {
    // SAFETY: this module is compiled only into an AVX2 build.
    unsafe { avx2_post_ft::affine_u7_sparse(output, biases, weights_col, input) }
}

/// Sparse-input `fc_0` kernel consuming precomputed non-zero 4-byte chunk indices.
///
/// # Safety
/// Every index in `nnz` must be `< input.len() / 4`.
#[inline]
#[allow(dead_code)]
pub unsafe fn affine_u7_sparse_with_nnz(
    output: &mut [i32],
    biases: &[i32],
    weights_col: &[i8],
    input: &[u8],
    nnz: &[u16],
) {
    // SAFETY: this module is compiled only into an AVX2 build; caller upholds `nnz` bounds.
    unsafe { avx2_post_ft::affine_u7_sparse_with_nnz(output, biases, weights_col, input, nnz) }
}

/// Pairwise element-wise multiply for one perspective fused with `find_nnz`.
///
/// # Safety
/// `half` must have `HIDDEN_SIZE` elements, `out` writable for `HIDDEN_SIZE / 2`
/// bytes, and `nnz_out` writable for at least `HIDDEN_SIZE / 8 + 8` `u16` elements.
#[inline]
#[allow(dead_code)]
pub unsafe fn ewm_one_perspective_with_nnz_ptr(
    half: *const i16,
    out: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    // SAFETY: this module is compiled only into an AVX2 build; caller upholds pointer bounds.
    unsafe { avx2_post_ft::ewm_one_perspective_with_nnz_ptr(half, out, nnz_out, base_chunk) }
}

/// Clamp `HIDDEN_SIZE` signed `i16` accumulator lanes to `[0, 127]` `u8`.
#[inline]
#[allow(dead_code)]
pub fn clip_i16_to_u7(half: &[i16], out: &mut [u8]) {
    // SAFETY: this module is compiled only into an AVX2 build.
    unsafe { avx2_post_ft::clip_i16_to_u7(half, out) }
}

/// Clamp `HIDDEN_SIZE` signed `i16` accumulator lanes to `[0, 127]` `u8`,
/// fused with `find_nnz`.
///
/// # Safety
/// `half` must have `HIDDEN_SIZE` elements, `out` writable for `HIDDEN_SIZE`
/// bytes, and `nnz_out` writable for at least `HIDDEN_SIZE / 4 + 8` `u16` elements.
#[inline]
#[allow(dead_code)]
pub unsafe fn clip_i16_to_u7_with_nnz_ptr(
    half: *const i16,
    out: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    // SAFETY: this module is compiled only into an AVX2 build; caller upholds pointer bounds.
    unsafe { avx2_post_ft::clip_i16_to_u7_with_nnz_ptr(half, out, nnz_out, base_chunk) }
}

/// Pairwise element-wise multiply for one perspective half. Used by the SFNN
/// output transform only.
#[inline]
#[allow(dead_code)]
pub fn ewm_one_perspective(half: &[i16], out: &mut [u8]) {
    // SAFETY: this module is compiled only into a build that enables avx2 —
    // exactly what the callee's `#[target_feature]` names — and such a build
    // only runs on a host providing it.
    unsafe { avx2_post_ft::ewm_one_perspective(half, out) }
}

/// Pairwise element-wise multiply for one perspective of the threat shape, whose
/// accumulator is at the scale the file holds: clamp to 127, multiply, shift by 7.
#[cfg(feature = "sfnn_threat")]
#[inline]
pub fn ewm_one_perspective_file_scale(half: &[i16], out: &mut [u8]) {
    // SAFETY: see `ewm_one_perspective`.
    unsafe { avx2_post_ft::ewm_one_perspective_file_scale(half, out) }
}

/// Pairwise element-wise multiply for one perspective of the threat shape
/// fused with `find_nnz`.
///
/// # Safety
/// `half` must have `HIDDEN_SIZE` elements, `out` writable for `HIDDEN_SIZE / 2`
/// bytes, and `nnz_out` writable for at least `HIDDEN_SIZE / 8 + 8` `u16` elements.
#[cfg(feature = "sfnn_threat")]
#[inline]
pub unsafe fn ewm_one_perspective_file_scale_with_nnz_ptr(
    half: *const i16,
    out: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    // SAFETY: this module is compiled only into an AVX2 build; caller upholds pointer bounds.
    unsafe {
        avx2_post_ft::ewm_one_perspective_file_scale_with_nnz_ptr(half, out, nnz_out, base_chunk)
    }
}

/// Rijin's element-wise multiply: one perspective with its threat rows added on.
#[cfg(feature = "sfnn_txd")]
#[inline]
pub fn ewm_one_perspective_txd(half: &[i16], weights: &[i8], rows: &[u32], out: &mut [u8]) {
    // SAFETY: see `ewm_one_perspective`.
    unsafe { avx2_post_ft::ewm_one_perspective_txd(half, weights, rows, out) }
}

/// Fused Rijin element-wise multiply + NNZ scan into uninitialized buffers.
///
/// # Safety
/// See `avx2_post_ft::ewm_one_perspective_txd_with_nnz_ptr`.
#[cfg(feature = "sfnn_txd")]
#[inline]
pub unsafe fn ewm_one_perspective_txd_with_nnz_ptr(
    half: &[i16],
    weights: &[i8],
    rows: &[u32],
    out: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    // SAFETY: caller upholds buffer bounds; AVX2 is enabled at compile time.
    unsafe {
        avx2_post_ft::ewm_one_perspective_txd_with_nnz_ptr(
            half, weights, rows, out, nnz_out, base_chunk,
        )
    }
}

/// Clipped ReLU.
#[inline]
pub fn clipped_relu(input: &[i32], output: &mut [u8]) {
    // SAFETY: see `ewm_one_perspective`.
    unsafe { avx2_post_ft::clipped_relu(input, output) }
}

/// Squared clipped ReLU.
#[inline]
#[allow(dead_code)]
pub fn sqr_clipped_relu(input: &[i32], output: &mut [u8]) {
    // SAFETY: see `ewm_one_perspective`.
    unsafe { avx2_post_ft::sqr_clipped_relu(input, output) }
}

/// Fused squared + linear clipped ReLU for SFNN `fc_0 -> fc_1`.
#[inline]
#[allow(dead_code)]
pub fn sqr_and_clipped_relu_into(fc_0_out: &[i32], fc_1_in: &mut [u8], hidden1: usize) {
    // SAFETY: see `ewm_one_perspective`.
    unsafe { avx2_post_ft::sqr_and_clipped_relu_into(fc_0_out, fc_1_in, hidden1) }
}
