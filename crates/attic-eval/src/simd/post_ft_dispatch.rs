/// Output-transform and layer element-wise kernels — scalar arm (the AVX-512 arm
/// above carries the selection rule).
/// The AVX2 arm. Partial on purpose: `ewm_one_perspective` and `clipped_relu`
/// are ported, `sqr_clipped_relu` is not.
///
/// That one squares into `i64` and needs `srai_epi64` / `min_epi64`, neither of
/// which AVX2 has, plus an `i64 -> u8` narrowing with no direct instruction. It
/// is the least frequent of the three, so it stays scalar until the two cheap
/// ones are shown to pay.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        feature = "sfnn_halfkahm2_1536_15_32_k3k3"
    ))
))]
pub mod post_ft_kernel {
    // Used by the SFNN chains only.
    #[allow(unused_imports)]
    pub use crate::simd::scalar_post_ft::affine;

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
            crate::simd::avx2_post_ft::affine_u7_vnni(
                output, biases, weights, input, in_dims, padded_in,
            )
        }
        // SAFETY: this module is compiled only into a build that enables avx2 —
        // exactly what the callee's `#[target_feature]` names — and such a build
        // only runs on a host providing it. The caller guarantees the 7-bit
        // input.
        #[cfg(not(target_feature = "avxvnni"))]
        unsafe {
            crate::simd::avx2_post_ft::affine_u7(output, biases, weights, input, in_dims, padded_in)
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
            crate::simd::avx2_post_ft::affine_u7_vnni(
                output, biases, weights, input, in_dims, padded_in,
            )
        }
        // SAFETY: see `affine_u7`.
        #[cfg(not(target_feature = "avxvnni"))]
        unsafe {
            crate::simd::avx2_post_ft::affine_u7_wide(
                output, biases, weights, input, in_dims, padded_in,
            )
        }
    }

    /// Sparse-input `fc_0` kernel over column-major `weights_col`.
    #[inline]
    #[allow(dead_code)]
    pub fn affine_u7_sparse(output: &mut [i32], biases: &[i32], weights_col: &[i8], input: &[u8]) {
        // SAFETY: this module is compiled only into an AVX2 build.
        unsafe { crate::simd::avx2_post_ft::affine_u7_sparse(output, biases, weights_col, input) }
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
        unsafe {
            crate::simd::avx2_post_ft::affine_u7_sparse_with_nnz(
                output,
                biases,
                weights_col,
                input,
                nnz,
            )
        }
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
        unsafe {
            crate::simd::avx2_post_ft::ewm_one_perspective_with_nnz_ptr(
                half, out, nnz_out, base_chunk,
            )
        }
    }

    /// Clamp `HIDDEN_SIZE` signed `i16` accumulator lanes to `[0, 127]` `u8`.
    #[inline]
    #[allow(dead_code)]
    pub fn clip_i16_to_u7(half: &[i16], out: &mut [u8]) {
        // SAFETY: this module is compiled only into an AVX2 build.
        unsafe { crate::simd::avx2_post_ft::clip_i16_to_u7(half, out) }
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
        unsafe {
            crate::simd::avx2_post_ft::clip_i16_to_u7_with_nnz_ptr(half, out, nnz_out, base_chunk)
        }
    }

    /// Pairwise element-wise multiply for one perspective half. Used by the SFNN
    /// output transform only.
    #[inline]
    #[allow(dead_code)]
    pub fn ewm_one_perspective(half: &[i16], out: &mut [u8]) {
        // SAFETY: this module is compiled only into a build that enables avx2 —
        // exactly what the callee's `#[target_feature]` names — and such a build
        // only runs on a host providing it.
        unsafe { crate::simd::avx2_post_ft::ewm_one_perspective(half, out) }
    }

    /// Pairwise element-wise multiply for one perspective of the threat shape, whose
    /// accumulator is at the scale the file holds: clamp to 127, multiply, shift by 7.
    #[cfg(feature = "sfnn_threat")]
    #[inline]
    pub fn ewm_one_perspective_file_scale(half: &[i16], out: &mut [u8]) {
        // SAFETY: see `ewm_one_perspective`.
        unsafe { crate::simd::avx2_post_ft::ewm_one_perspective_file_scale(half, out) }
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
            crate::simd::avx2_post_ft::ewm_one_perspective_file_scale_with_nnz_ptr(
                half, out, nnz_out, base_chunk,
            )
        }
    }

    /// Rijin's element-wise multiply: one perspective with its threat rows added on.
    #[cfg(feature = "sfnn_txd")]
    #[inline]
    pub fn ewm_one_perspective_txd(half: &[i16], weights: &[i8], rows: &[u32], out: &mut [u8]) {
        // SAFETY: see `ewm_one_perspective`.
        unsafe { crate::simd::avx2_post_ft::ewm_one_perspective_txd(half, weights, rows, out) }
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
            crate::simd::avx2_post_ft::ewm_one_perspective_txd_with_nnz_ptr(
                half, weights, rows, out, nnz_out, base_chunk,
            )
        }
    }

    /// Clipped ReLU.
    #[inline]
    pub fn clipped_relu(input: &[i32], output: &mut [u8]) {
        // SAFETY: see `ewm_one_perspective`.
        unsafe { crate::simd::avx2_post_ft::clipped_relu(input, output) }
    }

    /// Squared clipped ReLU.
    #[inline]
    #[allow(dead_code)]
    pub fn sqr_clipped_relu(input: &[i32], output: &mut [u8]) {
        // SAFETY: see `ewm_one_perspective`.
        unsafe { crate::simd::avx2_post_ft::sqr_clipped_relu(input, output) }
    }

    /// Fused squared + linear clipped ReLU for SFNN `fc_0 -> fc_1`.
    #[inline]
    #[allow(dead_code)]
    pub fn sqr_and_clipped_relu_into(fc_0_out: &[i32], fc_1_in: &mut [u8], hidden1: usize) {
        // SAFETY: see `ewm_one_perspective`.
        unsafe { crate::simd::avx2_post_ft::sqr_and_clipped_relu_into(fc_0_out, fc_1_in, hidden1) }
    }
}

/// The WebAssembly SIMD128 arm.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub mod post_ft_kernel {
    #[allow(unused_imports)]
    pub use crate::simd::scalar_post_ft::affine;
    #[allow(unused_imports)]
    pub use crate::simd::wasm_post_ft::{
        affine_u7, affine_u7_sparse, affine_u7_sparse_with_nnz, affine_u7_wide, clip_i16_to_u7,
        clip_i16_to_u7_with_nnz_ptr, clipped_relu, ewm_one_perspective,
        ewm_one_perspective_with_nnz_ptr, sqr_and_clipped_relu_into, sqr_clipped_relu,
    };
    #[cfg(feature = "sfnn_threat")]
    pub use crate::simd::wasm_post_ft::{
        ewm_one_perspective_file_scale, ewm_one_perspective_file_scale_with_nnz_ptr,
    };
    #[cfg(feature = "sfnn_txd")]
    pub use crate::simd::wasm_post_ft::{
        ewm_one_perspective_txd, ewm_one_perspective_txd_with_nnz_ptr,
    };
}

/// The portable arm: neither AVX-512, AVX2, nor WASM SIMD128.
#[cfg(not(any(
    all(
        target_arch = "x86_64",
        any(
            all(target_feature = "avx512f", target_feature = "avx512bw"),
            target_feature = "avx2"
        )
    ),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
pub mod post_ft_kernel {
    #[cfg(feature = "sfnn_threat")]
    pub use crate::simd::scalar_post_ft::ewm_one_perspective_file_scale;
    #[cfg(feature = "sfnn_txd")]
    pub use crate::simd::scalar_post_ft::ewm_one_perspective_txd;
    #[allow(unused_imports)]
    pub use crate::simd::scalar_post_ft::{
        affine, affine_u7, affine_u7_wide, clipped_relu, ewm_one_perspective, sqr_clipped_relu,
    };
}
