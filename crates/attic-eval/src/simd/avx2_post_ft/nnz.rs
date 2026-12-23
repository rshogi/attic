//! Sparse-input affine transform that finds the non-zero chunks itself.

use super::*;

/// Sparse-input `fc_0` affine transform (`AffineTransformSparseInputExplicit`):
/// scans `input` as `u32` chunks with branchless SIMD `NNZ_LUT`, skips zero
/// 4-byte chunks after EWM / ClippedReLU, and accumulates into all
/// `output.len()` (`% 8 == 0`) lanes at once from column-major `weights_col`
/// (`[in_chunk_4][out_dim][4]`).
///
/// # Safety
/// The running CPU must support `avx2` (and `avxvnni` when compiled with
/// `target_feature = "avxvnni"`). `input.len()` must be a multiple of 32
/// (`<= 4096`), `output.len()` a multiple of 8 (`<= 64`), and
/// `weights_col.len() == input.len() * output.len()`.
#[inline]
#[target_feature(enable = "avx2")]
#[cfg_attr(target_feature = "avxvnni", target_feature(enable = "avxvnni"))]
pub unsafe fn affine_u7_sparse(
    output: &mut [i32],
    biases: &[i32],
    weights_col: &[i8],
    input: &[u8],
) {
    use std::mem::MaybeUninit;
    let in_dims = input.len();
    let out_dims = output.len();
    assert_eq!(biases.len(), out_dims);
    assert_eq!(in_dims % 32, 0);
    assert!(in_dims / 4 <= 1024);
    assert_eq!(out_dims % 8, 0);
    assert!(out_dims <= 64);
    assert_eq!(weights_col.len(), in_dims * out_dims);

    let num_chunks32 = in_dims / 32;

    // Branchless SIMD `find_nnz`: uninitialized buffer (+8 slack for 16-byte
    // `_mm_storeu_si128` tail overwrite) — zero branches, zero stack zeroing.
    let mut nnz = [MaybeUninit::<u16>::uninit(); 1032];
    let nnz_ptr = nnz.as_mut_ptr().cast::<u16>();
    let mut count = 0usize;
    let zero = _mm256_setzero_si256();
    let mut base_vec = _mm_setzero_si128();
    let eight_vec = _mm_set1_epi16(8);
    // SAFETY: `in_dims` is a multiple of 32 bytes, `count <= 1024`, and `nnz` has 1032 slots.
    unsafe {
        for g in 0..num_chunks32 {
            let v = _mm256_loadu_si256(input.as_ptr().add(g * 32).cast::<__m256i>());
            let eq = _mm256_cmpeq_epi32(v, zero);
            let mask = (!_mm256_movemask_ps(_mm256_castsi256_ps(eq))) as usize & 0xFF;
            let lut = _mm_loadu_si128(NNZ_LUT.as_ptr().add(mask).cast::<__m128i>());
            _mm_storeu_si128(
                nnz_ptr.add(count).cast::<__m128i>(),
                _mm_add_epi16(lut, base_vec),
            );
            count += mask.count_ones() as usize;
            base_vec = _mm_add_epi16(base_vec, eight_vec);
        }
        affine_u7_sparse_with_nnz(
            output,
            biases,
            weights_col,
            input,
            std::slice::from_raw_parts(nnz_ptr, count),
        );
    }
}
