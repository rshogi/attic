//! Dense affine transform on AVX-VNNI's `vpdpbusd`.

use super::*;

/// Reduce four 8-lane `i32` accumulators to `[sum(a0), sum(a1), sum(a2),
/// sum(a3)]`. `hadd` works per 128-bit lane, so the low and high halves of the
/// final vector each hold the four partials for the same four accumulators.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn reduce4_epi32(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> __m128i {
    let s01 = _mm256_hadd_epi32(a0, a1);
    let s23 = _mm256_hadd_epi32(a2, a3);
    let s = _mm256_hadd_epi32(s01, s23);
    _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s))
}

/// The dot products of `R` consecutive weight rows with `input`, as `R`
/// 8-lane `i32` accumulators (each lane a partial sum of 4-byte groups).
///
/// `vpdpbusd` multiplies unsigned input bytes by signed weight bytes, adds the
/// four products of each 32-bit lane and accumulates into `i32`, **without the
/// `i16` saturation `maddubs` has**: one instruction replaces `maddubs` +
/// `madd` + `add`. Its accumulate wraps modulo 2^32 like the scalar loop's
/// `wrapping_add`, so the sum is the same for any input byte, 0..=255.
///
/// # Safety
/// The CPU must support `avx2` and `avxvnni`. Every row pointer must be valid
/// for `chunks * 32` bytes, and `input` likewise.
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn vnni_rows<const R: usize>(
    rows: [*const i8; R],
    input: *const u8,
    chunks: usize,
) -> [__m256i; R] {
    let mut acc = [_mm256_setzero_si256(); R];
    for c in 0..chunks {
        let off = c * U8_LANES;
        // SAFETY: off + 32 <= chunks * 32, in range for the input and each row.
        unsafe {
            let x = _mm256_loadu_si256(input.add(off).cast::<__m256i>());
            for r in 0..R {
                let w = _mm256_loadu_si256(rows[r].add(off).cast::<__m256i>());
                acc[r] = _mm256_dpbusd_avx_epi32(acc[r], x, w);
            }
        }
    }
    acc
}

/// [`affine_u7`] with AVX-VNNI: the same row-major layout, the same result,
/// and no 7-bit restriction (the products never saturate), but `vpdpbusd` does
/// in one instruction what `maddubs` + `madd` + `add` do in three.
///
/// Eight output rows are taken together, which gives the `vpdpbusd` chains
/// enough independent accumulators to cover its latency; a trailing 4 and then
/// single rows follow. An `in_dims` that is not a multiple of 32 falls back to
/// the scalar kernel.
///
/// # Safety
/// The running CPU must support `avx2` and `avxvnni`.
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn affine_u7_vnni(
    output: &mut [i32],
    biases: &[i32],
    weights: &[i8],
    input: &[u8],
    in_dims: usize,
    padded_in: usize,
) {
    // A real assert: the loads below trust these lengths.
    assert_affine_shape(
        output.len(),
        biases.len(),
        weights.len(),
        input.len(),
        in_dims,
        padded_in,
    );

    if !in_dims.is_multiple_of(U8_LANES) {
        scalar_post_ft::affine(output, biases, weights, input, in_dims, padded_in);
        return;
    }

    let chunks = in_dims / U8_LANES;
    let rows = output.len();
    let in_ptr = input.as_ptr();
    let w_ptr = weights.as_ptr();
    let b_ptr = biases.as_ptr();
    let out_ptr = output.as_mut_ptr();

    let mut j = 0;
    while j + 8 <= rows {
        // SAFETY: j + 8 <= rows and weights.len() == rows * padded_in.
        let acc = unsafe {
            vnni_rows::<8>(
                std::array::from_fn(|k| w_ptr.add((j + k) * padded_in)),
                in_ptr,
                chunks,
            )
        };
        // SAFETY: guarded by this function's own target_feature.
        let (lo, hi) = unsafe {
            (
                reduce4_epi32(acc[0], acc[1], acc[2], acc[3]),
                reduce4_epi32(acc[4], acc[5], acc[6], acc[7]),
            )
        };
        // SAFETY: j + 8 <= rows == biases.len() == output.len().
        unsafe {
            let (b_lo, b_hi) = (
                _mm_loadu_si128(b_ptr.add(j).cast::<__m128i>()),
                _mm_loadu_si128(b_ptr.add(j + 4).cast::<__m128i>()),
            );
            _mm_storeu_si128(out_ptr.add(j).cast::<__m128i>(), _mm_add_epi32(lo, b_lo));
            _mm_storeu_si128(
                out_ptr.add(j + 4).cast::<__m128i>(),
                _mm_add_epi32(hi, b_hi),
            );
        }
        j += 8;
    }
    if j + 4 <= rows {
        // SAFETY: j + 4 <= rows and weights.len() == rows * padded_in.
        let acc = unsafe {
            vnni_rows::<4>(
                std::array::from_fn(|k| w_ptr.add((j + k) * padded_in)),
                in_ptr,
                chunks,
            )
        };
        // SAFETY: guarded by this function's own target_feature.
        let sums = unsafe { reduce4_epi32(acc[0], acc[1], acc[2], acc[3]) };
        // SAFETY: j + 4 <= rows == biases.len() == output.len().
        unsafe {
            let bias = _mm_loadu_si128(b_ptr.add(j).cast::<__m128i>());
            _mm_storeu_si128(out_ptr.add(j).cast::<__m128i>(), _mm_add_epi32(sums, bias));
        }
        j += 4;
    }
    while j < rows {
        // SAFETY: j < rows and weights.len() == rows * padded_in.
        let acc = unsafe { vnni_rows::<1>([w_ptr.add(j * padded_in)], in_ptr, chunks) };
        // SAFETY: guarded by this function's own target_feature; j < rows.
        unsafe {
            let sum = hsum_epi32(acc[0]);
            *out_ptr.add(j) = (*b_ptr.add(j)).wrapping_add(sum);
        }
        j += 1;
    }
}
