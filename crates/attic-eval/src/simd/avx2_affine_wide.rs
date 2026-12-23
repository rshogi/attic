use super::avx2_affine::{assert_affine_shape, hsum_epi32};
#[allow(unused_imports)]
use super::*;

/// [`affine_u7`] for weights that passed
/// `scalar_post_ft::pair_sums_fit_i16`: 8 chunks of `maddubs` results are
/// added as `i16` before one widening `madd`, instead of widening each.
///
/// Per 4 rows and 8 chunks that is 32 `maddubs` + 32 `add_epi16` + 4 `madd` + 4
/// `add_epi32`, against `affine_u7`'s 32 + 32 + 32 -- about a quarter fewer
/// vector ops on the layer that dominates an evaluation (fc_0, 512 inputs).
///
/// ## Why it is still exact
///
/// `add_epi16` wraps, so the sum is right only if no lane leaves `i16`.
/// `pair_sums_fit_i16` proves that for every input in `0..=127` (it bounds the
/// positive and the negative weight mass of each row, lane and group), and the
/// caller must have run it on exactly these `weights`. Given that, every
/// `maddubs` pair sum, every partial `i16` sum and the group total equal the
/// true integers, so the result is the scalar one. If the check is skipped or
/// the weights changed, the memory accesses are unchanged but the numbers can
/// be wrong -- hence the `debug_assert!`.
///
/// # Safety
/// The running CPU must support `avx2`. `in_dims` must be a multiple of 32, and
/// every `input[..in_dims]` byte at most 127.
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn affine_u7_wide(
    output: &mut [i32],
    biases: &[i32],
    weights: &[i8],
    input: &[u8],
    in_dims: usize,
    padded_in: usize,
) {
    // Real asserts, not debug ones: the loads below go through raw pointers and
    // trust these lengths (and that the width is whole 32-byte chunks).
    assert_affine_shape(
        output.len(),
        biases.len(),
        weights.len(),
        input.len(),
        in_dims,
        padded_in,
    );
    assert!(
        in_dims.is_multiple_of(U8_LANES),
        "affine_u7_wide needs whole chunks"
    );
    // Value properties would cost a pass over the data, so they are checked in
    // debug builds only; `NetworkStack` proves the weights' once, at build.
    debug_assert!(
        input[..in_dims].iter().all(|&x| x <= 127),
        "affine_u7_wide needs 7-bit inputs: maddubs saturates above 127"
    );
    debug_assert!(
        scalar_post_ft::pair_sums_fit_i16(weights, output.len(), in_dims, padded_in),
        "affine_u7_wide called on weights whose i16 pair sums can overflow"
    );

    let chunks = in_dims / U8_LANES;
    let rows = output.len();
    let group = scalar_post_ft::U7_WIDE_GROUP_CHUNKS;
    let ones = _mm256_set1_epi16(1);
    let in_ptr = input.as_ptr();
    let w_ptr = weights.as_ptr();
    let b_ptr = biases.as_ptr();
    let out_ptr = output.as_mut_ptr();

    let mut j = 0;
    while j + 4 <= rows {
        // SAFETY: j + 4 <= rows and weights.len() == rows * padded_in (asserted).
        let (r0, r1, r2, r3) = unsafe {
            (
                w_ptr.add(j * padded_in),
                w_ptr.add((j + 1) * padded_in),
                w_ptr.add((j + 2) * padded_in),
                w_ptr.add((j + 3) * padded_in),
            )
        };
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
        let mut first = 0;
        while first < chunks {
            let last = (first + group).min(chunks);
            let mut s0 = _mm256_setzero_si256();
            let mut s1 = _mm256_setzero_si256();
            let mut s2 = _mm256_setzero_si256();
            let mut s3 = _mm256_setzero_si256();
            for c in first..last {
                let off = c * U8_LANES;
                // SAFETY: off + 32 <= in_dims <= padded_in (asserted), so each
                // 32-byte load is inside the input and inside its weight row.
                unsafe {
                    let x = _mm256_loadu_si256(in_ptr.add(off).cast::<__m256i>());
                    s0 = _mm256_add_epi16(
                        s0,
                        _mm256_maddubs_epi16(x, _mm256_loadu_si256(r0.add(off).cast::<__m256i>())),
                    );
                    s1 = _mm256_add_epi16(
                        s1,
                        _mm256_maddubs_epi16(x, _mm256_loadu_si256(r1.add(off).cast::<__m256i>())),
                    );
                    s2 = _mm256_add_epi16(
                        s2,
                        _mm256_maddubs_epi16(x, _mm256_loadu_si256(r2.add(off).cast::<__m256i>())),
                    );
                    s3 = _mm256_add_epi16(
                        s3,
                        _mm256_maddubs_epi16(x, _mm256_loadu_si256(r3.add(off).cast::<__m256i>())),
                    );
                }
            }
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(s0, ones));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(s1, ones));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(s2, ones));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(s3, ones));
            first = last;
        }
        // Same reduction as `affine_u7`: [sum0, sum1, sum2, sum3] + biases.
        let s01 = _mm256_hadd_epi32(a0, a1);
        let s23 = _mm256_hadd_epi32(a2, a3);
        let s = _mm256_hadd_epi32(s01, s23);
        let sums = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
        // SAFETY: j + 4 <= rows == biases.len() == output.len().
        unsafe {
            let bias = _mm_loadu_si128(b_ptr.add(j).cast::<__m128i>());
            _mm_storeu_si128(out_ptr.add(j).cast::<__m128i>(), _mm_add_epi32(sums, bias));
        }
        j += 4;
    }

    while j < rows {
        // SAFETY: j < rows and weights.len() == rows * padded_in.
        let r = unsafe { w_ptr.add(j * padded_in) };
        let mut acc = _mm256_setzero_si256();
        let mut first = 0;
        while first < chunks {
            let last = (first + group).min(chunks);
            let mut s = _mm256_setzero_si256();
            for c in first..last {
                let off = c * U8_LANES;
                // SAFETY: off + 32 <= in_dims <= padded_in.
                unsafe {
                    let x = _mm256_loadu_si256(in_ptr.add(off).cast::<__m256i>());
                    let w = _mm256_loadu_si256(r.add(off).cast::<__m256i>());
                    s = _mm256_add_epi16(s, _mm256_maddubs_epi16(x, w));
                }
            }
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(s, ones));
            first = last;
        }
        // SAFETY: guarded by this function's own target_feature.
        let sum = unsafe { hsum_epi32(acc) };
        // SAFETY: j < rows == biases.len() == output.len().
        unsafe { *out_ptr.add(j) = (*b_ptr.add(j)).wrapping_add(sum) };
        j += 1;
    }
}
