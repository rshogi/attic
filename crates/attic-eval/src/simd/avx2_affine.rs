#[allow(unused_imports)]
use super::*;

/// The one release-mode check the pointer loads in the affine kernels rely on:
/// every slice is as long as the shape says. One `assert!` over a combined
/// condition, so the hot path has a single not-taken branch and a single cold
/// panic site; `checked_mul` also rules out an `output.len() * padded_in` that
/// wraps around to a matching `weights.len()`.
#[inline]
pub(super) fn assert_affine_shape(
    output_len: usize,
    biases_len: usize,
    weights_len: usize,
    input_len: usize,
    in_dims: usize,
    padded_in: usize,
) {
    assert!(
        output_len == biases_len
            && in_dims <= padded_in
            && input_len >= in_dims
            && output_len.checked_mul(padded_in) == Some(weights_len),
        "affine kernel: slice lengths do not match the layer shape"
    );
}

/// Horizontal sum of the eight `i32` lanes of `v` (wrapping, like every other
/// `i32` add in this file).
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn hsum_epi32(v: __m256i) -> i32 {
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let s = _mm_hadd_epi32(s, s);
    let s = _mm_hadd_epi32(s, s);
    _mm_cvtsi128_si32(s)
}

/// Integer affine transform for **7-bit inputs**: the same function as
/// [`crate::simd::scalar_post_ft::affine`], restricted to `input[i] <= 127`.
///
/// `output[j] = biases[j] + sum_i weights[j][i] * input[i]` with `i32`
/// wrapping, weights row-major `[output][padded_in]`.
///
/// ## Why the restriction
///
/// `_mm256_maddubs_epi16` multiplies unsigned bytes by signed bytes and adds
/// adjacent pairs **with signed 16-bit saturation**. With `input <= 127` and
/// `weight >= -128`, a pair is at worst `2 * 127 * -128 = -32512` and at best
/// `2 * 127 * 127 = 32258`, both inside `i16`, so nothing saturates and the
/// result is the exact pair sum the scalar loop computes. A byte above 127
/// (the SFNN chains feed `u8` up to 255) could saturate, which is why the
/// general `affine` does not use this kernel. The KP/HalfKP chain feeds
/// `clamp(0, 127)` bytes into every layer, which is the case this serves.
///
/// Each pair sum is widened to `i32` with `madd_epi16(_, 1)` before it is
/// accumulated, so the running sum never lives in `i16`. `i32` addition is
/// associative modulo 2^32, so reordering the sum into per-lane partials
/// leaves the bits unchanged.
///
/// Four output rows are processed together so each 32-byte input chunk is
/// loaded once for four weight rows. A trailing `output.len() % 4` rows go one
/// at a time. An `in_dims` that is not a multiple of 32 falls back to the
/// scalar kernel (no current shape has one).
///
/// # Safety
/// The running CPU must support `avx2`. Every `input[..in_dims]` byte must be
/// at most 127 (checked by `debug_assert!`); a larger byte may saturate inside
/// `maddubs` and change the result, though it cannot read out of bounds: the
/// slice lengths are asserted on every call.
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn affine_u7(
    output: &mut [i32],
    biases: &[i32],
    weights: &[i8],
    input: &[u8],
    in_dims: usize,
    padded_in: usize,
) {
    // A real assert, not a debug one: the loads below go through raw pointers
    // and trust these lengths.
    assert_affine_shape(
        output.len(),
        biases.len(),
        weights.len(),
        input.len(),
        in_dims,
        padded_in,
    );
    // The 7-bit bound is a value property, not a length: it would cost a pass
    // over the input, so it stays a debug-only check.
    debug_assert!(
        input[..in_dims].iter().all(|&x| x <= 127),
        "affine_u7 needs 7-bit inputs: maddubs saturates above 127"
    );

    let rows = output.len();
    let in_ptr = input.as_ptr();
    let w_ptr = weights.as_ptr();
    let b_ptr = biases.as_ptr();
    let out_ptr = output.as_mut_ptr();

    // Fast path for `in_dims == 16` (`fc_1` in halfkp768 / ka2048 / ka4096):
    // hoist the single 16-byte input vector once outside the output-row loop
    // instead of multiplying 16 zero-padding bytes per row.
    if in_dims == 16 {
        let ones128 = _mm_set1_epi16(1);
        // SAFETY: `in_dims == 16 <= input.len()`, `weights.len() == rows * padded_in`,
        // `16 <= padded_in`, and `biases.len() == output.len() == rows`.
        unsafe {
            let x = _mm_loadu_si128(in_ptr.cast::<__m128i>());
            let mut j = 0;
            while j + 4 <= rows {
                let r0 = w_ptr.add(j * padded_in);
                let r1 = r0.add(padded_in);
                let r2 = r1.add(padded_in);
                let r3 = r2.add(padded_in);

                let a0 = _mm_madd_epi16(_mm_maddubs_epi16(x, _mm_loadu_si128(r0.cast())), ones128);
                let a1 = _mm_madd_epi16(_mm_maddubs_epi16(x, _mm_loadu_si128(r1.cast())), ones128);
                let a2 = _mm_madd_epi16(_mm_maddubs_epi16(x, _mm_loadu_si128(r2.cast())), ones128);
                let a3 = _mm_madd_epi16(_mm_maddubs_epi16(x, _mm_loadu_si128(r3.cast())), ones128);

                let sums = _mm_hadd_epi32(_mm_hadd_epi32(a0, a1), _mm_hadd_epi32(a2, a3));
                let bias = _mm_loadu_si128(b_ptr.add(j).cast::<__m128i>());
                _mm_storeu_si128(out_ptr.add(j).cast::<__m128i>(), _mm_add_epi32(sums, bias));
                j += 4;
            }
            while j < rows {
                let r = w_ptr.add(j * padded_in);
                let a = _mm_madd_epi16(_mm_maddubs_epi16(x, _mm_loadu_si128(r.cast())), ones128);
                let s2 = _mm_hadd_epi32(a, a);
                let s1 = _mm_hadd_epi32(s2, s2);
                *out_ptr.add(j) = (*b_ptr.add(j)).wrapping_add(_mm_cvtsi128_si32(s1));
                j += 1;
            }
        }
        return;
    }

    if !in_dims.is_multiple_of(U8_LANES) {
        scalar_post_ft::affine(output, biases, weights, input, in_dims, padded_in);
        return;
    }

    let chunks = in_dims / U8_LANES;
    let ones = _mm256_set1_epi16(1);

    // Fast path for `in_dims == 32` (`fc_1` in 30/32-input shapes, `fc_2` in 32-wide shapes):
    // hoist the single 32-byte input load once outside the 4-row loop.
    if chunks == 1 {
        // SAFETY: `in_dims == 32 <= input.len()`, `weights.len() == rows * padded_in`,
        // `32 <= padded_in`, and `biases.len() == output.len() == rows`.
        unsafe {
            let x = _mm256_loadu_si256(in_ptr.cast::<__m256i>());
            let mut j = 0;
            while j + 4 <= rows {
                let r0 = w_ptr.add(j * padded_in);
                let r1 = r0.add(padded_in);
                let r2 = r1.add(padded_in);
                let r3 = r2.add(padded_in);

                let a0 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_loadu_si256(r0.cast())), ones);
                let a1 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_loadu_si256(r1.cast())), ones);
                let a2 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_loadu_si256(r2.cast())), ones);
                let a3 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_loadu_si256(r3.cast())), ones);

                let s01 = _mm256_hadd_epi32(a0, a1);
                let s23 = _mm256_hadd_epi32(a2, a3);
                let s = _mm256_hadd_epi32(s01, s23);
                let sums =
                    _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
                let bias = _mm_loadu_si128(b_ptr.add(j).cast::<__m128i>());
                _mm_storeu_si128(out_ptr.add(j).cast::<__m128i>(), _mm_add_epi32(sums, bias));
                j += 4;
            }
            while j < rows {
                let r = w_ptr.add(j * padded_in);
                let acc =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_loadu_si256(r.cast())), ones);
                let sum = hsum_epi32(acc);
                *out_ptr.add(j) = (*b_ptr.add(j)).wrapping_add(sum);
                j += 1;
            }
        }
        return;
    }

    let mut j = 0;
    while j + 4 <= rows {
        // SAFETY: j + 4 <= rows and weights.len() == rows * padded_in, so the
        // four row bases are in range.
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
        for c in 0..chunks {
            let off = c * U8_LANES;
            // SAFETY: off + 32 <= in_dims <= padded_in, so each 32-byte load
            // is inside the input and inside its weight row.
            unsafe {
                let x = _mm256_loadu_si256(in_ptr.add(off).cast::<__m256i>());
                let w0 = _mm256_loadu_si256(r0.add(off).cast::<__m256i>());
                let w1 = _mm256_loadu_si256(r1.add(off).cast::<__m256i>());
                let w2 = _mm256_loadu_si256(r2.add(off).cast::<__m256i>());
                let w3 = _mm256_loadu_si256(r3.add(off).cast::<__m256i>());
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), ones));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), ones));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w2), ones));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w3), ones));
            }
        }
        // Reduce four 8-lane accumulators to [sum0, sum1, sum2, sum3]:
        // `hadd` works per 128-bit lane, so the low and high halves of the
        // final vector each hold the four partials for the same four rows.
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
        for c in 0..chunks {
            let off = c * U8_LANES;
            // SAFETY: off + 32 <= in_dims <= padded_in.
            unsafe {
                let x = _mm256_loadu_si256(in_ptr.add(off).cast::<__m256i>());
                let w = _mm256_loadu_si256(r.add(off).cast::<__m256i>());
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), ones));
            }
        }
        // SAFETY: guarded by this function's own target_feature.
        let sum = unsafe { hsum_epi32(acc) };
        // SAFETY: j < rows == biases.len() == output.len().
        unsafe { *out_ptr.add(j) = (*b_ptr.add(j)).wrapping_add(sum) };
        j += 1;
    }
}
