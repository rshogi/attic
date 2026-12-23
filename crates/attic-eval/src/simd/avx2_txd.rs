#[allow(unused_imports)]
use super::*;

/// Pre-permute every 32-byte chunk of `threat_weights` by `(0, 2, 1, 3)` in
/// 8-byte lanes once at load time so [`ewm_one_perspective_txd`] feeds
/// `_mm256_unpacklo_epi8` / `_mm256_unpackhi_epi8` directly without any
/// per-load `vpermq` at runtime (matching Rijin's `threat8c_` `NNUE_THREAT_PAIR8`).
#[cfg(feature = "sfnn_txd")]
pub fn permute_threat_weights_avx2(weights: &mut [i8]) {
    debug_assert_eq!(weights.len() % 32, 0);
    for chunk in weights.as_chunks_mut::<32>().0 {
        let (lo, hi) = chunk.split_at_mut(16);
        lo[8..16].swap_with_slice(&mut hi[0..8]);
    }
}

/// [`ewm_one_perspective`] for Rijin's shape, with the threat rows fused in:
/// processes one 32-output-byte chunk at a time (`s0a, s0b, s1a, s1b` = 4 YMM
/// accumulators, zero spills on 16-register AVX2), loading pre-permuted
/// `weights` ([`permute_threat_weights_avx2`]) so `maddubs` against ones
/// sums two rows per iteration with zero runtime `vpermq`.
///
/// # Safety
/// The running CPU must support `avx2`, and `weights` must have been
/// pre-permuted with [`permute_threat_weights_avx2`].
#[cfg(feature = "sfnn_txd")]
#[target_feature(enable = "avx2")]
pub unsafe fn ewm_one_perspective_txd(half: &[i16], weights: &[i8], rows: &[u32], out: &mut [u8]) {
    use crate::threat_txd::{HALF_WIDTH, THREAT_WIDTH};
    const THREAT_CHUNKS: usize = HALF_WIDTH / (I16_LANES * 2);
    debug_assert_eq!(half.len(), HIDDEN_SIZE);
    debug_assert_eq!(out.len(), EWM_HALF);
    debug_assert!(
        rows.iter()
            .all(|&r| (r as usize) < weights.len() / THREAT_WIDTH)
    );

    let w = weights.as_ptr();
    let hp = half.as_ptr();
    let op = out.as_mut_ptr();
    let zero = _mm256_setzero_si256();
    let cap = _mm256_set1_epi16(EWM_CLAMP_I16);
    let ones = _mm256_set1_epi8(1);
    let n = rows.len();
    let chunks = EWM_HALF / (I16_LANES * 2);

    // SAFETY: `half.len() == HIDDEN_SIZE == 2 * EWM_HALF`, `out.len() == EWM_HALF`,
    // and every `r in rows` satisfies `r < weights.len() / THREAT_WIDTH`.
    unsafe {
        for chunk in 0..chunks {
            let off = chunk * (I16_LANES * 2);
            let mut a0 = _mm256_loadu_si256(hp.add(off).cast::<__m256i>());
            let mut b0 = _mm256_loadu_si256(hp.add(off + I16_LANES).cast::<__m256i>());
            let mut a1 = _mm256_loadu_si256(hp.add(off + EWM_HALF).cast::<__m256i>());
            let mut b1 = _mm256_loadu_si256(hp.add(off + EWM_HALF + I16_LANES).cast::<__m256i>());

            if chunk < THREAT_CHUNKS && n > 0 {
                let mut s0a = zero;
                let mut s0b = zero;
                let mut s1a = zero;
                let mut s1b = zero;
                let byte_off = chunk * 32;
                let mut k = 0usize;
                while k + 1 < n {
                    let ra = w.add(*rows.get_unchecked(k) as usize * THREAT_WIDTH + byte_off);
                    let rb = w.add(*rows.get_unchecked(k + 1) as usize * THREAT_WIDTH + byte_off);
                    let a0v = _mm256_loadu_si256(ra.cast::<__m256i>());
                    let b0v = _mm256_loadu_si256(rb.cast::<__m256i>());
                    s0a = _mm256_add_epi16(
                        s0a,
                        _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(a0v, b0v)),
                    );
                    s0b = _mm256_add_epi16(
                        s0b,
                        _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(a0v, b0v)),
                    );
                    let a1v = _mm256_loadu_si256(ra.add(HALF_WIDTH).cast::<__m256i>());
                    let b1v = _mm256_loadu_si256(rb.add(HALF_WIDTH).cast::<__m256i>());
                    s1a = _mm256_add_epi16(
                        s1a,
                        _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(a1v, b1v)),
                    );
                    s1b = _mm256_add_epi16(
                        s1b,
                        _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(a1v, b1v)),
                    );
                    k += 2;
                }
                if k < n {
                    let ra = w.add(*rows.get_unchecked(k) as usize * THREAT_WIDTH + byte_off);
                    let a0v = _mm256_loadu_si256(ra.cast::<__m256i>());
                    s0a = _mm256_add_epi16(
                        s0a,
                        _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(a0v, zero)),
                    );
                    s0b = _mm256_add_epi16(
                        s0b,
                        _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(a0v, zero)),
                    );
                    let a1v = _mm256_loadu_si256(ra.add(HALF_WIDTH).cast::<__m256i>());
                    s1a = _mm256_add_epi16(
                        s1a,
                        _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(a1v, zero)),
                    );
                    s1b = _mm256_add_epi16(
                        s1b,
                        _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(a1v, zero)),
                    );
                }
                a0 = _mm256_add_epi16(a0, _mm256_slli_epi16::<1>(s0a));
                b0 = _mm256_add_epi16(b0, _mm256_slli_epi16::<1>(s0b));
                a1 = _mm256_add_epi16(a1, _mm256_slli_epi16::<1>(s1a));
                b1 = _mm256_add_epi16(b1, _mm256_slli_epi16::<1>(s1b));
            }

            let sum0a = _mm256_max_epi16(_mm256_min_epi16(a0, cap), zero);
            let sum1a = _mm256_max_epi16(_mm256_min_epi16(a1, cap), zero);
            let p0 = _mm256_mulhi_epi16(_mm256_slli_epi16::<EWM_PRESHIFT>(sum0a), sum1a);

            let sum0b = _mm256_max_epi16(_mm256_min_epi16(b0, cap), zero);
            let sum1b = _mm256_max_epi16(_mm256_min_epi16(b1, cap), zero);
            let p1 = _mm256_mulhi_epi16(_mm256_slli_epi16::<EWM_PRESHIFT>(sum0b), sum1b);

            let bytes = fix_pack_lanes(_mm256_packus_epi16(p0, p1));
            _mm256_storeu_si256(op.add(off).cast::<__m256i>(), bytes);
        }
    }
}

/// Fused [`ewm_one_perspective_txd`] + branchless 8-chunk NNZ scan writing
/// directly to an uninitialized `out` buffer and `nnz_out` buffer (with +8 slack).
///
/// # Safety
/// The running CPU must support `avx2`, `weights` must have been pre-permuted
/// with [`permute_threat_weights_avx2`], `out` must be valid for `EWM_HALF`
/// bytes, and `nnz_out` must have at least `EWM_HALF / 4 + 8` `u16` slots.
#[cfg(feature = "sfnn_txd")]
#[target_feature(enable = "avx2")]
pub unsafe fn ewm_one_perspective_txd_with_nnz_ptr(
    half: &[i16],
    weights: &[i8],
    rows: &[u32],
    out: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    use crate::threat_txd::{HALF_WIDTH, THREAT_WIDTH};
    const THREAT_CHUNKS: usize = HALF_WIDTH / (I16_LANES * 2);
    debug_assert_eq!(half.len(), HIDDEN_SIZE);
    debug_assert!(
        rows.iter()
            .all(|&r| (r as usize) < weights.len() / THREAT_WIDTH)
    );

    let w = weights.as_ptr();
    let hp = half.as_ptr();
    let zero = _mm256_setzero_si256();
    let cap = _mm256_set1_epi16(EWM_CLAMP_I16);
    let ones = _mm256_set1_epi8(1);
    let n = rows.len();
    let chunks = EWM_HALF / (I16_LANES * 2);
    let mut count = 0usize;
    let mut base_vec = _mm_set1_epi16(base_chunk as i16);
    let eight_vec = _mm_set1_epi16(8);

    // SAFETY: `half.len() == HIDDEN_SIZE == 2 * EWM_HALF`, every `r in rows`
    // satisfies `r < weights.len() / THREAT_WIDTH`, `out` covers `EWM_HALF`
    // bytes, and `nnz_out` has at least `EWM_HALF / 4 + 8` slots.
    unsafe {
        for chunk in 0..chunks {
            let off = chunk * (I16_LANES * 2);
            let mut a0 = _mm256_loadu_si256(hp.add(off).cast::<__m256i>());
            let mut b0 = _mm256_loadu_si256(hp.add(off + I16_LANES).cast::<__m256i>());
            let mut a1 = _mm256_loadu_si256(hp.add(off + EWM_HALF).cast::<__m256i>());
            let mut b1 = _mm256_loadu_si256(hp.add(off + EWM_HALF + I16_LANES).cast::<__m256i>());

            if chunk < THREAT_CHUNKS && n > 0 {
                let mut s0a = zero;
                let mut s0b = zero;
                let mut s1a = zero;
                let mut s1b = zero;
                let byte_off = chunk * 32;
                let mut k = 0usize;
                while k + 1 < n {
                    let ra = w.add(*rows.get_unchecked(k) as usize * THREAT_WIDTH + byte_off);
                    let rb = w.add(*rows.get_unchecked(k + 1) as usize * THREAT_WIDTH + byte_off);
                    let a0v = _mm256_loadu_si256(ra.cast::<__m256i>());
                    let b0v = _mm256_loadu_si256(rb.cast::<__m256i>());
                    s0a = _mm256_add_epi16(
                        s0a,
                        _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(a0v, b0v)),
                    );
                    s0b = _mm256_add_epi16(
                        s0b,
                        _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(a0v, b0v)),
                    );
                    let a1v = _mm256_loadu_si256(ra.add(HALF_WIDTH).cast::<__m256i>());
                    let b1v = _mm256_loadu_si256(rb.add(HALF_WIDTH).cast::<__m256i>());
                    s1a = _mm256_add_epi16(
                        s1a,
                        _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(a1v, b1v)),
                    );
                    s1b = _mm256_add_epi16(
                        s1b,
                        _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(a1v, b1v)),
                    );
                    k += 2;
                }
                if k < n {
                    let ra = w.add(*rows.get_unchecked(k) as usize * THREAT_WIDTH + byte_off);
                    let a0v = _mm256_loadu_si256(ra.cast::<__m256i>());
                    s0a = _mm256_add_epi16(
                        s0a,
                        _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(a0v, zero)),
                    );
                    s0b = _mm256_add_epi16(
                        s0b,
                        _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(a0v, zero)),
                    );
                    let a1v = _mm256_loadu_si256(ra.add(HALF_WIDTH).cast::<__m256i>());
                    s1a = _mm256_add_epi16(
                        s1a,
                        _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(a1v, zero)),
                    );
                    s1b = _mm256_add_epi16(
                        s1b,
                        _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(a1v, zero)),
                    );
                }
                a0 = _mm256_add_epi16(a0, _mm256_slli_epi16::<1>(s0a));
                b0 = _mm256_add_epi16(b0, _mm256_slli_epi16::<1>(s0b));
                a1 = _mm256_add_epi16(a1, _mm256_slli_epi16::<1>(s1a));
                b1 = _mm256_add_epi16(b1, _mm256_slli_epi16::<1>(s1b));
            }

            let sum0a = _mm256_max_epi16(_mm256_min_epi16(a0, cap), zero);
            let sum1a = _mm256_max_epi16(_mm256_min_epi16(a1, cap), zero);
            let p0 = _mm256_mulhi_epi16(_mm256_slli_epi16::<EWM_PRESHIFT>(sum0a), sum1a);

            let sum0b = _mm256_max_epi16(_mm256_min_epi16(b0, cap), zero);
            let sum1b = _mm256_max_epi16(_mm256_min_epi16(b1, cap), zero);
            let p1 = _mm256_mulhi_epi16(_mm256_slli_epi16::<EWM_PRESHIFT>(sum0b), sum1b);

            let bytes = fix_pack_lanes(_mm256_packus_epi16(p0, p1));
            _mm256_storeu_si256(out.add(off).cast::<__m256i>(), bytes);
            let eq = _mm256_cmpeq_epi32(bytes, zero);
            let mask = (!_mm256_movemask_ps(_mm256_castsi256_ps(eq))) as usize & 0xFF;
            let lut = _mm_loadu_si128(NNZ_LUT.as_ptr().add(mask).cast::<__m128i>());
            _mm_storeu_si128(
                nnz_out.add(count).cast::<__m128i>(),
                _mm_add_epi16(lut, base_vec),
            );
            count += mask.count_ones() as usize;
            base_vec = _mm_add_epi16(base_vec, eight_vec);
        }
    }
    count
}
