//! AVX2 post-feature-transformer element-wise kernels.
//!
//! The 256-bit counterparts of [`crate::simd::avx512_post_ft`]'s element-wise
//! stages. Unlike the feature-transformer kernels ([`crate::simd::avx2`]),
//! these are not a mechanical halving, because AVX-512's narrowing converts
//! (`cvtepi16_epi8` and friends) have no AVX2 equivalent.
//!
//! ## The pack/permute idiom
//!
//! `_mm256_packus_epi16(a, b)` packs **within each 128-bit lane**, so the result
//! reads `[a_lo, b_lo, a_hi, b_hi]` in 64-bit groups — not the straight
//! concatenation `cvtepi16_epi8` produces. Every use here follows the pack with
//! `_mm256_permute4x64_epi64::<0b11_01_10_00>()`, which reorders those groups to
//! `[a_lo, a_hi, b_lo, b_hi]`. Forgetting it yields plausible-but-wrong bytes
//! that no coarse test would catch, which is why the parity tests below compare
//! against the scalar baseline element by element.
//!
//! ## Why saturation is safe here
//!
//! `packus` saturates to `[0, 255]` where `cvtepi16_epi8` truncates. They agree
//! only while the values already fit. They do: `ewm_one_perspective`'s product
//! is `(sum0 * sum1) >> 9` with both inputs clamped to `EWM_CLAMP = 254`, so its
//! maximum is `(254 * 254) >> 9 = 126`, and the clipped-ReLU stages clamp to
//! `[0, 127]` before packing.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::simd::scalar_post_ft;
use crate::types::HIDDEN_SIZE;

mod affine;
mod affine_wide;
mod nnz;
mod sparse;
#[cfg(test)]
mod tests;
mod vnni;

// Which kernels have a caller depends on the target features and the shape, as with the
// `dead_code` allowance on this module.
#[allow(unused_imports)]
pub use affine::affine_u7;
#[allow(unused_imports)]
pub use affine_wide::affine_u7_wide;
#[allow(unused_imports)]
pub use nnz::affine_u7_sparse;
#[allow(unused_imports)]
pub use sparse::affine_u7_sparse_with_nnz;
#[allow(unused_imports)]
pub use vnni::affine_u7_vnni;

const I16_LANES: usize = 16;
const EWM_HALF: usize = HIDDEN_SIZE / 2;
const EWM_CLAMP_I16: i16 = 127 * 2;
// Same mulhi trick as the AVX-512 path: mulhi(sum0 << 7, sum1) == (sum0 * sum1) >> 9.
const EWM_PRESHIFT: i32 = 7;
const WEIGHT_SCALE_BITS: u32 = 6;
const SQR_SHIFT: i32 = 19;
const SQR_MAX_ABS: i32 = 8192;

/// Reorder `packus`/`packs` output from lane-local `[a_lo, b_lo, a_hi, b_hi]`
/// into the straight `[a_lo, a_hi, b_lo, b_hi]` a narrowing convert would give.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn fix_pack_lanes(packed: __m256i) -> __m256i {
    _mm256_permute4x64_epi64::<0b11_01_10_00>(packed)
}

/// Pairwise element-wise multiply for one perspective.
///
/// Lane `j` pairs with lane `j + HIDDEN_SIZE/2`; both are clamped to
/// `[0, EWM_CLAMP]`, multiplied, and shifted right by 9. Reads `HIDDEN_SIZE`
/// `i16` from `half`, writes `HIDDEN_SIZE / 2` `u8` to `out`.
///
/// # Safety
/// The running CPU must support `avx2`. `half` must be readable for
/// `HIDDEN_SIZE` `i16` and `out` writable for `EWM_HALF` bytes.
#[target_feature(enable = "avx2")]
pub unsafe fn ewm_one_perspective_ptr(half: *const i16, out: *mut u8) {
    let zero = _mm256_setzero_si256();
    let cap = _mm256_set1_epi16(EWM_CLAMP_I16);

    // Two 16-lane halves per iteration so one `packus` fills a whole 32-byte
    // store, matching the AVX-512 kernel's store granularity.
    let chunks = EWM_HALF / (I16_LANES * 2);
    for chunk in 0..chunks {
        let off = chunk * I16_LANES * 2;

        let mut packed = [zero; 2];
        for (i, slot) in packed.iter_mut().enumerate() {
            let at = off + i * I16_LANES;
            // SAFETY: at + I16_LANES <= EWM_HALF, and the second load is
            // EWM_HALF further into a buffer of 2 * EWM_HALF i16.
            let (in0, in1) = unsafe {
                (
                    _mm256_loadu_si256(half.add(at).cast::<__m256i>()),
                    _mm256_loadu_si256(half.add(at + EWM_HALF).cast::<__m256i>()),
                )
            };
            let sum0 = _mm256_max_epi16(_mm256_min_epi16(in0, cap), zero);
            let sum1 = _mm256_max_epi16(_mm256_min_epi16(in1, cap), zero);
            let shifted = _mm256_slli_epi16::<EWM_PRESHIFT>(sum0);
            *slot = _mm256_mulhi_epi16(shifted, sum1);
        }

        // SAFETY: guarded by this function's own target_feature.
        let bytes = unsafe { fix_pack_lanes(_mm256_packus_epi16(packed[0], packed[1])) };
        // SAFETY: off + 32 <= EWM_HALF keeps the 32-byte store in range.
        unsafe { _mm256_storeu_si256(out.add(off).cast::<__m256i>(), bytes) };
    }
}

/// Pairwise element-wise multiply for one perspective fused with branchless
/// SIMD `find_nnz` (emitting non-zero 4-byte chunk indices offset by
/// `base_chunk` into `nnz_out`).
///
/// # Safety
/// The running CPU must support `avx2`. `half` must be readable for
/// `HIDDEN_SIZE` `i16`, `out` writable for `EWM_HALF` bytes, and `nnz_out`
/// writable for at least `EWM_HALF / 4 + 8` `u16` elements.
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn ewm_one_perspective_with_nnz_ptr(
    half: *const i16,
    out: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    let zero = _mm256_setzero_si256();
    let cap = _mm256_set1_epi16(EWM_CLAMP_I16);
    let mut base_vec = _mm_set1_epi16(base_chunk as i16);
    let eight_vec = _mm_set1_epi16(8);
    let mut count = 0usize;

    let chunks = EWM_HALF / (I16_LANES * 2);
    for chunk in 0..chunks {
        let off = chunk * I16_LANES * 2;

        let mut packed = [zero; 2];
        for (i, slot) in packed.iter_mut().enumerate() {
            let at = off + i * I16_LANES;
            // SAFETY: at + I16_LANES <= EWM_HALF, and the second load is
            // EWM_HALF further into a buffer of 2 * EWM_HALF i16.
            let (in0, in1) = unsafe {
                (
                    _mm256_loadu_si256(half.add(at).cast::<__m256i>()),
                    _mm256_loadu_si256(half.add(at + EWM_HALF).cast::<__m256i>()),
                )
            };
            let sum0 = _mm256_max_epi16(_mm256_min_epi16(in0, cap), zero);
            let sum1 = _mm256_max_epi16(_mm256_min_epi16(in1, cap), zero);
            let shifted = _mm256_slli_epi16::<EWM_PRESHIFT>(sum0);
            *slot = _mm256_mulhi_epi16(shifted, sum1);
        }

        // SAFETY: guarded by this function's own target_feature.
        let bytes = unsafe { fix_pack_lanes(_mm256_packus_epi16(packed[0], packed[1])) };
        // SAFETY: off + 32 <= EWM_HALF keeps the 32-byte store in range, and
        // `nnz_out` has at least `EWM_HALF / 4 + 8` slots.
        unsafe {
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

/// Clamp `HIDDEN_SIZE` signed `i16` accumulator lanes to `[0, 127]` `u8` for
/// standard NNUE (`kp*` / `halfkp*`).
///
/// `_mm256_packs_epi16` saturates `i16` to signed `i8` (`[-128, 127]`), and
/// `_mm256_max_epi8(..., 0)` clamps negatives to `0`, yielding bit-identical
/// results to `sum.clamp(0, 127) as u8` for every `i16`.
///
/// # Safety
/// The running CPU must support `avx2`. `half` must be readable for
/// `HIDDEN_SIZE` `i16` and `out` writable for `HIDDEN_SIZE` bytes.
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn clip_i16_to_u7_ptr(half: *const i16, out: *mut u8) {
    let zero = _mm256_setzero_si256();
    let chunks = HIDDEN_SIZE / 32;
    for chunk in 0..chunks {
        let off = chunk * 32;
        // SAFETY: off + 32 <= HIDDEN_SIZE (all standard shapes have HIDDEN_SIZE % 32 == 0).
        unsafe {
            let a = _mm256_loadu_si256(half.add(off).cast::<__m256i>());
            let b = _mm256_loadu_si256(half.add(off + 16).cast::<__m256i>());
            let packed = _mm256_max_epi8(_mm256_packs_epi16(a, b), zero);
            let bytes = fix_pack_lanes(packed);
            _mm256_storeu_si256(out.add(off).cast::<__m256i>(), bytes);
        }
    }
}

/// [`clip_i16_to_u7_ptr`] over slices.
///
/// # Safety
/// The running CPU must support `avx2`.
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn clip_i16_to_u7(half: &[i16], out: &mut [u8]) {
    assert_eq!(half.len(), HIDDEN_SIZE);
    assert_eq!(out.len(), HIDDEN_SIZE);
    // SAFETY: slice lengths just checked; target_feature guarded by self.
    unsafe { clip_i16_to_u7_ptr(half.as_ptr(), out.as_mut_ptr()) };
}

/// [`clip_i16_to_u7_ptr`] fused with branchless SIMD `find_nnz`.
///
/// # Safety
/// The running CPU must support `avx2`. `half` must be readable for
/// `HIDDEN_SIZE` `i16`, `out` writable for `HIDDEN_SIZE` bytes, and `nnz_out`
/// writable for at least `HIDDEN_SIZE / 4 + 8` `u16` elements.
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn clip_i16_to_u7_with_nnz_ptr(
    half: *const i16,
    out: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    let zero = _mm256_setzero_si256();
    let mut base_vec = _mm_set1_epi16(base_chunk as i16);
    let eight_vec = _mm_set1_epi16(8);
    let mut count = 0usize;

    let chunks = HIDDEN_SIZE / 32;
    for chunk in 0..chunks {
        let off = chunk * 32;
        // SAFETY: off + 32 <= HIDDEN_SIZE and `nnz_out` has +8 slack.
        unsafe {
            let a = _mm256_loadu_si256(half.add(off).cast::<__m256i>());
            let b = _mm256_loadu_si256(half.add(off + 16).cast::<__m256i>());
            let packed = _mm256_max_epi8(_mm256_packs_epi16(a, b), zero);
            let bytes = fix_pack_lanes(packed);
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

/// [`ewm_one_perspective_ptr`] over slices.
///
/// # Safety
/// The running CPU must support `avx2`.
#[target_feature(enable = "avx2")]
pub unsafe fn ewm_one_perspective(half: &[i16], out: &mut [u8]) {
    debug_assert_eq!(half.len(), HIDDEN_SIZE);
    debug_assert_eq!(out.len(), EWM_HALF);
    // SAFETY: lengths checked above; caller guarantees avx2.
    unsafe { ewm_one_perspective_ptr(half.as_ptr(), out.as_mut_ptr()) }
}

/// [`ewm_one_perspective_ptr`] for an accumulator at the scale the file holds: both lanes
/// clamped to `[0, 127]`, and `(a * b) >> 7` taken as `mulhi(a << 8, b << 1)`. The largest
/// operands are `127 << 8 = 32512` and `127 << 1 = 254`, both positive in `i16`, and the
/// largest product `127 * 127 >> 7 = 126` fits a byte, so `packus` does not saturate.
///
/// # Safety
/// The running CPU must support `avx2`. `half` must be readable for `HIDDEN_SIZE` `i16` and
/// `out` writable for `EWM_HALF` bytes.
#[cfg(feature = "sfnn_threat")]
#[target_feature(enable = "avx2")]
pub unsafe fn ewm_one_perspective_file_scale_ptr(half: *const i16, out: *mut u8) {
    let zero = _mm256_setzero_si256();
    let cap = _mm256_set1_epi16(127);

    let chunks = EWM_HALF / (I16_LANES * 2);
    for chunk in 0..chunks {
        let off = chunk * I16_LANES * 2;

        let mut packed = [zero; 2];
        for (i, slot) in packed.iter_mut().enumerate() {
            let at = off + i * I16_LANES;
            // SAFETY: at + I16_LANES <= EWM_HALF, and the second load is EWM_HALF further
            // into a buffer of 2 * EWM_HALF i16.
            let (in0, in1) = unsafe {
                (
                    _mm256_loadu_si256(half.add(at).cast::<__m256i>()),
                    _mm256_loadu_si256(half.add(at + EWM_HALF).cast::<__m256i>()),
                )
            };
            let sum0 = _mm256_max_epi16(_mm256_min_epi16(in0, cap), zero);
            let sum1 = _mm256_max_epi16(_mm256_min_epi16(in1, cap), zero);
            *slot = _mm256_mulhi_epi16(_mm256_slli_epi16::<8>(sum0), _mm256_slli_epi16::<1>(sum1));
        }

        // SAFETY: guarded by this function's own target_feature.
        let bytes = unsafe { fix_pack_lanes(_mm256_packus_epi16(packed[0], packed[1])) };
        // SAFETY: off + 32 <= EWM_HALF keeps the 32-byte store in range.
        unsafe { _mm256_storeu_si256(out.add(off).cast::<__m256i>(), bytes) };
    }
}

/// [`ewm_one_perspective_file_scale_ptr`] over slices.
///
/// # Safety
/// The running CPU must support `avx2`.
#[cfg(feature = "sfnn_threat")]
#[target_feature(enable = "avx2")]
pub unsafe fn ewm_one_perspective_file_scale(half: &[i16], out: &mut [u8]) {
    assert_eq!(half.len(), HIDDEN_SIZE);
    assert_eq!(out.len(), EWM_HALF);
    // SAFETY: lengths checked above; caller guarantees avx2.
    unsafe { ewm_one_perspective_file_scale_ptr(half.as_ptr(), out.as_mut_ptr()) }
}

/// [`ewm_one_perspective_file_scale_ptr`] fused with branchless SIMD `find_nnz`
/// over 4-byte chunks of `out`.
///
/// # Safety
/// The running CPU must support `avx2`. `half` must be readable for
/// `HIDDEN_SIZE` `i16`, `out` writable for `EWM_HALF` bytes, and `nnz_out`
/// writable for at least `EWM_HALF / 4 + 8` `u16` elements.
#[cfg(feature = "sfnn_threat")]
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn ewm_one_perspective_file_scale_with_nnz_ptr(
    half: *const i16,
    out: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    let zero = _mm256_setzero_si256();
    let cap = _mm256_set1_epi16(127);
    let mut base_vec = _mm_set1_epi16(base_chunk as i16);
    let eight_vec = _mm_set1_epi16(8);
    let mut count = 0usize;

    let chunks = EWM_HALF / (I16_LANES * 2);
    for chunk in 0..chunks {
        let off = chunk * I16_LANES * 2;

        let mut packed = [zero; 2];
        for (i, slot) in packed.iter_mut().enumerate() {
            let at = off + i * I16_LANES;
            // SAFETY: at + I16_LANES <= EWM_HALF, and the second load is
            // EWM_HALF further into a buffer of 2 * EWM_HALF i16.
            let (in0, in1) = unsafe {
                (
                    _mm256_loadu_si256(half.add(at).cast::<__m256i>()),
                    _mm256_loadu_si256(half.add(at + EWM_HALF).cast::<__m256i>()),
                )
            };
            let sum0 = _mm256_max_epi16(_mm256_min_epi16(in0, cap), zero);
            let sum1 = _mm256_max_epi16(_mm256_min_epi16(in1, cap), zero);
            *slot = _mm256_mulhi_epi16(_mm256_slli_epi16::<8>(sum0), _mm256_slli_epi16::<1>(sum1));
        }

        // SAFETY: guarded by this function's own target_feature.
        let bytes = unsafe { fix_pack_lanes(_mm256_packus_epi16(packed[0], packed[1])) };
        // SAFETY: off + 32 <= EWM_HALF keeps the 32-byte store in range, and
        // `nnz_out` has at least `EWM_HALF / 4 + 8` slots.
        unsafe {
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

/// `output = clamp(input >> WEIGHT_SCALE_BITS, 0, 127)`.
///
/// Processes 32 `i32` per iteration (a full 32-byte store), then 16, so the
/// two-stage narrowing (`i32` -> `i16` -> `u8`) never wastes a register half.
/// A tail shorter than 16 falls back to scalar,
/// which every current caller avoids — `fc_0`'s output is 16 wide and `fc_1`'s
/// is 32 or 64 — but the tail keeps this correct for any length.
///
/// # Safety
/// The running CPU must support `avx2`. `input` and `output` must be the same
/// length.
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn clipped_relu(input: &[i32], output: &mut [u8]) {
    debug_assert_eq!(input.len(), output.len());
    let lanes = 16;
    let in_ptr = input.as_ptr();
    let out_ptr = output.as_mut_ptr();
    let zero = _mm256_setzero_si256();
    let cap = _mm256_set1_epi32(127);

    // 32 lanes per step: shift, narrow `i32` -> `i16` -> `i8` with saturation,
    // and raise the floor to zero. The two saturating narrowings are monotone
    // and clip to `[-32768, 32767]` and then `[-128, 127]`, so with the floor
    // applied the result equals `clamp(0, 127)` for every `i32`. Each pack is
    // lane-local and leaves the dwords as `[a0..4, b0..4, c0..4, d0..4,
    // a4..8, b4..8, c4..8, d4..8]`; `permutevar8x32` puts them back in
    // `a, b, c, d` order.
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let mut done = 0;
    while done + 2 * lanes <= input.len() {
        // SAFETY: done + 32 <= input.len() == output.len() for the four loads
        // and the store.
        let (a, b, c, d) = unsafe {
            (
                _mm256_loadu_si256(in_ptr.add(done).cast::<__m256i>()),
                _mm256_loadu_si256(in_ptr.add(done + 8).cast::<__m256i>()),
                _mm256_loadu_si256(in_ptr.add(done + 16).cast::<__m256i>()),
                _mm256_loadu_si256(in_ptr.add(done + 24).cast::<__m256i>()),
            )
        };
        let a = _mm256_srai_epi32::<{ WEIGHT_SCALE_BITS as i32 }>(a);
        let b = _mm256_srai_epi32::<{ WEIGHT_SCALE_BITS as i32 }>(b);
        let c = _mm256_srai_epi32::<{ WEIGHT_SCALE_BITS as i32 }>(c);
        let d = _mm256_srai_epi32::<{ WEIGHT_SCALE_BITS as i32 }>(d);
        let bytes = _mm256_max_epi8(
            _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d)),
            zero,
        );
        let bytes = _mm256_permutevar8x32_epi32(bytes, order);
        // SAFETY: done + 32 <= output.len().
        unsafe { _mm256_storeu_si256(out_ptr.add(done).cast::<__m256i>(), bytes) };
        done += 2 * lanes;
    }

    // Then 16 lanes at a time, then the scalar tail.
    let chunks = input.len() / lanes;
    for k in done / lanes..chunks {
        let off = k * lanes;
        // SAFETY: chunks*16 <= input.len(); both 8-lane loads stay in range.
        let (a, b) = unsafe {
            (
                _mm256_loadu_si256(in_ptr.add(off).cast::<__m256i>()),
                _mm256_loadu_si256(in_ptr.add(off + 8).cast::<__m256i>()),
            )
        };
        let ca = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<{ WEIGHT_SCALE_BITS as i32 }>(a), zero),
            cap,
        );
        let cb = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<{ WEIGHT_SCALE_BITS as i32 }>(b), zero),
            cap,
        );

        // i32 -> i16, then i16 -> u8. Each pack is lane-local, so each needs its
        // own reorder; values are already in [0, 127] so neither saturates.
        // SAFETY: guarded by this function's own target_feature.
        let words = unsafe { fix_pack_lanes(_mm256_packs_epi32(ca, cb)) };
        // SAFETY: same.
        let bytes = unsafe { fix_pack_lanes(_mm256_packus_epi16(words, words)) };
        // The useful half is the low 128 bits: `packus` duplicated the input.
        let low = _mm256_castsi256_si128(bytes);
        // SAFETY: off + 16 <= input.len() == output.len().
        unsafe { _mm_storeu_si128(out_ptr.add(off).cast::<__m128i>(), low) };
    }

    for i in chunks * lanes..input.len() {
        output[i] = (input[i] >> WEIGHT_SCALE_BITS).clamp(0, 127) as u8;
    }
}

/// Compute `(min(|v|, 8192)^2) >> 19` for 8 `i32` lanes.
///
/// For `|v| >= 8192`, `(8192^2) >> 19 = 128`, which saturates to `127` on signed
/// `i16 -> i8` packing (`_mm256_packs_epi16`). Using unsigned `min_epu32` also
/// handles `i32::MIN` cleanly (`abs_epi32(i32::MIN) == 0x8000_0000 > 8192`).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sqr_shift_epi32(v: __m256i, max_abs: __m256i) -> __m256i {
    let abs_x = _mm256_min_epu32(_mm256_abs_epi32(v), max_abs);
    _mm256_srli_epi32::<SQR_SHIFT>(_mm256_mullo_epi32(abs_x, abs_x))
}

/// Squared clipped ReLU: `((x as i64)^2 >> 19).clamp(0, 127) as u8`.
///
/// # Safety
/// The running CPU must support `avx2`. `input` and `output` must have the same
/// length.
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn sqr_clipped_relu(input: &[i32], output: &mut [u8]) {
    debug_assert_eq!(input.len(), output.len());
    let in_ptr = input.as_ptr();
    let out_ptr = output.as_mut_ptr();
    let max_abs = _mm256_set1_epi32(SQR_MAX_ABS);
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    let mut done = 0;
    while done + 32 <= input.len() {
        // SAFETY: done + 32 <= input.len() == output.len().
        let (a, b, c, d) = unsafe {
            (
                _mm256_loadu_si256(in_ptr.add(done).cast::<__m256i>()),
                _mm256_loadu_si256(in_ptr.add(done + 8).cast::<__m256i>()),
                _mm256_loadu_si256(in_ptr.add(done + 16).cast::<__m256i>()),
                _mm256_loadu_si256(in_ptr.add(done + 24).cast::<__m256i>()),
            )
        };
        // SAFETY: guarded by this function's own target_feature.
        let (sa, sb, sc, sd) = unsafe {
            (
                sqr_shift_epi32(a, max_abs),
                sqr_shift_epi32(b, max_abs),
                sqr_shift_epi32(c, max_abs),
                sqr_shift_epi32(d, max_abs),
            )
        };
        // Values are in [0, 128]; signed packs_epi16 saturates 128 -> 127.
        let bytes = _mm256_packs_epi16(_mm256_packs_epi32(sa, sb), _mm256_packs_epi32(sc, sd));
        let bytes = _mm256_permutevar8x32_epi32(bytes, order);
        // SAFETY: done + 32 <= output.len().
        unsafe { _mm256_storeu_si256(out_ptr.add(done).cast::<__m256i>(), bytes) };
        done += 32;
    }

    while done + 16 <= input.len() {
        // SAFETY: done + 16 <= input.len() == output.len().
        let (a, b) = unsafe {
            (
                _mm256_loadu_si256(in_ptr.add(done).cast::<__m256i>()),
                _mm256_loadu_si256(in_ptr.add(done + 8).cast::<__m256i>()),
            )
        };
        // SAFETY: guarded by this function's own target_feature.
        let (sa, sb) = unsafe { (sqr_shift_epi32(a, max_abs), sqr_shift_epi32(b, max_abs)) };
        let w = _mm256_packs_epi32(sa, sb);
        let bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(w, w), order);
        let low = _mm256_castsi256_si128(bytes);
        // SAFETY: done + 16 <= output.len().
        unsafe { _mm_storeu_si128(out_ptr.add(done).cast::<__m128i>(), low) };
        done += 16;
    }

    if done + 8 <= input.len() {
        // SAFETY: done + 8 <= input.len() == output.len().
        let a = unsafe { _mm256_loadu_si256(in_ptr.add(done).cast::<__m256i>()) };
        // SAFETY: guarded by this function's own target_feature.
        let sa = unsafe { sqr_shift_epi32(a, max_abs) };
        let w = _mm256_packs_epi32(sa, sa);
        let bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(w, w), order);
        let low = _mm256_castsi256_si128(bytes);
        // SAFETY: done + 8 <= output.len().
        unsafe { _mm_storel_epi64(out_ptr.add(done).cast::<__m128i>(), low) };
        done += 8;
    }

    for i in done..input.len() {
        let sq = (input[i] as i64) * (input[i] as i64);
        output[i] = (sq >> SQR_SHIFT).clamp(0, 127) as u8;
    }
}

/// Fused SFNN `fc_0` activation: writes `sqr_clipped_relu(fc_0_out[..hidden1])`
/// into `fc_1_in[..hidden1]`, `clipped_relu(fc_0_out[..hidden1])` into
/// `fc_1_in[hidden1..2 * hidden1]`, and zeros `fc_1_in[2 * hidden1..]`.
///
/// Specialises the two SFNN widths (`hidden1 == 15` with `fc_0_out.len() >= 16`
/// and `hidden1 == 8` with `fc_0_out.len() >= 8`, both into 32-byte `fc_1_in`),
/// avoiding the scalar tail loops and intermediate copies.
///
/// # Safety
/// The running CPU must support `avx2`. `fc_0_out.len() >= hidden1` and
/// `fc_1_in.len() >= 2 * hidden1`.
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn sqr_and_clipped_relu_into(fc_0_out: &[i32], fc_1_in: &mut [u8], hidden1: usize) {
    debug_assert!(fc_0_out.len() >= hidden1);
    debug_assert!(fc_1_in.len() >= 2 * hidden1);

    let in_ptr = fc_0_out.as_ptr();
    let out_ptr = fc_1_in.as_mut_ptr();
    let zero = _mm256_setzero_si256();
    let max_abs = _mm256_set1_epi32(SQR_MAX_ABS);
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    if hidden1 == 15 && fc_0_out.len() >= 16 && fc_1_in.len() == 32 {
        // SAFETY: fc_0_out.len() >= 16, fc_1_in.len() == 32.
        unsafe {
            let v0 = _mm256_loadu_si256(in_ptr.cast::<__m256i>());
            let v1 = _mm256_loadu_si256(in_ptr.add(8).cast::<__m256i>());
            let s0 = sqr_shift_epi32(v0, max_abs);
            let s1 = sqr_shift_epi32(v1, max_abs);
            let c0 = _mm256_srai_epi32::<{ WEIGHT_SCALE_BITS as i32 }>(v0);
            let c1 = _mm256_srai_epi32::<{ WEIGHT_SCALE_BITS as i32 }>(v1);

            let bytes = _mm256_max_epi8(
                _mm256_packs_epi16(_mm256_packs_epi32(s0, s1), _mm256_packs_epi32(c0, c1)),
                zero,
            );
            let ordered = _mm256_permutevar8x32_epi32(bytes, order);
            let sqr_16 = _mm256_castsi256_si128(ordered);
            let clip_16 = _mm256_extracti128_si256::<1>(ordered);
            let mask_15 = _mm_setr_epi8(
                -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0,
            );
            // Assemble all 32 bytes in one register so the immediately following
            // 32-byte `fc_1` load gets clean store-to-load forwarding (or stays
            // in a YMM register across inlining):
            //   lo_16 = [sqr[0..15], clip[0]]
            //   hi_16 = [clip[1..15], 0, 0]
            let clip_15_zero = _mm_and_si128(clip_16, mask_15);
            let lo_16 = _mm_or_si128(
                _mm_and_si128(sqr_16, mask_15),
                _mm_slli_si128::<15>(clip_16),
            );
            let hi_16 = _mm_srli_si128::<1>(clip_15_zero);
            let full_32 = _mm256_set_m128i(hi_16, lo_16);
            _mm256_storeu_si256(out_ptr.cast::<__m256i>(), full_32);
        }
        return;
    }

    if hidden1 == 8 && fc_0_out.len() >= 8 && fc_1_in.len() == 32 {
        // SAFETY: fc_0_out.len() >= 8, fc_1_in.len() == 32.
        unsafe {
            let v0 = _mm256_loadu_si256(in_ptr.cast::<__m256i>());
            let s0 = sqr_shift_epi32(v0, max_abs);
            let c0 = _mm256_srai_epi32::<{ WEIGHT_SCALE_BITS as i32 }>(v0);

            let sc = _mm256_packs_epi32(s0, c0);
            let bytes = _mm256_max_epi8(_mm256_packs_epi16(sc, zero), zero);
            let ordered = _mm256_permutevar8x32_epi32(bytes, order);
            _mm256_storeu_si256(out_ptr.cast::<__m256i>(), ordered);
        }
        return;
    }

    // SAFETY: guarded by this function's own target_feature; slice lengths checked above.
    unsafe {
        sqr_clipped_relu(&fc_0_out[..hidden1], &mut fc_1_in[..hidden1]);
        clipped_relu(&fc_0_out[..hidden1], &mut fc_1_in[hidden1..2 * hidden1]);
    }
    fc_1_in[2 * hidden1..].fill(0);
}

/// Byte lanes in a 256-bit register.
const U8_LANES: usize = 32;

/// The one release-mode check the pointer loads in the affine kernels rely on:
/// every slice is as long as the shape says. One `assert!` over a combined
/// condition, so the hot path has a single not-taken branch and a single cold
/// panic site; `checked_mul` also rules out an `output.len() * padded_in` that
/// wraps around to a matching `weights.len()`.
#[inline]
fn assert_affine_shape(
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
unsafe fn hsum_epi32(v: __m256i) -> i32 {
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let s = _mm_hadd_epi32(s, s);
    let s = _mm_hadd_epi32(s, s);
    _mm_cvtsi128_si32(s)
}

/// Compile-time lookup table mapping an 8-bit non-zero chunk mask to the
/// packed list of set bit positions (`0..8`), used for branchless SIMD
/// `find_nnz` (matching Stockfish / YaneuraOu `lookup_indices`).
const NNZ_LUT: [[u16; 8]; 256] = {
    let mut lut = [[0u16; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut idx = 0usize;
        let mut bit = 0u16;
        while bit < 8 {
            if (mask & (1usize << bit)) != 0 {
                lut[mask][idx] = bit;
                idx += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    lut
};
