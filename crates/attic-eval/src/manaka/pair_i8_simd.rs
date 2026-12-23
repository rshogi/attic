#[allow(unused_imports)]
use super::*;

#[cfg(any(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use super::super::pair::row_offsets;
use super::super::pair_table::{ROW, SCALED_ROW};
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
use super::{GROUPS, LANES};
use crate::tokens::FeatureIndex;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[target_feature(enable = "simd128")]
pub(in crate::manaka) unsafe fn cube_totals_wasm(
    q: &[u8],
    scale: &[f32; ROW],
    token: FeatureIndex,
    others: &[FeatureIndex],
) -> [f32; ROW] {
    use std::arch::wasm32::*;

    const GROUPS_WASM: usize = ROW / 4;
    assert_eq!(q.len(), PAIR_ROWS * ROW);
    let base = q.as_ptr();
    let offsets = row_offsets(token, others, ROW);
    let row = |at: usize| -> *const u8 {
        // SAFETY: `offsets[at] + ROW <= PAIR_ROWS * ROW == q.len()`.
        unsafe { base.add(offsets[at] as usize) }
    };
    let add_pass = |start: usize| -> [v128; GROUPS_WASM] {
        let mut totals = [f32x4_splat(0.0); GROUPS_WASM];
        let mut at = start;
        while at < others.len() {
            let r = row(at);
            for g in (0..GROUPS_WASM).step_by(4) {
                // SAFETY: `(g + 4) * 4 <= ROW`.
                let b16 = unsafe { v128_load(r.add(g * 4).cast()) };
                let i16_lo = i16x8_extend_low_i8x16(b16);
                let i16_hi = i16x8_extend_high_i8x16(b16);
                let vecs = [
                    f32x4_convert_i32x4(i32x4_extend_low_i16x8(i16_lo)),
                    f32x4_convert_i32x4(i32x4_extend_high_i16x8(i16_lo)),
                    f32x4_convert_i32x4(i32x4_extend_low_i16x8(i16_hi)),
                    f32x4_convert_i32x4(i32x4_extend_high_i16x8(i16_hi)),
                ];
                for k in 0..4 {
                    let lv = vecs[k];
                    let cube = f32x4_mul(f32x4_mul(lv, lv), lv);
                    totals[g + k] = f32x4_add(totals[g + k], cube);
                }
            }
            at += 2;
        }
        totals
    };
    let mut out = [0.0f32; ROW];
    let even = add_pass(0);
    for (chunk, e) in out.as_chunks_mut::<4>().0.iter_mut().zip(even) {
        // SAFETY: `chunk` is 4 `f32`s long.
        unsafe { v128_store(chunk.as_mut_ptr().cast(), e) };
    }
    if others.len() > 1 {
        let odd = add_pass(1);
        for ((chunk, o), sc) in out
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(odd)
            .zip(scale.as_chunks::<4>().0)
        {
            // SAFETY: `sc` and `chunk` are 4 `f32`s long.
            unsafe {
                let e = v128_load(chunk.as_ptr().cast());
                let s = v128_load(sc.as_ptr().cast());
                v128_store(chunk.as_mut_ptr().cast(), f32x4_mul(f32x4_add(e, o), s));
            }
        }
    } else {
        for (chunk, sc) in out
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(scale.as_chunks::<4>().0)
        {
            // SAFETY: `sc` and `chunk` are 4 `f32`s long.
            unsafe {
                let e = v128_load(chunk.as_ptr().cast());
                let s = v128_load(sc.as_ptr().cast());
                v128_store(chunk.as_mut_ptr().cast(), f32x4_mul(e, s));
            }
        }
    }
    out
}

/// [`scaled_totals_scalar`] with eight channels of a total in one register.
///
/// # Safety
/// The running CPU must support AVX2 and FMA. The `cfg` that compiles this in names
/// both, and the build is for the host CPU, so it does.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
#[target_feature(enable = "avx2,fma")]
pub(in crate::manaka) unsafe fn scaled_totals_avx2(
    q: &[u8],
    token: FeatureIndex,
    others: &[FeatureIndex],
) -> [f32; ROW] {
    use std::arch::x86_64::*;

    assert_eq!(q.len(), PAIR_ROWS * SCALED_ROW);
    let base = q.as_ptr();
    let offsets = row_offsets(token, others, SCALED_ROW);
    let row = |at: usize| -> *const u8 {
        // SAFETY: the row starts `pair_row · SCALED_ROW` in, and the whole row is in
        // the table (asserted above).
        unsafe { base.add(offsets[at] as usize) }
    };
    let mut even = [_mm256_setzero_ps(); GROUPS];
    let mut odd = [_mm256_setzero_ps(); GROUPS];
    let add_row = |totals: &mut [__m256; GROUPS], row: *const u8| {
        // SAFETY: the two scales are the last eight bytes of the row; the reads are
        // unaligned.
        let (black, white) = unsafe {
            (
                _mm256_set1_ps(row.add(ROW).cast::<f32>().read_unaligned()),
                _mm256_set1_ps(row.add(ROW + 4).cast::<f32>().read_unaligned()),
            )
        };
        // The black frame's groups come first, then the white frame's.
        let (low, high) = totals.split_at_mut(PAIR / LANES);
        for (group, total) in low.iter_mut().enumerate() {
            // SAFETY: `group · 8 + 8 <= ROW`, inside the row; the load is unaligned.
            let eight = unsafe { _mm_loadl_epi64(row.add(group * LANES).cast()) };
            let level = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(eight));
            *total = _mm256_fmadd_ps(level, black, *total);
        }
        for (group, total) in high.iter_mut().enumerate() {
            // SAFETY: as above, the group being `PAIR / 8` further on.
            let eight = unsafe { _mm_loadl_epi64(row.add((PAIR / LANES + group) * LANES).cast()) };
            let level = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(eight));
            *total = _mm256_fmadd_ps(level, white, *total);
        }
    };
    let mut at = 0;
    while at + 2 <= others.len() {
        add_row(&mut even, row(at));
        add_row(&mut odd, row(at + 1));
        at += 2;
    }
    if at < others.len() {
        add_row(&mut even, row(at));
    }
    let mut out = [0.0f32; ROW];
    for ((chunk, e), o) in out.as_chunks_mut::<LANES>().0.iter_mut().zip(even).zip(odd) {
        // SAFETY: `chunk` is eight `f32`s long; the store is unaligned.
        unsafe { _mm256_storeu_ps(chunk.as_mut_ptr(), _mm256_add_ps(e, o)) };
    }
    out
}
