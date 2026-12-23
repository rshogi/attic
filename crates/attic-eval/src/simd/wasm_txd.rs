use super::wasm_sparse::emit_nnz_4;
#[allow(unused_imports)]
use super::*;

/// Rijin's element-wise multiply: add threat rows onto `half`, then run SIMD EWM.
/// Rijin's element-wise multiply with threat rows fused in via SIMD128
/// (no intermediate `HIDDEN_SIZE` copy).
#[cfg(feature = "sfnn_txd")]
#[inline]
pub fn ewm_one_perspective_txd(half: &[i16], weights: &[i8], rows: &[u32], out: &mut [u8]) {
    use crate::threat_txd::{HALF_WIDTH, THREAT_WIDTH};
    const HALF: usize = HIDDEN_SIZE / 2;
    const { assert!(HALF.is_multiple_of(16) && HALF_WIDTH.is_multiple_of(16)) };
    const THREAT_CHUNKS: usize = HALF_WIDTH / 16;
    debug_assert_eq!(half.len(), HIDDEN_SIZE);
    debug_assert_eq!(out.len(), HALF);
    debug_assert!(
        rows.iter()
            .all(|&r| (r as usize) < weights.len() / THREAT_WIDTH)
    );

    let zero = i16x8_splat(0);
    let max_v = i16x8_splat(EWM_CLAMP);
    let hp = half.as_ptr();
    let wp = weights.as_ptr();
    let op = out.as_mut_ptr();
    let chunks = HALF / 16;
    unsafe {
        for chunk in 0..chunks {
            let off = chunk * 16;
            let mut a0 = v128_load(hp.add(off).cast::<v128>());
            let mut a1 = v128_load(hp.add(off + 8).cast::<v128>());
            let mut b0 = v128_load(hp.add(HALF + off).cast::<v128>());
            let mut b1 = v128_load(hp.add(HALF + off + 8).cast::<v128>());

            if chunk < THREAT_CHUNKS && !rows.is_empty() {
                let mut s0a = zero;
                let mut s0b = zero;
                let mut s1a = zero;
                let mut s1b = zero;
                for &r in rows {
                    let ra = wp.add(r as usize * THREAT_WIDTH + off);
                    let v0 = v128_load(ra.cast::<v128>());
                    s0a = i16x8_add(s0a, i16x8_extend_low_i8x16(v0));
                    s0b = i16x8_add(s0b, i16x8_extend_high_i8x16(v0));
                    let v1 = v128_load(ra.add(HALF_WIDTH).cast::<v128>());
                    s1a = i16x8_add(s1a, i16x8_extend_low_i8x16(v1));
                    s1b = i16x8_add(s1b, i16x8_extend_high_i8x16(v1));
                }
                a0 = i16x8_add(a0, i16x8_shl(s0a, 1));
                a1 = i16x8_add(a1, i16x8_shl(s0b, 1));
                b0 = i16x8_add(b0, i16x8_shl(s1a, 1));
                b1 = i16x8_add(b1, i16x8_shl(s1b, 1));
            }

            let c0a = i16x8_min(i16x8_max(a0, zero), max_v);
            let c0b = i16x8_min(i16x8_max(b0, zero), max_v);
            let q0 = i16x8_narrow_i32x4(
                u32x4_shr(i32x4_extmul_low_i16x8(c0a, c0b), EWM_SHIFT),
                u32x4_shr(i32x4_extmul_high_i16x8(c0a, c0b), EWM_SHIFT),
            );
            let c1a = i16x8_min(i16x8_max(a1, zero), max_v);
            let c1b = i16x8_min(i16x8_max(b1, zero), max_v);
            let q1 = i16x8_narrow_i32x4(
                u32x4_shr(i32x4_extmul_low_i16x8(c1a, c1b), EWM_SHIFT),
                u32x4_shr(i32x4_extmul_high_i16x8(c1a, c1b), EWM_SHIFT),
            );
            v128_store(op.add(off).cast::<v128>(), u8x16_narrow_i16x8(q0, q1));
        }
    }
}

/// Fused [`ewm_one_perspective_txd`] + branchless 4-chunk NNZ scan writing
/// directly to an uninitialized `out_ptr` and `nnz_out` (with +8 slack).
///
/// # Safety
/// `out_ptr` must be valid for `HIDDEN_SIZE / 2` bytes and `nnz_out` must have
/// at least `(HIDDEN_SIZE / 2) / 4 + 8` `u16` slots.
#[cfg(feature = "sfnn_txd")]
#[inline]
pub unsafe fn ewm_one_perspective_txd_with_nnz_ptr(
    half: &[i16],
    weights: &[i8],
    rows: &[u32],
    out_ptr: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    use crate::threat_txd::{HALF_WIDTH, THREAT_WIDTH};
    const HALF: usize = HIDDEN_SIZE / 2;
    const { assert!(HALF.is_multiple_of(16) && HALF_WIDTH.is_multiple_of(16)) };
    const THREAT_CHUNKS: usize = HALF_WIDTH / 16;
    debug_assert_eq!(half.len(), HIDDEN_SIZE);
    debug_assert!(
        rows.iter()
            .all(|&r| (r as usize) < weights.len() / THREAT_WIDTH)
    );

    let zero = i16x8_splat(0);
    let max_v = i16x8_splat(EWM_CLAMP);
    let step_v = i16x8_splat(4);
    let mut base_v = i16x8_splat(base_chunk as i16);
    let mut count = 0usize;
    let hp = half.as_ptr();
    let wp = weights.as_ptr();
    let chunks = HALF / 16;
    unsafe {
        for chunk in 0..chunks {
            let off = chunk * 16;
            let mut a0 = v128_load(hp.add(off).cast::<v128>());
            let mut a1 = v128_load(hp.add(off + 8).cast::<v128>());
            let mut b0 = v128_load(hp.add(HALF + off).cast::<v128>());
            let mut b1 = v128_load(hp.add(HALF + off + 8).cast::<v128>());

            if chunk < THREAT_CHUNKS && !rows.is_empty() {
                let mut s0a = zero;
                let mut s0b = zero;
                let mut s1a = zero;
                let mut s1b = zero;
                for &r in rows {
                    let ra = wp.add(r as usize * THREAT_WIDTH + off);
                    let v0 = v128_load(ra.cast::<v128>());
                    s0a = i16x8_add(s0a, i16x8_extend_low_i8x16(v0));
                    s0b = i16x8_add(s0b, i16x8_extend_high_i8x16(v0));
                    let v1 = v128_load(ra.add(HALF_WIDTH).cast::<v128>());
                    s1a = i16x8_add(s1a, i16x8_extend_low_i8x16(v1));
                    s1b = i16x8_add(s1b, i16x8_extend_high_i8x16(v1));
                }
                a0 = i16x8_add(a0, i16x8_shl(s0a, 1));
                a1 = i16x8_add(a1, i16x8_shl(s0b, 1));
                b0 = i16x8_add(b0, i16x8_shl(s1a, 1));
                b1 = i16x8_add(b1, i16x8_shl(s1b, 1));
            }

            let c0a = i16x8_min(i16x8_max(a0, zero), max_v);
            let c0b = i16x8_min(i16x8_max(b0, zero), max_v);
            let q0 = i16x8_narrow_i32x4(
                u32x4_shr(i32x4_extmul_low_i16x8(c0a, c0b), EWM_SHIFT),
                u32x4_shr(i32x4_extmul_high_i16x8(c0a, c0b), EWM_SHIFT),
            );
            let c1a = i16x8_min(i16x8_max(a1, zero), max_v);
            let c1b = i16x8_min(i16x8_max(b1, zero), max_v);
            let q1 = i16x8_narrow_i32x4(
                u32x4_shr(i32x4_extmul_low_i16x8(c1a, c1b), EWM_SHIFT),
                u32x4_shr(i32x4_extmul_high_i16x8(c1a, c1b), EWM_SHIFT),
            );
            let bytes = u8x16_narrow_i16x8(q0, q1);
            v128_store(out_ptr.add(off).cast::<v128>(), bytes);
            count += emit_nnz_4(bytes, zero, base_v, nnz_out.add(count));
            base_v = i16x8_add(base_v, step_v);
        }
    }
    count
}
