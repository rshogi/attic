#[allow(unused_imports)]
use super::*;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub(super) unsafe fn row_offsets_wasm(
    token: FeatureIndex,
    others: &[FeatureIndex],
    stride: u32,
) -> [u32; OFFSETS] {
    use std::arch::wasm32::*;

    let mut out = [0u32; OFFSETS];
    let this = u32x4_splat(token);
    let across = u32x4_splat((2 * TOKENS - 1) as u32);
    let one = u32x4_splat(1);
    let stride_v = u32x4_splat(stride);
    let mut at = 0;
    while at + 4 <= others.len() {
        // SAFETY: `at + 4 <= others.len() <= OFFSETS`.
        let other = unsafe { v128_load(others.as_ptr().add(at).cast()) };
        let lo = u32x4_min(this, other);
        let hi = u32x4_max(this, other);
        let triangle = u32x4_shr(i32x4_mul(lo, i32x4_sub(across, lo)), 1);
        let row = i32x4_add(triangle, i32x4_sub(i32x4_sub(hi, lo), one));
        // SAFETY: `at + 4 <= OFFSETS`.
        unsafe { v128_store(out.as_mut_ptr().add(at).cast(), i32x4_mul(row, stride_v)) };
        at += 4;
    }
    for i in at..others.len() {
        out[i] = (pair_row(token, others[i]) * stride as usize) as u32;
    }
    out
}

/// Convert four finite IEEE-754 `f16` lanes (in `u32x4`) to `f32x4` without
/// denormal `f32` arithmetic, bit-exact for all finite normals, subnormals, and
/// signed zeros.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[target_feature(enable = "simd128")]
fn f16x4_to_f32x4_wasm_exact(u: std::arch::wasm32::v128) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;

    let sign = u32x4_shl(v128_and(u, u32x4_splat(0x8000)), 16);
    let abs_h = v128_and(u, u32x4_splat(0x7FFF));
    let is_sub = u32x4_lt(abs_h, u32x4_splat(0x0400));
    let norm = i32x4_add(u32x4_shl(abs_h, 13), u32x4_splat(112 << 23));
    let magic = u32x4_splat(0x3F00_0000);
    let sub = f32x4_sub(v128_or(abs_h, magic), magic);
    v128_or(v128_bitselect(sub, norm, is_sub), sign)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
#[target_feature(enable = "simd128")]
pub(super) unsafe fn row_totals_wasm(
    table: &PairTable,
    token: FeatureIndex,
    others: &[FeatureIndex],
) -> [f32; ROW] {
    use std::arch::wasm32::*;

    const GROUPS: usize = ROW / 4;
    let halves = table.halves();
    assert_eq!(halves.len(), PAIR_ROWS * ROW);
    let base = halves.as_ptr();
    let offsets = row_offsets(token, others, ROW);
    let row = |at: usize| -> *const u16 {
        // SAFETY: `offsets[at] + ROW <= PAIR_ROWS * ROW == halves.len()`.
        unsafe { base.add(offsets[at] as usize) }
    };
    let mask_abs = u16x8_splat(0x7FFF);
    let thresh = u16x8_splat(0x0400);
    let mask_norm = u32x4_splat(0x8FFF_E000);
    let bias = u32x4_splat(112 << 23);
    let mut out = [0.0f32; ROW];
    let add_pass = |start: usize| -> [v128; GROUPS] {
        let mut totals = [f32x4_splat(0.0); GROUPS];
        let mut at = start;
        while at < others.len() {
            let r = row(at);
            // Check all `ROW` halves at once via unsigned minimum of `|h|`:
            // if every lane is normal (`|h| >= 0x0400`, >95% of rows), convert
            // with pure integer bit shifts/adds (zero denormal `f32` assists,
            // zero function calls).
            let mut min_abs = mask_abs;
            for g in (0..GROUPS).step_by(2) {
                // SAFETY: `(g + 2) * 4 <= ROW`.
                let eight = unsafe { v128_load(r.add(g * 4).cast()) };
                min_abs = u16x8_min(min_abs, v128_and(eight, mask_abs));
            }
            if !v128_any_true(u16x8_lt(min_abs, thresh)) {
                for g in (0..GROUPS).step_by(2) {
                    // SAFETY: `(g + 2) * 4 <= ROW`.
                    let eight = unsafe { v128_load(r.add(g * 4).cast()) };
                    let lo = i32x4_add(
                        v128_and(i32x4_shl(i32x4_extend_low_i16x8(eight), 13), mask_norm),
                        bias,
                    );
                    let hi = i32x4_add(
                        v128_and(i32x4_shl(i32x4_extend_high_i16x8(eight), 13), mask_norm),
                        bias,
                    );
                    totals[g] = f32x4_add(totals[g], lo);
                    totals[g + 1] = f32x4_add(totals[g + 1], hi);
                }
            } else {
                for g in (0..GROUPS).step_by(2) {
                    // SAFETY: `(g + 2) * 4 <= ROW`.
                    let eight = unsafe { v128_load(r.add(g * 4).cast()) };
                    let lo = f16x4_to_f32x4_wasm_exact(u32x4_extend_low_u16x8(eight));
                    let hi = f16x4_to_f32x4_wasm_exact(u32x4_extend_high_u16x8(eight));
                    totals[g] = f32x4_add(totals[g], lo);
                    totals[g + 1] = f32x4_add(totals[g + 1], hi);
                }
            }
            at += 2;
        }
        totals
    };
    let even = add_pass(0);
    for (chunk, e) in out.as_chunks_mut::<4>().0.iter_mut().zip(even) {
        // SAFETY: `chunk` is 4 `f32`s long.
        unsafe { v128_store(chunk.as_mut_ptr().cast(), e) };
    }
    if others.len() > 1 {
        let odd = add_pass(1);
        for (chunk, o) in out.as_chunks_mut::<4>().0.iter_mut().zip(odd) {
            // SAFETY: `chunk` is 4 `f32`s long.
            let e = unsafe { v128_load(chunk.as_ptr().cast()) };
            unsafe { v128_store(chunk.as_mut_ptr().cast(), f32x4_add(e, o)) };
        }
    }
    out
}
