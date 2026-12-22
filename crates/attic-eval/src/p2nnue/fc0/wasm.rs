//! The WebAssembly SIMD128 kernels for `p2nnue`'s fused transform + NNZ scan
//! and sparse first dense layer.

use std::arch::wasm32::*;

use super::{FT_CLAMP, FT_MS, NNZ_LUT, THREAT_OUT};

/// Raw-pointer core of [`super::transform_nnz`] and [`super::transform_nnz_uninit`].
///
/// # Safety
/// `half` must be a multiple of 16, `ap` valid for `2 * half` reads, `op` valid
/// for `half` writes, and `ip` valid for `len + half / 2 + NNZ_SLACK` writes.
#[target_feature(enable = "simd128")]
pub(super) unsafe fn transform_nnz_ptr(
    ap: *const i16,
    half: usize,
    thr: Option<&[i16; THREAT_OUT]>,
    op: *mut i16,
    ip: *mut u16,
    mut len: usize,
    mut base: u16,
) -> usize {
    let ccl = i16x8_splat(FT_CLAMP);
    let zero = i16x8_splat(0);
    let t_half = THREAT_OUT / 2;
    let mut j = 0;

    if let Some(t) = thr {
        let tp = t.as_ptr();
        while j < t_half {
            unsafe {
                let mut lo0 = v128_load(ap.add(j) as *const v128);
                let mut lo1 = v128_load(ap.add(j + 8) as *const v128);
                let mut hi0 = v128_load(ap.add(half + j) as *const v128);
                let mut hi1 = v128_load(ap.add(half + j + 8) as *const v128);
                lo0 = i16x8_add(lo0, i16x8_shl(v128_load(tp.add(j) as *const v128), 3));
                lo1 = i16x8_add(lo1, i16x8_shl(v128_load(tp.add(j + 8) as *const v128), 3));
                hi0 = i16x8_add(
                    hi0,
                    i16x8_shl(v128_load(tp.add(t_half + j) as *const v128), 3),
                );
                hi1 = i16x8_add(
                    hi1,
                    i16x8_shl(v128_load(tp.add(t_half + j + 8) as *const v128), 3),
                );
                lo0 = i16x8_max(i16x8_min(lo0, ccl), zero);
                lo1 = i16x8_max(i16x8_min(lo1, ccl), zero);
                hi0 = i16x8_max(i16x8_min(hi0, ccl), zero);
                hi1 = i16x8_max(i16x8_min(hi1, ccl), zero);

                let v0 = i16x8_narrow_i32x4(
                    u32x4_shr(i32x4_extmul_low_i16x8(lo0, hi0), 10),
                    u32x4_shr(i32x4_extmul_high_i16x8(lo0, hi0), 10),
                );
                let v1 = i16x8_narrow_i32x4(
                    u32x4_shr(i32x4_extmul_low_i16x8(lo1, hi1), 10),
                    u32x4_shr(i32x4_extmul_high_i16x8(lo1, hi1), 10),
                );
                v128_store(op.add(j) as *mut v128, v0);
                v128_store(op.add(j + 8) as *mut v128, v1);

                let m0 = i32x4_bitmask(i32x4_gt(v0, zero)) as usize;
                let m1 = i32x4_bitmask(i32x4_gt(v1, zero)) as usize;
                let mask = m0 | (m1 << 4);
                let slots = i16x8_add(
                    v128_load(NNZ_LUT[mask].as_ptr() as *const v128),
                    i16x8_splat(base as i16),
                );
                v128_store(ip.add(len) as *mut v128, slots);
                len += mask.count_ones() as usize;
            }
            base += 8;
            j += 16;
        }
    }

    while j < half {
        unsafe {
            let lo0 = i16x8_max(i16x8_min(v128_load(ap.add(j) as *const v128), ccl), zero);
            let lo1 = i16x8_max(
                i16x8_min(v128_load(ap.add(j + 8) as *const v128), ccl),
                zero,
            );
            let hi0 = i16x8_max(
                i16x8_min(v128_load(ap.add(half + j) as *const v128), ccl),
                zero,
            );
            let hi1 = i16x8_max(
                i16x8_min(v128_load(ap.add(half + j + 8) as *const v128), ccl),
                zero,
            );

            let v0 = i16x8_narrow_i32x4(
                u32x4_shr(i32x4_extmul_low_i16x8(lo0, hi0), 10),
                u32x4_shr(i32x4_extmul_high_i16x8(lo0, hi0), 10),
            );
            let v1 = i16x8_narrow_i32x4(
                u32x4_shr(i32x4_extmul_low_i16x8(lo1, hi1), 10),
                u32x4_shr(i32x4_extmul_high_i16x8(lo1, hi1), 10),
            );
            v128_store(op.add(j) as *mut v128, v0);
            v128_store(op.add(j + 8) as *mut v128, v1);

            let m0 = i32x4_bitmask(i32x4_gt(v0, zero)) as usize;
            let m1 = i32x4_bitmask(i32x4_gt(v1, zero)) as usize;
            let mask = m0 | (m1 << 4);
            let slots = i16x8_add(
                v128_load(NNZ_LUT[mask].as_ptr() as *const v128),
                i16x8_splat(base as i16),
            );
            v128_store(ip.add(len) as *mut v128, slots);
            len += mask.count_ones() as usize;
        }
        base += 8;
        j += 16;
    }
    len
}

/// See [`super::transform_nnz`].
///
/// # Safety
/// The bounds [`super::transform_nnz`] asserts must hold.
#[cfg(test)]
#[target_feature(enable = "simd128")]
pub(super) unsafe fn transform_nnz(
    a: &[i16],
    thr: Option<&[i16; THREAT_OUT]>,
    out: &mut [i16],
    nnz: &mut [u16],
    len: usize,
    base: u16,
) -> usize {
    unsafe {
        transform_nnz_ptr(
            a.as_ptr(),
            a.len() / 2,
            thr,
            out.as_mut_ptr(),
            nnz.as_mut_ptr(),
            len,
            base,
        )
    }
}

/// See [`super::first_layer`]; `N = 16`, four `v128`s of outputs per pair, two
/// pairs per step into separate accumulators.
///
/// # Safety
/// `N == 16`; `w` must hold `x.len() / 2 * 32` weights and every entry of `nnz`
/// must be below `x.len() / 2` (see [`super::first_layer`]).
#[target_feature(enable = "simd128")]
pub(super) unsafe fn first_layer<const N: usize>(
    x: &[i16],
    nnz: &[u16],
    w: &[i16],
    bias: &[i32; N],
    out: &mut [i32; N],
) {
    let (xp, wp, bp) = (x.as_ptr() as *const i32, w.as_ptr(), bias.as_ptr());
    // SAFETY: `bias` and `out` hold 16 `i32`s; every listed pair `p` is below
    // `x.len() / 2` and its 32 weights are inside `w`.
    unsafe {
        let mut a0 = i32x4_shl(v128_load(bp as *const v128), FT_MS);
        let mut a1 = i32x4_shl(v128_load(bp.add(4) as *const v128), FT_MS);
        let mut a2 = i32x4_shl(v128_load(bp.add(8) as *const v128), FT_MS);
        let mut a3 = i32x4_shl(v128_load(bp.add(12) as *const v128), FT_MS);
        let z = i32x4_splat(0);
        let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
        let (pairs, rest) = nnz.as_chunks::<2>();
        for &[p0, p1] in pairs {
            let x0 = i32x4_splat(xp.add(usize::from(p0)).read_unaligned());
            let x1 = i32x4_splat(xp.add(usize::from(p1)).read_unaligned());
            let w0 = wp.add(usize::from(p0) * 32);
            let w1 = wp.add(usize::from(p1) * 32);
            a0 = i32x4_add(a0, i32x4_dot_i16x8(x0, v128_load(w0 as *const v128)));
            a1 = i32x4_add(a1, i32x4_dot_i16x8(x0, v128_load(w0.add(8) as *const v128)));
            a2 = i32x4_add(
                a2,
                i32x4_dot_i16x8(x0, v128_load(w0.add(16) as *const v128)),
            );
            a3 = i32x4_add(
                a3,
                i32x4_dot_i16x8(x0, v128_load(w0.add(24) as *const v128)),
            );
            c0 = i32x4_add(c0, i32x4_dot_i16x8(x1, v128_load(w1 as *const v128)));
            c1 = i32x4_add(c1, i32x4_dot_i16x8(x1, v128_load(w1.add(8) as *const v128)));
            c2 = i32x4_add(
                c2,
                i32x4_dot_i16x8(x1, v128_load(w1.add(16) as *const v128)),
            );
            c3 = i32x4_add(
                c3,
                i32x4_dot_i16x8(x1, v128_load(w1.add(24) as *const v128)),
            );
        }
        if let [p] = *rest {
            let x0 = i32x4_splat(xp.add(usize::from(p)).read_unaligned());
            let w0 = wp.add(usize::from(p) * 32);
            a0 = i32x4_add(a0, i32x4_dot_i16x8(x0, v128_load(w0 as *const v128)));
            a1 = i32x4_add(a1, i32x4_dot_i16x8(x0, v128_load(w0.add(8) as *const v128)));
            a2 = i32x4_add(
                a2,
                i32x4_dot_i16x8(x0, v128_load(w0.add(16) as *const v128)),
            );
            a3 = i32x4_add(
                a3,
                i32x4_dot_i16x8(x0, v128_load(w0.add(24) as *const v128)),
            );
        }
        let op = out.as_mut_ptr() as *mut v128;
        v128_store(op, i32x4_shr(i32x4_add(a0, c0), FT_MS));
        v128_store(op.add(1), i32x4_shr(i32x4_add(a1, c1), FT_MS));
        v128_store(op.add(2), i32x4_shr(i32x4_add(a2, c2), FT_MS));
        v128_store(op.add(3), i32x4_shr(i32x4_add(a3, c3), FT_MS));
    }
}
