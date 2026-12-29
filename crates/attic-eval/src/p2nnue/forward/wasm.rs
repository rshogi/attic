//! The WASM SIMD128 kernels of [`super`].

use std::arch::wasm32::*;

/// The second and third layers; see [`super::tail`]. `w1_pairs` is the layout of
/// `net::pairs_l2` without AVX2's lane swap: the input is the 15 squares, a zero,
/// the 15 linear parts and a zero.
///
/// # Safety
/// The target must have SIMD128.
#[target_feature(enable = "simd128")]
pub(super) unsafe fn tail<const OUT2: usize, const SQ: i32, const LIN: i32>(
    l1: &[i32; 16],
    w1_pairs: &[i16],
    b1: &[i32; OUT2],
    w2: &[i8; OUT2],
    b2: i32,
) -> i32 {
    #[repr(C, align(16))]
    struct Aligned([i16; 32]);
    let mut l2in = Aligned([0; 32]);
    for (i, &v) in l1.iter().take(15).enumerate() {
        let sqr = ((i64::from(v) * i64::from(v)) >> SQ) as i32;
        l2in.0[i] = super::clampi(sqr, 0, super::ACT_MAX) as i16;
        l2in.0[16 + i] = super::clampi(v >> LIN, 0, super::ACT_MAX) as i16;
    }
    let mut l2out = [0i32; OUT2];
    // SAFETY: SIMD128 is enabled; `affine_pairs` asserts the lengths.
    unsafe {
        affine_pairs::<OUT2>(&l2in.0, w1_pairs, b1, &mut l2out);
    }
    super::output(&l2out, w2, b2, l1[15])
}

/// `out[o] = bias[o] + w[o] . x`, with `w` interleaved as `[x.len() / 2][N][2]`
/// `i16`. Input pairs that are both zero are skipped.
#[target_feature(enable = "simd128")]
unsafe fn affine_pairs<const N: usize>(x: &[i16], w: &[i16], bias: &[i32; N], out: &mut [i32; N]) {
    const { assert!(N.is_multiple_of(4) && N <= 64) };
    let pairs = x.len() / 2;
    assert!(x.len() == pairs * 2 && pairs.is_multiple_of(4) && w.len() >= pairs * N * 2);
    let ng = N / 4;
    let zero = i32x4_splat(0);
    let mut acc = [zero; 16];
    for (g, a) in acc.iter_mut().enumerate().take(ng) {
        // SAFETY: `bias` has `N` elements.
        unsafe {
            *a = v128_load(bias.as_ptr().add(g * 4) as *const v128);
        }
    }
    let xp = x.as_ptr() as *const i32;
    let wp = w.as_ptr();
    let mut p0 = 0;
    while p0 < pairs {
        // SAFETY: `x` has `2 * pairs` elements and `pairs` is a multiple of 4.
        let v = unsafe { v128_load(xp.add(p0) as *const v128) };
        let nz = (!(i32x4_bitmask(i32x4_eq(v, zero)) as u32)) & 0xf;
        let mut m = nz;
        while m != 0 {
            let p = p0 + m.trailing_zeros() as usize;
            m &= m - 1;
            // SAFETY: `p < pairs` and `w` has at least `pairs * N * 2` elements.
            unsafe {
                let xv = i32x4_splat(std::ptr::read_unaligned(xp.add(p)));
                let wb = wp.add(p * N * 2);
                for (g, a) in acc.iter_mut().enumerate().take(ng) {
                    *a = i32x4_add(
                        *a,
                        i32x4_dot_i16x8(xv, v128_load(wb.add(g * 8) as *const v128)),
                    );
                }
            }
        }
        p0 += 4;
    }
    for (g, &a) in acc.iter().enumerate().take(ng) {
        // SAFETY: `out` has `N` elements.
        unsafe { v128_store(out.as_mut_ptr().add(g * 4) as *mut v128, a) };
    }
}
