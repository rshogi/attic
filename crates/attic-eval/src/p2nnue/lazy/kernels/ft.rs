//! The main transformer's catch-up sum, outside WASM SIMD128.

use super::super::super::accumulator::rows_into;
use super::super::super::net::FT;
use super::super::MAX_ROWS;

/// `dst = src + Σ table[add] - Σ table[sub]` over transformer rows of [`FT`]
/// columns. The counts a catch-up has most (one ply: one row out and one in, a
/// capture two and two; two plies) get kernels of their own, unrolled over the
/// rows, with each block of columns in registers.
#[inline(always)]
pub(in super::super::super) fn ft_rows_into(
    dst: &mut [i16; FT],
    src: &[i16; FT],
    table: &[i16],
    add: &[u32],
    sub: &[u32],
) {
    let rows = table.len() / FT;
    assert!(add.iter().chain(sub).all(|&r| (r as usize) < rows));
    let base = table.as_ptr();
    let ptrs = |rs: &[u32], out: &mut [*const i16]| {
        for (o, &r) in out.iter_mut().zip(rs) {
            // In bounds: `r < rows` (asserted above).
            *o = base.wrapping_add(r as usize * FT);
        }
    };
    macro_rules! fixed {
        ($na:literal, $ns:literal) => {{
            let mut a: [*const i16; $na] = [std::ptr::null(); $na];
            let mut s: [*const i16; $ns] = [std::ptr::null(); $ns];
            ptrs(add, &mut a);
            ptrs(sub, &mut s);
            // SAFETY: every pointer is the start of a row of `FT` columns in `table`.
            unsafe { ft_fixed::<$na, $ns>(dst, src, &a, &s) }
        }};
    }
    match (add.len(), sub.len()) {
        (1, 1) => fixed!(1, 1),
        (2, 2) => fixed!(2, 2),
        (3, 3) => fixed!(3, 3),
        (2, 1) => fixed!(2, 1),
        (1, 2) => fixed!(1, 2),
        _ => {
            let mut a: [&[i16]; MAX_ROWS] = [&[]; MAX_ROWS];
            let mut s: [&[i16]; MAX_ROWS] = [&[]; MAX_ROWS];
            for (o, &r) in a.iter_mut().zip(add) {
                *o = &table[r as usize * FT..(r as usize + 1) * FT];
            }
            for (o, &r) in s.iter_mut().zip(sub) {
                *o = &table[r as usize * FT..(r as usize + 1) * FT];
            }
            rows_into(dst, src, &a[..add.len()], &s[..sub.len()]);
        }
    }
}

/// [`ft_rows_into`] for `NA` rows in and `NS` out.
///
/// # Safety
///
/// Every pointer is the start of `FT` readable `i16`s.
#[inline(always)]
unsafe fn ft_fixed<const NA: usize, const NS: usize>(
    dst: &mut [i16; FT],
    src: &[i16; FT],
    add: &[*const i16; NA],
    sub: &[*const i16; NS],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: AVX2 is enabled at compile time; the rows as the caller promises.
    unsafe {
        super::avx2::ft_fixed::<NA, NS>(dst, src, add, sub)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for k in (0..FT).step_by(BLOCK) {
        let mut v: [i16; BLOCK] = src[k..k + BLOCK].try_into().expect("a whole block");
        for &r in sub {
            // SAFETY: `k + BLOCK <= FT`, and the row has `FT` elements.
            let w = unsafe { &*(r.add(k) as *const [i16; BLOCK]) };
            for (a, &x) in v.iter_mut().zip(w) {
                *a = a.wrapping_sub(x);
            }
        }
        for &r in add {
            // SAFETY: as above.
            let w = unsafe { &*(r.add(k) as *const [i16; BLOCK]) };
            for (a, &x) in v.iter_mut().zip(w) {
                *a = a.wrapping_add(x);
            }
        }
        dst[k..k + BLOCK].copy_from_slice(&v);
    }
}

/// Columns the portable [`ft_fixed`] keeps in registers at a time.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
const BLOCK: usize = 64;
