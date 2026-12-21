//! The AVX-512 F/BW first layer (with VNNI's `dpwssd` where the target has it).

use std::arch::x86_64::*;

use super::FT_MS;

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn dot(acc: __m512i, x: __m512i, w: __m512i) -> __m512i {
    #[cfg(target_feature = "avx512vnni")]
    // SAFETY: AVX-512 VNNI is enabled at compile time.
    unsafe {
        _mm512_dpwssd_epi32(acc, x, w)
    }
    #[cfg(not(target_feature = "avx512vnni"))]
    {
        _mm512_add_epi32(acc, _mm512_madd_epi16(x, w))
    }
}

/// See [`super::first_layer`]; `N = 16`, one `zmm` of outputs per pair, four
/// pairs per step into separate accumulators.
///
/// # Safety
/// The CPU must have AVX-512 F/BW; `N == 16`; `w` must hold `x.len() / 2 * 32` weights and
/// every entry of `nnz` must be below `x.len() / 2` (see [`super::first_layer`]).
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn first_layer<const N: usize>(
    x: &[i16],
    nnz: &[u16],
    w: &[i16],
    bias: &[i32; N],
    out: &mut [i32; N],
) {
    let (xp, wp) = (x.as_ptr() as *const i32, w.as_ptr());
    // SAFETY: as in the AVX2 kernel; one pair's 32 weights are one `zmm`.
    unsafe {
        let ld = |p: u16| _mm512_loadu_si512(wp.add(usize::from(p) * 32) as *const __m512i);
        let bx = |p: u16| _mm512_set1_epi32(xp.add(usize::from(p)).read_unaligned());
        let mut acc = [
            _mm512_slli_epi32::<{ FT_MS }>(_mm512_loadu_si512(bias.as_ptr() as *const __m512i)),
            _mm512_setzero_si512(),
            _mm512_setzero_si512(),
            _mm512_setzero_si512(),
        ];
        let (quads, rest) = nnz.as_chunks::<4>();
        for q in quads {
            for (a, &p) in acc.iter_mut().zip(q) {
                *a = dot(*a, bx(p), ld(p));
            }
        }
        for &p in rest {
            acc[0] = dot(acc[0], bx(p), ld(p));
        }
        let sum = _mm512_add_epi32(
            _mm512_add_epi32(acc[0], acc[1]),
            _mm512_add_epi32(acc[2], acc[3]),
        );
        _mm512_storeu_si512(
            out.as_mut_ptr() as *mut __m512i,
            _mm512_srai_epi32::<{ FT_MS }>(sum),
        );
    }
}
