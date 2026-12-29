//! The dense layers with AVX-512 VNNI: `vpdpbusd` sums four `u8 x i8` products into
//! each `i32` lane without an intermediate 16-bit step, so two `zmm` registers carry
//! all 32 outputs. The rest of the forward pass stays on [`super::avx2`].

use std::arch::x86_64::*;

/// `biases + W x` over the listed four-byte groups of `input`.
///
/// `vpdpbusd` does not saturate (its sums wrap, as the reference's `i32` sums do), so
/// this kernel needs no bound on the bytes. Two groups are taken per step into two
/// pairs of accumulators, so consecutive `vpdpbusd`s do not wait on each other.
///
/// # Safety
/// The CPU must have AVX-512 F, BW and VNNI; every group must be below
/// `input.len() / 4` and `weights.len() >= 128 * input.len() / 4`.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub(super) unsafe fn dense(
    input: &[u8],
    groups: &[u16],
    biases: &[i32; 32],
    weights: &[i8],
) -> [i32; 32] {
    let (x, w, b) = (input.as_ptr(), weights.as_ptr(), biases.as_ptr());
    let mut out = [0i32; 32];
    // SAFETY: the biases and `out` are 32 `i32`s, two `zmm`s; each group's four input
    // bytes and 128 weights are inside `input` and `weights` by the caller's bounds.
    unsafe {
        let broadcast =
            |g: u16| _mm512_set1_epi32(x.add(4 * usize::from(g)).cast::<i32>().read_unaligned());
        let block = |g: u16, half: usize| {
            _mm512_loadu_si512(w.add(128 * usize::from(g) + 64 * half).cast())
        };
        let mut a0 = _mm512_loadu_si512(b.cast());
        let mut a1 = _mm512_loadu_si512(b.add(16).cast());
        let (mut c0, mut c1) = (_mm512_setzero_si512(), _mm512_setzero_si512());
        let (pairs, rest) = groups.as_chunks::<2>();
        for &[g0, g1] in pairs {
            let (x0, x1) = (broadcast(g0), broadcast(g1));
            a0 = _mm512_dpbusd_epi32(a0, x0, block(g0, 0));
            a1 = _mm512_dpbusd_epi32(a1, x0, block(g0, 1));
            c0 = _mm512_dpbusd_epi32(c0, x1, block(g1, 0));
            c1 = _mm512_dpbusd_epi32(c1, x1, block(g1, 1));
        }
        for &g in rest {
            let x0 = broadcast(g);
            a0 = _mm512_dpbusd_epi32(a0, x0, block(g, 0));
            a1 = _mm512_dpbusd_epi32(a1, x0, block(g, 1));
        }
        _mm512_storeu_si512(out.as_mut_ptr().cast(), _mm512_add_epi32(a0, c0));
        _mm512_storeu_si512(out.as_mut_ptr().add(16).cast(), _mm512_add_epi32(a1, c1));
    }
    out
}
