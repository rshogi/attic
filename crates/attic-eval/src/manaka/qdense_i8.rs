//! The first dense layer with `i8` weights against a `u8` input: NNUE's types,
//! run on `vpmaddubsw` or `vpdpbusd`.
//!
//! The layer is `HIDDEN × FEATURE_LEN` multiply-adds against an input that is
//! already in `[0, 1]`, as [`QuantW1`](super::QuantW1)'s is. The input is held as
//! `round(x · 127)`, a `u8` between 0 and 127, and each row of the weights as
//! `round(w / max · 127)`, an `i8` between −127 and 127, where `max` is the row's
//! largest magnitude. One instruction takes thirty-two products where the `i16`
//! layer's takes sixteen, and the weights are half the bytes: at width 128 the
//! whole matrix is 24.6 KB, which sits in a core's L1 where the `i16` one does
//! not.
//!
//! The answer carries the same two roundings as the `i16` layer's, and they are
//! far coarser: the input to 1/127 and the weights to 127 levels a row. On trained
//! SYNN nets (KP and token at width 128, KP at 256, a thousand positions, 290 cp
//! to the unit) that moves the value by 10 to 18 cp on average, which is 0.4 to
//! 0.7 points of win rate (`σ(cp / 290)`, the trainer's), and 2 to 3.5 points at
//! the 99th percentile. It costs the validation loss 0.00006 to 0.00014. Nothing
//! here is trained for it; the layer is a switch, `ATTIC_SYNN_W1=i8`.
//!
//! ## Why nothing saturates or overflows
//!
//! `vpmaddubsw` multiplies a `u8` by an `i8` and adds neighbouring pairs into an
//! `i16` with saturation. With the input at most 127, a pair is at most
//! `2 · 127 · 127 = 32,258`, inside an `i16`, so it never saturates and the sum is
//! the one `vpdpbusd` and the scalar path compute. That is why the input stops at
//! 127 and not the 255 a `u8` could hold. A row's total is at most
//! `cols · 127 · 127`, about 25 million at the widest shape here, far inside an
//! `i32`.

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use super::dense::{finish_eight, totals_of_eight};

/// What 1.0 is in the quantised input, and the most levels a weight has either
/// side of zero: `vpmaddubsw` cannot saturate on a pair below it (see above).
pub(super) const LEVELS: f32 = 127.0;

/// The bytes of an AVX2 register, which is how far a row is padded.
const LANES: usize = 32;

/// How many rows one pass handles, as in the `i16` layer: eight accumulators and
/// the input register fit in the sixteen vector registers.
const ROWS: usize = 8;

/// The first layer's input width, padded to whole vectors: what the quantised
/// input takes and what a row of [`QuantW1I8`] is stored as.
const INPUT_STRIDE: usize = super::FEATURE_LEN.next_multiple_of(LANES);

/// The first layer's weights as `i8`, one scale per row.
#[derive(Clone, Debug)]
pub struct QuantW1I8 {
    /// `[rows][stride]`, each row padded with zeros to a whole number of vectors so
    /// that no kernel needs a tail.
    w: Vec<i8>,
    /// What an `i32` row total is multiplied by to be the `f32` layer's sum:
    /// `max / 127 / 127`, the weight's step times the input's.
    scale: Vec<f32>,
    rows: usize,
    cols: usize,
    stride: usize,
}

impl QuantW1I8 {
    /// Quantise `w`, `rows` by `cols`, row-major.
    pub fn new(w: &[f32], rows: usize, cols: usize) -> QuantW1I8 {
        assert_eq!(w.len(), rows * cols);
        let stride = cols.next_multiple_of(LANES);
        let mut out = vec![0i8; rows * stride];
        let mut scale = vec![0.0f32; rows];
        for (row, src) in w.chunks_exact(cols).enumerate() {
            let max = src.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            if max == 0.0 || !max.is_finite() {
                continue;
            }
            for (dst, &v) in out[row * stride..].iter_mut().zip(src) {
                *dst = (v / max * LEVELS).round_ties_even() as i8;
            }
            scale[row] = max / LEVELS / LEVELS;
        }
        QuantW1I8 {
            w: out,
            scale,
            rows,
            cols,
            stride,
        }
    }

    /// `out[row] = clamp(bias[row] + weights[row] · input, 0, 1)`, with the product
    /// taken in integers.
    ///
    /// `input` has to be in `[0, 1]`, which every block the head reads is after its
    /// clip. This is the head's first layer, `HIDDEN` rows over `FEATURE_LEN`
    /// columns.
    pub fn layer_clip(&self, input: &[f32], bias: &[f32], out: &mut [f32]) {
        // On the stack and exactly as wide as the layer, as the `i16` layer's is.
        let mut x = [0u8; INPUT_STRIDE];
        self.layer_clip_with(input, bias, out, &mut x);
    }

    /// [`QuantW1I8::layer_clip`] with the buffer for the quantised input supplied,
    /// which has to be one row's padded width (`stride`). Split out so that the
    /// tests can run a layer of any width.
    fn layer_clip_with(&self, input: &[f32], bias: &[f32], out: &mut [f32], x: &mut [u8]) {
        debug_assert_eq!(input.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        debug_assert_eq!(bias.len(), self.rows);
        assert_eq!(x.len(), self.stride, "the buffer is one padded row wide");
        quantize_input(input, x);
        let x = &*x;
        let row = |at: usize| &self.w[at * self.stride..(at + 1) * self.stride];
        let mut at = 0;
        while at + ROWS <= self.rows {
            block(
                std::array::from_fn(|r| row(at + r)),
                x,
                &self.scale[at..at + ROWS],
                &bias[at..at + ROWS],
                &mut out[at..at + ROWS],
            );
            at += ROWS;
        }
        while at < self.rows {
            let sum = dots::<1>([row(at)], x)[0];
            out[at] = (bias[at] + sum as f32 * self.scale[at]).clamp(0.0, 1.0);
            at += 1;
        }
    }

    /// [`QuantW1I8::layer_clip`] for a layer of any width, for the tests.
    #[cfg(test)]
    pub(super) fn layer_clip_any_width(&self, input: &[f32], bias: &[f32], out: &mut [f32]) {
        let mut x = vec![0u8; self.stride];
        self.layer_clip_with(input, bias, out, &mut x);
    }

    #[cfg(test)]
    pub(super) fn weights(&self, row: usize) -> &[i8] {
        &self.w[row * self.stride..(row + 1) * self.stride]
    }
}

/// The input as `round(x · 127)`, with the padding zeroed.
///
/// The conversion rounds to nearest with ties to even, as `round_ties_even` does,
/// so the vector and scalar paths agree.
fn quantize_input(x: &[f32], out: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: the `cfg` above is the build enabling AVX2 for the CPU it runs on.
        unsafe { quantize_input_avx2(x, out) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: `simd128` is enabled on this wasm32 build.
        unsafe { quantize_input_wasm(x, out) }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        quantize_input_scalar(x, out);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn quantize_input_wasm(x: &[f32], out: &mut [u8]) {
    use std::arch::wasm32::*;

    assert!(out.len() >= x.len());
    let scale = f32x4_splat(LEVELS);
    let mut at = 0;
    while at + 16 <= x.len() {
        // SAFETY: `at + 16 <= x.len() <= out.len()`.
        unsafe {
            let load = |off: usize| {
                i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(
                    v128_load(x.as_ptr().add(at + off).cast()),
                    scale,
                )))
            };
            let lo = i16x8_narrow_i32x4(load(0), load(4));
            let hi = i16x8_narrow_i32x4(load(8), load(12));
            let packed = u8x16_narrow_i16x8(lo, hi);
            v128_store(out.as_mut_ptr().add(at).cast(), packed);
        }
        at += 16;
    }
    for i in at..x.len() {
        out[i] = (x[i] * LEVELS).round_ties_even() as u8;
    }
    for slot in &mut out[x.len()..] {
        *slot = 0;
    }
}

/// [`quantize_input`] one number at a time.
#[allow(dead_code)]
fn quantize_input_scalar(x: &[f32], out: &mut [u8]) {
    debug_assert!(out.len() >= x.len());
    for (slot, &v) in out.iter_mut().zip(x) {
        *slot = (v * LEVELS).round_ties_even() as u8;
    }
    for slot in &mut out[x.len()..] {
        *slot = 0;
    }
}

/// [`quantize_input_scalar`] thirty-two at a time.
///
/// # Safety
/// The running CPU must support AVX2. The `cfg` that compiles this in names it.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[allow(dead_code)]
#[target_feature(enable = "avx2")]
unsafe fn quantize_input_avx2(x: &[f32], out: &mut [u8]) {
    use std::arch::x86_64::*;

    assert!(out.len() >= x.len());
    let blocks = x.len() / LANES;
    let scale = _mm256_set1_ps(LEVELS);
    // `packs` and `packus` work inside each 128-bit half, so the four groups of
    // eight come out as their low and high quarters interleaved: dword `i` of the
    // result holds group `i % 4`'s quarter `i / 4`. The permute puts them back.
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for block in 0..blocks {
        let at = block * LANES;
        // SAFETY: `at + 32 <= blocks · 32 <= x.len() <= out.len()`; the accesses
        // are unaligned.
        unsafe {
            let load = |offset: usize| {
                _mm256_cvtps_epi32(_mm256_mul_ps(
                    _mm256_loadu_ps(x.as_ptr().add(at + offset)),
                    scale,
                ))
            };
            // Neither pack saturates: the input is in [0, 1], so every value is
            // between 0 and 127.
            let low = _mm256_packs_epi32(load(0), load(8));
            let high = _mm256_packs_epi32(load(16), load(24));
            let packed = _mm256_packus_epi16(low, high);
            let ordered = _mm256_permutevar8x32_epi32(packed, order);
            _mm256_storeu_si256(out.as_mut_ptr().add(at).cast::<__m256i>(), ordered);
        }
    }
    for at in blocks * LANES..x.len() {
        out[at] = (x[at] * LEVELS).round_ties_even() as u8;
    }
    for slot in &mut out[x.len()..] {
        *slot = 0;
    }
}

/// [`ROWS`] rows of the layer: each row's `i32` total, then the same finish the
/// layer gives every row, `clamp(bias + total · scale, 0, 1)`, into `out`.
///
/// On AVX2 the eight totals are brought together and finished as one register of
/// eight, where a row at a time spends a reduction of its own on each, and the
/// finish is the same two roundings and the same clip, so the bits are the row's.
#[inline]
fn block(rows: [&[i8]; ROWS], x: &[u8], scale: &[f32], bias: &[f32], out: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: the `cfg` above is the build enabling AVX2 for the CPU it runs on.
        unsafe { block_avx2(rows, x, scale, bias, out) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let sums = dots::<ROWS>(rows, x);
        for (r, sum) in sums.into_iter().enumerate() {
            out[r] = (bias[r] + sum as f32 * scale[r]).clamp(0.0, 1.0);
        }
    }
}

/// One step of the dot product: thirty-two products of `input` and `weights` added
/// into `acc`'s eight `i32` lanes. `vpdpbusd` where the build has it, and
/// `vpmaddubsw`, `vpmaddwd` against ones and `vpaddd` where it does not; see the
/// module's note on why the pairs cannot saturate.
///
/// # Safety
/// AVX2 (and AVX-VNNI where the build enables it) must be available.
#[cfg(all(target_arch = "x86_64", target_feature = "avxvnni"))]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
fn multiply_add(
    acc: std::arch::x86_64::__m256i,
    input: std::arch::x86_64::__m256i,
    weights: std::arch::x86_64::__m256i,
    _ones: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    std::arch::x86_64::_mm256_dpbusd_avx_epi32(acc, input, weights)
}

/// [`multiply_add`] without AVX-VNNI.
///
/// # Safety
/// AVX2 must be available.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(target_feature = "avxvnni")
))]
#[inline]
#[target_feature(enable = "avx2")]
fn multiply_add(
    acc: std::arch::x86_64::__m256i,
    input: std::arch::x86_64::__m256i,
    weights: std::arch::x86_64::__m256i,
    ones: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let pairs = _mm256_maddubs_epi16(input, weights);
    _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones))
}

/// [`block`] on AVX2.
///
/// # Safety
/// The running CPU must support AVX2 (and AVX-VNNI if the build enables it). The
/// `cfg` that compiles this in names them, and the build is for the host CPU.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[cfg_attr(target_feature = "avxvnni", target_feature(enable = "avx2,avxvnni"))]
#[cfg_attr(not(target_feature = "avxvnni"), target_feature(enable = "avx2"))]
unsafe fn block_avx2(rows: [&[i8]; ROWS], x: &[u8], scale: &[f32], bias: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;

    let n = x.len();
    assert_eq!(n % LANES, 0, "a padded row is whole vectors");
    for row in rows {
        assert_eq!(row.len(), n, "a row is as long as the input");
    }
    assert_eq!(scale.len(), ROWS);
    assert_eq!(bias.len(), ROWS);
    assert_eq!(out.len(), ROWS);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_si256(); ROWS];
    for at in (0..n).step_by(LANES) {
        // SAFETY: `at + 32 <= n`, and the input and every row are `n` long
        // (asserted above); the loads are unaligned.
        unsafe {
            let input = _mm256_loadu_si256(x.as_ptr().add(at).cast::<__m256i>());
            for r in 0..ROWS {
                let weights = _mm256_loadu_si256(rows[r].as_ptr().add(at).cast::<__m256i>());
                acc[r] = multiply_add(acc[r], input, weights, ones);
            }
        }
    }
    // SAFETY: AVX2 is enabled on this function; `scale`, `bias` and `out` are eight
    // `f32` long (asserted above).
    unsafe { finish_eight(totals_of_eight(acc), scale, bias, out) };
}

/// `Σ w[i] · x[i]` for `R` rows against one input, in `i32`.
#[inline]
fn dots<const R: usize>(rows: [&[i8]; R], x: &[u8]) -> [i32; R] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avxvnni"))]
    {
        // SAFETY: the `cfg` above is the build enabling AVX-VNNI for the CPU it runs on.
        unsafe { dots_vnni(rows, x) }
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avxvnni")
    ))]
    {
        // SAFETY: the `cfg` above is the build enabling AVX2 for the CPU it runs on.
        unsafe { dots_maddubs(rows, x) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: `simd128` is enabled on this wasm32 build.
        unsafe { dots_wasm(rows, x) }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        dots_scalar(rows, x)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn dots_wasm<const R: usize>(rows: [&[i8]; R], x: &[u8]) -> [i32; R] {
    use std::arch::wasm32::*;

    let n = x.len();
    assert_eq!(n % 16, 0, "a padded row is whole vectors");
    for row in rows {
        assert_eq!(row.len(), n, "a row is as long as the input");
    }
    let mut acc = [i32x4_splat(0); R];
    for at in (0..n).step_by(16) {
        // SAFETY: `at + 16 <= n`.
        unsafe {
            let x16 = v128_load(x.as_ptr().add(at).cast());
            let x_lo = u16x8_extend_low_u8x16(x16);
            let x_hi = u16x8_extend_high_u8x16(x16);
            for r in 0..R {
                let w16 = v128_load(rows[r].as_ptr().add(at).cast());
                let w_lo = i16x8_extend_low_i8x16(w16);
                let w_hi = i16x8_extend_high_i8x16(w16);
                acc[r] = i32x4_add(acc[r], i32x4_dot_i16x8(w_lo, x_lo));
                acc[r] = i32x4_add(acc[r], i32x4_dot_i16x8(w_hi, x_hi));
            }
        }
    }
    std::array::from_fn(|r| {
        let a = acc[r];
        i32x4_extract_lane::<0>(a)
            .wrapping_add(i32x4_extract_lane::<1>(a))
            .wrapping_add(i32x4_extract_lane::<2>(a))
            .wrapping_add(i32x4_extract_lane::<3>(a))
    })
}

/// [`dots`] one product at a time: the reference the vector paths are held to.
#[allow(dead_code)]
fn dots_scalar<const R: usize>(rows: [&[i8]; R], x: &[u8]) -> [i32; R] {
    std::array::from_fn(|r| {
        debug_assert_eq!(rows[r].len(), x.len());
        rows[r]
            .iter()
            .zip(x)
            .map(|(&w, &x)| i32::from(w) * i32::from(x))
            .sum()
    })
}

/// The total of an `i32` vector's eight lanes.
///
/// # Safety
/// AVX2 must be available.
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[target_feature(enable = "avx2")]
unsafe fn total(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let sum = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b01_00_11_10>(sum));
    let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b10_11_00_01>(sum));
    _mm_cvtsi128_si32(sum)
}

/// [`dots_scalar`] with `vpdpbusd`: thirty-two products added into eight `i32`
/// lanes by one instruction.
///
/// # Safety
/// The running CPU must support AVX2 and AVX-VNNI.
#[cfg(all(target_arch = "x86_64", target_feature = "avxvnni"))]
#[allow(dead_code)]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn dots_vnni<const R: usize>(rows: [&[i8]; R], x: &[u8]) -> [i32; R] {
    use std::arch::x86_64::*;

    let n = x.len();
    assert_eq!(n % LANES, 0, "a padded row is whole vectors");
    for row in rows {
        assert_eq!(row.len(), n, "a row is as long as the input");
    }
    let mut acc = [_mm256_setzero_si256(); R];
    for at in (0..n).step_by(LANES) {
        // SAFETY: `at + 32 <= n`, and the input and every row are `n` long
        // (asserted above); the loads are unaligned.
        unsafe {
            let input = _mm256_loadu_si256(x.as_ptr().add(at).cast::<__m256i>());
            for r in 0..R {
                let weights = _mm256_loadu_si256(rows[r].as_ptr().add(at).cast::<__m256i>());
                acc[r] = _mm256_dpbusd_avx_epi32(acc[r], input, weights);
            }
        }
    }
    // SAFETY: AVX2 is enabled on this function.
    std::array::from_fn(|r| unsafe { total(acc[r]) })
}

/// [`dots_vnni`] for a CPU with AVX2 and no AVX-VNNI: `vpmaddubsw` into `i16`
/// pairs, `vpmaddwd` against ones into `i32`, then `vpaddd`. The pairs cannot
/// saturate (see the module's note), so the total is the scalar one.
///
/// # Safety
/// The running CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[target_feature(enable = "avx2")]
unsafe fn dots_maddubs<const R: usize>(rows: [&[i8]; R], x: &[u8]) -> [i32; R] {
    use std::arch::x86_64::*;

    let n = x.len();
    assert_eq!(n % LANES, 0, "a padded row is whole vectors");
    for row in rows {
        assert_eq!(row.len(), n, "a row is as long as the input");
    }
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_si256(); R];
    for at in (0..n).step_by(LANES) {
        // SAFETY: as in `dots_vnni`.
        unsafe {
            let input = _mm256_loadu_si256(x.as_ptr().add(at).cast::<__m256i>());
            for r in 0..R {
                let weights = _mm256_loadu_si256(rows[r].as_ptr().add(at).cast::<__m256i>());
                let pairs = _mm256_maddubs_epi16(input, weights);
                acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(pairs, ones));
            }
        }
    }
    // SAFETY: AVX2 is enabled on this function.
    std::array::from_fn(|r| unsafe { total(acc[r]) })
}

#[cfg(test)]
#[path = "qdense_i8_tests.rs"]
mod tests;
