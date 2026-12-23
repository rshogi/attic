#[allow(unused_imports)]
use super::*;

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
