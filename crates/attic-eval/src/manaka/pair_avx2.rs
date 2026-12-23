#[allow(unused_imports)]
use super::*;

/// [`row_totals_scalar`] with eight channels of a total in one register, each
/// group of eight halves widened by `vcvtph2ps`, which is exact as the scalar
/// widening is.
///
/// A pair16 row is thirty-two halves, sixty-four bytes, and the table is
/// [`Aligned64`](crate::Aligned64), so a row is one cache line. The loads are
/// unaligned all the same, so a table of another width is still read correctly.
///
/// # Safety
/// The running CPU must support AVX2 and F16C. The `cfg` that compiles this in
/// names both, and the build is for the host CPU, so it does.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "f16c"
))]
#[target_feature(enable = "avx2,f16c")]
pub(in crate::manaka) unsafe fn row_totals_avx2(
    table: &PairTable,
    token: FeatureIndex,
    others: &[FeatureIndex],
) -> [f32; ROW] {
    use std::arch::x86_64::*;

    const GROUPS: usize = ROW / LANES;
    let halves = table.halves();
    // Every row read is `pair_row(token, other)`, which is below `PAIR_ROWS`, and
    // the table is that many rows long.
    assert_eq!(halves.len(), PAIR_ROWS * ROW);
    let base = halves.as_ptr();
    let offsets = row_offsets(token, others, ROW);
    let row = |at: usize| -> *const u16 {
        // SAFETY: the row starts `pair_row · ROW` in, and the whole row is in the
        // table (asserted above).
        unsafe { base.add(offsets[at] as usize) }
    };
    let mut even = [_mm256_setzero_ps(); GROUPS];
    let mut odd = [_mm256_setzero_ps(); GROUPS];
    // Group by group of eight halves: `group · 8 + 8 <= ROW`, inside the row.
    let add_row = |totals: &mut [__m256; GROUPS], row: *const u16| {
        for (group, total) in totals.iter_mut().enumerate() {
            // SAFETY: see above; the row is in the table, and the load is unaligned.
            let eight = unsafe { _mm_loadu_si128(row.add(group * LANES).cast()) };
            *total = _mm256_add_ps(*total, _mm256_cvtph_ps(eight));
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
