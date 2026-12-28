//! The move picker's sorts: the reference `partial_insertion_sort` and the
//! branch-free route to the same arrangement.

use std::cell::UnsafeCell;
use std::hint::select_unpredictable;

use attic_state::{ExtMove, Move};

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[path = "sort_neon.rs"]
mod sort_neon;

/// Lists shorter than this keep the plain insertion sort: they are mostly the
/// two-to-seven-element capture lists, where its data-dependent branches cost
/// less than the branch-free path's setup.
const BRANCHLESS_SORT_MIN_LEN: usize = 16;

/// The reference `partial_insertion_sort`: a stable descending insertion sort
/// over the elements scoring at or above `limit`, leaving the rest toward the
/// tail in unspecified order. Equal-scored elements keep their input order, so
/// a full sort tie-breaks on generation order.
///
/// The result is exactly the reference's, element for element, including the
/// order of the unsorted tail (see [`insertion_partial`]). Long lists take a
/// branch-free route to the same arrangement, because the reference's
/// data-dependent branches (a keep-or-skip test per element and a shift loop
/// whose length varies) mispredict about once per element on the quiet lists
/// the main search sorts.
pub(super) fn partial_insertion_sort(a: &mut [ExtMove], limit: i32) {
    if limit == i32::MIN {
        stable_sort_desc(a);
        return;
    }
    if crate::tune::YO10 {
        // V10 also tests the first move against the limit. Branch-free
        // promotion swap produces the exact same prefix and tail order.
        let ptr = a.as_mut_ptr();
        let mut count = 0usize;
        for i in 0..a.len() {
            // SAFETY: `count <= i < a.len()` holds at every step.
            unsafe {
                let cur = *ptr.add(i);
                let front = *ptr.add(count);
                let promote = cur.value >= limit;
                *ptr.add(i) = select_unpredictable(promote, front, cur);
                *ptr.add(select_unpredictable(promote, count, i)) = cur;
                count += usize::from(promote);
            }
        }
        stable_sort_desc(&mut a[..count]);
        return;
    }
    if a.len() < BRANCHLESS_SORT_MIN_LEN {
        insertion_partial(a, limit);
        return;
    }

    // Pass 1: the reference's promotion swaps, without its insertion.
    //
    // The reference moves each element scoring `>= limit` to `a[sorted_end]`,
    // the slot just past its sorted prefix, and copies that slot's previous
    // occupant into the promoted element's old place. Doing only that exchange
    // leaves `a[0..=sorted_end]` holding the same elements the reference's
    // sorted prefix would, in arrival order, and leaves the tail exactly as the
    // reference does. The two stores below are an unconditional swap-or-keep,
    // so there is no branch on the element's score.
    let mut sorted_end = 0usize;
    for p in 1..a.len() {
        let cur = a[p];
        // `sorted_end < p` holds before every step, so this index is in range.
        let front = a[sorted_end + 1];
        let promote = cur.value >= limit;
        // A promoted element takes the slot past the prefix and hands that
        // slot's occupant its old place; anything else is rewritten in place.
        // Aiming the second store at `p` (rather than rewriting `front`) keeps
        // the next step's load of `a[sorted_end + 1]` from waiting on it.
        a[p] = select_unpredictable(promote, front, cur);
        a[select_unpredictable(promote, sorted_end + 1, p)] = cur;
        sorted_end += promote as usize;
    }

    // Pass 2: the reference's insertion order is a stable descending sort of
    // the prefix by score, which is a pure function of the prefix.
    stable_sort_desc(&mut a[..=sorted_end]);
}

/// Descending sort of `a` by score, equal scores keeping their input order.
fn stable_sort_desc(a: &mut [ExtMove]) {
    let m = a.len();
    if m < 2 {
        return;
    }
    if m <= 4 || m > SORT_CAPACITY {
        insertion_sort_desc(a);
        return;
    }

    SORT_SCRATCH.with(|cell| {
        // SAFETY: `stable_sort_desc` never re-enters itself or invokes callbacks.
        let SortScratch { keys, copy } = unsafe { &mut *cell.get() };

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            // SAFETY: `target_feature = "avx2"` is enabled at compile time, and `m <= SORT_CAPACITY`.
            if unsafe { stable_sort_desc_avx2(a, keys, copy) } {
                return;
            }
            insertion_sort_desc(a);
        }

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: NEON is enabled at compile time, and `m <= SORT_CAPACITY`.
            if unsafe { sort_neon::stable_sort_desc_neon(a, keys, copy) } {
                return;
            }
            insertion_sort_desc(a);
        }

        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            // One key per element, unique and strictly ordered by (score desc,
            // index asc): a higher score is a higher key, and among equal scores
            // the earlier index has the larger low field. A score outside the
            // window the key can carry sends the whole list to the fallback.
            let mut in_window = true;
            for (i, e) in a.iter().enumerate() {
                let score = e.value.wrapping_add(SCORE_BIAS) as u32;
                in_window &= score < 1 << SCORE_BITS;
                keys[i] = ((score << INDEX_BITS) | ((1 << INDEX_BITS) - 1 - i as u32)) as i32;
                copy[i] = *e;
            }
            if !in_window {
                insertion_sort_desc(a);
                return;
            }

            // Zero padding is never greater than a real key (all are non-negative),
            // so it adds nothing to a rank.
            let padded = m.next_multiple_of(LANES);
            keys[m..padded].fill(0);

            // The keys are unique, so an element's rank (how many keys exceed its
            // own) is its final position. Ranks are counted for `LANES` elements at
            // a time with no branch on the data, which vectorizes.
            for block in (0..m).step_by(LANES) {
                let mine: [i32; LANES] = keys[block..block + LANES].try_into().unwrap();
                let mut rank = [0u32; LANES];
                for &other in &keys[..m] {
                    for lane in 0..LANES {
                        rank[lane] += (other > mine[lane]) as u32;
                    }
                }
                for lane in 0..(m - block).min(LANES) {
                    a[rank[lane] as usize] = copy[block + lane];
                }
            }
        }
    });
}

/// Explicit AVX2 rank-counting sort processing up to 32 elements per pass over `keys[..m]`
/// (4 independent `ymm` rank accumulators, zero horizontal reductions, unchecked scatter).
/// Returns `false` if any score falls outside the packed-key window.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn stable_sort_desc_avx2(
    a: &mut [ExtMove],
    keys: &mut [i32; SORT_CAPACITY + PAD_LANES],
    copy: &mut [ExtMove; SORT_CAPACITY],
) -> bool {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    #[repr(C, align(32))]
    struct AlignedRanks([u32; 32]);

    let m = a.len();
    let a_ptr = a.as_mut_ptr();
    let kp = keys.as_mut_ptr();
    let cp = copy.as_mut_ptr();

    let mut out_of_window = 0u32;
    let mut i = 0usize;
    while i < m {
        unsafe {
            let e = *a_ptr.add(i);
            let score = e.value.wrapping_add(SCORE_BIAS) as u32;
            out_of_window |= score >> SCORE_BITS;
            *kp.add(i) = ((score << INDEX_BITS) | ((1 << INDEX_BITS) - 1 - i as u32)) as i32;
            *cp.add(i) = e;
        }
        i += 1;
    }
    if out_of_window != 0 {
        return false;
    }

    let zero = _mm256_setzero_si256();
    let mut ranks = MaybeUninit::<AlignedRanks>::uninit();
    let r_u32 = ranks.as_mut_ptr().cast::<u32>();
    let r_vec = ranks.as_mut_ptr().cast::<__m256i>();
    let mut block = 0usize;

    // `keys` is padded with 32 initialized elements, so any tail `> 16` runs in one
    // 32-wide pass (eliminating extra full scans for `m = 17..31`, `49..63`, etc.).
    while block + 16 < m {
        unsafe {
            let m0 = _mm256_load_si256(kp.add(block).cast());
            let m1 = _mm256_load_si256(kp.add(block + 8).cast());
            let m2 = _mm256_load_si256(kp.add(block + 16).cast());
            let m3 = _mm256_load_si256(kp.add(block + 24).cast());
            let (mut r0, mut r1, mut r2, mut r3) = (zero, zero, zero, zero);
            let mut j = 0usize;
            while j < m {
                let o = _mm256_set1_epi32(*kp.add(j));
                r0 = _mm256_sub_epi32(r0, _mm256_cmpgt_epi32(o, m0));
                r1 = _mm256_sub_epi32(r1, _mm256_cmpgt_epi32(o, m1));
                r2 = _mm256_sub_epi32(r2, _mm256_cmpgt_epi32(o, m2));
                r3 = _mm256_sub_epi32(r3, _mm256_cmpgt_epi32(o, m3));
                j += 1;
            }
            _mm256_store_si256(r_vec, r0);
            _mm256_store_si256(r_vec.add(1), r1);
            _mm256_store_si256(r_vec.add(2), r2);
            _mm256_store_si256(r_vec.add(3), r3);
            let rem = (m - block).min(32);
            for lane in 0..rem {
                let dst = *r_u32.add(lane) as usize;
                *a_ptr.add(dst) = *cp.add(block + lane);
            }
        }
        block += 32;
    }

    if block + 8 < m {
        unsafe {
            let m0 = _mm256_load_si256(kp.add(block).cast());
            let m1 = _mm256_load_si256(kp.add(block + 8).cast());
            let (mut r0, mut r1) = (zero, zero);
            let mut j = 0usize;
            while j < m {
                let o = _mm256_set1_epi32(*kp.add(j));
                r0 = _mm256_sub_epi32(r0, _mm256_cmpgt_epi32(o, m0));
                r1 = _mm256_sub_epi32(r1, _mm256_cmpgt_epi32(o, m1));
                j += 1;
            }
            _mm256_store_si256(r_vec, r0);
            _mm256_store_si256(r_vec.add(1), r1);
            let rem = m - block;
            for lane in 0..rem {
                let dst = *r_u32.add(lane) as usize;
                *a_ptr.add(dst) = *cp.add(block + lane);
            }
        }
        return true;
    }

    if block < m {
        unsafe {
            let m0 = _mm256_load_si256(kp.add(block).cast());
            let mut r0 = zero;
            let mut j = 0usize;
            while j < m {
                let o = _mm256_set1_epi32(*kp.add(j));
                r0 = _mm256_sub_epi32(r0, _mm256_cmpgt_epi32(o, m0));
                j += 1;
            }
            _mm256_store_si256(r_vec, r0);
            let rem = m - block;
            for lane in 0..rem {
                let dst = *r_u32.add(lane) as usize;
                *a_ptr.add(dst) = *cp.add(block + lane);
            }
        }
    }

    true
}

/// Bits of the position index packed under the score in a sort key.
const INDEX_BITS: u32 = 10;
/// Width, in bits, of the score window a sort key can carry. With
/// [`INDEX_BITS`] the key fits in 31 bits, so signed lane compares order it.
const SCORE_BITS: u32 = 21;
/// Added to a score to move the window `[-2^20, 2^20)` onto `[0, 2^21)`. Quiet
/// scores stay well inside it: the six history terms bound them by about
/// `2.6 * 10^5`.
const SCORE_BIAS: i32 = 1 << (SCORE_BITS - 1);
/// Elements the rank count handles per scalar pass; AVX2 pads by 32 for tail passes.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon")
)))]
const LANES: usize = 8;
const PAD_LANES: usize = 32;
/// Longest list [`stable_sort_desc`] sorts by packed key: the index must fit
/// under the score, and the move buffer holds at most 600 entries anyway.
const SORT_CAPACITY: usize = 1 << INDEX_BITS;

/// The fallback for [`stable_sort_desc`] when the scores are too spread, or the
/// list too long, for the packed-key route.
fn insertion_sort_desc(a: &mut [ExtMove]) {
    for p in 1..a.len() {
        let tmp = a[p];
        let mut q = p;
        while q != 0 && a[q - 1].value < tmp.value {
            a[q] = a[q - 1];
            q -= 1;
        }
        a[q] = tmp;
    }
}

/// Buffers for [`stable_sort_desc`]. One per thread rather than one per picker,
/// because they only live for the duration of one call.
#[repr(C, align(32))]
struct SortScratch {
    /// Packed `(score, index)` keys, zero-padded to a multiple of 32.
    keys: [i32; SORT_CAPACITY + PAD_LANES],
    /// A copy of the list being sorted, read while its slots are overwritten.
    copy: [ExtMove; SORT_CAPACITY],
}

thread_local! {
    static SORT_SCRATCH: UnsafeCell<SortScratch> = const {
        UnsafeCell::new(SortScratch {
            keys: [0; SORT_CAPACITY + PAD_LANES],
            copy: [ExtMove { mv: Move::none(), value: 0 }; SORT_CAPACITY],
        })
    };
}

/// The reference's `partial_insertion_sort` verbatim: the correctness oracle
/// for [`partial_insertion_sort`], and the path for short lists.
pub(super) fn insertion_partial(a: &mut [ExtMove], limit: i32) {
    if a.is_empty() {
        return;
    }
    let mut sorted_end = 0usize;
    for p in 1..a.len() {
        if a[p].value >= limit {
            let tmp = a[p];
            sorted_end += 1;
            a[p] = a[sorted_end];
            let mut q = sorted_end;
            while q != 0 && a[q - 1].value < tmp.value {
                a[q] = a[q - 1];
                q -= 1;
            }
            a[q] = tmp;
        }
    }
}
