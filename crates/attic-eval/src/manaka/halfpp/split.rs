//! [`HalfMode::Split`](super::HalfMode::Split): the accumulator keeps the others in two lists by owner, and a
//! touch reads one list against the blocks of M and the other against the blocks of S, which is held square.

use std::arch::x86_64::*;

use crate::tokens::{FeatureIndex, MAX_ACTIVE_FEATURES, other_frame};

use super::super::cache::TokenList;
use super::{CHUNK, KW, M_BYTES, OWN, PAIR, ROW, S_AT, S_BYTES, first_side_token};

/// Tables built for [`HalfMode::Split`](super::HalfMode::Split), as
/// [`HalfPairs::as_split`](super::HalfPairs::as_split) gives them: only it makes one, so a
/// `SplitTable` is one whose S is square.
#[derive(Clone, Copy)]
pub(crate) struct SplitTable<'a>(pub(super) &'a [u16]);

impl SplitTable<'_> {
    /// The pair totals of `token` against the tokens `split` holds, in the frames `update` names (the others'
    /// channels are zero): the pairs of the other side's pieces into both frames and then the pairs of the
    /// token's own side into its own frame, each in two totals in turn, as `blend_lists::totals_scalar` has them.
    #[inline]
    pub(crate) fn totals(
        self,
        token: FeatureIndex,
        split: &Split,
        folded: [bool; 2],
        update: [bool; 2],
    ) -> [f32; ROW] {
        let mut out = [0.0f32; ROW];
        // SAFETY: this module is compiled only for a build that enables AVX2 and F16C; the tables are split
        // ones (only `as_split` makes a `SplitTable`), and every offset a list holds is a block of M or of S
        // inside them (see `Split`). `out` is `ROW` floats, eight to a register; the stores are unaligned.
        unsafe {
            let totals = self.registers(token, split, folded, update);
            for (chunk, total) in out.as_chunks_mut::<8>().0.iter_mut().zip(totals) {
                _mm256_storeu_ps(chunk.as_mut_ptr(), total);
            }
        }
        out
    }

    /// [`Self::totals`] times `sign` added to the pair sums of the frames `update` names, from the registers
    /// the totals are in: what storing them and adding each frame's channels (`pair::add_frame`) gives, to the
    /// bit, without the store, the reload and the call.
    #[inline]
    pub(crate) fn touch(
        self,
        sums: &mut [Vec<f64>; 2],
        token: FeatureIndex,
        split: &Split,
        sign: f64,
        folded: [bool; 2],
        update: [bool; 2],
    ) {
        // SAFETY: as in `totals`; each sum is checked to be `PAIR` long before its four registers are loaded
        // and stored, unaligned.
        unsafe {
            let totals = self.registers(token, split, folded, update);
            let sign = _mm256_set1_pd(sign);
            for (frame, sum) in sums.iter_mut().enumerate() {
                if !update[frame] {
                    continue;
                }
                let sum: &mut [f64; PAIR] = sum
                    .as_mut_slice()
                    .try_into()
                    .expect("a pair sum is PAIR long");
                let at = sum.as_mut_ptr();
                for g in 0..2 {
                    let total = totals[frame * 2 + g];
                    let halves = [
                        _mm256_cvtps_pd(_mm256_castps256_ps128(total)),
                        _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(total)),
                    ];
                    for (h, half) in halves.into_iter().enumerate() {
                        let p = at.add(g * 8 + h * 4);
                        _mm256_storeu_pd(
                            p,
                            _mm256_add_pd(_mm256_loadu_pd(p), _mm256_mul_pd(sign, half)),
                        );
                    }
                }
            }
        }
    }

    /// The totals of [`Self::totals`], eight channels to a register: black's two, then white's.
    ///
    /// # Safety
    /// As [`split_avx2`].
    #[inline]
    unsafe fn registers(
        self,
        token: FeatureIndex,
        split: &Split,
        folded: [bool; 2],
        update: [bool; 2],
    ) -> [__m256; 4] {
        let base = self.0.as_ptr().cast::<u8>();
        // SAFETY: the caller's.
        unsafe {
            match update {
                [true, true] => split_avx2::<true, true>(base, token, split, folded),
                [true, false] => split_avx2::<true, false>(base, token, split, folded),
                [false, true] => split_avx2::<false, true>(base, token, split, folded),
                [false, false] => [_mm256_setzero_ps(); 4],
            }
        }
    }
}

/// The tokens present, as the black frame numbers them, in two lists by owner (`theirs` 0 and 1), each entry
/// the token's own number (`KW`): the kind and square, or the hand slot, as its owner's frame reads it.
///
/// A touch of a token of owner `s` reads the other owner's list against its blocks of M and its own owner's list
/// against its blocks of S, and the offsets are a shift or a product of the numbers: no token is looked up
/// and no pair is told apart. The lists are moved as `active` is, a token taken out before its rows are and put
/// in after, so a touch sees the others present. 162 bytes, which a derive copies with its parent's sums.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Split {
    own: [[u16; MAX_ACTIVE_FEATURES]; 2],
    len: [u8; 2],
}

impl Default for Split {
    fn default() -> Self {
        Split::new()
    }
}

impl Split {
    pub(crate) const fn new() -> Split {
        Split {
            own: [[0; MAX_ACTIVE_FEATURES]; 2],
            len: [0; 2],
        }
    }

    /// The owner of `token` and its own number.
    #[inline]
    fn entry(token: FeatureIndex) -> (usize, u16) {
        let kw = KW[token as usize];
        ((kw >> 16) as usize, (kw & 0xFFFF) as u16)
    }

    /// The lists of `tokens`, in their order.
    pub(crate) fn from_tokens(tokens: &[FeatureIndex]) -> Split {
        let mut split = Split::new();
        for &token in tokens {
            split.push(token);
        }
        split
    }

    /// # Panics
    /// Panics if an owner already has [`MAX_ACTIVE_FEATURES`] tokens.
    #[inline]
    pub(crate) fn push(&mut self, token: FeatureIndex) {
        let (side, own) = Self::entry(token);
        let at = usize::from(self.len[side]);
        self.own[side][at] = own;
        self.len[side] += 1;
    }

    /// Take `token` out, moving its owner's last token into its place.
    ///
    /// # Panics
    /// Panics if `token` is not in the lists.
    #[inline]
    pub(crate) fn remove(&mut self, token: FeatureIndex) {
        let (side, own) = Self::entry(token);
        let len = usize::from(self.len[side]);
        // SAFETY: this module is compiled only for a build that enables AVX2 for the CPU it runs on.
        let at = unsafe { find_avx2(&self.own[side], len, own) }
            .expect("a token taken out of the lists is in them");
        self.own[side][at] = self.own[side][len - 1];
        self.len[side] -= 1;
    }

    /// The tokens the lists hold, as the black frame numbers them: owner 0's, then owner 1's, each in its
    /// list's order.
    pub(in crate::manaka) fn black_tokens(&self) -> TokenList {
        let mut list = TokenList::new();
        for side in 0..2 {
            for &own in self.same(side) {
                let token = first_side_token(usize::from(own));
                list.push(if side == 0 { token } else { other_frame(token) });
            }
        }
        list
    }

    /// Owner `side`'s tokens, as their own numbers.
    #[inline]
    pub(crate) fn same(&self, side: usize) -> &[u16] {
        &self.own[side][..usize::from(self.len[side])]
    }
}

const _: () = assert!(
    MAX_ACTIVE_FEATURES == 40,
    "find_avx2 reads a list as 16 + 16 + 8 entries"
);

/// Where `own` is among the first `len` entries of `list`, the first place it is: what `iter().position` finds,
/// in three compares. The entries from `len` on are what removals left there and may hold `own`, so they are
/// masked off.
///
/// # Safety
/// The running CPU must support AVX2.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn find_avx2(
    list: &[u16; MAX_ACTIVE_FEATURES],
    len: usize,
    own: u16,
) -> Option<usize> {
    debug_assert!(len <= MAX_ACTIVE_FEATURES);
    let p = list.as_ptr();
    let key = _mm256_set1_epi16(own as i16);
    // SAFETY: 16 + 16 + 8 entries are the 40 of `list`; the loads are unaligned.
    let (a, b, c) = unsafe {
        (
            _mm256_loadu_si256(p.cast()),
            _mm256_loadu_si256(p.add(16).cast()),
            _mm_loadu_si128(p.add(32).cast()),
        )
    };
    // Two bits an entry: entries 0 to 31 in `low`, 32 to 39 in `high`.
    let low = u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi16(a, key)) as u32)
        | u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi16(b, key)) as u32) << 32;
    let high = u64::from(_mm_movemask_epi8(_mm_cmpeq_epi16(c, _mm256_castsi256_si128(key))) as u32);
    let low = low
        & if len >= 32 {
            u64::MAX
        } else {
            (1u64 << (2 * len)) - 1
        };
    let high = high & ((1u64 << (2 * len.saturating_sub(32))) - 1);
    if low != 0 {
        Some(low.trailing_zeros() as usize / 2)
    } else if high != 0 {
        Some(32 + high.trailing_zeros() as usize / 2)
    } else {
        None
    }
}

/// [`SplitTable::totals`] for the frames `B` (black) and `W` (white), eight channels to a register.
///
/// # Safety
/// The running CPU must support AVX2 and F16C, and `base` must be the first block of tables built for
/// [`HalfMode::Split`](super::HalfMode::Split).
#[target_feature(enable = "avx2,f16c")]
unsafe fn split_avx2<const B: bool, const W: bool>(
    base: *const u8,
    token: FeatureIndex,
    split: &Split,
    folded: [bool; 2],
) -> [__m256; 4] {
    let kw = KW[token as usize];
    let (own, side) = ((kw & 0xFFFF) as usize, (kw >> 16) as usize);
    let other = 1 - side;
    // The touched token's part of the offsets of its blocks of M: `x · OWN · 128` if it is owner 0's, `y · 128`
    // if it is owner 1's, and each frame's chunk in the block's row of its fold.
    let m = if side == 0 {
        own * OWN * M_BYTES
    } else {
        own * M_BYTES
    };
    let fold = folded.map(usize::from);
    // SAFETY: inside the tables, as the caller says.
    let (black, white) = unsafe {
        (
            base.add(m + fold[0] * ROW * 2),
            base.add(m + fold[1] * ROW * 2 + CHUNK),
        )
    };
    let cross = split.same(other);
    // The other token's part of a block of M: `y · 128` for an owner-1 other, `x · OWN · 128` for an owner-0 one.
    let stride = if side == 0 { M_BYTES } else { OWN * M_BYTES };
    let mut even = [_mm256_setzero_ps(); 4];
    let mut odd = [_mm256_setzero_ps(); 4];
    let add = |totals: &mut [__m256; 4], own: u16| {
        let at = usize::from(own) * stride;
        // SAFETY: `at` is the other token's part of a block of M inside the tables; each chunk is sixteen
        // halves, and the loads are unaligned.
        unsafe {
            if B {
                let b = black.add(at);
                totals[0] = _mm256_add_ps(totals[0], _mm256_cvtph_ps(_mm_loadu_si128(b.cast())));
                totals[1] = _mm256_add_ps(
                    totals[1],
                    _mm256_cvtph_ps(_mm_loadu_si128(b.add(16).cast())),
                );
            }
            if W {
                let w = white.add(at);
                totals[2] = _mm256_add_ps(totals[2], _mm256_cvtph_ps(_mm_loadu_si128(w.cast())));
                totals[3] = _mm256_add_ps(
                    totals[3],
                    _mm256_cvtph_ps(_mm_loadu_si128(w.add(16).cast())),
                );
            }
        }
    };
    let (pairs, last) = cross.as_chunks::<2>();
    for &[a, b] in pairs {
        add(&mut even, a);
        add(&mut odd, b);
    }
    for &a in last {
        add(&mut even, a);
    }
    let mut out: [__m256; 4] = std::array::from_fn(|g| _mm256_add_ps(even[g], odd[g]));
    // The pairs of the token's own side, which only its own frame reads.
    if (side == 0 && B) || (side == 1 && W) {
        // SAFETY: inside the tables, as the caller says.
        let s = unsafe { base.add(S_AT + own * OWN * S_BYTES + fold[side] * CHUNK) };
        let same = split.same(side);
        let mut even = [_mm256_setzero_ps(); 2];
        let mut odd = [_mm256_setzero_ps(); 2];
        let one = |totals: &mut [__m256; 2], other: u16| {
            // SAFETY: `other · 64` is the other token's part of a block of S inside the tables; the loads are
            // unaligned.
            unsafe {
                let at = s.add(usize::from(other) * S_BYTES);
                totals[0] = _mm256_add_ps(totals[0], _mm256_cvtph_ps(_mm_loadu_si128(at.cast())));
                totals[1] = _mm256_add_ps(
                    totals[1],
                    _mm256_cvtph_ps(_mm_loadu_si128(at.add(16).cast())),
                );
            }
        };
        let (pairs, last) = same.as_chunks::<2>();
        for &[a, b] in pairs {
            one(&mut even, a);
            one(&mut odd, b);
        }
        for &a in last {
            one(&mut even, a);
        }
        for (g, (e, o)) in even.into_iter().zip(odd).enumerate() {
            out[side * 2 + g] = _mm256_add_ps(out[side * 2 + g], _mm256_add_ps(e, o));
        }
    }
    out
}
