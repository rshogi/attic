//! The active features of one position and perspective as a bitset, for the shapes whose
//! features all sit in one block per own-king square.

use super::*;

/// Offsets a feature can have within one own-king bucket: every shape's index
/// is `bucket_base + offset` with the offset below this (`encode_feature` adds
/// `p_adj < FE_END + 2 * SQ_NB` to a base that depends only on the own king).
const BUCKET_FEATURES: usize =
    FE_END + 2 * SQ_NB + if cfg!(feature = "sfnn_ka2") { SQ_NB } else { 0 };
const BUCKET_WORDS: usize = BUCKET_FEATURES.div_ceil(64);
const _: () = assert!(E_KING <= BUCKET_FEATURES);

/// The active-feature multiset of one position and perspective, as a bitset over
/// the offsets within its own-king bucket, plus the count of padding copies.
///
/// The multiset difference of two such sets is a few word operations, where the
/// list form had to sort both lists first. That is possible because the only
/// repeated feature is the `BONA_PIECE_ZERO` padding (see
/// [`active_features`]), which is offset `0` and counted rather than stored; a
/// real feature never has offset `0`, and no two real ones coincide.
///
/// Only two sets from the **same bucket** (same perspective and own-king
/// square, hence the same `base`) can be compared, which is exactly how the
/// finny table uses them.
#[derive(Clone, Debug)]
pub(crate) struct FeatureSet {
    bits: [u64; BUCKET_WORDS],
    /// Index of offset `0`: the bucket's `BONA_PIECE_ZERO` feature.
    base: FeatureIndex,
    /// Copies of the offset-`0` padding feature in the multiset.
    padding: u32,
}

impl FeatureSet {
    pub(crate) fn new() -> Self {
        FeatureSet {
            bits: [0; BUCKET_WORDS],
            base: 0,
            padding: 0,
        }
    }

    /// Overwrite `self` with the multiset [`active_features`] would list for
    /// `pos` and `perspective`.
    ///
    /// # Panics
    /// Panics if `pos` is missing `perspective`'s king, or (an invariant
    /// violation) if a feature falls outside its bucket's offset range.
    pub(crate) fn fill(&mut self, pos: &Position, perspective: Color) {
        let (sq_k_code, mirror) = king_code(pos, perspective);
        let base = encode_feature(sq_k_code, BONA_PIECE_ZERO);
        let bits = &mut self.bits;
        *bits = [0; BUCKET_WORDS];
        let mut real = 0usize;
        scan_active(pos, perspective, sq_k_code, mirror, |feature| {
            // An index below `base` wraps to a huge offset and trips the bounds
            // check below rather than setting a wrong bit.
            let offset = feature.wrapping_sub(base) as usize;
            debug_assert!(offset != 0, "a real feature coincides with the padding");
            debug_assert_eq!(
                bits[offset / 64] >> (offset % 64) & 1,
                0,
                "two real features coincide"
            );
            bits[offset / 64] |= 1u64 << (offset % 64);
            real += 1;
        });
        debug_assert!(real <= MAX_ACTIVE_FEATURES);
        self.base = base;
        self.padding = MAX_ACTIVE_FEATURES.saturating_sub(real) as u32;
    }

    /// The multiset as an ascending list, padding first -- the order
    /// [`changed_indices_into`] works in.
    #[cfg(test)]
    pub(crate) fn to_indices(&self) -> Vec<FeatureIndex> {
        let mut out = vec![self.base; self.padding as usize];
        for (word_index, &word) in self.bits.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                let offset = word_index * 64 + word.trailing_zeros() as usize;
                out.push(self.base + offset as FeatureIndex);
                word &= word - 1;
            }
        }
        out
    }
}

/// Multiset difference of two [`FeatureSet`]s of the same bucket:
/// `removed = before - after`, `added = after - before`. Both come out in
/// ascending index order with the padding first, which is exactly what
/// [`changed_indices_into`] returns for the two equivalent lists, so a caller
/// can swap one for the other without the result changing in any way.
///
/// # Panics
/// Panics if the sets are from different buckets.
pub(crate) fn diff_feature_sets(
    before: &FeatureSet,
    after: &FeatureSet,
    removed: &mut Vec<FeatureIndex>,
    added: &mut Vec<FeatureIndex>,
) {
    assert_eq!(
        before.base, after.base,
        "feature sets from different buckets"
    );
    removed.clear();
    added.clear();
    let base = before.base;
    for _ in after.padding..before.padding {
        removed.push(base);
    }
    for _ in before.padding..after.padding {
        added.push(base);
    }
    for word_index in 0..BUCKET_WORDS {
        let (b, a) = (before.bits[word_index], after.bits[word_index]);
        let diff = b ^ a;
        if diff == 0 {
            continue;
        }
        let mut gone = b & diff;
        let mut new = a & diff;
        while gone != 0 {
            let offset = word_index * 64 + gone.trailing_zeros() as usize;
            removed.push(base + offset as FeatureIndex);
            gone &= gone - 1;
        }
        while new != 0 {
            let offset = word_index * 64 + new.trailing_zeros() as usize;
            added.push(base + offset as FeatureIndex);
            new &= new - 1;
        }
    }
}
