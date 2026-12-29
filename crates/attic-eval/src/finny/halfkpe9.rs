//! The finny table under HalfKPE9, whose feature sets are sorted lists the accumulator has
//! already made by the time it asks.

use attic_state::{Color, Position};

use super::FinnyCache;
use crate::features::{FeatureDiff, FeatureSet};
use crate::simd::transformer_kernel;
use crate::types::NnueNetwork;

impl FinnyCache {
    /// Rebuild `perspective`'s half for `pos` into `dst` through this cache, `active` being its
    /// feature set. Bit-identical to a from-scratch `refresh_perspective`.
    ///
    /// Attack counts can differ under most pieces between two visits of a king square, so an
    /// entry too far from `active` is rebuilt from the biases. Returns whether it was not.
    ///
    /// # Panics
    /// Panics if `pos` is missing `perspective`'s king.
    pub(crate) fn refresh_into_with_set(
        &mut self,
        net: &NnueNetwork,
        pos: &Position,
        perspective: Color,
        active: &FeatureSet,
        dst: &mut [i16],
    ) -> bool {
        self.track_network(net);
        let bucket = pos
            .king_square(perspective)
            .expect("position must have the perspective's king")
            .index() as usize;
        let entry = &mut self.entries[perspective.index()][bucket];
        let diff = entry
            .initialized
            .then(|| FeatureDiff::between(&entry.active, active))
            .filter(FeatureDiff::beats_rebuild);
        match &diff {
            Some(diff) => transformer_kernel::apply_diff_and_copy(
                &mut entry.accumulation,
                dst,
                &net.ft_weights,
                diff.added(),
                diff.removed(),
            ),
            None => transformer_kernel::refresh_and_copy(
                &mut entry.accumulation,
                dst,
                &net.ft_biases,
                &net.ft_weights,
                active.as_slice(),
            ),
        }
        entry.active.clone_from(active);
        entry.initialized = true;
        diff.is_some()
    }

    /// [`refresh_into_with_set`](Self::refresh_into_with_set), listing the features itself.
    #[cfg(test)]
    pub(crate) fn refresh_into(
        &mut self,
        net: &NnueNetwork,
        pos: &Position,
        perspective: Color,
        dst: &mut [i16],
    ) {
        let mut active = FeatureSet::new();
        active.fill(pos, perspective);
        self.refresh_into_with_set(net, pos, perspective, &active, dst);
    }
}
