//! The kernels of a build with none of AVX2, AVX-512, WASM SIMD128 and NEON.

/// Feature-transformer accumulate/update kernels.
pub mod transformer_kernel {
    #[cfg(feature = "sfnn_threat")]
    pub use super::super::scalar::apply_threat_rows;
    #[allow(unused_imports)]
    pub use super::super::scalar::{
        add_features, add_sub_features, add_sub_sub_features, derive_features, sub_features,
    };
    use crate::features::FeatureIndex;

    /// Update `entry_acc` in place with `added`/`removed` and copy to `dst`.
    #[inline]
    pub fn apply_diff_and_copy(
        entry_acc: &mut [i16],
        dst: &mut [i16],
        weights: &[i16],
        added: &[FeatureIndex],
        removed: &[FeatureIndex],
    ) {
        sub_features(entry_acc, weights, removed);
        add_features(entry_acc, weights, added);
        dst.copy_from_slice(entry_acc);
    }

    /// Rebuild `entry_acc` from `biases` + `indices` and copy to `dst`.
    #[inline]
    pub fn refresh_and_copy(
        entry_acc: &mut [i16],
        dst: &mut [i16],
        biases: &[i16],
        weights: &[i16],
        indices: &[FeatureIndex],
    ) {
        entry_acc.copy_from_slice(biases);
        add_features(entry_acc, weights, indices);
        dst.copy_from_slice(entry_acc);
    }
}

/// Output-transform and layer kernels.
pub mod post_ft_kernel {
    #[cfg(feature = "sfnn_threat")]
    pub use super::super::scalar_post_ft::ewm_one_perspective_file_scale;
    #[cfg(feature = "sfnn_txd")]
    pub use super::super::scalar_post_ft::ewm_one_perspective_txd;
    #[allow(unused_imports)]
    pub use super::super::scalar_post_ft::{
        affine, affine_u7, affine_u7_wide, clipped_relu, ewm_one_perspective, sqr_clipped_relu,
    };

    /// Clamp each `i16` lane of `half` to a `[0, 127]` byte.
    #[inline]
    #[allow(dead_code)]
    pub fn clip_i16_to_u7(half: &[i16], out: &mut [u8]) {
        for (slot, &v) in out.iter_mut().zip(half) {
            *slot = v.clamp(0, 127) as u8;
        }
    }

    /// Squared + linear clipped ReLU of `fc_0_out[..hidden1]`, one after the other in `fc_1_in`.
    #[inline]
    #[allow(dead_code)]
    pub fn sqr_and_clipped_relu_into(fc_0_out: &[i32], fc_1_in: &mut [u8], hidden1: usize) {
        let (sqr, linear) = fc_1_in.split_at_mut(hidden1);
        sqr_clipped_relu(&fc_0_out[..hidden1], sqr);
        clipped_relu(&fc_0_out[..hidden1], &mut linear[..hidden1]);
    }
}
