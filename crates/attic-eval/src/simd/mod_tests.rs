use super::*;

#[test]
fn active_backend_follows_compile_time_target_features() {
    // Only the shape that has the AVX-512 kernels reports the SIMD backend;
    // every other shape runs the AVX2 or scalar kernels on the same target
    // features, and says so.
    let simd_build = cfg!(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni",
        feature = "sfnn_halfkahm2_1536_15_32_k3k3"
    ));
    let expected = if simd_build {
        Backend::Avx512Vnni
    } else {
        Backend::Scalar
    };
    assert_eq!(active_backend(), expected);
}

// Only a `-C target-cpu=native` build promises the host's features; under a
// fixed baseline (CI pins `x86-64-v3`) the scalar backend is correct on any
// CPU, a runner that happens to have AVX-512 VNNI included. The shape with
// the AVX-512 kernels is the one that must pick them up.
#[cfg(all(
    target_cpu_native,
    target_arch = "x86_64",
    feature = "sfnn_halfkahm2_1536_15_32_k3k3"
))]
#[test]
fn native_build_on_a_vnni_host_is_the_simd_build() {
    let has_vnni = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vnni");
    if has_vnni {
        assert_eq!(
            active_backend(),
            Backend::Avx512Vnni,
            "a `-C target-cpu=native` build on an AVX-512 VNNI host compiled \
             the scalar backend",
        );
    }
}
