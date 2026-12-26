// Exactly one shape is selected at build time. `cfg` cannot count, so the
// exclusion is spelled as a chain: each guard names one shape against every
// shape declared after it, which is one guard per shape rather than one for
// every pair. The internal features (`sfnn`, `sfnn_progress`, `nnue_standard`, ...)
// are not shapes and are left out of every list below: each is switched on by
// the shapes that share it, so counting it would reject the builds it exists to
// describe, and enabling one alone still falls into the first guard.
//
// Two families are spelled differently, because each has several shapes that
// would otherwise widen every guard above it. `hce` and `sym` stand for all of
// theirs in the pairwise lists: an HCE or a Manaka shape is exactly what the
// feature being on means. The first guard names the HCE shapes, but for Manaka
// `sym` itself: it alone selects nothing, and the count in `manaka/shape.rs`
// reports that. What separates the shapes *within* a family is counted by a
// `const` assertion there, beside the table of their dimensions: it does not grow
// with the square of the shapes the way a pairwise chain does, and Manaka alone
// has eight. And `hce_fit_qsearched` is a qualifier on a shape, not a
// shape, so it is in no list at all.
#[cfg(not(any(
    feature = "sfnn_halfkahm2_1536_15_32_k3k3",
    feature = "sfnn_ka2_2048_8_64_progress8x",
    feature = "sfnn_ka2_4096_8_64_progress8x",
    feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs",
    feature = "sfnn_halfkahm2_1024_15_64_progress8ek",
    feature = "sfnn_halfkahm2_2304_15_64_progress8ek",
    feature = "sfnn_halfkahm2_threat_1024_15_64_8gp",
    feature = "sfnn_halfkahm2txd_768_15_32_k3k3",
    feature = "nnue_kp_256x2_32_32",
    feature = "nnue_kp_128x2_32_32",
    feature = "nnue_halfkp_256x2_32_32",
    feature = "nnue_halfkp_128x2_32_32",
    feature = "nnue_halfkp_768x2_16_64",
    feature = "nnue_halfkp_1024x2_8_32",
    feature = "nnue_halfkp_512x2_8_64",
    feature = "nnue_halfkpe9_256x2_32_32",
    feature = "sym",
    feature = "hce_material_17",
    feature = "hce_mobility_107_57",
    feature = "p2nnue_halfkahm_1024_15_32_opn_kh",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly_1024_i8_progress8",
    feature = "sfnn_halfkahm_merged_threat_1024_16_64_progress8ek3"
)))]
compile_error!(
    "select a network: --features sfnn_halfkahm2_1536_15_32_k3k3, \
     sfnn_halfkahm2_1024_15_64_progress8kpabs, sfnn_halfkahm2_1024_15_64_progress8ek, \
     sfnn_halfkahm2_2304_15_64_progress8ek, sfnn_halfkahm2_threat_1024_15_64_8gp, \
     sfnn_halfkahm2txd_768_15_32_k3k3, \
     sfnn_ka2_2048_8_64_progress8x, sfnn_ka2_4096_8_64_progress8x, \
     nnue_kp_256x2_32_32, nnue_kp_128x2_32_32, nnue_halfkp_256x2_32_32, nnue_halfkp_128x2_32_32, nnue_halfkp_768x2_16_64, \
     nnue_halfkp_1024x2_8_32, nnue_halfkp_512x2_8_64, nnue_halfkpe9_256x2_32_32, one of the synn_* shapes listed in \
     attic-eval's Cargo.toml, hce_material_17, hce_mobility_107_57, p2nnue_halfkahm_1024_15_32_opn_kh, sfnn_halfkahm2_threat_1024_32_32_progress8 or aonly_1024_i8_progress8"
);

// A checking build of the threat shape's update; any other shape has nothing for it to force.
#[cfg(all(
    feature = "threat_force_refresh",
    not(any(
        feature = "sfnn_threat",
        feature = "sfnn_txd",
        feature = "nnue_halfkpe9"
    ))
))]
compile_error!(
    "`threat_force_refresh` rebuilds the accumulator of a shape whose features depend on \
     attacks (sfnn_halfkahm2_threat_1024_15_64_8gp, sfnn_halfkahm2txd_768_15_32_k3k3, \
     nnue_halfkpe9_256x2_32_32); no other shape has such an update to check"
);

#[cfg(all(
    feature = "sfnn_ka2",
    any(
        all(
            feature = "sfnn_ka2_2048_8_64_progress8x",
            feature = "sfnn_ka2_4096_8_64_progress8x"
        ),
        feature = "sfnn_halfkahm2_1536_15_32_k3k3",
        feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs",
        feature = "sfnn_halfkahm2_1024_15_64_progress8ek",
        feature = "sfnn_halfkahm2_2304_15_64_progress8ek",
        feature = "sfnn_threat",
        feature = "sfnn_txd",
        feature = "nnue_standard",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("the K-A2 SFNN shapes must be selected individually");

#[cfg(all(
    feature = "sfnn_halfkahm2_1536_15_32_k3k3",
    any(
        feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs",
        feature = "sfnn_halfkahm2_1024_15_64_progress8ek",
        feature = "sfnn_halfkahm2_2304_15_64_progress8ek",
        feature = "sfnn_halfkahm2_threat_1024_15_64_8gp",
        feature = "sfnn_halfkahm2txd_768_15_32_k3k3",
        feature = "nnue_kp_256x2_32_32",
        feature = "nnue_kp_128x2_32_32",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("sfnn_halfkahm2_1536_15_32_k3k3 is a different network from the rest; select one");

#[cfg(all(
    feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs",
    any(
        feature = "sfnn_halfkahm2_1024_15_64_progress8ek",
        feature = "sfnn_halfkahm2_2304_15_64_progress8ek",
        feature = "sfnn_halfkahm2_threat_1024_15_64_8gp",
        feature = "sfnn_halfkahm2txd_768_15_32_k3k3",
        feature = "nnue_kp_256x2_32_32",
        feature = "nnue_kp_128x2_32_32",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!(
    "sfnn_halfkahm2_1024_15_64_progress8kpabs is a different network from the rest; select one"
);

#[cfg(all(
    feature = "sfnn_halfkahm2_1024_15_64_progress8ek",
    any(
        feature = "sfnn_halfkahm2_2304_15_64_progress8ek",
        feature = "sfnn_halfkahm2_threat_1024_15_64_8gp",
        feature = "sfnn_halfkahm2txd_768_15_32_k3k3",
        feature = "nnue_kp_256x2_32_32",
        feature = "nnue_kp_128x2_32_32",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!(
    "sfnn_halfkahm2_1024_15_64_progress8ek is a different network from the rest; select one"
);

#[cfg(all(
    feature = "sfnn_halfkahm2_2304_15_64_progress8ek",
    any(
        feature = "sfnn_halfkahm2_threat_1024_15_64_8gp",
        feature = "sfnn_halfkahm2txd_768_15_32_k3k3",
        feature = "nnue_kp_256x2_32_32",
        feature = "nnue_kp_128x2_32_32",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!(
    "sfnn_halfkahm2_2304_15_64_progress8ek is a different network from the rest; select one"
);

#[cfg(all(
    feature = "sfnn_halfkahm2_threat_1024_15_64_8gp",
    any(
        feature = "sfnn_halfkahm2txd_768_15_32_k3k3",
        feature = "nnue_kp_256x2_32_32",
        feature = "nnue_kp_128x2_32_32",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!(
    "sfnn_halfkahm2_threat_1024_15_64_8gp is a different network from the rest; select one"
);

#[cfg(all(
    feature = "sfnn_halfkahm2txd_768_15_32_k3k3",
    any(
        feature = "nnue_kp_256x2_32_32",
        feature = "nnue_kp_128x2_32_32",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("sfnn_halfkahm2txd_768_15_32_k3k3 is a different network from the rest; select one");

#[cfg(all(
    feature = "nnue_kp_256x2_32_32",
    any(
        feature = "nnue_kp_128x2_32_32",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("nnue_kp_256x2_32_32 is a different network from the rest; select one");

#[cfg(all(
    feature = "nnue_kp_128x2_32_32",
    any(
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("nnue_kp_128x2_32_32 is a different network from the rest; select one");

#[cfg(all(
    feature = "nnue_halfkp_256x2_32_32",
    any(
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("nnue_halfkp_256x2_32_32 is a different network from the rest; select one");

#[cfg(all(
    feature = "nnue_halfkp_128x2_32_32",
    any(
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("nnue_halfkp_128x2_32_32 is a different network from the rest; select one");

#[cfg(all(
    feature = "nnue_halfkp_768x2_16_64",
    any(
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!("nnue_halfkp_768x2_16_64 is a different network from the rest; select one");

#[cfg(all(
    feature = "p2nnue",
    any(
        feature = "sym",
        feature = "hce",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!(
    "p2nnue_halfkahm_1024_15_32_opn_kh is a different evaluation from the rest; select one"
);

#[cfg(all(
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    any(feature = "sym", feature = "hce")
))]
compile_error!(
    "sfnn_halfkahm2_threat_1024_32_32_progress8 is a different evaluation from the rest; select one"
);

// The three newest standard shapes against every family and each other, so that no list above
// names them.
#[cfg(all(
    any(
        feature = "nnue_halfkp_1024x2_8_32",
        feature = "nnue_halfkp_512x2_8_64",
        feature = "nnue_halfkpe9_256x2_32_32"
    ),
    any(
        all(
            feature = "nnue_halfkp_1024x2_8_32",
            any(
                feature = "nnue_halfkp_512x2_8_64",
                feature = "nnue_halfkpe9_256x2_32_32"
            )
        ),
        all(
            feature = "nnue_halfkp_512x2_8_64",
            feature = "nnue_halfkpe9_256x2_32_32"
        ),
        feature = "nnue_kp",
        feature = "nnue_halfkp_256x2_32_32",
        feature = "nnue_halfkp_128x2_32_32",
        feature = "nnue_halfkp_768x2_16_64",
        feature = "sfnn",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"
    )
))]
compile_error!(
    "nnue_halfkp_1024x2_8_32, nnue_halfkp_512x2_8_64 and nnue_halfkpe9_256x2_32_32 are different \
     networks from the rest; select one"
);

// The A-only shape against every family at once, so that no list above names it.
#[cfg(all(
    feature = "aonly",
    any(
        feature = "sfnn",
        feature = "nnue_standard",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
        feature = "threat16"
    )
))]
compile_error!("aonly_1024_i8_progress8 is a different evaluation from the rest; select one");

// The merged-threat 1024x16x64 shape against every family at once.
#[cfg(all(
    feature = "threat16",
    any(
        feature = "sfnn",
        feature = "nnue_standard",
        feature = "sym",
        feature = "hce",
        feature = "p2nnue",
        feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
        feature = "aonly"
    )
))]
compile_error!(
    "sfnn_halfkahm_merged_threat_1024_16_64_progress8ek3 is a different evaluation from the rest; select one"
);

#[cfg(all(feature = "sym", feature = "hce"))]
compile_error!("a Manaka shape is a different evaluation from a hand-crafted one; select one");

#[cfg(all(feature = "hce_material_17", feature = "hce_mobility_107_57"))]
compile_error!("the two hand-crafted evaluations have different weights; select one");
