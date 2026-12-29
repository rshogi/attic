// swift-tools-version: 6.0
import PackageDescription

// Local development manifest, permanent: the root `Package.swift` is replaced by
// the URL-based one at release time. The binaries are not committed, so run
// `scripts/build-attic-xcframeworks.sh` before resolving this package.
// Consume with `.package(path: "<attic>/apple/AtticEngines")`.

/// One dynamic framework per neural network shape. HCE is built locally but is not a product.
let engines = [
    "halfkp128x2_32_32",
    "halfkp256x2_32_32",
    "halfkahm2_1536_15_32_k3k3",
    "kp256x2_32_32",
    "halfkp768x2_16_64",
    "halfkp1024x2_8_32",
    "halfkp512x2_8_64",
    "halfkpe9_256x2_32_32",
    "halfkahm2_threat_1024_15_64_8gp",
    "halfkahm2txd_768_15_32_k3k3",
    "halfkahm2_1024_15_64_progress8kpabs",
    "halfkahm2_1024_15_64_progress8ek",
    "ka2_2048_8_64_progress8x",
    "ka2_4096_8_64_progress8x",
    "halfkahm2_2304_15_64_progress8ek",
    "halfkahm_1024_15_32_opn_kh",
    "halfkahm2_threat_1024_32_32_progress8",
    "aonly_1024_i8_progress8",
]

let package = Package(
    name: "AtticEngines",
    platforms: [.iOS(.v17)],
    products: [.library(name: "AtticEngines", targets: engines)]
        + engines.map { .library(name: $0, targets: [$0]) },
    targets: engines.map { .binaryTarget(name: $0, path: "../../Frameworks/\($0).xcframework") }
)
