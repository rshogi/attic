// swift-tools-version: 6.0
import PackageDescription

// Local development manifest, permanent: the root `Package.swift` is replaced by
// the URL-based one at release time. The binaries are not committed, so run
// `scripts/build-attic-xcframeworks.sh` before resolving this package.
// Consume with `.package(path: "<attic>/apple/AtticEngines")`.

/// One dynamic framework per evaluation network shape.
let engines = [
    "ArtemisAtticHCE",
    "ArtemisAtticHalfKP256",
    "ArtemisAtticSFNN1536",
    "ArtemisAtticKP256",
    "ArtemisAtticHalfKP768",
    "ArtemisAtticSirius",
    "ArtemisAtticNagisa3",
    "ArtemisAtticKA2048",
    "ArtemisAtticKA4096",
    "ArtemisAtticNagisa4",
    "ArtemisAtticP2Shogi",
]

let package = Package(
    name: "AtticEngines",
    platforms: [.iOS(.v18)],
    products: [.library(name: "AtticEngines", targets: engines)]
        + engines.map { .library(name: $0, targets: [$0]) },
    targets: engines.map { .binaryTarget(name: $0, path: "../../Frameworks/\($0).xcframework") }
)
