// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "GigaSTT",
    platforms: [
        .iOS("15.1"),
        .macOS("13.4")
    ],
    products: [
        .library(name: "GigaSTT", targets: ["GigaSTT"])
    ],
    targets: [
        // Prebuilt C-ABI static library, shipped as an xcframework attached to
        // a GitHub release by .github/workflows/ios-xcframework.yml.
        //
        // The `url:` and `checksum:` below are rewritten automatically by that
        // workflow on every release it runs for — do not edit them by hand.
        .binaryTarget(
            name: "GigasttFFI",
            url: "https://github.com/ekhodzitsky/gigastt/releases/download/v2.17.0/GigasttFFI.xcframework.zip",
            checksum: "97718a3dde9b1678539a7ec095de6d52da691c4340b093db5df20ba55542a185"
        ),
        // --- Local development -------------------------------------------------
        // To build against a locally produced xcframework instead of the
        // released zip, comment out the `.binaryTarget(... url: ...)` above and
        // uncomment the path form below, then drop GigasttFFI.xcframework next
        // to this Package.swift:
        //
        // .binaryTarget(
        //     name: "GigasttFFI",
        //     path: "GigasttFFI.xcframework"
        // ),
        // -----------------------------------------------------------------------
        .target(
            name: "GigaSTT",
            dependencies: ["GigasttFFI"],
            // Cargo's native link directives for the static ONNX Runtime
            // archive do not propagate through the XCFramework. Match the
            // platform consumer link used by the archive qualification.
            linkerSettings: [
                .linkedLibrary("c++"),
                .linkedLibrary("iconv"),
                .linkedFramework("Foundation"),
                .linkedFramework("CoreML")
            ]
        )
    ]
)
