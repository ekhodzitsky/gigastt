# GigaSTT for Swift

On-device Russian speech-to-text for iOS and macOS, powered by GigaAM v3 and
ONNX Runtime. No cloud APIs, no network calls at inference time, full privacy.

This package wraps the gigastt C ABI in a safe Swift interface. The native code
ships as a prebuilt `GigasttFFI.xcframework` (iOS device `arm64` + simulator
`arm64`/`x86_64` + macOS `arm64`). ONNX Runtime is statically linked into the
arm64 slices — there is no separate runtime to bundle there; the
x86_64-simulator slice is built with a deferred link instead (`-l onnxruntime`
is resolved at the consumer's app link, see
`.github/workflows/ios-xcframework.yml`).
The SwiftPM target declares the native consumer link dependencies libc++,
iconv, Foundation and CoreML. Intel simulator consumers must additionally
supply compatible ONNX Runtime libraries for their deferred link.

The package is published in two places: in the engine monorepo
(`packaging/swift`, for local path dependencies and development) and in the
[ekhodzitsky/gigastt-swift](https://github.com/ekhodzitsky/gigastt-swift)
mirror — the canonical remote install source. Mirror tags trail engine
releases (they are pushed per xcframework release, not for every engine tag),
so pin `from:` to a version that exists as a tag in the mirror (SwiftPM
requires `Package.swift` at the repository root, so the monorepo subdirectory
cannot be consumed via URL).

## Requirements

- iOS 15.1 or later, or macOS 13.4 or later (Apple Silicon)
  for source builds with the pinned ONNX Runtime 1.31.0 archives. The Apple
  build workflow and SwiftPM manifest use these deployment minimums.
- Xcode 15 or later (Swift 5.9 tools)

## Installation

### Swift Package Manager (Xcode)

File -> Add Package Dependencies, then enter the mirror repository URL:

```
https://github.com/ekhodzitsky/gigastt-swift
```

Add the `GigaSTT` product to your target.

### Package.swift

```swift
dependencies: [
    .package(url: "https://github.com/ekhodzitsky/gigastt-swift", from: "2.10.0")
],
targets: [
    .target(name: "MyApp", dependencies: [
        .product(name: "GigaSTT", package: "gigastt-swift")
    ])
]
```

### Local checkout (development)

To work against a local copy of the wrapper instead, clone the monorepo
(a sparse checkout keeps it small — only the package directory is
materialized):

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/ekhodzitsky/gigastt
cd gigastt
git sparse-checkout set packaging/swift
```

In Xcode: File -> Add Package Dependencies... -> Add Local... -> select the
`packaging/swift` directory, then add the `GigaSTT` product to your target.

Or from another `Package.swift`:

```swift
dependencies: [
    .package(path: "/path/to/gigastt/packaging/swift")
],
targets: [
    .target(name: "MyApp", dependencies: [
        .product(name: "GigaSTT", package: "GigaSTT")
    ])
]
```

The prebuilt `GigasttFFI.xcframework` is fetched from GitHub releases in both
modes: the `url:`/`checksum:` in `Package.swift` are rewritten automatically
by `.github/workflows/ios-xcframework.yml` on every xcframework release, so
no manual edits are ever needed.

## Shipping the model

The xcframework contains only the inference code. The GigaAM v3 model
(~310 MiB for the current main ONNX bundle) is not embedded — download it once on a
developer machine and bundle the directory with your app (or fetch it on
first launch and cache it).

Download the prequantized model with the gigastt CLI:

```sh
gigastt download --skip-diarization
```

This writes the model directory to `~/.gigastt/models/`. Copy that directory
into your app bundle as a folder reference (so the file layout is preserved),
then pass its on-device path to `Engine(modelDir:)`.

```swift
import GigaSTT

guard let modelDir = Bundle.main.url(
    forResource: "models", withExtension: nil
)?.path else {
    fatalError("bundle the model directory as a folder reference")
}

// poolSize: 1 is the on-device default (~46 MB resident / ~277 MB ps RSS).
let engine = try Engine(modelDir: modelDir, poolSize: 1)
```

## File transcription

```swift
// Path is relative to the current working directory; absolute paths and ".."
// are rejected by the engine.
let text = try engine.transcribeFile(path: "audio.wav")
print(text)
```

## Live streaming

Feed little-endian mono PCM16 chunks at your capture sample rate. Audio is
resampled to 16 kHz internally. This is buffered/chunked over an offline
RNN-T (not batch-equal WER; see [docs/benchmarks.md](../../docs/benchmarks.md#streaming-measurement-protocol)).

```swift
let stream = try Stream(engine: engine)

// pcm16: Data of little-endian Int16 mono samples at 48 kHz.
for segment in try stream.processChunk(pcm16, sampleRate: 48000) {
    print(segment.text, segment.isFinal)
}

// Drain the tail at end-of-stream.
for segment in try stream.flush() {
    print(segment.text)
}
```

`processChunk` and `flush` return `[TranscriptSegment]`, where each segment
carries `text`, `words` (per-word `start`/`end`/`confidence` and an optional
`speaker`), `isFinal`, and a `timestamp`.

## Memory management

`Engine` and `Stream` own their native handles and free them in `deinit`.
Strings returned by the C ABI are copied and freed internally — there is
nothing to release manually.

## Source-build qualification

Maintainers can dispatch the iOS XCFramework workflow on a chosen source ref
with `qualification_only=true` and an empty release tag:

```sh
gh workflow run ios-xcframework.yml --ref main -f qualification_only=true
```

The workflow builds the exact dispatch commit, assembles the XCFramework
slices, links actual arm64 iOS device and simulator consumers against their
SDKs, runs the macOS local consumer smoke, checks packaged decoder notices
when present, and uploads `gigastt-xcframework-qualification` with its ZIP and
source/checksum receipt to the workflow run. This mode performs no release
attachment, signing, SwiftPM manifest update or mirror push. It verifies source
assembly, arm64 iOS SDK linkage and the macOS missing-model smoke. The Intel
simulator slice is checked for assembly. iOS device and simulator inference
require their own runtime tests. To publish an XCFramework, supply the
existing release tag with qualification disabled.

## License

MIT. See the repository root for details.
