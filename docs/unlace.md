# WebM/Matroska Opus demuxing

Standard file-enabled builds use the published Unlace 0.2.5 sequential
demuxer for supported WebM/Matroska Opus files. They also use Unlace and
Syom for supported Matroska AAC. The Opus route does not change raw PCM
WebSocket recognition or Ogg/Opus decoding.

## Compatibility build

Strict admission and PCM trimming intentionally differ from the previous
Symphonia-based Opus route. Some previously accepted inputs are rejected,
including conflicting track sample-rate metadata and padding larger than the
declared block duration. There is no automatic fallback after recognition of
the selected Matroska Opus track, even on late decode errors.

To keep the previous Opus behavior, explicitly build from source:

```sh
cargo build --locked --release -p gigastt --features legacy-webm-opus
```

This applies to the entire executable (CLI, REST, SSE and jobs). Rust core and
native binding source builds can select the same `legacy-webm-opus` Cargo
feature on `gigastt-core`, `gigastt-ffi`, `gigastt-uniffi` or `gigastt-node`.
The historical `unlace` feature remains an alias enabling `file-decode`;
the explicit compatibility feature takes precedence if both are selected.
The compatibility feature does not change Matroska AAC or other codecs.
It is a build selection, not a runtime switch: prebuilt binaries and bindings
must be replaced with a corresponding compatibility build. Existing
producer-side malformed timing can also be corrected by a verified
timestamp-preserving remux; do not assume an arbitrary stream copy preserves
timestamps.

## Supported strict route

The adapter keeps the existing shared Opus packet splitter and Opura 0.2.14 decoder. It supports
one enabled mono/stereo Opus audio track with mapping family zero and zero output
gain. Other container formats and non-Opus WebM audio use the existing decoder.
The existing generic demuxer identifies the selected Matroska audio codec
before strict Opus parsing; routing is decided before emitting PCM.
Malformed recognized WebM, unsupported Opus parameters, discontinuous
timelines and truncated blocks return errors;
there is no fallback after decoding starts.

Unlike the compatibility WebM path, this adapter applies signed DiscardPadding to the
whole decoded block, then removes Opus pre-skip once across the stream, before
48 kHz mono PCM is resampled. CodecDelay is not subtracted a second time. The
container clock is checked against the untrimmed decoded frame count within one
container timestamp tick; later lace timestamps are not guessed. These choices
change output lengths and can reject files accepted by the previous demuxer.

After codec identification, Opus input is read sequentially without constructing
an encoded-file index or retaining complete PCM in the file-window path. The existing AAC classifier may perform generic
codec identification outside the strict reader's budget. The Opus route's
bounded raw codec probe may seek to existing SeekHead/Cues metadata;
its codec identification and strict header parsing share an 8 MiB
input-read budget (and strict header position limit). This is not a bound on
all generic identification reads. If the bounded codec identification fails
before selecting a track, the ordinary generic probe may identify a
different, known Matroska audio codec and use its existing route without
the strict reader's ceiling. A generic Opus selection or an unidentified
codec does not permit that recovery. No strict error after Opus selection
permits a generic retry. Encoded
blocks are limited to 1 MiB, packets to 64 KiB and lacing to 256 frames. The decoded interleaved block
has a separate ceiling of 256 × 5,760 frames (one or two channels); stereo decoder scratch holds at
most 5,760 frames per channel. Resampler staging and the requested output window
are additional bounded buffers. The existing `channels=split` API still returns
whole channel vectors and retains its separate whole-buffer duration ceiling.
It demuxes and decodes each packet once, then resamples each channel.

Duration limits count decoded frames before trimming. Cooperative cancellation
is checked between packet decoding, block completion and resampling calls;
it cannot interrupt a blocking local read or an active decoder call. A successful
unknown-size Segment EOF is not proof that its producer intended to finish.

A duration probe or layout-only mono channel scan remains a generic
metadata hint, not certification of strict admission or trailing checksum
integrity. Full decode drains the strict reader to completion.

The native tests exercise signed padding across laces, pre-skip across blocks,
mono/stereo file/bytes/channel paths, bounded window retention, duration limits,
cancellation and truncated tails. Existing fixture comparisons establish packet
and untrimmed same-decoder equality on the shared admitted subset, but strict
trim changes PCM and the historical libopus numeric gates remain unmet. With the current Opura
codec, 16 of 18 reconstructed files admit both demuxers, with matching packets
and untrimmed PCM and strict trim lengths matching FFmpeg on all 16. Two files
retain their strict admission differences. None of the 16 shared files meet
the original normalized RMSE limit of 0.0001 (range 0.000215–0.003826); maximum
absolute error remains below the original 0.001 limit. The previous codec
met both limits on 2 of 16. These comparisons hold the demuxer-independent
codec fixed within each run and do not attribute the codec/reference mismatch
to container parsing. Custom binary distributions enabling `file-decode` must include the full MIT
license from the pinned registry package, preserved in
`packaging/notices/unlace-0.2.5/LICENSE`. The historical independent numerical
gate remains unmet; enabling the strict route by default is an explicit
admission and trim policy, not evidence of numerical codec conformance,
performance superiority or transparent migration.
