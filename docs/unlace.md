# Experimental WebM/Matroska demuxing

Build with `cargo build --release --features unlace` to opt into the published
`unlace` 0.2.5 sequential demuxer for WebM/Matroska Opus files. This feature is
**off by default**. It enables file decoding and is forwarded by the server crate
to the core crate. It does not change raw PCM WebSocket recognition.
Standard file-enabled builds already use Unlace for supported Matroska AAC;
the opt-in feature only changes the Opus route.

The adapter keeps the existing shared Opus packet splitter and Opura 0.2.14 decoder. It supports
one enabled mono/stereo Opus audio track with mapping family zero and zero output
gain. Other container formats and non-Opus WebM audio use the existing decoder.
The existing demuxer identifies the audio codec before strict Opus parsing;
routing is decided before emitting PCM. Malformed recognized WebM, unsupported
Opus parameters, discontinuous timelines and truncated blocks return errors;
there is no fallback after decoding starts.

Unlike the legacy WebM path, this adapter applies signed DiscardPadding to the
whole decoded block, then removes Opus pre-skip once across the stream, before
48 kHz mono PCM is resampled. CodecDelay is not subtracted a second time. The
container clock is checked against the untrimmed decoded frame count within one
container timestamp tick; later lace timestamps are not guessed. These choices
change output lengths and can reject files accepted by the default demuxer.

After codec identification, Opus input is read sequentially without constructing
an encoded-file index or retaining complete PCM in the file-window path. The
initial legacy probe may seek to existing SeekHead/Cues metadata, which is
discarded before strict decoding. Codec identification and strict header parsing share an 8 MiB input-read budget
(and strict header position limit). This opt-in ceiling can reject unusual
non-Opus Matroska headers before the codec is identified. Encoded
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
`packaging/notices/unlace-0.2.5/LICENSE`. This feature
is experimental: no ASR quality, performance superiority or transparent migration
guarantee is implied.
