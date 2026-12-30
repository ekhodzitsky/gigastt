# CLI Reference

Start with `gigastt transcribe recording.wav` or `gigastt serve`. Use `-h` for
common options. Run `gigastt help serve` or `gigastt help transcribe` for every option.
For installation and more examples, see the [README](../README.md).

Most flags have a matching `GIGASTT_*` environment variable (noted on each
option). A few are CLI-only — notably `--pool-size`.

```
gigastt [OPTIONS] <COMMAND>

Options:
  --log-level <LEVEL>    Log level [default: info]
  --offline              Air-gapped mode (env: GIGASTT_OFFLINE=1): refuse every
                         network fetch — model download, punctuation /
                         diarization / VAD auto-fetch — with an error naming
                         the missing file instead of a connect timeout
  --model-family <FAMILY>  Explicit family: gigaam_v3 (legacy default), gigaam_v4,
                         or gigaam_multilingual_v2.
                         Env: GIGASTT_MODEL_FAMILY.
  --model-head <HEAD>     Required for v4 (rnnt or ctc). Multilingual-v2 uses rnnt. Env: GIGASTT_MODEL_HEAD.
  --transcript-style <STYLE>  Explicit v4 style: raw | e2e.
                         Env: GIGASTT_TRANSCRIPT_STYLE.
  --model-precision <PRECISION>  Optional for GigaAM v4 and Multilingual-v2. Only fp32 is supported.
                         Env: GIGASTT_MODEL_PRECISION.
  --language-hint <TAGS> Multilingual-v2 conditioning (auto or hyphen-separated tags).
                         Env: GIGASTT_LANGUAGE_HINT. Default: auto in that family only.
  --v4-mkl-runtime-dir <PATH>  Optional MKL override on portable builds.
                         Env: GIGASTT_V4_MKL_RUNTIME_DIR.

Commands:
  serve        Start STT server
  download     Download lean INT8 model (~310 MiB; default)
  transcribe   Transcribe audio file (offline)
  transcribe-batch  Transcribe every audio file in a directory (offline)
  watch        Watch a directory and transcribe new/changed audio files
  quantize     Quantize encoder to INT8 (requires quantize feature; default on)
  cache-gc     Prune stale ORT optimized graphs and stale CoreML compiled-model
               caches; optional content-hash dedupe

gigastt serve [OPTIONS]
  --port <PORT>             Listen port [default: 9876]
  --host <HOST>             Bind address [default: 127.0.0.1]
  --model-dir <DIR>         Model directory [default: ~/.gigastt/models]
  --v4-file-vad-model <PATH>  Optional verified GigaAM VAD ONNX for explicit raw v4 RNNT
                             FP32 server files. Env: GIGASTT_V4_FILE_VAD_MODEL.
  --optimized-cache-dir <PATH>  ORT optimized-graph cache directory
                            [default: <model-dir>/optimized_cache]. Where the
                            CPU encoder writes/reads its *_optimized.ort graphs.
                            If the directory cannot be created or is not
                            writable, the server logs a warning and starts
                            without the cache (slower cold start, higher
                            per-session RAM) instead of failing.
                            Env: GIGASTT_OPTIMIZED_CACHE_DIR.
  --model-variant <V>       Recognition head: rnnt | e2e_rnnt | ml_ctc | ml_ctc_large.
                            Omit to use the model already installed; fresh installs
                            default to rnnt (lower WER, no punctuation). e2e_rnnt keeps
                            punctuation/casing/ITN. ml_ctc / ml_ctc_large are the GigaAM
                            Multilingual charwise-CTC heads (220M / 600M encoder,
                            ru/en/kk/ky/uz, bare lowercase). ml_ctc is a speed SKU
                            (~1.3× faster than rnnt, RTF 0.032 vs 0.043), not a
                            lean-RAM SKU (ready RSS ≈ rnnt).
                            Env: GIGASTT_MODEL_VARIANT.
  --execution-provider <P>  ORT execution provider: auto | cpu | coreml | cuda
                            [default: auto]. auto uses the provider compiled into
                            this binary and may fall back to CPU if CoreML or CUDA
                            cannot run. cpu, coreml, and cuda are exact: boot fails
                            when that provider is not in the build, or when warmup
                            would otherwise move the whole pool onto CPU. The
                            provider that actually loaded is logged as
                            `execution provider bound` and returned by GET /v1/models
                            as `execution_provider`. Env: GIGASTT_EXECUTION_PROVIDER.
  --punctuation <MODE>      Restore punctuation/casing on output: auto | on | off
                            [default: auto = on for rnnt, off for e2e_rnnt].
                            Optional ONNX pass; absent model → text unchanged.
                            When present, ready RSS tax ~+4…28 MiB; edge hosts may
                            leave off. Env: GIGASTT_PUNCTUATION.
  --punct-model-dir <DIR>   Punctuation model directory [default: ~/.gigastt/models/punct].
                            Auto-downloaded from ekhodzitsky/rupunct-small-onnx when
                            the pass is enabled and the files are absent.
                            Env: GIGASTT_PUNCT_MODEL_DIR.
  --itn <MODE>              Inverse text normalization (number-words → digits):
                            auto | on | off [default: auto = on for rnnt, off for
                            e2e_rnnt]. Runs before punctuation. Env: GIGASTT_ITN.
  --hotwords-file <FILE>    Contextual hotword biasing: file of phrases to boost
                            (one per line, optional `\t<weight>` suffix). Off when
                            unset. Env: GIGASTT_HOTWORDS_FILE.
  --hotwords-default        Also bias the built-in Russian brand/acronym lexicon.
                            Env: GIGASTT_HOTWORDS_DEFAULT.
  --hotwords-boost <N>      Additive logit boost for hotword continuation tokens
                            [default: 5.0]. Env: GIGASTT_HOTWORDS_BOOST.
  --vad                     Voice activity detection: skip silence before decoding
                            and finalize streaming segments on trailing silence.
                            Recommended for pause-rich long files (meetings/podcasts);
                            RTF up to ~×2.6 on silence-rich audio. Downloads the
                            Silero VAD model on first use. Env: GIGASTT_VAD.
  --vad-threshold <N>       VAD speech-probability threshold in [0,1]
                            [default: 0.5]. No effect unless --vad.
                            Env: GIGASTT_VAD_THRESHOLD.
  --vad-min-silence-ms <N>  Minimum trailing silence (ms) to close a speech region
                            [default: 500]. No effect unless --vad.
                            Env: GIGASTT_VAD_MIN_SILENCE_MS.
  --vad-model-dir <DIR>     Silero VAD model directory [default: ~/.gigastt/models/vad].
                            Env: GIGASTT_VAD_MODEL_DIR.
  --endpoint-silence-ms <MS> Decoder blank-run duration, 40–2000 [default: 600].
                            Env: GIGASTT_ENDPOINT_SILENCE_MS. Auto without VAD only;
                            rounds up to 40 ms frames, not acoustic silence.
  --endpoint-mode <MODE>    WS utterance end: auto|assistant|manual [default: auto].
                            Env: GIGASTT_ENDPOINT_MODE. Window cap never emits final.
  --stream-max-window-secs <N>  Max retained streaming encoder window (seconds)
                            [default: 2.5], clamped to 2.4–30. Longer windows
                            (e.g. 7.5) improve WER on phrases longer than the
                            window, at a linear per-stride encoder-cost increase.
                            Env: GIGASTT_STREAM_MAX_WINDOW_SECS.
  --stream-stable-prefix[=true|false]  At the window cap, commit only the prefix
                            two consecutive decodes agree on [default: true].
                            Use --stream-stable-prefix=false to disable it.
                            The bare flag and =true enable it even when the
                            environment disables it. Use = to specify a value.
                            Env: GIGASTT_STREAM_STABLE_PREFIX.
  --v4-streaming-model-dir <PATH> Qualified same-family native streaming pack (optional).
                            Env: GIGASTT_V4_STREAMING_MODEL_DIR.
  --v4-streaming-future-context-ms <MS> Default native v4 context: 160, 320, or 640 [default: 320].
                            Requires the native pack. Env: GIGASTT_V4_STREAMING_FUTURE_CONTEXT_MS.
  --stream-ctc-model-dir <DIR> Cached ml_ctc_large sidecar for RNN-T WebSocket
                            speech/automatic-endpoint confirmation [default: off].
                            Env: GIGASTT_STREAM_CTC_MODEL_DIR. No automatic download.
                            Requires CPU INT8 rnnt, pool-size=1, pool-min-size=1,
                            batch-pool-size=0, file-window-concurrency=1,
                            encoder-intra-threads=1, auto endpoint,
                            stable prefix enabled and VAD off. File/REST/jobs
                            transcription is unchanged. See stream-ctc-confirmation.md.
  --profile <P>             Deploy profile: default | edge [default: default].
                            edge applies --pool-size 1 and --vad when those
                            flags are left at defaults. Env: GIGASTT_PROFILE.
  --pool-size <N>           Concurrent inference sessions [default: 2].
                            CLI-only (no matching env var). Edge / low-RAM:
                            use `--pool-size 1` and measure peak memory on the
                            deployment host. The encoder mapping is shared, but
                            each slot needs scratch/decoder state. Historical M1
                            footprint figures used the old model bundle.
                            Pool > 1 splits encoder threads across slots.
  --encoder-intra-threads <N>  Intra-op threads for the encoder session (CPU build
                            only). Unset: logical CPUs divided across the pool.
                            Avoid `1` on multi-core (~3× slower than auto); explicit
                            `1` is still allowed for debugging.
                            Env: GIGASTT_ENCODER_INTRA_THREADS.
  --file-window-concurrency <N>  Max pooled triplets one file transcription may
                            hold to decode overlapping 24 s windows in parallel
                            [default: 1]. `1` is serial. `2` with `--pool-size 2`
                            uses an idle extra slot (try-checkout, never waits).
                            File path only; WebSocket is unchanged.
                            Env: GIGASTT_FILE_WINDOW_CONCURRENCY.
  --pool-checkout-timeout-secs <S>  Seconds a handler waits for a free session triplet
                            before returning 503 + retry_after_ms [default: 30].
                            Longer = queue under saturation; shorter = fail-fast.
                            Zero is clamped to one second on legacy and v4 servers.
                            Env: GIGASTT_POOL_CHECKOUT_TIMEOUT_SECS.
  --bind-all                Required to listen on a non-loopback address.
                            Also: GIGASTT_ALLOW_BIND_ANY=1.
  --allow-origin <URL>      Additional Origin allowed (repeatable).
                            Loopback origins are always allowed.
  --cors-allow-any          Accept any cross-origin caller (wildcard CORS).
  --idle-timeout-secs <S>   WebSocket idle timeout [default: 300].
                            Env: GIGASTT_IDLE_TIMEOUT_SECS.
  --ws-frame-max-bytes <B>  Max WS frame size [default: 524288 = 512 KiB].
                            Env: GIGASTT_WS_FRAME_MAX_BYTES.
  --body-limit-bytes <B>    Max REST body size [default: 52428800 = 50 MiB].
                            Env: GIGASTT_BODY_LIMIT_BYTES.
  --rate-limit-per-minute <N>  Per-IP rate limit (requests/min). 0 = off (default).
                            Applies to /v1/* only; /health is exempt.
                            Env: GIGASTT_RATE_LIMIT_PER_MINUTE.
  --rate-limit-burst <N>    Token-bucket burst size [default: 10].
                            Env: GIGASTT_RATE_LIMIT_BURST.
  --trust-proxy             Trust X-Forwarded-For / X-Real-IP for rate-limit IP
                            extraction (only when the direct peer is loopback,
                            RFC1918, IPv6 unique-local, or IPv6 link-local).
                            Env: GIGASTT_TRUST_PROXY.
  --metrics                 Expose Prometheus metrics at GET /metrics.
                            Off by default. Env: GIGASTT_METRICS.
  --metrics-listen <ADDR>   Bind address for the separate metrics listener
                            [default: 127.0.0.1:9090]. Only used with --metrics.
                            Env: GIGASTT_METRICS_LISTEN.

  --pool-min-size <N>           Minimum session triplets that must load for the server to
                                boot; degraded-pool boot floor, clamped to 1..=pool_size
                                [default: 1]. Env: GIGASTT_POOL_MIN_SIZE.
  --batch-pool-size <N>         Triplets reserved for batch REST file transcription, split
                                off from --pool-size (not additive — total loaded sessions
                                stay at --pool-size) so a long file job can't starve
                                WebSocket/SSE streaming. 0 disables the split [default: 0].
                                Env: GIGASTT_BATCH_POOL_SIZE.
  --enable-jobs                 Enable the asynchronous /v1/jobs API for long-file and
                                batch transcription (off by default; routes 404 when
                                disabled). Env: GIGASTT_ENABLE_JOBS.
  --jobs-file-zero-context      Experimental zero right context for full native mono
                                /jobs windows (default off). Requires CPU INT8 RNNT,
                                serial file windows, VAD off and no configured hotwords.
                                Env: GIGASTT_JOBS_FILE_ZERO_CONTEXT.
                                See long-recordings.md#experimental-jobs-zero-context.
  --jobs-ttl-secs <N>           TTL for finished/failed/cancelled jobs before eviction
                                [default: 3600]. Env: GIGASTT_JOBS_TTL_SECS.
  --max-audio-secs <N>          Reject audio longer than N seconds on every path; 0 leaves
                                the streaming file path unlimited [default: 0], with or
                                without --vad. Paths that still need the whole buffer
                                (diarization, channels=split, telephony) keep their own
                                1800 s ceiling regardless. Over the limit returns
                                413 audio_too_long. Env: GIGASTT_MAX_AUDIO_SECS.
  --jobs-max <N>                Max jobs kept in memory; POST /v1/jobs returns 429 when
                                full [default: 100]. Env: GIGASTT_JOBS_MAX.
  --jobs-max-bytes <N>          Soft upload threshold. At or above it, new jobs get 429.
                                One upload may cross it [default: 536870912 = 512 MiB].
                                Env: GIGASTT_JOBS_MAX_BYTES.
  --jobs-retry <N>              Retries after a panic, none for inference_timeout
                                [default: 3]. Env: GIGASTT_JOBS_RETRY.
  --inference-timeout-secs <N>  Per-request inference timeout; a run exceeding it returns
                                inference_timeout (REST 504 / WS close). 0 disables
                                [default: 600]. Env: GIGASTT_INFERENCE_TIMEOUT_SECS.
  --max-session-secs <S>        Wall-clock session cap [default: 3600]. 0 = disabled.
                                Env: GIGASTT_MAX_SESSION_SECS.
  --shutdown-drain-secs <S>     Max wait for in-flight sessions on SIGTERM [default: 10].
                                Env: GIGASTT_SHUTDOWN_DRAIN_SECS.
  --config <FILE>               Legacy SIGHUP reload uses startup flags > startup env > TOML.
                                Omitted jobs_enabled keeps its active value. Invalid limits
                                reject the reload, as do effective changes to jobs_*,
                                body_limit_bytes or shutdown_drain_secs. These require a restart.

gigastt download [OPTIONS]
  --pack <PACK>            Explicit signed GigaAM FP32 release pack ID.
                            Choose RNNT, CTC, Multilingual-v2 file/native, or VAD.
  --destination <PATH>     New installation directory for --pack.
  --archive <FILE>         Install the RNNT pack from a local archive.
  --pack-index <FILE>      Install a supplemental pack from a local index and its volumes.

  --model-dir <DIR>      Model directory [default: ~/.gigastt/models]
  --model-variant <V>    Head to download: rnnt (default) | e2e_rnnt | ml_ctc | ml_ctc_large.
                         Env: GIGASTT_MODEL_VARIANT.
  --skip-diarization     Skip downloading the speaker diarization model
  --progress <FORMAT>    Progress output: human (default) | json.
                         Env: GIGASTT_DOWNLOAD_PROGRESS.

  Fetches the default **INT8** bundle (~310 MiB). This command does not provision
  FP32 or quantize models. See docs/fp32-cpu.md for the separate FP32 installer.

  Machine-readable progress (--progress=json)
    stdout carries one NDJSON event per line and nothing else (the human
    `\r`-progress renderer is disabled and tracing logs go to stderr), so a
    sidecar can drive an exact progress bar:

      {"phase":"download","file":"v3_rnnt_encoder_int8.onnx","bytes_done":N,"bytes_total":M}
      {"phase":"verify","file":"v3_rnnt_encoder_int8.onnx"}
      {"phase":"done","model_dir":"/home/u/.gigastt/models"}
      {"phase":"error","kind":"network|disk|checksum|interrupted|other","message":"..."}

    download events fire on the first chunk, then at most once per ~200 ms per
    file, and always once at 100% (bytes_total is 0 when the server does not
    send a length). verify fires per SHA-256 check. There is **no** `quantize`
    phase on the product path (INT8 is pre-shipped). done is emitted once,
    last, on success; error is emitted right before a non-zero exit.

  Legacy model download exit codes (sysexits-flavored; 2 is deliberately unused — clap exits 2 on
  argument/usage errors before any NDJSON event can be emitted, so a code-2
  exit always means a misconfigured invocation, never a download failure)
    0    success
    1    other error
    65   checksum mismatch (corrupt or tampered download)
    69   network error (unreachable host, broken stream, HTTP error status)
    74   disk error (cannot create/write/rename model files)
    130  interrupted (Ctrl-C / SIGINT)

  Signed pack installation requires GNU Linux x86-64 and minisign. Supply a new directory for --destination. Signed packs use
  human output. JSON progress is available for the legacy downloader.
  With --offline or GIGASTT_OFFLINE=1, use --archive for RNNT or --pack-index for CTC,
  Multilingual-v2 and VAD. The installer verifies the pinned release
  signature, SHA-256 and exact bundle contents before publishing.
  See the [RNNT delivery guide](v4-rnnt-delivery.md#verify-and-install)
  and the [supplemental delivery guide](v4-supplemental-delivery.md#install-with-the-cli).

gigastt transcribe [OPTIONS] <FILE>
  --model-dir <DIR>           Model directory [default: ~/.gigastt/models]
  --model-variant <V>         Recognition head: rnnt | e2e_rnnt | ml_ctc | ml_ctc_large.
                              Omit to auto-detect. Env: GIGASTT_MODEL_VARIANT.
  --punctuation <MODE>        Restore punctuation/casing: auto | on | off
                              [default: auto = on for rnnt, off for e2e_rnnt].
                              Env: GIGASTT_PUNCTUATION.
  --punct-model-dir <DIR>     Punctuation model directory [default: ~/.gigastt/models/punct].
                              Auto-downloaded from ekhodzitsky/rupunct-small-onnx when
                              enabled and absent. Env: GIGASTT_PUNCT_MODEL_DIR.
  --itn <MODE>                Inverse text normalization (number-words → digits):
                              auto | on | off [default: auto = on for rnnt, off for
                              e2e_rnnt]. Runs before punctuation. Env: GIGASTT_ITN.
  --hotwords-file <FILE>      Hotword biasing: file of phrases to boost (one per
                              line, optional `\t<weight>`).
                              Env: GIGASTT_HOTWORDS_FILE.
  --hotwords-default          Also bias the built-in brand/acronym lexicon.
                              Env: GIGASTT_HOTWORDS_DEFAULT.
  --hotwords-boost <N>        Logit boost for hotword tokens [default: 5.0].
                              Env: GIGASTT_HOTWORDS_BOOST.
  --vad                       Voice activity detection: skip silence before decoding
                              (recommended for pause-rich long files; RTF up to ~×2.6
                              on silence-rich audio). Downloads the Silero VAD model
                              on first use. Env: GIGASTT_VAD.
  --v4-gigaam-vad-model <PATH>  Optional exact local GigaAM VAD ONNX for explicit
                              v4 raw RNNT FP32 transcription; default off.
                              Env: GIGASTT_V4_GIGAAM_VAD_MODEL.
  --vad-threshold <N>         VAD speech-probability threshold [default: 0.5].
                              Env: GIGASTT_VAD_THRESHOLD.
  --vad-min-silence-ms <N>    Minimum trailing silence (ms) to close a speech region
                              [default: 500]. Env: GIGASTT_VAD_MIN_SILENCE_MS.
  --vad-model-dir <DIR>       Silero VAD model directory [default: ~/.gigastt/models/vad].
                              Env: GIGASTT_VAD_MODEL_DIR.
  --encoder-intra-threads <N>  Intra-op threads for the encoder session (CPU build
                              only). Unset: logical CPUs (single triplet). Avoid
                              `1` on multi-core (~3× slower than auto); explicit
                              `1` still allowed for debugging.
                              Env: GIGASTT_ENCODER_INTRA_THREADS.
  --file-window-concurrency <N>  Max triplets this file decode may hold to run
                              overlapping 24 s windows in parallel [default: 1].
                              `2` loads two triplets and splits encoder threads.
                              Env: GIGASTT_FILE_WINDOW_CONCURRENCY.
  -f, --format <FORMAT>       Export format: json, txt, srt, vtt, md [default: txt].
                              Env: GIGASTT_FORMAT.
  -o, --output <FILE>         Write rendered output to file instead of stdout.
                              Env: GIGASTT_OUTPUT.
  --max-chars-per-line <N>    Max chars per subtitle line (SRT/VTT) [default: 80].
                              Env: GIGASTT_MAX_CHARS_PER_LINE.
  --max-words-per-line <N>    Max words per subtitle line (SRT/VTT) [default: 14].
                              Env: GIGASTT_MAX_WORDS_PER_LINE.
  --word-timestamps           Include per-word timestamps in Markdown output.
                              Env: GIGASTT_WORD_TIMESTAMPS.
  --stereo-speakers           Transcribe left/right channels as separate speakers
                              (speaker_0 / speaker_1); falls back to mono when the
                              input is not stereo. Env: GIGASTT_STEREO_SPEAKERS.
  --diarization               Attribute words to speakers using WeSpeaker.
                              Legacy encoded files only, up to 1800 seconds.
                              Env: GIGASTT_DIARIZATION. Default: off.
  --codec <CODEC>             Decode a headerless raw stream instead of a container:
                              pcmu | pcma | g722 (aliases: ulaw, alaw). Requires
                              --sample-rate. Env: GIGASTT_CODEC.
  --sample-rate <HZ>          Sample rate of a raw --codec stream (8000 or 16000
                              for g722). Env: GIGASTT_SAMPLE_RATE.
  Supports: WAV (incl. G.711 A-law/μ-law, G.722 payloads, G.726, GSM 06.10 / wav49, MS/IMA ADPCM, RF64), M4A, MP3,
            OGG/Vorbis, OGG/Opus (.opus), WebM/Opus, FLAC (mono or
            auto-mixed); raw .ulaw/.alaw/.g722 via --codec

  Examples:
    gigastt transcribe recording.wav
    gigastt transcribe recording.wav -f srt -o recording.srt
    gigastt transcribe recording.wav -f md --word-timestamps -o notes.md
    gigastt transcribe recording.wav --diarization -f json -o speakers.json
    gigastt transcribe call.ulaw --codec pcmu --sample-rate 8000

gigastt transcribe-batch [OPTIONS] <INPUT_DIR> <OUTPUT_DIR>
  Recursively transcribe audio files (WAV, MP3, M4A, OGG, .opus, FLAC, WebM) under
  INPUT_DIR, writing one `<stem>.<ext>` file per format into OUTPUT_DIR.
  Files are processed in parallel (--pool-size workers). Files already inside
  a --move-to directory are excluded from the scan. Batch rejects duplicate
  destination names and existing reports or archives before processing.
  Reports are staged before publication. If another writer claims a name
  mid-run, files already published remain in place and the source is kept.
  --model-dir <DIR>           Model directory [default: ~/.gigastt/models]
  --model-variant <V>         Recognition head: rnnt | e2e_rnnt | ml_ctc | ml_ctc_large.
                              Omit to auto-detect. Env: GIGASTT_MODEL_VARIANT.
  --punctuation <MODE>        Restore punctuation/casing: auto | on | off.
                              Env: GIGASTT_PUNCTUATION.
  --punct-model-dir <DIR>     Punctuation model directory. Env: GIGASTT_PUNCT_MODEL_DIR.
  --itn <MODE>                Inverse text normalization: auto | on | off. Env: GIGASTT_ITN.
  -f, --format <LIST>         Export formats, comma-separated: txt, json, md, srt, vtt
                              [default: txt,json]. Env: GIGASTT_FORMAT.
  --pool-size <N>             Concurrent transcription workers [default: 2].
                              CLI-only. Edge: `--pool-size 1`; measure peak memory
                              with the deployed model. Pool > 1 splits encoder
                              threads and can slow a serial job.
  --retries <N>               Extra attempts per file after a failure [default: 0].
                              Env: GIGASTT_BATCH_RETRIES.
  --move-to <DIR>             Move each successfully transcribed source into DIR
                              (e.g. --move-to done/). Env: GIGASTT_BATCH_MOVE_TO.
  --delete-source             Delete each successfully transcribed source
                              (exclusive with --move-to). Env: GIGASTT_BATCH_DELETE_SOURCE.
  --max-chars-per-line <N>    Max chars per subtitle line (SRT/VTT) [default: 80]
  --max-words-per-line <N>    Max words per subtitle line (SRT/VTT) [default: 14]
  --word-timestamps           Include per-word timestamps in Markdown output
  Also accepts the recognition flags of `transcribe`: --hotwords-file,
  --hotwords-default, --hotwords-boost, --vad, --vad-threshold,
  --vad-min-silence-ms, --vad-model-dir, --encoder-intra-threads.
  --v4-gigaam-vad-model <PATH>  Optional exact local GigaAM VAD ONNX for explicit
                              v4 raw RNNT FP32. Env: GIGASTT_V4_GIGAAM_VAD_MODEL.
                              Keep originals or use --move-to. Rejects --delete-source.
  Exit codes: 0 = all files done · 1 = at least one file failed · 130 = interrupted
  (Ctrl-C finishes in-flight files, skips the rest).

  Examples:
    gigastt transcribe-batch samples/ out/
    gigastt transcribe-batch samples/ out/ --format txt,json,srt --pool-size 4
    gigastt transcribe-batch inbox/ out/ --move-to inbox/done/

gigastt watch [OPTIONS] <INPUT_DIR> <OUTPUT_DIR>
  With --delete-source or --move-to, create INPUT_DIR/.ready (no symlink). Only this
  directory is watched. The archive cannot equal or contain it. Otherwise watch scans INPUT_DIR.
  Write outside the tree, close, wait for "watching", then rename atomically on the same
  filesystem with a unique name. Never copy directly or append. Polling misses paused writes.
  A warning counts audio skipped at startup, including files published during model loading.
  Once closed, recover each with gigastt transcribe <FILE>. Never batch-process staging files.
  Ctrl-C drains active work. Conflicts keep the source.
  Same file extensions (including .opus) and options as transcribe-batch, plus:
  --poll-interval-ms <MS>     Poll interval [default: 1000].
                              Env: GIGASTT_WATCH_POLL_INTERVAL_MS.
  --settle-polls <N>          Identical polls required before scheduling a file
                              [default: 2]. Env: GIGASTT_WATCH_SETTLE_POLLS.
  --retries <N>               Extra attempts per file after a failure [default: 2].
                              Env: GIGASTT_BATCH_RETRIES.

  Example (use --delete-source instead of --move-to inbox/done/ to delete):
    mkdir -p inbox/.ready
    gigastt watch inbox/ out/ --move-to inbox/done/
    # In another terminal after "watching": mv inbox/closed.wav inbox/.ready/

gigastt quantize [OPTIONS]          # packaging only (local FP32 source; quantize feature)
  --model-dir <DIR>      Model directory holding the FP32 encoder
  --model-variant <HEAD> Rebuild this head; otherwise detect from local files.
                         Env: GIGASTT_MODEL_VARIANT. Use this in mixed-head dirs.
  --force                Required to replace an existing INT8 encoder
  --quantize-conv        Experimental ConvInteger recipe shown in long help only.
                         May increase phrase loss and latency. Env: GIGASTT_QUANTIZE_CONV.
  Migration: Remove --skip-conv from older scripts and leave GIGASTT_QUANTIZE_CONV unset.
  Conv stays FP32 by default, with per-channel INT8 for MatMul and Gemm.
  The hidden --skip-conv flag remains accepted and conflicts with --quantize-conv.

gigastt cache-gc [OPTIONS]
  --model-dir <DIR>      Model directory [default: ~/.gigastt/models]
  --optimized-cache-dir <PATH>  ORT optimized-graph cache directory to prune
                         [default: <model-dir>/optimized_cache]. Pass the same
                         path `serve` uses (e.g. /var/cache/gigastt under the
                         shipped systemd unit) so stale *_optimized.ort graphs
                         are pruned from the right place.
                         Env: GIGASTT_OPTIMIZED_CACHE_DIR.
  --dry-run              Report reclaimable files without deleting / hardlinking
  --dedupe               Also hardlink content-identical files (SHA-256 groups)

  Removes *_optimized.{ort,onnx} graphs (from optimized_cache/, or the
  --optimized-cache-dir directory when given) that no installed head can
  load, keeping all configuration variants matching the contents of each
  installed preferred encoder (INT8 preferred). Legacy basename-only
  graphs are removed. Also prunes stale
  CoreML compiled-model caches under coreml_cache/: keeps only the current
  ort-<minor>/ version dir, removes dirs left by other ONNX Runtime builds
  and legacy unversioned hash dirs.
  Safe on accuracy: leftovers are pure disk waste from FP32 runs, head
  switches, or ONNX Runtime upgrades.
```


## Explicit v4 full-context file profile

Build with [`v4-portable`](v4-portable.md) or use the GNU Linux x86-64
`v4-mkl` build and [qualified MKL runtime](v4-pack-validation.md).
The default family remains v3. Select `gigaam_v4` explicitly with a head,
style and local model directory. RNNT and CTC use FP32 even
when `--model-precision fp32` is omitted. Both support `serve` and `transcribe`.
The bilingual RNNT and CTC heads also support serial batch transcription ([RNNT](#explicit-v4-rnnt-offline-batch), [CTC](#explicit-v4-ctc-offline-batch)).

```sh
gigastt transcribe audio.wav --model-dir /path/to/v4-pack \
  --model-family gigaam_v4 --model-head rnnt \
  --transcript-style e2e --v4-mkl-runtime-dir /path/to/runtime --format json

gigastt serve --model-dir /path/to/v4-pack --model-family gigaam_v4 \
  --model-head rnnt --transcript-style raw \
  --v4-mkl-runtime-dir /path/to/runtime --enable-jobs

```

Select `--model-head ctc` and the separate [qualified CTC pack](v4-ctc-pack.md)
for CTC instead. The CTC and RNN-T packs are not interchangeable. The CTC
file route uses greedy decoding only; it does not use the legacy CTC beam
or hotword path.

Both styles use the verified CPU FP32 split graphs with one CPU inference
thread and one full-context request slot, without downloads, warmup, optimized
graph cache or provider fallback. The engine uses the model's own text style;
no extra punctuation or ITN is applied. Ordinary full-context file inputs
are bounded to 30 seconds after decoding. A lower positive audio limit on
the file server is respected. A limit above 30 seconds requires the optional
raw RNNT server VAD profile below.
Legacy model-variant, sidecar, hotword, speaker splitting, Silero VAD, streaming,
cache and reload overrides are not applicable to this profile.
Explicit conflicting options are rejected rather than silently ignored.
Asynchronous file jobs have no automatic retries. See the
[API's v4 profile section](api.md#explicit-v4-full-context-file-profile) for
the exact server route subset and errors. To enable the separate cached v4
WebSocket profile, see [native v4 WebSocket](v4-native-websocket.md).

Opt in to [v4 metrics](api.md#v4-http-metrics) with `serve --metrics`
(`GIGASTT_METRICS`). The separate `--metrics-listen` socket
(`GIGASTT_METRICS_LISTEN`, default `127.0.0.1:9090`) must be a loopback
address when metrics are enabled, even if the API is bound to all interfaces.
Request counters, HTTP duration histograms and rate-limit rejection counts
are available for all explicit v4 server families. A configured native streaming
pack also enables the active WebSocket connection gauge. Pool and native
inference telemetry remain outside this metrics profile.

### GigaAM VAD for raw RNNT server files

Add the verified local [GigaAM VAD sidecar](v4-gigaam-vad.md) to the raw
bilingual RNNT `serve` command:

```sh
gigastt serve --model-dir /path/to/v4-pack --model-family gigaam_v4 \
  --model-head rnnt --model-precision fp32 --transcript-style raw \
  --v4-mkl-runtime-dir /path/to/runtime --v4-file-vad-model /path/to/vad.onnx \
  --enable-jobs
```

The sidecar applies to REST, final-only file SSE, OpenAI-compatible files
and enabled jobs. It loads once during startup. The default and zero audio
limit select the 120-second source cap. A positive `--max-audio-secs` can
lower the cap, and values above 120 fail at startup. Each detected region is
at most 30 seconds. `/health` and `/v1/models` advertise the enabled sidecar
and its effective source limit. The separate native WebSocket path uses
its own streaming pack.

## Explicit Multilingual-v2 full-context file profile

Use `--model-family gigaam_multilingual_v2` with a separate [qualified pack](multilingual-v2.md),
`--model-dir`, `--transcript-style raw|e2e`, and `--v4-mkl-runtime-dir` on MKL-only builds.
The only supported combination, `--model-head rnnt --model-precision fp32`, is implicit.
`--language-hint` / `GIGASTT_LANGUAGE_HINT` is only available for this family;
it sets the file hint, fixed batch hint or the server default. Existing v3 and bilingual v4
selection are unchanged. To enable native conditioned WebSocket, additionally
provide the exact same-family `--v4-streaming-model-dir` and optional
`--v4-streaming-future-context-ms` (160/320/640). The file and streaming packs
are distinct; incompatible families and full-context graphs are rejected.
See [the native conditioned streaming profile](multilingual-v2.md#native-conditioned-streaming).

## Optional GigaAM VAD for v4 raw file transcription

On a `v4-portable` or GNU Linux x86-64 `v4-mkl` build, `transcribe`, `transcribe-batch` and
`watch` can use the separate [GigaAM VAD](v4-gigaam-vad.md) sidecar with an
explicit raw v4 RNNT FP32 pack:

```sh
gigastt transcribe audio.wav --model-dir /path/to/v4-pack \
  --model-family gigaam_v4 --model-head rnnt --model-precision fp32 \
  --transcript-style raw --v4-mkl-runtime-dir /path/to/runtime \
  --v4-gigaam-vad-model /path/to/vad.onnx --format json
```

The option is off when neither the flag nor `GIGASTT_V4_GIGAAM_VAD_MODEL`
is supplied. The sidecar profile allows up to 120 seconds of decoded audio;
each detected speech region is recognized independently and is at most 30
seconds. Word and subtitle times remain on the original audio timeline, and
JSON duration includes silence. Regions can omit speech. The 30-second limit
for ordinary v4 files and the behavior of legacy Silero `--vad` are unchanged.
E2E, other families or heads and legacy VAD controls are outside this profile.
For `serve`, see [GigaAM VAD for raw RNNT server files](#gigaam-vad-for-raw-rnnt-server-files).
No model is downloaded and there is no fallback.

For `transcribe-batch` or `watch`, replace `transcribe audio.wav` with the
directory subcommand and its input and output directories. Each run loads
one sidecar and one RNNT engine and processes files serially. The sidecar
can omit speech or return empty text, so directory commands require keeping
or archiving the source audio.

## Explicit v4 RNNT offline batch

```sh
gigastt transcribe-batch recordings/ transcripts/ --offline \
  --model-dir /path/to/v4-pack --model-family gigaam_v4 --model-head rnnt \
  --model-precision fp32 --transcript-style e2e \
  --v4-mkl-runtime-dir /path/to/runtime --format txt,json
```

The RNNT batch command loads one qualified engine, then processes files serially.
Specify `--model-dir` explicitly and omit `--pool-size` or set it to one.
Without the optional sidecar, each file has a 30-second full-context limit.
Batch output, retry, collision, source handling and interrupts follow the
directory command contract above. [Optional GigaAM VAD](#optional-gigaam-vad-for-v4-raw-file-transcription)
requires `--transcript-style raw`.

<a name="explicit-v4-raw-rnnt-offline-watch"></a>

## Explicit v4 offline watch

```sh
gigastt watch inbox/ transcripts/ --offline \
  --model-dir /path/to/v4-pack --model-family gigaam_v4 --model-head rnnt \
  --model-precision fp32 --transcript-style raw \
  --v4-mkl-runtime-dir /path/to/runtime --format txt,json
```

On GNU Linux x86-64 with the `v4-mkl` feature, watch supports the same FP32
file profiles as batch. Choose GigaAM v4 with RNNT or CTC, or Multilingual-v2
with RNNT. Each profile accepts raw and e2e styles. Specify the matching
`--model-dir` explicitly. For Multilingual-v2, set one `--language-hint`
for the watcher or omit it for `auto`.

Watch loads one engine and uses one request slot. The full-context limit is
30 seconds per file. Watch follows the existing contract for startup backlog,
file stability, retry, collision, source policies, and Ctrl-C draining.
With a raw v4 RNNT FP32 pack, [optional GigaAM VAD](#optional-gigaam-vad-for-v4-raw-file-transcription)
allows up to 120 seconds per file and requires keeping or archiving the input.

## Explicit v4 CTC offline batch

```sh
gigastt transcribe-batch recordings/ transcripts/ --offline \
  --model-dir /path/to/ctc-pack/file --model-family gigaam_v4 --model-head ctc \
  --model-precision fp32 --transcript-style e2e \
  --v4-mkl-runtime-dir /path/to/runtime --format txt,json
```

Use the separate [qualified CTC pack](v4-ctc-pack.md) in raw or e2e style.
One CTC engine is loaded for the entire serial batch, with the same file
limit, request slot and output/source policies as the RNNT batch above.
CTC uses greedy decoding and has no optional VAD, language hints or hotwords.

## Explicit Multilingual-v2 offline batch

```sh
gigastt transcribe-batch recordings/ transcripts/ --offline \
  --model-dir /path/to/multilingual-v2-pack/file \
  --model-family gigaam_multilingual_v2 \
  --transcript-style e2e \
  --v4-mkl-runtime-dir /path/to/runtime --language-hint ru-en --format txt,json
```

Use the [qualified Multilingual-v2 file pack](multilingual-v2.md), raw or e2e,
with an explicit model directory. One engine and one typed language hint are
used for the entire serial batch, with the same 30-second per-file limit
and output/source policies as the bilingual RNNT batch above.
Omit the hint for `auto`; a hyphen-separated mixture and the `kz` alias use
exactly the same rules as single-file transcription. Per-file hint overrides,
CTC for this family and optional VAD are unsupported.
