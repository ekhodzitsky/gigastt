# Multi-stage build for gigastt
# Build: docker build -f packaging/docker/Dockerfile -t gigastt .
# Run:   docker run -p 9876:9876 gigastt

# --- Builder stage ---
# Use the pinned bootstrap image for the v4 qualification build.
# Install the workspace compiler explicitly before resolving dependencies.
# trixie (not bookworm): ort's prebuilt onnxruntime statics are compiled with
# gcc >= 13 and reference `__cxa_call_terminate` (CXXABI_1.3.15), which
# bookworm's libstdc++ 12 lacks — the final link fails there.
FROM rust:1.94-trixie AS builder
RUN rustup toolchain install 1.101.0 --profile minimal && rustup default 1.101.0

# `prost-build` (via build.rs) requires `protoc` at compile time; without it
# the build aborts with "prost-build failed to compile gigastt-quantize proto/onnx.proto".
RUN apt-get update && \
    apt-get install -y --no-install-recommends protobuf-compiler python3 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Dependency-compilation cache: copy manifests + build.rs + proto/ first and
# compile a dummy binary so `cargo build` downloads + builds every transitive
# crate. Subsequent edits to src/ only invalidate the final compilation
# layer, cutting incremental rebuild time from minutes to seconds.
COPY Cargo.toml Cargo.lock ./
COPY crates/gigastt-core/Cargo.toml crates/gigastt-core/
COPY crates/gigastt-quantize/Cargo.toml crates/gigastt-quantize/
COPY crates/gigastt-quantize/build.rs crates/gigastt-quantize/
COPY crates/gigastt-quantize/proto/ crates/gigastt-quantize/proto/
COPY crates/gigastt-ffi/Cargo.toml crates/gigastt-ffi/
COPY crates/gigastt/Cargo.toml crates/gigastt/
COPY crates/gigastt-batch/Cargo.toml crates/gigastt-batch/
COPY crates/gigastt-uniffi/Cargo.toml crates/gigastt-uniffi/
COPY crates/gigastt-node/Cargo.toml crates/gigastt-node/
# Every [[bench]]/[[test]]/[[bin]] target declared in the manifests must exist
# on disk for cargo to parse the workspace, hence the extra stubs below.
# (gigastt-uniffi and gigastt-node are workspace members but not dependencies of
# `gigastt`, so they are never compiled here — their stubs only satisfy parsing.)
RUN mkdir -p crates/gigastt-core/src crates/gigastt-quantize/src crates/gigastt-ffi/src crates/gigastt/src/server crates/gigastt-uniffi/src/bin crates/gigastt-node/src && \
    echo 'pub mod error; pub mod inference; pub mod model; pub mod protocol;' > crates/gigastt-core/src/lib.rs && \
    echo '#[cfg(feature = "quantize")] pub mod quantize { pub use gigastt_quantize::*; }' >> crates/gigastt-core/src/lib.rs && \
    echo '#[cfg(feature = "quantize")] pub mod onnx_proto { pub use gigastt_quantize::onnx_proto::*; }' >> crates/gigastt-core/src/lib.rs && \
    mkdir -p crates/gigastt-core/src/inference crates/gigastt-core/src/model crates/gigastt-core/src/protocol && \
    touch crates/gigastt-core/src/error.rs && \
    touch crates/gigastt-core/src/inference/mod.rs crates/gigastt-core/src/model/mod.rs crates/gigastt-core/src/protocol/mod.rs && \
    echo 'pub mod onnx_proto {} pub fn quantize_model(_: &std::path::Path, _: &std::path::Path) -> anyhow::Result<()> { Ok(()) }' > crates/gigastt-quantize/src/lib.rs && \
    mkdir -p crates/gigastt-batch/src && touch crates/gigastt-batch/src/lib.rs && \
    echo 'pub use gigastt_core::*; pub mod server;' > crates/gigastt/src/lib.rs && \
    echo 'fn main() {}' > crates/gigastt/src/main.rs && \
    touch crates/gigastt/src/server/mod.rs && \
    echo '' > crates/gigastt-ffi/src/lib.rs && \
    echo 'fn main() {}' > crates/gigastt-ffi/build.rs && \
    echo '' > crates/gigastt-uniffi/src/lib.rs && \
    echo 'fn main() {}' > crates/gigastt-uniffi/src/bin/uniffi-bindgen.rs && \
    echo '' > crates/gigastt-node/src/lib.rs && \
    echo 'fn main() {}' > crates/gigastt-node/build.rs && \
    mkdir -p crates/gigastt-core/benches crates/gigastt-core/examples crates/gigastt/tests && \
    echo 'fn main() {}' > crates/gigastt-core/benches/mel.rs && \
    echo 'fn main() {}' > crates/gigastt-core/benches/resample.rs && \
    echo 'fn main() {}' > crates/gigastt-core/benches/tokenizer.rs && \
    echo 'fn main() {}' > crates/gigastt-core/benches/decode.rs && \
    echo 'fn main() {}' > crates/gigastt-core/benches/transcript_snapshot.rs && \
    echo 'fn main() {}' > crates/gigastt-core/benches/ctc_beam.rs && \
    echo 'fn main() {}' > crates/gigastt-core/benches/file_scheduling.rs && \
    echo 'fn main() {}' > crates/gigastt-core/benches/raw_telephony.rs && \
    echo 'fn main() {}' > crates/gigastt-core/examples/quantize_file.rs && \
    echo 'fn main() {}' > crates/gigastt/tests/benchmark.rs && \
    echo '# stub' > crates/gigastt-quantize/README.md && \
    cargo build --release -p gigastt --locked --no-default-features --features production && \
    rm -rf crates/*/src target/release/deps/gigastt* target/release/gigastt*

# Now bring in the actual source and build the real binary.
COPY crates/ crates/

# COPY preserves host mtimes (older than the dummy artifacts above), so cargo
# would consider the dummy-built workspace rlibs fresh and link the real
# binary against them. Touch the sources to force a rebuild of the workspace
# crates; the dependency cache stays valid.
RUN find crates -name '*.rs' -exec touch {} + && \
    cargo build --release -p gigastt --locked --no-default-features --features production && \
    strip target/release/gigastt

# Stage the pinned redistribution notices only after compiling the application.
COPY scripts/packaging/notice-tools/Cargo.toml scripts/packaging/notice-tools/Cargo.lock scripts/packaging/notice-tools/
COPY scripts/packaging/notice-tools/src/ scripts/packaging/notice-tools/src/
COPY packaging/notices/opura-0.2.14/LICENSE packaging/notices/opura-0.2.14/THIRD_PARTY_NOTICES.md packaging/notices/opura-0.2.14/
COPY packaging/notices/syom-0.10.3/LICENSE packaging/notices/syom-0.10.3/NOTICE packaging/notices/syom-0.10.3/
COPY packaging/notices/unlace-0.2.5/LICENSE packaging/notices/unlace-0.2.5/
RUN cargo run --locked --manifest-path scripts/packaging/notice-tools/Cargo.toml --bin stage-opura-notices -- opura-distribution

# --- Explicit v4 CPU target (select with BuildKit --platform linux/amd64 --target v4-cpu) ---
# Build from the same pinned toolchain and locked sources. BuildKit skips these
# stages for the existing final CPU target, including ARM64.
FROM builder AS v4-builder

RUN test "$(dpkg --print-architecture)" = amd64 && \
    cargo build --release -p gigastt --locked --no-default-features --features production,v4-mkl && \
    strip target/release/gigastt

FROM debian:trixie-slim AS v4-cpu

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl libstdc++6 && \
    rm -rf /var/lib/apt/lists/*

COPY --from=v4-builder /build/target/release/gigastt /usr/local/bin/gigastt
COPY --from=builder /build/opura-distribution/notices/ /usr/local/share/doc/gigastt/notices/
COPY --from=v4-builder /build/crates/gigastt-core/src/inference/v4/frontend/gigaam_v4_frontend.LICENSE /usr/local/share/doc/gigastt/LICENSE-GigaAM-frontend

RUN groupadd -r gigastt && useradd -r -g gigastt gigastt && \
    mkdir -p /home/gigastt/.gigastt/models && chown -R gigastt:gigastt /home/gigastt

USER gigastt
ENV RUST_LOG=gigastt=info
EXPOSE 9876
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:9876/health || exit 1

# The operator supplies explicit model/runtime mounts and CLI arguments.
ENTRYPOINT ["gigastt", "--offline"]
CMD ["--help"]

# --- Model bake stage (runs only when GIGASTT_BAKE_MODEL=1) ---
# trixie-slim to match the builder's glibc/libstdc++ (the stage runs the binary).
FROM debian:trixie-slim AS model-fetcher

ARG GIGASTT_BAKE_MODEL=0

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/target/release/gigastt /usr/local/bin/gigastt

RUN mkdir -p /models && \
    if [ "$GIGASTT_BAKE_MODEL" = "1" ]; then \
        gigastt download --model-dir /models; \
    fi

# --- Runtime stage ---
FROM debian:trixie-slim

ARG GIGASTT_BAKE_MODEL=0

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/target/release/gigastt /usr/local/bin/gigastt
COPY --from=builder /build/opura-distribution/notices/ /usr/local/share/doc/gigastt/notices/

RUN groupadd -r gigastt && useradd -r -g gigastt gigastt && \
    mkdir -p /home/gigastt/.gigastt/models && chown -R gigastt:gigastt /home/gigastt

# Copy baked model files (only present when GIGASTT_BAKE_MODEL=1)
COPY --from=model-fetcher --chown=gigastt:gigastt /models/. /home/gigastt/.gigastt/models/

USER gigastt

ENV RUST_LOG=gigastt=info

EXPOSE 9876

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:9876/health || exit 1

# Download model if not present, then start server.
# `--bind-all` acknowledges that container networking requires listening on
# 0.0.0.0; outside Docker the default `127.0.0.1` bind stays in effect.
ENTRYPOINT ["gigastt"]
CMD ["serve", "--port", "9876", "--host", "0.0.0.0", "--bind-all"]
