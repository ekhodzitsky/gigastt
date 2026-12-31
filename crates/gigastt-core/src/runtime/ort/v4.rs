//! Explicit verified v4 CPU session construction. No legacy cache/fallback.

use super::factory::shared_environment;
use crate::model::{
    ArtifactRole, CtcArtifactRole, SplitAbi, StreamingTensorSpec, TensorAxis, TensorElement,
    TensorSpec, TranscriptStyle, V4_RNNT_SPLIT_ABI, VerifiedGigaamVadGraph,
    VerifiedMultilingualStreamingGraph, VerifiedMultilingualV2Graph, VerifiedV4CtcGraph,
    VerifiedV4CtcStreamingGraph, VerifiedV4Graph, VerifiedV4StreamingGraph,
    multilingual_streaming_graph_specs, multilingual_v2_abi,
};
use crate::runtime::{RuntimeError, RuntimeSession};
use ort::session::{Session, builder::GraphOptimizationLevel};

mod outlets;
use outlets::{OutputProfile, full_context_session, streaming_session};

fn load_error(role: &str, message: impl std::fmt::Display) -> RuntimeError {
    RuntimeError::LoadFailed {
        path: role.into(),
        message: message.to_string(),
    }
}

/// The graph wrapper can only be produced by the exact qualified pack's
/// byte-verification method. ORT parses these same bytes, not a reopened file.
pub(crate) fn load_verified_cpu(
    graph: VerifiedV4Graph,
) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
    load_cpu_bytes(graph.role(), graph.bytes(), [], &V4_RNNT_SPLIT_ABI)
}

/// Install the verified external initializer snapshots by their original
/// ONNX locations; a graph path or unverified external directory never enters
/// ORT. The builder owns these buffers through session creation.
pub(crate) fn load_multilingual_cpu(
    graph: VerifiedMultilingualV2Graph,
) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
    let (role, bytes, external) = graph.into_parts();
    let style = match role {
        ArtifactRole::E2eDecoder | ArtifactRole::E2eJoint => TranscriptStyle::E2e,
        _ => TranscriptStyle::Raw,
    };
    load_cpu_bytes(role, &bytes, external, multilingual_v2_abi(style))
}

fn load_cpu_bytes(
    role: ArtifactRole,
    bytes: &[u8],
    external: impl IntoIterator<Item = (String, std::sync::Arc<[u8]>)>,
    abi: &SplitAbi,
) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
    let specs = match role {
        ArtifactRole::Encoder => (abi.encoder_inputs, abi.encoder_outputs, true),
        ArtifactRole::RawDecoder | ArtifactRole::E2eDecoder => {
            (abi.decoder_inputs, abi.decoder_outputs, false)
        }
        ArtifactRole::RawJoint | ArtifactRole::E2eJoint => {
            (abi.joint_inputs, abi.joint_outputs, false)
        }
        ArtifactRole::RawTokenizer | ArtifactRole::E2eTokenizer => {
            return Err(load_error(role.as_str(), "tokenizer is not an ONNX graph"));
        }
    };
    let session = build_verified_cpu(bytes, external, role.as_str())?;
    full_context_session(role.as_str(), session, specs)
}

pub(crate) fn load_verified_ctc_cpu(
    graph: VerifiedV4CtcGraph,
) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
    use TensorAxis::{Batch, Fixed, Frames};
    const INPUT: &[TensorSpec] = &[TensorSpec {
        name: "encoded",
        element: TensorElement::F32,
        axes: &[Batch, Fixed(768), Frames],
    }];
    const RAW: &[TensorSpec] = &[TensorSpec {
        name: "log_probs",
        element: TensorElement::F32,
        axes: &[Batch, Frames, Fixed(61)],
    }];
    const E2E: &[TensorSpec] = &[TensorSpec {
        name: "log_probs",
        element: TensorElement::F32,
        axes: &[Batch, Frames, Fixed(146)],
    }];
    let role = graph.role().as_str();
    let specs = match graph.role() {
        CtcArtifactRole::Encoder => (
            V4_RNNT_SPLIT_ABI.encoder_inputs,
            V4_RNNT_SPLIT_ABI.encoder_outputs,
            true,
        ),
        CtcArtifactRole::RawCtc => (INPUT, RAW, false),
        CtcArtifactRole::E2eCtc => (INPUT, E2E, false),
        CtcArtifactRole::Config => return Err(load_error(role, "CTC config is not an ONNX graph")),
    };
    let session = build_verified_cpu(graph.bytes(), [], role)?;
    full_context_session(role, session, specs)
}

fn build_verified_cpu(
    bytes: &[u8],
    external: impl IntoIterator<Item = (String, std::sync::Arc<[u8]>)>,
    role: &str,
) -> Result<Session, RuntimeError> {
    let environment = shared_environment()?;
    let cpu = ort::ep::CPU::default().with_arena_allocator(true).build();
    let mut builder = Session::builder(&environment)
        .map_err(|e| load_error(role, e))?
        .with_no_environment_execution_providers()
        .map_err(|e| load_error(role, e))?
        .with_execution_providers([cpu.error_on_failure()])
        .map_err(|e| load_error(role, e))?
        // Explicit CPU registration alone leaves ORT free to select CoreML.
        .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
        .map_err(|e| load_error(role, e))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| load_error(role, e))?
        .with_parallel_execution(false)
        .map_err(|e| load_error(role, e))?
        .with_intra_threads(1)
        .map_err(|e| load_error(role, e))?
        .with_inter_threads(1)
        .map_err(|e| load_error(role, e))?;
    for (name, bytes) in external {
        builder = builder
            .with_external_initializer_file_in_memory(name, bytes)
            .map_err(|e| load_error(role, e))?;
    }
    builder
        .commit_from_memory(bytes)
        .map_err(|e| load_error(role, e))
}

/// Load the exact separately authenticated author GigaAM VAD graph.
pub(crate) fn load_verified_vad_cpu(
    graph: VerifiedGigaamVadGraph,
) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
    const INPUTS: &[StreamingTensorSpec] = &[
        StreamingTensorSpec {
            name: "features",
            element: TensorElement::F32,
            shape: &[-1, 64, -1],
        },
        StreamingTensorSpec {
            name: "lengths",
            element: TensorElement::I64,
            shape: &[-1],
        },
    ];
    const OUTPUTS: &[StreamingTensorSpec] = &[StreamingTensorSpec {
        name: "logits",
        element: TensorElement::F32,
        shape: &[-1, -1],
    }];
    let role = "gigaam_vad";
    let session = build_verified_cpu(graph.bytes(), [], role)?;
    // VAD has no streaming-cache dimensions or symbolic output exceptions.
    streaming_session(role, session, (INPUTS, OUTPUTS), OutputProfile::Vad)
}

/// Load only exact role-pinned streaming graphs, not arbitrary ONNX bytes.
pub(crate) fn load_verified_streaming_cpu(
    graph: VerifiedV4StreamingGraph,
) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
    let role = graph.role();
    let specs = role
        .graph_specs()
        .ok_or_else(|| load_error(role.as_str(), "not a v4 streaming ONNX role"))?;
    let session = build_verified_cpu(graph.bytes(), [], role.as_str())?;
    streaming_session(role.as_str(), session, specs, OutputProfile::V4)
}

/// Load one immutable, role-qualified conditioned streaming graph. External
/// initializer buffers remain owned by ORT through session construction.
pub(crate) fn load_multilingual_streaming_cpu(
    graph: VerifiedMultilingualStreamingGraph,
) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
    let (role, bytes, external) = graph.into_parts();
    let specs = multilingual_streaming_graph_specs(role)
        .ok_or_else(|| load_error(role.as_str(), "not a conditioned streaming graph"))?;
    let session = build_verified_cpu(&bytes, external, role.as_str())?;
    streaming_session(role.as_str(), session, specs, OutputProfile::Multilingual)
}

/// Verify the exact CTC cached graph role at runtime; no generic graph load.
pub(crate) fn load_verified_ctc_streaming_cpu(
    graph: VerifiedV4CtcStreamingGraph,
) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
    let role = graph.role();
    let specs = role
        .graph_specs()
        .ok_or_else(|| load_error(role.as_str(), "not a v4 CTC streaming graph"))?;
    let session = build_verified_cpu(graph.bytes(), [], role.as_str())?;
    streaming_session(role.as_str(), session, specs, OutputProfile::V4)
}
