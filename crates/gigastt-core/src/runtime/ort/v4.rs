//! Explicit verified v4 CPU session construction. No legacy cache/fallback.

use ort::{
    session::{Session, builder::GraphOptimizationLevel},
    value::{Outlet, TensorElementType},
};

use super::{factory::shared_environment, session::OrtSession};
use crate::model::{
    ArtifactRole, CtcArtifactRole, MULTILINGUAL_STREAMING_FRONT_CACHE_SHAPES,
    MULTILINGUAL_STREAMING_LAYER_CACHE_SHAPES, SplitAbi, StreamingTensorSpec, TensorAxis,
    TensorElement, TensorSpec, TranscriptStyle, V4_RNNT_SPLIT_ABI, V4_STREAMING_FRONT_CACHE_SHAPES,
    V4_STREAMING_LAYER_CACHE_SHAPES, VerifiedGigaamVadGraph, VerifiedMultilingualStreamingGraph,
    VerifiedMultilingualV2Graph, VerifiedV4CtcGraph, VerifiedV4CtcStreamingGraph, VerifiedV4Graph,
    VerifiedV4StreamingGraph, multilingual_streaming_graph_specs, multilingual_v2_abi,
};
use crate::runtime::{RuntimeError, RuntimeSession};

fn load_error(role: &str, message: impl std::fmt::Display) -> RuntimeError {
    RuntimeError::LoadFailed {
        path: role.into(),
        message: message.to_string(),
    }
}

fn validate_outlets(
    actual: &[Outlet],
    expected: &[TensorSpec],
    encoder_output: bool,
    role: &str,
) -> Result<(), RuntimeError> {
    if actual.len() != expected.len() {
        return Err(load_error(role, "unexpected v4 graph input/output count"));
    }
    for (actual, expected) in actual.iter().zip(expected) {
        if actual.name() != expected.name {
            return Err(load_error(role, "unexpected v4 graph tensor name/order"));
        }
        let ty = match expected.element {
            TensorElement::F32 => TensorElementType::Float32,
            TensorElement::I64 => TensorElementType::Int64,
        };
        if actual.dtype().tensor_type() != Some(ty) {
            return Err(load_error(role, "unexpected v4 graph tensor type"));
        }
        let shape = actual
            .dtype()
            .tensor_shape()
            .ok_or_else(|| load_error(role, "non-tensor v4 graph outlet"))?;
        if shape.len() != expected.axes.len() {
            return Err(load_error(role, "unexpected v4 graph tensor rank"));
        }
        for (index, (&dim, axis)) in shape.iter().zip(expected.axes).enumerate() {
            let valid = match axis {
                // Exact qualified encoder output uses a dynamic symbolic channel
                // axis in its exported metadata; actual width is checked at run.
                TensorAxis::Fixed(n)
                    if encoder_output && expected.name == "encoded" && index == 1 =>
                {
                    dim == -1 || dim == *n as i64
                }
                TensorAxis::Fixed(n) => dim == *n as i64,
                TensorAxis::Batch | TensorAxis::MelFrames | TensorAxis::Frames => dim == -1,
            };
            if !valid {
                return Err(load_error(
                    role,
                    format!(
                        "unexpected v4 graph dimension {}[{index}]={dim}",
                        expected.name
                    ),
                ));
            }
        }
    }
    Ok(())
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
    let (inputs, outputs, encoder_output) = match role {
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
    let session = build_verified_cpu(bytes, external, |message| {
        load_error(role.as_str(), message)
    })?;
    validate_outlets(session.inputs(), inputs, false, role.as_str())?;
    validate_outlets(session.outputs(), outputs, encoder_output, role.as_str())?;
    Ok(Box::new(OrtSession::from_session(session)))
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
    let (inputs, outputs, encoder) = match graph.role() {
        CtcArtifactRole::Encoder => (
            V4_RNNT_SPLIT_ABI.encoder_inputs,
            V4_RNNT_SPLIT_ABI.encoder_outputs,
            true,
        ),
        CtcArtifactRole::RawCtc => (INPUT, RAW, false),
        CtcArtifactRole::E2eCtc => (INPUT, E2E, false),
        CtcArtifactRole::Config => return Err(load_error(role, "CTC config is not an ONNX graph")),
    };
    let session = build_verified_cpu(graph.bytes(), [], |message| load_error(role, message))?;
    validate_outlets(session.inputs(), inputs, false, role)?;
    validate_outlets(session.outputs(), outputs, encoder, role)?;
    Ok(Box::new(OrtSession::from_session(session)))
}

fn build_verified_cpu(
    bytes: &[u8],
    external: impl IntoIterator<Item = (String, std::sync::Arc<[u8]>)>,
    error: impl Fn(String) -> RuntimeError,
) -> Result<Session, RuntimeError> {
    let environment = shared_environment()?;
    let cpu = ort::ep::CPU::default().with_arena_allocator(true).build();
    let mut builder = Session::builder(&environment)
        .map_err(|e| error(e.to_string()))?
        .with_no_environment_execution_providers()
        .map_err(|e| error(e.to_string()))?
        .with_execution_providers([cpu.error_on_failure()])
        .map_err(|e| error(e.to_string()))?
        // Explicit CPU registration alone leaves ORT free to select CoreML.
        .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
        .map_err(|e| error(e.to_string()))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| error(e.to_string()))?
        .with_parallel_execution(false)
        .map_err(|e| error(e.to_string()))?
        .with_intra_threads(1)
        .map_err(|e| error(e.to_string()))?
        .with_inter_threads(1)
        .map_err(|e| error(e.to_string()))?;
    for (name, bytes) in external {
        builder = builder
            .with_external_initializer_file_in_memory(name, bytes)
            .map_err(|e| error(e.to_string()))?;
    }
    builder
        .commit_from_memory(bytes)
        .map_err(|e| error(e.to_string()))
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
    let error = |message: String| RuntimeError::LoadFailed {
        path: "gigaam_vad".into(),
        message,
    };
    let session = build_verified_cpu(graph.bytes(), [], error)?;
    for (actual, expected) in [(session.inputs(), INPUTS), (session.outputs(), OUTPUTS)] {
        // VAD has no streaming-cache dimensions or symbolic output exceptions.
        validate_streaming_outlets(actual, expected, false, (0, &[], &[]))
            .map_err(|message| error(format!("GigaAM VAD ABI: {message}")))?;
    }
    Ok(Box::new(OrtSession::from_session(session)))
}

/// Load only exact role-pinned streaming graphs, not arbitrary ONNX bytes.
pub(crate) fn load_verified_streaming_cpu(
    graph: VerifiedV4StreamingGraph,
) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
    let role = graph.role();
    let error = |message: String| RuntimeError::LoadFailed {
        path: role.as_str().into(),
        message,
    };
    let (inputs, outputs) = role
        .graph_specs()
        .ok_or_else(|| error("not a v4 streaming ONNX role".into()))?;
    let session = build_verified_cpu(graph.bytes(), [], error)?;
    validate_streaming_outlets(
        session.inputs(),
        inputs,
        false,
        (
            768,
            V4_STREAMING_FRONT_CACHE_SHAPES,
            V4_STREAMING_LAYER_CACHE_SHAPES,
        ),
    )
    .map_err(error)?;
    validate_streaming_outlets(
        session.outputs(),
        outputs,
        true,
        (
            768,
            V4_STREAMING_FRONT_CACHE_SHAPES,
            V4_STREAMING_LAYER_CACHE_SHAPES,
        ),
    )
    .map_err(error)?;
    Ok(Box::new(OrtSession::from_session(session)))
}

/// Load one immutable, role-qualified conditioned streaming graph. External
/// initializer buffers remain owned by ORT through session construction.
pub(crate) fn load_multilingual_streaming_cpu(
    graph: VerifiedMultilingualStreamingGraph,
) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
    let (role, bytes, external) = graph.into_parts();
    let error = |message: String| RuntimeError::LoadFailed {
        path: role.as_str().into(),
        message,
    };
    let (inputs, outputs) = multilingual_streaming_graph_specs(role)
        .ok_or_else(|| error("not a conditioned streaming graph".into()))?;
    let session = build_verified_cpu(&bytes, external, error)?;
    let geometry = (
        1024,
        MULTILINGUAL_STREAMING_FRONT_CACHE_SHAPES,
        MULTILINGUAL_STREAMING_LAYER_CACHE_SHAPES,
    );
    validate_streaming_outlets(session.inputs(), inputs, false, geometry).map_err(error)?;
    validate_streaming_outlets(session.outputs(), outputs, true, geometry).map_err(error)?;
    Ok(Box::new(OrtSession::from_session(session)))
}

/// Verify the exact CTC cached graph role at runtime; no generic graph load.
pub(crate) fn load_verified_ctc_streaming_cpu(
    graph: VerifiedV4CtcStreamingGraph,
) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
    let role = graph.role();
    let error = |message: String| load_error(role.as_str(), message);
    let (inputs, outputs) = role
        .graph_specs()
        .ok_or_else(|| error("not a v4 CTC streaming graph".into()))?;
    let session = build_verified_cpu(graph.bytes(), [], error)?;
    let geometry = (
        768,
        V4_STREAMING_FRONT_CACHE_SHAPES,
        V4_STREAMING_LAYER_CACHE_SHAPES,
    );
    validate_streaming_outlets(session.inputs(), inputs, false, geometry).map_err(error)?;
    validate_streaming_outlets(session.outputs(), outputs, true, geometry).map_err(error)?;
    Ok(Box::new(OrtSession::from_session(session)))
}

type StreamingGeometry = (
    usize,
    &'static [&'static [usize]],
    &'static [&'static [usize]],
);

fn validate_streaming_outlets(
    actual: &[Outlet],
    expected: &[StreamingTensorSpec],
    output: bool,
    geometry: StreamingGeometry,
) -> Result<(), String> {
    if actual.len() != expected.len() {
        return Err("unexpected v4 streaming graph input/output count".into());
    }
    for (actual, expected) in actual.iter().zip(expected) {
        let ty = match expected.element {
            TensorElement::F32 => TensorElementType::Float32,
            TensorElement::I64 => TensorElementType::Int64,
        };
        if actual.name() != expected.name || actual.dtype().tensor_type() != Some(ty) {
            return Err(format!(
                "unexpected v4 streaming graph outlet {} type/name",
                expected.name
            ));
        }
        let shape = actual
            .dtype()
            .tensor_shape()
            .ok_or_else(|| format!("non-tensor v4 streaming outlet {}", expected.name))?;
        let shape_ok = shape.len() == expected.shape.len()
            && shape
                .iter()
                .zip(expected.shape)
                .enumerate()
                .all(|(axis, (&got, &want))| {
                    got == want
                        || (output
                            && want == -1
                            && inferred_streaming_output_axis(expected.name, axis, geometry)
                                == Some(got))
                });
        if !shape_ok {
            return Err(format!(
                "unexpected v4 streaming outlet {} shape {:?}",
                expected.name,
                shape.as_ref()
            ));
        }
    }
    Ok(())
}

// ORT can resolve a symbolic output axis to its known physical geometry.
// Do not accept a fixed temporal width or any unqualified specialization.
fn inferred_streaming_output_axis(
    name: &str,
    axis: usize,
    geometry: StreamingGeometry,
) -> Option<i64> {
    let (channels, front, layers) = geometry;
    let known = if name == "pre_encoded" || name == "encoded" {
        match (name, axis) {
            (_, 0) => 1,
            ("encoded", 1) | ("pre_encoded", 2) => channels,
            _ => return None,
        }
    } else {
        let (index, shapes) = if let Some(index) = name.strip_prefix("next_front_") {
            (index, front)
        } else {
            (name.strip_prefix("next_cache_")?, layers)
        };
        *shapes.get(index.parse::<usize>().ok()?)?.get(axis)?
    };
    i64::try_from(known).ok()
}
