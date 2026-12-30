//! Ordered graph metadata checks for the qualified v4 profiles.
use super::super::session::OrtSession;
use super::load_error;
use crate::model::{
    MULTILINGUAL_STREAMING_FRONT_CACHE_SHAPES, MULTILINGUAL_STREAMING_LAYER_CACHE_SHAPES,
    StreamingTensorSpec, TensorAxis, TensorElement, TensorSpec, V4_STREAMING_FRONT_CACHE_SHAPES,
    V4_STREAMING_LAYER_CACHE_SHAPES,
};
use crate::runtime::{RuntimeError, RuntimeSession};
use ort::{
    session::Session,
    value::{Outlet, TensorElementType},
};

fn tensor_type(element: TensorElement) -> TensorElementType {
    match element {
        TensorElement::F32 => TensorElementType::Float32,
        TensorElement::I64 => TensorElementType::Int64,
    }
}

fn checked_session<T>(
    session: Session,
    (inputs, outputs): (&[T], &[T]),
    count_error: &str,
    validate: impl Fn(&Outlet, &T, bool) -> Result<(), String>,
) -> Result<Box<dyn RuntimeSession>, String> {
    for (actual, expected, output) in [
        (session.inputs(), inputs, false),
        (session.outputs(), outputs, true),
    ] {
        if actual.len() != expected.len() {
            return Err(count_error.into());
        }
        for (actual, expected) in actual.iter().zip(expected) {
            validate(actual, expected, output)?;
        }
    }
    Ok(Box::new(OrtSession::from_session(session)))
}

pub(super) fn full_context_session(
    role: &str,
    session: Session,
    (inputs, outputs, encoder): (&[TensorSpec], &[TensorSpec], bool),
) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
    checked_session(
        session,
        (inputs, outputs),
        "unexpected v4 graph input/output count",
        |actual, expected, output| validate_full_context(actual, expected, encoder && output),
    )
    .map_err(|e| load_error(role, e))
}

fn validate_full_context(
    actual: &Outlet,
    expected: &TensorSpec,
    encoder_output: bool,
) -> Result<(), String> {
    if actual.name() != expected.name {
        return Err("unexpected v4 graph tensor name/order".into());
    }
    if actual.dtype().tensor_type() != Some(tensor_type(expected.element)) {
        return Err("unexpected v4 graph tensor type".into());
    }
    let shape = actual
        .dtype()
        .tensor_shape()
        .ok_or("non-tensor v4 graph outlet")?;
    validate_full_shape(shape, expected, encoder_output)
}

fn validate_full_shape(
    shape: &[i64],
    expected: &TensorSpec,
    encoder_output: bool,
) -> Result<(), String> {
    if shape.len() != expected.axes.len() {
        return Err("unexpected v4 graph tensor rank".into());
    }
    for (index, (&dim, &axis)) in shape.iter().zip(expected.axes).enumerate() {
        let valid = match axis {
            // ORT can leave the encoder channel width symbolic. Check it again at run time.
            TensorAxis::Fixed(n) => {
                dim == n as i64
                    || (encoder_output && expected.name == "encoded" && index == 1 && dim == -1)
            }
            TensorAxis::Batch | TensorAxis::MelFrames | TensorAxis::Frames => dim == -1,
        };
        if !valid {
            return Err(format!(
                "unexpected v4 graph dimension {}[{index}]={dim}",
                expected.name
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) enum OutputProfile {
    V4,
    Multilingual,
    Vad,
}

pub(super) fn streaming_session(
    role: &str,
    session: Session,
    specs: (&[StreamingTensorSpec], &[StreamingTensorSpec]),
    profile: OutputProfile,
) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
    checked_session(
        session,
        specs,
        "unexpected v4 streaming graph input/output count",
        |actual, expected, output| validate_streaming(actual, expected, output.then_some(profile)),
    )
    .map_err(|message| match profile {
        OutputProfile::Vad => load_error(role, format!("GigaAM VAD ABI: {message}")),
        _ => load_error(role, message),
    })
}

fn validate_streaming(
    actual: &Outlet,
    expected: &StreamingTensorSpec,
    profile: Option<OutputProfile>,
) -> Result<(), String> {
    if actual.name() != expected.name
        || actual.dtype().tensor_type() != Some(tensor_type(expected.element))
    {
        return Err(format!(
            "unexpected v4 streaming graph outlet {} type/name",
            expected.name
        ));
    }
    let shape = actual
        .dtype()
        .tensor_shape()
        .ok_or_else(|| format!("non-tensor v4 streaming outlet {}", expected.name))?;
    if !streaming_shape_matches(shape, expected, profile) {
        return Err(format!(
            "unexpected v4 streaming outlet {} shape {:?}",
            expected.name,
            shape.as_ref()
        ));
    }
    Ok(())
}

fn streaming_shape_matches(
    shape: &[i64],
    expected: &StreamingTensorSpec,
    profile: Option<OutputProfile>,
) -> bool {
    shape.len() == expected.shape.len()
        && shape
            .iter()
            .zip(expected.shape)
            .enumerate()
            .all(|(axis, (&got, &want))| {
                got == want
                    || (want == -1
                        && profile.and_then(|p| p.output_axis(expected.name, axis)) == Some(got))
            })
}

// ORT can resolve a symbolic output axis to its known physical geometry.
// Do not accept a fixed temporal width or any unqualified specialization.
impl OutputProfile {
    fn output_axis(self, name: &str, axis: usize) -> Option<i64> {
        let (channels, front, layers) = match self {
            Self::V4 => (
                768,
                V4_STREAMING_FRONT_CACHE_SHAPES,
                V4_STREAMING_LAYER_CACHE_SHAPES,
            ),
            Self::Multilingual => (
                1024,
                MULTILINGUAL_STREAMING_FRONT_CACHE_SHAPES,
                MULTILINGUAL_STREAMING_LAYER_CACHE_SHAPES,
            ),
            Self::Vad => return None,
        };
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
}

#[cfg(test)]
mod tests;
