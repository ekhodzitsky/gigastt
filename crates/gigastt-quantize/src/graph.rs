//! ONNX graph rewrite: opset bump and integer MatMul/Conv chains.

use crate::onnx_proto::{AttributeProto, ModelProto, NodeProto, TensorProto};
use crate::weights::QuantizedWeight;
use crate::{ATTR_INT, CAST_TO_FLOAT, INT64, MIN_OPSET};

/// Ensure the model imports opset (domain "") ≥ [`MIN_OPSET`]; bump it if lower
/// and add the default operator set if the model declares none.
pub(crate) fn bump_opset(model: &mut ModelProto) {
    let default = model
        .opset_import
        .iter_mut()
        .find(|o| o.domain() == "" || o.domain() == "ai.onnx");
    match default {
        Some(o) => {
            if o.version() < MIN_OPSET {
                o.version = Some(MIN_OPSET);
            }
        }
        None => {
            model
                .opset_import
                .push(crate::onnx_proto::OperatorSetIdProto {
                    domain: Some(String::new()),
                    version: Some(MIN_OPSET),
                });
        }
    }
}

/// Quantize A, apply the integer kernel, cast to float and combine channel scales.
fn integer_chain(
    node: &NodeProto,
    qw: &QuantizedWeight,
    base: &str,
) -> (Vec<NodeProto>, String, String) {
    let (op, suffix, scale, attrs) = match node.op_type() {
        "Conv" => ("ConvInteger", "ci", "scale_c", copy_conv_attrs(node)),
        _ => ("MatMulInteger", "mm", "scale_vec", Vec::new()),
    };
    let a_q = format!("{base}_a_q");
    let a_scale = format!("{base}_a_scale");
    let a_zp = format!("{base}_a_zp");
    let int = format!("{base}_{suffix}_i32");
    let float = format!("{base}_{suffix}_f32");
    let scale = format!("{base}_{scale}");
    let scale_mul = format!("{base}_scale_mul");
    let nodes = vec![
        NodeProto {
            op_type: Some("DynamicQuantizeLinear".into()),
            input: vec![node.input[0].clone()],
            output: vec![a_q.clone(), a_scale.clone(), a_zp.clone()],
            name: Some(format!("{base}_dynq")),
            ..Default::default()
        },
        NodeProto {
            op_type: Some(op.into()),
            input: vec![a_q, qw.q_name.clone(), a_zp, qw.zp_name.clone()],
            output: vec![int.clone()],
            name: Some(format!("{base}_{}", op.to_ascii_lowercase())),
            attribute: attrs,
            ..Default::default()
        },
        cast_to_float(&int, &float, &format!("{base}_cast")),
        mul(a_scale, qw.s_name.clone(), &scale, scale_mul),
    ];
    (nodes, float, scale)
}

fn mul(left: String, right: String, output: &str, name: String) -> NodeProto {
    NodeProto {
        op_type: Some("Mul".into()),
        input: vec![left, right],
        output: vec![output.into()],
        name: Some(name),
        ..Default::default()
    }
}

/// MatMul and Gemm broadcast the scale along the last output dimension.
pub(crate) fn build_matmul_chain(node: &NodeProto, qw: &QuantizedWeight) -> Vec<NodeProto> {
    let base = node_base_name(node);
    let (mut nodes, float, scale) = integer_chain(node, qw, &base);
    nodes.push(mul(
        float,
        scale,
        &node.output[0],
        format!("{base}_rescale"),
    ));
    nodes
}

/// Build the dynamic-INT8 replacement chain for a `Conv`:
/// `Y = Cast(ConvInteger(DynQ(A), W)) * reshape(a_scale * W_scale) [+ reshape(bias)]`.
///
/// The Conv's spatial attributes (`strides`, `pads`, `dilations`, `group`,
/// `kernel_shape`, `auto_pad`) are copied verbatim onto `ConvInteger`, which
/// takes no bias — any bias is folded back as a trailing `Add`.
pub(crate) fn build_conv_chain(
    node: &NodeProto,
    qw: &QuantizedWeight,
    initializers: &[TensorProto],
    chain_initializers: &mut Vec<TensorProto>,
) -> Vec<NodeProto> {
    let base = node_base_name(node);
    let (mut nodes, float, scale) = integer_chain(node, qw, &base);
    let shape = channel_broadcast_shape(&node.input[1], initializers);
    let mut broadcast = |input: &str, kind: &str, output: &str| {
        let name = format!("{base}_{kind}");
        let shape_name = format!("{name}_shape");
        chain_initializers.push(int64_shape_initializer(&shape_name, &shape));
        reshape_node(input, &shape_name, output, &format!("{name}_reshape"))
    };
    let reshaped = format!("{base}_scale_reshaped");
    nodes.push(broadcast(&scale, "scale", &reshaped));
    let bias = node
        .input
        .get(2)
        .filter(|b| !b.is_empty() && initializers.iter().any(|t| t.name() == *b));
    let output = &node.output[0];
    let rescale = format!("{base}_rescale");
    if let Some(bias) = bias {
        let scaled = format!("{base}_scaled");
        let bias_reshaped = format!("{base}_bias_reshaped");
        nodes.push(mul(float, reshaped, &scaled, rescale));
        nodes.push(broadcast(bias, "bias", &bias_reshaped));
        nodes.push(NodeProto {
            op_type: Some("Add".into()),
            input: vec![scaled, bias_reshaped],
            output: vec![output.clone()],
            name: Some(format!("{base}_bias_add")),
            ..Default::default()
        });
    } else {
        nodes.push(mul(float, reshaped, output, rescale));
    }
    nodes
}

/// `[1, C_out, 1, ...]` broadcast shape for a conv output of the given rank.
fn channel_broadcast_shape(weight_name: &str, initializers: &[TensorProto]) -> Vec<i64> {
    let weight = initializers.iter().find(|t| t.name() == weight_name);
    let rank = weight.map_or(4, |t| t.dims.len());
    let mut shape = vec![1i64; rank.max(2)];
    shape[1] = weight.map_or(0, |t| t.dims[0].max(0));
    shape
}

/// Build an INT64 1-D shape initializer (for `Reshape`'s second input).
fn int64_shape_initializer(name: &str, shape: &[i64]) -> TensorProto {
    let mut raw = Vec::with_capacity(shape.len() * 8);
    for &v in shape {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    TensorProto {
        name: Some(name.into()),
        dims: vec![shape.len() as i64],
        data_type: Some(INT64),
        raw_data: Some(raw),
        ..Default::default()
    }
}

/// A `Reshape` node `out = Reshape(data, shape_init)`.
fn reshape_node(data: &str, shape_init: &str, out: &str, name: &str) -> NodeProto {
    NodeProto {
        op_type: Some("Reshape".into()),
        input: vec![data.into(), shape_init.into()],
        output: vec![out.into()],
        name: Some(name.into()),
        ..Default::default()
    }
}

/// A `Cast` node to FLOAT.
fn cast_to_float(input: &str, output: &str, name: &str) -> NodeProto {
    NodeProto {
        op_type: Some("Cast".into()),
        input: vec![input.into()],
        output: vec![output.into()],
        name: Some(name.into()),
        attribute: vec![AttributeProto {
            name: Some("to".into()),
            i: Some(CAST_TO_FLOAT),
            r#type: Some(ATTR_INT),
            ..Default::default()
        }],
        ..Default::default()
    }
}

/// Copy the spatial attributes a `ConvInteger` understands from a `Conv`.
/// `ConvInteger` shares Conv's `strides`/`pads`/`dilations`/`group`/
/// `kernel_shape`/`auto_pad`; everything else (e.g. fused activations) is
/// dropped because there is no float weight to fuse against anymore.
fn copy_conv_attrs(node: &NodeProto) -> Vec<AttributeProto> {
    const CONV_ATTRS: &[&str] = &[
        "strides",
        "pads",
        "dilations",
        "group",
        "kernel_shape",
        "auto_pad",
    ];
    node.attribute
        .iter()
        .filter(|a| CONV_ATTRS.contains(&a.name()))
        .cloned()
        .collect()
}

/// Stable base name for the nodes/tensors we synthesize for a quantized op.
/// Falls back to the op's first output (always present and unique) when the
/// node itself is unnamed, so generated tensor names never collide.
fn node_base_name(node: &NodeProto) -> String {
    let raw = if !node.name().is_empty() {
        node.name().to_string()
    } else {
        node.output
            .first()
            .cloned()
            .unwrap_or_else(|| node.op_type().to_string())
    };
    sanitize(&raw)
}

/// Make a string safe as part of an ONNX tensor name (no `/` or `:`).
fn sanitize(s: &str) -> String {
    s.replace(['/', ':'], "_")
}
