"""Compile the pinned WeSpeaker ONNX to a static Core ML sidecar on macOS.
Tested with Python 3.12, coremltools 9.0, onnx 1.24.0, numpy 2.3.5 and Xcode 26.2.
The Float16 bridge packs 148 rounded rows followed by 148 scaled residuals.
"""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import coremltools as ct
import numpy as np
import onnx
from coremltools.converters.mil.mil import Builder as mb, types

SOURCE = "3955447b0499dc9e0a4541a895df08b03c69098eba4e56c02b5603e9f7f4fcbb"
CPU_FILES = {
    "model.espresso.net": "b3f4b361b61f456145501f93b8b208ba58e9333188d49a0fad6d364dd29497e1",
    "model.espresso.shape": "6a4665c742e99e2a1c34d4e5fcacc0a7f29037c6c3806e9cb49b73c31b1960ac",
    "model.espresso.weights": "a1a55a981933de666563da2fe9792b23b538a88ff10b6541620f349fd0a6e9f9",
}
ANE_FILES = {
    "model.mil": "a6fe3e5ef6d4c2b203d7bb5839c3dba29f1cc4d19ca0747ac521940ae28f3721",
    "weights/weight.bin": "f602136ff6f9b7f429b9ed2ea919a8eae813932450a585a48719034a46578bc6",
}


def checked_bytes(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return data


def activation(x, dtype):
    if dtype is np.float16 and x.dtype != types.fp16:
        return mb.cast(x=x, dtype="fp16")
    return x


def backbone(mel, nodes, weights, ane):
    features = {"222": mb.expand_dims(x=mb.transpose(x=mel, perm=[0, 2, 1]), axes=[1])}
    for i, node in enumerate(nodes[2:87], start=2):
        # Keep the first convolution and ReLU in FP32. The remaining 35
        # convolutions and their residual connections use FP16 on the ANE.
        dtype = np.float16 if ane and i >= 4 else np.float32
        x = activation(features[node.input[0]], dtype)
        if node.op_type == "Conv":
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            p = attrs["pads"]
            out = mb.conv(
                x=x, weight=weights[node.input[1]].astype(dtype, copy=False),
                bias=weights[node.input[2]].astype(dtype, copy=False),
                strides=attrs["strides"], dilations=attrs["dilations"], groups=attrs["group"],
                pad_type="custom", pad=[p[0], p[2], p[1], p[3]],
            )
        elif node.op_type == "Add":
            out = mb.add(x=x, y=activation(features[node.input[1]], dtype))
        elif node.op_type == "Relu":
            out = mb.relu(x=x)
        else:
            raise ValueError(f"Unexpected operation {node.op_type}")
        features[node.output[0]] = out
    x = features["343"]
    return mb.cast(x=x, dtype="fp32") if ane else x


def convert(source, package, ane=False):
    graph = onnx.load_from_string(checked_bytes(source, SOURCE)).graph
    w = {t.name: onnx.numpy_helper.to_array(t).copy() for t in graph.initializer}
    target = ct.target.iOS17 if ane else ct.target.iOS14

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 296, 80), dtype=types.fp32)],
                opset_version=target)
    def prog(mel):
        upper, lower = mb.split(x=mel, axis=1, num_splits=2)
        mel = mb.add(x=upper, y=mb.mul(x=lower, y=np.float32(1 / 1024)))
        x = backbone(mel, graph.node, w, ane)
        # Three downsampling stages leave 19 frames. Preserve sample variance.
        mean = mb.reduce_mean(x=x, axes=[3], keep_dims=True)
        sub = mb.sub(x=x, y=mean)
        var = mb.reduce_mean(x=mb.mul(x=sub, y=sub), axes=[3], keep_dims=True)
        var = mb.real_div(x=mb.mul(x=var, y=np.float32(19)), y=np.float32(18))
        std = mb.sqrt(x=mb.add(x=var, y=np.float32(w["358"].item())))
        stats = mb.concat(values=[mb.reshape(x=p, shape=[1, 2560]) for p in (mean, std)], axis=1)
        raw = mb.linear(x=stats, weight=w["model.seg_1.weight"], bias=w["model.seg_1.bias"])
        return mb.identity(x=raw, name="encoded")  # The pinned mean_vec is zero.

    model = ct.convert(prog, source="milinternal", convert_to="mlprogram" if ane else "neuralnetwork",
                       compute_precision=ct.precision.FLOAT32 if ane else None,
                       minimum_deployment_target=target, skip_model_load=True)
    model.user_defined_metadata["source_sha256"] = SOURCE
    model.save(str(package))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--ane", action="store_true", help="Build the mixed-precision ANE sidecar")
    args = parser.parse_args()
    source = args.model_dir.resolve(strict=True) / "wespeaker_resnet34.onnx"
    target = source.with_suffix(".ane.mlmodelc" if args.ane else ".mlmodelc")
    if os.path.lexists(target):
        parser.error(f"Refusing to replace {target}")
    with TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / target.name
        package = output.with_suffix(".mlpackage")
        convert(source, package, args.ane)
        subprocess.run(["xcrun", "coremlcompiler", "compile", package, tmp], check=True)
        files = ANE_FILES if args.ane else CPU_FILES
        for name, digest in files.items():
            checked_bytes(output / name, digest)
        output.rename(target)


if __name__ == "__main__":
    main()
