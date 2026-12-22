#!/usr/bin/env python3
"""Synthetic ONNX models for test_model_io.cpp (input/output/batch validation).

Usage: python3 make_model_io_models.py <out_dir>
"""

import os
import sys

from make_synthetic_models import (
    _image_input,
    _output,
    _save,
    _scaled_constant,
    detection_constant,
    obb_constant,
    pose_constant,
)

import numpy as np
from onnx import TensorProto, helper


def write_models(out_dir):
    os.makedirs(out_dir, exist_ok=True)

    def model(name, const, batch=None, channels=3, size=640):
        dims = list(const.shape[1:])
        nodes, inits = _scaled_constant("output0", const, reshape_dims=len(dims))
        _save(
            os.path.join(out_dir, name),
            nodes, inits,
            [_image_input(batch, size, channels)],
            [_output("output0", batch, dims)],
        )

    def typed(name, consts, fp16=False, batch=None):
        """One model (dynamic batch unless given), one output per constant."""
        size = 224 if name.startswith("io_cls") else 640
        nodes, inits, outputs = [], [], []
        for i, const in enumerate(consts):
            out = f"output{i}"
            dims = list(const.shape[1:])
            raw = out + "_f32" if fp16 else out
            new_nodes, new_inits = _scaled_constant(raw, const, reshape_dims=len(dims))
            nodes += new_nodes if i == 0 else new_nodes[1:]  # one ReduceMean only
            inits += new_inits
            if fp16:
                nodes.append(helper.make_node("Cast", [raw], [out], to=TensorProto.FLOAT16))
            elem = TensorProto.FLOAT16 if fp16 else TensorProto.FLOAT
            outputs.append(helper.make_tensor_value_info(out, elem, ["batch" if batch is None else batch] + dims))
        _save(os.path.join(out_dir, name), nodes, inits,
              [_image_input(batch, size)], outputs)

    def zeros(*dims):
        return np.zeros((1,) + dims, dtype=np.float32)

    protos = zeros(32, 160, 160)

    # Right shapes, wrong element type.
    typed("io_det_fp16.onnx", [zeros(6, 100)], fp16=True)
    typed("io_seg_fp16.onnx", [zeros(38, 100), protos], fp16=True)
    typed("io_pose_fp16.onnx", [zeros(56, 100)], fp16=True)
    typed("io_obb_fp16.onnx", [zeros(20, 100)], fp16=True)
    typed("io_cls_fp16.onnx", [zeros(10)], fp16=True)

    # Right element type, shapes no decoder can read.
    typed("io_det_rank2.onnx", [zeros(6)])
    typed("io_det_noclass.onnx", [zeros(4, 100)])
    typed("io_det_v7_noclass.onnx", [zeros(100, 5)])
    typed("io_nas_badboxes.onnx", [zeros(100, 3), zeros(100, 2)])
    typed("io_nas_badscores.onnx", [zeros(100, 4), zeros(50, 2)])
    typed("io_seg_nocoeffs.onnx", [zeros(36, 100), protos])
    typed("io_seg_badprotos.onnx", [zeros(38, 100), zeros(16, 160, 160)])
    typed("io_pose_badshape.onnx", [zeros(50, 100)])
    typed("io_obb_rank2.onnx", [zeros(20)])
    typed("io_cls_rank4.onnx", [zeros(10, 1, 1)])

    depth_nodes, depth_inits = _scaled_constant("output0_f32", np.ones((1, 1, 64, 64)), 3)
    depth_nodes.append(helper.make_node("Cast", ["output0_f32"], ["output0"], to=TensorProto.FLOAT16))
    _save(os.path.join(out_dir, "io_depth_fp16.onnx"), depth_nodes, depth_inits,
          [_image_input(None, 64)],
          [helper.make_tensor_value_info("output0", TensorProto.FLOAT16, ["batch", 1, 64, 64])])

    model("io_det_gray.onnx", detection_constant(6, 100), channels=1)
    model("io_depth.onnx", np.ones((1, 1, 64, 64), dtype=np.float32), size=64)

    # Fixed batch of 3, each with a dynamic-batch twin to compare results against.
    seg_det = np.concatenate(
        [detection_constant(6, 100), np.full((1, 32, 100), 0.1, dtype=np.float32)], axis=1)
    seg_protos = np.linspace(-2.0, 2.0, 32 * 160 * 160, dtype=np.float32).reshape(1, 32, 160, 160)
    for task, consts in [
        ("det", [detection_constant(6, 100)]),
        ("seg", [seg_det, seg_protos]),
        ("pose", [pose_constant(100)]),
        ("obb", [obb_constant(15, 100)]),
        ("cls", [np.linspace(0.5, 9.5, 10, dtype=np.float32).reshape(1, 10)]),
    ]:
        typed(f"io_{task}_dyn.onnx", consts)
        typed(f"io_{task}_b3.onnx", consts, batch=3)
    typed("io_det_b3_fp16.onnx", [detection_constant(6, 100)], fp16=True, batch=3)


if __name__ == "__main__":
    write_models(sys.argv[1] if len(sys.argv) > 1 else "models")
