#!/usr/bin/env python3
"""Generate tiny synthetic ONNX models for the semantic segmentation tests.

These are not YOLO networks. They reproduce the tensor shapes, dtypes, and
metadata contracts of a YOLO26-sem export (and unbaked 4D float logits exports)
so the C++ segmenter can be tested without downloading weights or PyTorch.

Requires: onnx, numpy
Usage:    python3 make_synthetic_models.py [output_dir]
"""

import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET = 13
SIZE = 320


def _save(path, nodes, initializers, inputs, outputs, metadata=None):
    graph = helper.make_graph(nodes, os.path.basename(path), inputs, outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = 8
    if metadata:
        for key, value in metadata.items():
            entry = model.metadata_props.add()
            entry.key = key
            entry.value = value
    onnx.checker.check_model(model)
    onnx.save(model, path)
    print(f"wrote {path}")


def _vertical_stripes_uint8():
    """320x320 uint8 map with 5 equal vertical bands: classes 0, 1, 2, 3, 4."""
    arr = np.zeros((1, SIZE, SIZE), dtype=np.uint8)
    band = SIZE // 5  # 64 px each
    for cls_id in range(5):
        arr[0, :, cls_id * band : (cls_id + 1) * band] = cls_id
    return arr


def write_models(out_dir):
    os.makedirs(out_dir, exist_ok=True)

    images_1 = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, SIZE, SIZE])
    images_dyn = helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, SIZE, SIZE])

    # 1. semantic_uint8_synthetic.onnx: [1, 320, 320] uint8 with ONNX `task` and `names` metadata
    stripes = _vertical_stripes_uint8()
    _save(
        os.path.join(out_dir, "semantic_uint8_synthetic.onnx"),
        [helper.make_node("Identity", ["_cls_const"], ["output0"])],
        [numpy_helper.from_array(stripes, "_cls_const")],
        [images_1],
        [helper.make_tensor_value_info("output0", TensorProto.UINT8, [1, SIZE, SIZE])],
        metadata={
            "task": "semantic",
            "names": "{0: 'road', 1: 'sidewalk', 2: 'building', 3: 'sky', 4: 'car'}",
        },
    )

    # 2. semantic_uint8_dynamic_batch.onnx: ["batch", 320, 320] uint8 dependent on per-image mean
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["_mean"], axes=[1, 2, 3], keepdims=0),
        helper.make_node("Reshape", ["_mean", "_reshape_shape"], ["_mean_3d"]),
        helper.make_node("Mul", ["_mean_3d", "_scale10"], ["_offset"]),
        helper.make_node("Add", ["_offset", "_base_stripes"], ["_sum_f32"]),
        helper.make_node("Cast", ["_sum_f32"], ["output0"], to=TensorProto.UINT8),
    ]
    inits = [
        numpy_helper.from_array(np.array([-1, 1, 1], dtype=np.int64), "_reshape_shape"),
        numpy_helper.from_array(np.array([10.0], dtype=np.float32), "_scale10"),
        numpy_helper.from_array(stripes.astype(np.float32), "_base_stripes"),
    ]
    _save(
        os.path.join(out_dir, "semantic_uint8_dynamic_batch.onnx"),
        nodes,
        inits,
        [images_dyn],
        [helper.make_tensor_value_info("output0", TensorProto.UINT8, ["batch", SIZE, SIZE])],
    )

    # 3. semantic_int32_synthetic.onnx: [1, 320, 320] int32 with IDs > 255
    int32_map = np.zeros((1, SIZE, SIZE), dtype=np.int32)
    int32_map[0, :, :100] = 0
    int32_map[0, :, 100:220] = 300
    int32_map[0, :, 220:] = 512
    _save(
        os.path.join(out_dir, "semantic_int32_synthetic.onnx"),
        [helper.make_node("Identity", ["_i32_const"], ["output0"])],
        [numpy_helper.from_array(int32_map, "_i32_const")],
        [images_1],
        [helper.make_tensor_value_info("output0", TensorProto.INT32, [1, SIZE, SIZE])],
    )

    # 4. semantic_logits_synthetic.onnx: [1, 4, 40, 40] float32 (1/8-scale 4-class quadrants)
    small = SIZE // 8  # 40
    half = small // 2  # 20
    logits = np.full((1, 4, small, small), -5.0, dtype=np.float32)
    logits[0, 0, :half, :half] = 5.0   # top-left -> class 0
    logits[0, 1, :half, half:] = 5.0   # top-right -> class 1
    logits[0, 2, half:, :half] = 5.0   # bottom-left -> class 2
    logits[0, 3, half:, half:] = 5.0   # bottom-right -> class 3
    _save(
        os.path.join(out_dir, "semantic_logits_synthetic.onnx"),
        [helper.make_node("Identity", ["_logits_const"], ["output0"])],
        [numpy_helper.from_array(logits, "_logits_const")],
        [images_1],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4, small, small])],
    )

    # 5. semantic_binary_logits.onnx: [1, 1, 40, 40] float32 (left < 0 -> 0, right > 0 -> 1)
    bin_logits = np.full((1, 1, small, small), -2.0, dtype=np.float32)
    bin_logits[0, 0, :, half:] = 2.0
    _save(
        os.path.join(out_dir, "semantic_binary_logits.onnx"),
        [helper.make_node("Identity", ["_bin_const"], ["output0"])],
        [numpy_helper.from_array(bin_logits, "_bin_const")],
        [images_1],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 1, small, small])],
    )

    # 6. not_semantic_det.onnx: [1, 84, 100] float32 detection output, must be rejected
    det = np.zeros((1, 84, 100), dtype=np.float32)
    _save(
        os.path.join(out_dir, "not_semantic_det.onnx"),
        [helper.make_node("Identity", ["_det_const"], ["output0"])],
        [numpy_helper.from_array(det, "_det_const")],
        [images_1],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 84, 100])],
    )

    # 7. not_semantic_instseg.onnx: 2-output instance segmentation model, must be rejected
    inst0 = np.zeros((1, 116, 100), dtype=np.float32)
    inst1 = np.zeros((1, 32, 80, 80), dtype=np.float32)
    _save(
        os.path.join(out_dir, "not_semantic_instseg.onnx"),
        [
            helper.make_node("Identity", ["_inst0"], ["output0"]),
            helper.make_node("Identity", ["_inst1"], ["output1"]),
        ],
        [
            numpy_helper.from_array(inst0, "_inst0"),
            numpy_helper.from_array(inst1, "_inst1"),
        ],
        [images_1],
        [
            helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 116, 100]),
            helper.make_tensor_value_info("output1", TensorProto.FLOAT, [1, 32, 80, 80]),
        ],
    )

    # 8. not_semantic_depth.onnx: [1, 1, 320, 320] float32 with task=depth metadata, must be rejected
    depth = np.ones((1, 1, SIZE, SIZE), dtype=np.float32)
    _save(
        os.path.join(out_dir, "not_semantic_depth.onnx"),
        [helper.make_node("Identity", ["_depth_const"], ["output0"])],
        [numpy_helper.from_array(depth, "_depth_const")],
        [images_1],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 1, SIZE, SIZE])],
        metadata={"task": "depth"},
    )


if __name__ == "__main__":
    write_models(sys.argv[1] if len(sys.argv) > 1 else "models")
