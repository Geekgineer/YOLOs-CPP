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
)

import numpy as np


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

    model("io_det_gray.onnx", detection_constant(6, 100), channels=1)
    model("io_depth.onnx", np.ones((1, 1, 64, 64), dtype=np.float32), size=64)


if __name__ == "__main__":
    write_models(sys.argv[1] if len(sys.argv) > 1 else "models")
