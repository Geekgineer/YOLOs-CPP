#!/usr/bin/env python3
"""Generate synthetic ONNX models with the YOLOv7 detection layout.

Output is [batch, boxes, 5 + classes]: cx, cy, w, h, objectness, class scores.
As in make_synthetic_models.py the constant is multiplied by the image mean, so
a white image of the model's size (mean 1.0) reproduces the values below.

Requires: onnx, numpy
Usage:    python3 make_synthetic_yolov7_models.py [output_dir]
"""

import os
import sys

import numpy as np

from make_synthetic_models import _image_input, _output, _save, _scaled_constant

SIZE = 64


def write_model(path, rows):
    # Zero rows keep boxes > features, the shape auto-detection expects of V7.
    constant = np.zeros((1, 16, len(rows[0])), dtype=np.float32)
    constant[0, :len(rows)] = rows
    nodes, inits = _scaled_constant("output0", constant, reshape_dims=2)
    _save(path, nodes, inits, [_image_input(None, SIZE)],
          [_output("output0", None, constant.shape[1:])])


def write_models(out_dir):
    os.makedirs(out_dir, exist_ok=True)

    #                          cx  cy   w   h  obj   class scores
    write_model(os.path.join(out_dir, "det_v7.onnx"), [
        [10, 10, 10, 10, 0.90, 0.10, 0.50, 0.20],   # class 1, product 0.45
        [40, 10, 10, 10, 0.80, 0.05, 0.10, 0.95],   # class 2, product 0.76
        [20, 40, 16, 16, 0.95, 0.60, 0.00, 0.00],   # class 0, product 0.57
        [22, 40, 16, 16, 0.70, 0.90, 0.00, 0.00],   # class 0, product 0.63, overlaps
    ])
    write_model(os.path.join(out_dir, "det_v7_single.onnx"), [
        [20, 20, 10, 10, 0.90, 0.50],
    ])


if __name__ == "__main__":
    write_models(sys.argv[1] if len(sys.argv) > 1 else "models")
