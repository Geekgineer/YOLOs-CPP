#!/usr/bin/env python3
"""Generate synthetic YOLOv7 and YOLO-NAS models with two overlapping boxes.

The boxes belong to different classes, so class-aware NMS keeps both and
class-agnostic NMS keeps only the higher-scoring one. As in
make_synthetic_models.py the constants are multiplied by the image mean, so a
white image of the model's size (mean 1.0) reproduces the values below.

Requires: onnx, numpy
Usage:    python3 make_synthetic_agnostic_nms_models.py [output_dir]
"""

import os
import sys

import numpy as np

from make_synthetic_models import _image_input, _output, _save, _scaled_constant

SIZE = 64
ROWS = 16  # unused rows stay zero, so they score below any threshold


def _constants(path, outputs):
    nodes, inits, infos = [], [], []
    for name, rows in outputs:
        constant = np.zeros((1, ROWS, len(rows[0])), dtype=np.float32)
        constant[0, :len(rows)] = rows
        n, i = _scaled_constant(name, constant, reshape_dims=2)
        nodes += n[1:] if nodes else n  # the image mean is computed once
        inits += i
        infos.append(_output(name, None, constant.shape[1:]))
    _save(path, nodes, inits, [_image_input(None, SIZE)], infos)


def write_models(out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # YOLOv7: cx, cy, w, h, objectness, class scores
    _constants(os.path.join(out_dir, "det_v7_overlap.onnx"), [
        ("output0", [
            [20, 20, 16, 16, 1.0, 0.90, 0.10],
            [22, 20, 16, 16, 1.0, 0.10, 0.80],
        ]),
    ])
    # YOLO-NAS: x1, y1, x2, y2 boxes and per-class scores
    _constants(os.path.join(out_dir, "det_nas_overlap.onnx"), [
        ("boxes", [[12, 12, 28, 28], [14, 12, 30, 28]]),
        ("scores", [[0.90, 0.10], [0.10, 0.80]]),
    ])


if __name__ == "__main__":
    write_models(sys.argv[1] if len(sys.argv) > 1 else "models")
