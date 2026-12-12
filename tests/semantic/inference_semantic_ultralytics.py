"""
Semantic segmentation ground truth from Ultralytics.

Runs the exported ONNX through Ultralytics' SemanticSegmentationPredictor so
the reference includes its exact LetterBox preprocessing and scale_masks
postprocessing. Writes each class-ID map as raw int32 alongside a JSON index.
"""

import glob
import json
import os
import shutil
import sys

import numpy as np
from ultralytics import YOLO

SEMANTIC_SUBDIR = os.path.join("results", "semantic", "ultralytics")

# Keep in sync with PARITY_MODELS in inference_semantic_cpp.cpp
# and models/export_onnx_yolo26_semantic.py.
PARITY_MODELS = ["yolo26n-sem"]


def run_model(onnx_path: str, image_paths: list, imgsz: int) -> list:
    print(f"\n####### Semantic segmentation inference for {onnx_path} #######")
    model = YOLO(onnx_path, task="semantic")

    entries = []
    for image_path in image_paths:
        results = model.predict(image_path, imgsz=imgsz, device="cpu", verbose=False)
        # SemanticSegmentationPredictor stores the class map in results[0].masks.data
        # or results[0].semantic_mask depending on Ultralytics version.
        res = results[0]
        if hasattr(res, "semantic_mask") and res.semantic_mask is not None:
            raw_map = res.semantic_mask.data
        elif hasattr(res, "masks") and res.masks is not None:
            raw_map = res.masks.data
        else:
            raise RuntimeError(f"No semantic mask found on Ultralytics Results for {image_path}")

        if hasattr(raw_map, "cpu"):
            raw_map = raw_map.cpu().numpy()
        class_map = np.asarray(raw_map, dtype=np.int32)
        if class_map.ndim == 3 and class_map.shape[0] == 1:
            class_map = class_map[0]
        assert class_map.ndim == 2, f"expected (H, W) class map, got {class_map.shape}"

        stem = os.path.splitext(os.path.basename(image_path))[0]
        model_stem = os.path.splitext(os.path.basename(onnx_path))[0]
        rel = os.path.join(SEMANTIC_SUBDIR, f"{model_stem}__{stem}.bin")
        class_map.tofile(rel)

        entries.append({
            "image_path": os.path.abspath(image_path),
            "semantic_file": rel,
            "height": int(class_map.shape[0]),
            "width": int(class_map.shape[1]),
            "num_unique_classes": int(np.unique(class_map).size),
        })
        print(f"  {stem}: {class_map.shape} unique_classes={np.unique(class_map).size}")

    return entries


def main() -> None:
    images_path = os.path.join("data", "images")
    weights_path = "models"

    for path in (images_path, weights_path):
        if not os.path.exists(path):
            print(f"Path '{path}' does not exist.")
            sys.exit(1)

    with open("inference_config.json") as f:
        imgsz = int(json.load(f).get("imgsz", 320))

    if os.path.exists("results"):
        shutil.rmtree("results")
    os.makedirs(SEMANTIC_SUBDIR)

    image_paths = sorted(
        p for p in glob.glob(os.path.join(images_path, "*"))
        if os.path.splitext(p)[1].lower() in (".jpg", ".jpeg", ".png")
    )
    if not image_paths:
        print(f"No images found in '{images_path}'.")
        sys.exit(1)

    out = {}
    for model_stem in PARITY_MODELS:
        onnx_path = os.path.join(weights_path, model_stem + ".onnx")
        if not os.path.exists(onnx_path):
            print(f"Skipping {model_stem}: {onnx_path} not found.")
            continue
        out[model_stem] = {
            "weights_path": os.path.abspath(onnx_path),
            "task": "semantic",
            "results": run_model(onnx_path, image_paths, imgsz),
        }
    if not out:
        print("No parity models found; nothing to compare.")
        sys.exit(1)

    with open(os.path.join("results", "results_ultralytics.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("\nResults saved to 'results/results_ultralytics.json'.")


if __name__ == "__main__":
    main()
