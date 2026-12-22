# Development Guide

Architecture overview, extending YOLOs-CPP, and debugging.

## Architecture

```
include/yolos/
├── core/                    # Shared utilities
│   ├── types.hpp           # Detection, Segmentation types
│   ├── preprocessing.hpp   # Letterbox, normalization
│   ├── nms.hpp             # Non-maximum suppression
│   ├── drawing.hpp         # Visualization
│   ├── version.hpp         # YOLO version detection
│   ├── utils.hpp           # Helper functions
│   └── session_base.hpp    # ONNX session wrapper
├── tasks/                   # Task implementations
│   ├── detection.hpp       # YOLODetector
│   ├── segmentation.hpp    # YOLOSegDetector
│   ├── pose.hpp            # YOLOPoseDetector
│   ├── obb.hpp             # YOLOOBBDetector
│   ├── classification.hpp  # YOLOClassifier
│   ├── semantic.hpp        # YOLOSemanticSegmenter
│   ├── depth.hpp           # YOLODepthEstimator
│   └── yoloe.hpp           # YOLOEDetector, YOLOESegDetector (open-vocabulary)
└── yolos.hpp               # Master include
```

## Core Components

### Preprocessing (`preprocessing.hpp`)

```cpp
// Resize with padding into a normalized RGB blob in CHW order
std::vector<float> blob;
cv::Size actualSize;
yolos::preprocessing::letterBoxToBlob(image, blob, /*targetChannels=*/3,
                                      cv::Size(640, 640), actualSize);
```

### NMS (`nms.hpp`)

```cpp
// Class-aware NMS: boxes of different classes never suppress each other
std::vector<cv::Rect2f> boxes;  // with one score and class ID per box
std::vector<int> indices;       // the boxes to keep
yolos::nms::NMSBoxesFBatched(
    boxes, scores, classIds,
    confThreshold, iouThreshold,
    indices
);
```

### Drawing (`drawing.hpp`)

```cpp
yolos::drawing::drawBoundingBox(image, box, label, color);
yolos::drawing::drawSegmentationMask(image, mask, color, alpha);
yolos::drawing::drawPoseSkeleton(image, keypoints, yolos::getPoseSkeleton());
yolos::drawing::drawDepthMap(image, depth);
```

## Adding a New YOLO Version

### Step 1: Update Version Enum

```cpp
// include/yolos/core/version.hpp
enum class YOLOVersion {
    Auto, V7, V8, V10, V11, V12, V26, NAS,
    VNew  // Add your version
};
```

### Step 2: Implement Postprocessing

<!-- not compiled -->
```cpp
// include/yolos/tasks/detection.hpp
void postprocessVNew(/* params */) {
    // Parse model output
    // Apply NMS
    // Return detections
}
```

### Step 3: Update Factory

<!-- not compiled -->
```cpp
switch (version) {
    case YOLOVersion::VNew:
        return postprocessVNew(...);
    // ...
}
```

### Step 4: Add Tests

```cpp
// tests/detection/compare_results.cpp
// Add model to test suite
```

## Open-Vocabulary (YOLOE)

YOLOE is not a new output-tensor layout: exports match the same postprocessing as the backbone
(YOLO11 → standard detection/seg; YOLO26 → end-to-end seg). Integration lives in
[`include/yolos/tasks/yoloe.hpp`](https://github.com/Geekgineer/YOLOs-CPP/blob/main/include/yolos/tasks/yoloe.hpp) as thin wrappers over
`YOLODetector` / `YOLOSegDetector` with inline class names, `setClasses()`, and agnostic NMS defaults.

- **ONNX semantics:** Ultralytics documents `set_classes()` **before** `export(format="onnx")` for text-prompt models; that bakes the vocabulary into the graph. C++ supplies matching strings for labeling—see [Model Guide — YOLOE and ONNX runtime](models.md#yoloe-and-onnx-runtime-ultralytics). Prompt-free `*-pf` models use a large fixed vocabulary; the `.names` file line count must match the export.
- **Export:** [`scripts/export_yoloe_onnx.py`](https://github.com/Geekgineer/YOLOs-CPP/blob/main/scripts/export_yoloe_onnx.py) (Ultralytics `YOLOE`, `set_classes`, `export(..., nms=False)`).
- **Parity tests:** [`tests/test_yoloe.sh`](https://github.com/Geekgineer/YOLOs-CPP/blob/main/tests/test_yoloe.sh) — Ultralytics `YOLOE` vs C++ `YOLOESegDetector` (JSON + mask comparison, same workflow as segmentation tests). ONNX for CI is produced by [`tests/yoloe/models/export_yoloe_test_onnx.py`](https://github.com/Geekgineer/YOLOs-CPP/blob/main/tests/yoloe/models/export_yoloe_test_onnx.py); class names live in [`tests/yoloe/inference_config.json`](https://github.com/Geekgineer/YOLOs-CPP/blob/main/tests/yoloe/inference_config.json).
- **Docs / benchmarks:** [Model Guide](models.md#yoloe-open-vocabulary-detection-segmentation), [`benchmarks/README.md`](https://github.com/Geekgineer/YOLOs-CPP/blob/main/benchmarks/README.md).

## ONNX Runtime Integration

### Session Management

```cpp
Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "YOLOs-CPP");
Ort::SessionOptions options;

// CPU optimization
options.SetIntraOpNumThreads(4);
options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);

// GPU (CUDA)
OrtCUDAProviderOptions cuda_options{};
options.AppendExecutionProvider_CUDA(cuda_options);

Ort::Session session(env, "model.onnx", options);
```

### Memory Efficiency

```cpp
// Pre-allocate buffers
std::vector<float> inputBuffer(3 * 640 * 640);

// Create tensor from existing memory
Ort::Value::CreateTensor<float>(
    memoryInfo,
    inputBuffer.data(),
    inputBuffer.size(),
    inputShape.data(),
    inputShape.size()
);
```

## Debugging

### Enable Verbose Output

```cpp
Ort::Env env(ORT_LOGGING_LEVEL_VERBOSE, "Debug");
```

### Profile Inference

```cpp
#include <chrono>

auto start = std::chrono::high_resolution_clock::now();
auto detections = detector.detect(frame);
auto end = std::chrono::high_resolution_clock::now();

auto ms = std::chrono::duration<double, std::milli>(end - start).count();
std::cout << "Inference: " << ms << " ms" << std::endl;
```

### Validate Against Python

```bash
# Run comparison tests
cd tests
./test_detection.sh
```

## Code Style

- **C++17** standard
- **camelCase** for variables and functions (`detect`, `confThreshold`)
- **PascalCase** for classes and types (`YOLODetector`, `BoundingBox`)
- **UPPER_CASE** for constants
- Use `const` and `[[nodiscard]]` where appropriate

## Building Tests

```bash
cd tests
./build_test.sh 0  # Detection
./build_test.sh 1  # Classification
./build_test.sh 2  # Segmentation
./build_test.sh 3  # Pose
./build_test.sh 4  # OBB
./build_test.sh 5  # All tasks
./build_test.sh 6  # YOLOE
./build_test.sh 7  # API: batches, loading from memory
./build_test.sh 8  # Depth
./build_test.sh 9  # Semantic segmentation
./build_test.sh 10 # NMS
```

## Benchmarking

```bash
cd benchmarks
./auto_bench.sh 1.20.1 0 yolo11n,yolov8n
```

## Next Steps

- [Contributing](../contributing.md) — Submit changes
- [Model Guide](models.md) — Model compatibility
