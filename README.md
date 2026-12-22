<p align="center">
  <img src="https://raw.githubusercontent.com/Geekgineer/YOLOs-CPP/main/data/cover.png" alt="YOLOs-CPP" width="100%"/>
</p>

<h1 align="center">YOLOs-CPP</h1>
<h3 align="center">Production-Ready YOLO Inference Engine for C++</h3>

<p align="center">
  <em>One C++ API for YOLOv5 through YOLO26: detection, segmentation, pose, OBB, classification and depth, on CPU or NVIDIA GPU</em>
</p>

<p align="center">
  <a href="https://github.com/Geekgineer/YOLOs-CPP/stargazers"><img src="https://img.shields.io/github/stars/Geekgineer/YOLOs-CPP?style=flat-square&logo=github&color=f5c211" alt="Stars"/></a>
  <a href="https://github.com/Geekgineer/YOLOs-CPP/network/members"><img src="https://img.shields.io/github/forks/Geekgineer/YOLOs-CPP?style=flat-square&logo=github&color=3b82f6" alt="Forks"/></a>
  <a href="https://github.com/Geekgineer/YOLOs-CPP/releases"><img src="https://img.shields.io/github/v/release/Geekgineer/YOLOs-CPP?style=flat-square&color=10b981" alt="Release"/></a>
  <a href="https://github.com/Geekgineer/YOLOs-CPP/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-ef4444?style=flat-square" alt="License"/></a>
  <a href="https://github.com/Geekgineer/YOLOs-CPP/actions"><img src="https://img.shields.io/github/actions/workflow/status/Geekgineer/YOLOs-CPP/main.yml?style=flat-square&label=CI" alt="CI"/></a>
</p>

<p align="center">
  <a href="#-quick-start">Quick Start</a> · 
  <a href="#-features">Features</a> · 
  <a href="#supported-models">Models</a> · 
  <a href="#-api-reference">API</a> · 
  <a href="#-benchmarks">Benchmarks</a> · 
  <a href="docs/guides/getting-started.md">Docs</a>
</p>

---

## 📰 Latest News

* **[2026.08.23]** Released [ros2_yolos_trt](https://github.com/Geekgineer/ros2_yolos_trt), a ROS 2 TensorRT inference package achieving **sub-2 ms inference latency**.
* **[2026.08.02]** Released **v1.1.0** with depth estimation, batch inference, in-memory model loading, and Ultralytics parity improvements. See the [release notes](https://github.com/Geekgineer/YOLOs-CPP/releases/tag/v1.1.0).
* **[2026.08.02]** Added monocular metric depth estimation for YOLO26 via `yolos::depth::YOLODepthEstimator` and the `image_depth_inference` example.
* **[2026.08.02]** Added batch inference with `batchDetect`, `batchSegment`, and `batchClassify`, plus in-memory model loading across all supported tasks.
* **[2026.04.11]** Added [YOLOE](https://arxiv.org/abs/2503.07465) open-vocabulary detection and segmentation in C++. See the [Model Guide](docs/guides/models.md#yoloe-open-vocabulary-detection-segmentation) and the `image_yoloe_seg` / `video_yoloe_seg` examples.
* **[2026.01.22]** Released [YOLOs-CPP-TensorRT](https://github.com/Geekgineer/YOLOs-CPP-TensorRT), achieving **530+ FPS** on NVIDIA GPUs and Jetson platforms.
* **[2026.01.22]** Released [motcpp](https://github.com/Geekgineer/motcpp), a C++ implementation of popular multi-object tracking (MOT) algorithms.
* **[2026.01.22]** Released the [ros2_yolos_cpp](https://github.com/Geekgineer/ros2_yolos_cpp) ROS 2 integration package.
* **[2026.01.18]** Released production-ready **v1.0.0**. [Watch the demo](https://www.youtube.com/watch?v=Ax5vaYJ-mVQ).
* **[2025.05.15]** Added image classification support.
* **[2025.04.04]** Released [Depths-CPP](https://github.com/Geekgineer/Depths-CPP), a new project for real-time metric depth estimation.
* **[2025.03.16]** Added pose estimation support.
* **[2025.02.19]** Added YOLOv12 object detection support.
* **[2025.02.11]** Added oriented bounding box (OBB) support.
* **[2025.01.29]** Added YOLOv9 object detection support.
* **[2025.01.26]** Added YOLOv9 segmentation support.
* **[2025.01.26]** Added segmentation support for YOLOv8 and YOLO11, including quantized models.
* **[2024.10.23]** Released **v0.0.1**, the initial YOLOs-CPP release with object detection support.

---

## Why YOLOs-CPP?

**YOLOs-CPP** is a production-grade inference engine that brings the entire YOLO ecosystem to C++. Unlike scattered implementations, YOLOs-CPP provides a **unified, consistent API** across all YOLO versions and tasks.

```cpp
#include "yolos/yolos.hpp"

// One API for all YOLO versions and tasks
auto detector = yolos::det::YOLODetector("yolo11n.onnx", "coco.names");
auto detections = detector.detect(frame);
```

### The Problem

- **Fragmented ecosystem**: Each YOLO version has different C++ implementations
- **Inconsistent APIs**: Different interfaces for detection, segmentation, pose
- **Production gaps**: Most implementations lack proper error handling, testing, and optimization

### The Solution

YOLOs-CPP unifies everything under one roof:

| What You Get | Description |
|--------------|-------------|
| **Unified API** | Same interface for YOLOv5 through YOLO26 |
| **All Tasks** | Detection, Segmentation, Semantic Segmentation, Pose, OBB, Classification, Depth, [YOLOE](docs/guides/models.md#yoloe-open-vocabulary-detection-segmentation) open-vocabulary |
| **Battle-Tested** | 56 Ultralytics-parity tests + 170 self-contained tests, CI/CD pipeline |
| **Optimized** | Zero-copy preprocessing, batched NMS, GPU acceleration |
| **Batch Inference** | `batchDetect` / `batchSegment` / `batchClassify` in one ONNX call, [with fallback](docs/api/api.md#batch-inference) |
| **Flexible Loading** | Models from a file path or [straight from memory](docs/api/api.md#in-memory-model-loading) (encrypted stores, network streams, embedded resources) |
| **Cross-Platform** | Linux, Windows, macOS, Docker |

---

## 🎬 Demo

<table>
  <tr>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/Geekgineer/YOLOs-CPP/main/data/SIG_experience_center_seg_processed.gif" alt="Instance Segmentation" width="100%"/>
      <br/><strong>Instance Segmentation</strong>
    </td>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/Geekgineer/YOLOs-CPP/main/data/dance_output.gif" alt="Pose Estimation" width="100%"/>
      <br/><strong>Pose Estimation</strong>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/Geekgineer/YOLOs-CPP/main/data/final_test_compressed_output.gif" alt="Object Detection" width="100%"/>
      <br/><strong>Real-time Detection</strong>
    </td>
    <td align="center" width="50%">
      <img src="https://raw.githubusercontent.com/Geekgineer/YOLOs-CPP/main/data/SIG_experience_center_seg_processed-2.gif" alt="Multi-Object Detection and Segmentation" width="100%"/>
      <br/><strong>Multi-Object Detection</strong>
    </td>
  </tr>
</table>

---

## ⚡ Quick Start

### Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| C++ Compiler | C++17 | GCC 9+, Clang 10+, MSVC 2019+ |
| CMake | ≥ 3.16 | |
| OpenCV | ≥ 4.5 | Core, ImgProc, HighGUI |
| ONNX Runtime | ≥ 1.16 | Auto-downloaded by build script |

### Installation

```bash
# Clone
git clone https://github.com/Geekgineer/YOLOs-CPP.git
cd YOLOs-CPP

# Build (auto-downloads ONNX Runtime)
./build.sh 1.20.1 0   # CPU build
./build.sh 1.20.1 1   # GPU build (requires CUDA)

# Run
./build/image_inference models/yolo11n.onnx data/dog.jpg
```

<details>
<summary><strong>📦 Manual CMake Build</strong></summary>

```bash
# Download ONNX Runtime
wget https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-linux-x64-1.20.1.tgz
tar -xzf onnxruntime-linux-x64-1.20.1.tgz

# Configure and build
mkdir build && cd build
cmake .. -DONNXRUNTIME_DIR=../onnxruntime-linux-x64-1.20.1 -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

</details>

### Use as a CMake Library

Link `yolos::yolos` from your own project with `add_subdirectory` (or `FetchContent`). The target carries the include path, C++17, OpenCV `core` and `imgproc`, and ONNX Runtime. The bundled applications are not built unless `YOLOS_BUILD_EXAMPLES=ON`.

```cmake
set(ONNXRUNTIME_DIR "/path/to/onnxruntime-linux-x64-1.20.1")
add_subdirectory(YOLOs-CPP)
target_link_libraries(my_app PRIVATE yolos::yolos)
```

If your code calls `cv::imread`, `cv::VideoCapture` or `cv::imshow`, include and link `imgcodecs`, `videoio` or `highgui` yourself. On Windows, copy `onnxruntime.dll` next to your executable.

<details>
<summary><strong>🐳 Docker</strong></summary>

```bash
# CPU
docker build -f Dockerfile.cpu -t yolos-cpp:cpu .
docker run --rm -it yolos-cpp:cpu

# GPU (requires nvidia-docker)
docker build -t yolos-cpp:gpu .
docker run --gpus all --rm -it yolos-cpp:gpu
```

</details>

---

## 🎯 Features

### Supported Models

| Version | Detection | Segmentation | Semantic | Pose | OBB | Classification | Depth |
|---------|:---------:|:------------:|:--------:|:----:|:---:|:--------------:|:-----:|
| YOLOv5  | ✅ | — | — | — | — | — | — |
| YOLOv6  | ✅ | — | — | — | — | — | — |
| YOLOv7  | ✅ | — | — | — | — | — | — |
| YOLOv8  | ✅ | ✅ | — | ✅ | ✅ | ✅ | — |
| YOLOv9  | ✅ | — | — | — | — | — | — |
| YOLOv10 | ✅ | — | — | — | — | — | — |
| YOLOv11 | ✅ | ✅ | — | ✅ | ✅ | ✅ | — |
| YOLOv12 | ✅ | — | — | — | — | — | — |
| **YOLO26** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **[YOLOE](docs/guides/models.md#yoloe-open-vocabulary-detection-segmentation)** (open-vocab) | ✅ | ✅ | — | — | — | — | — |

Open-vocabulary [YOLOE](docs/guides/models.md#yoloe-open-vocabulary-detection-segmentation) uses ONNX exported after `set_classes()` (text) or prompt-free `*-pf` checkpoints; see the guide for how that differs from interactive Python prompts. Export with [`scripts/export_yoloe_onnx.py`](scripts/export_yoloe_onnx.py), then run `./build/image_yoloe_seg` or `./build/video_yoloe_seg`, or the [benchmarks](benchmarks/README.md) `yoloe-seg` task.

> **Depth estimation** (`yolo26{n,s,m,l,x}-depth`) and **semantic segmentation** (`yolo26{n,s,m,l,x}-sem`) are YOLO26-only. See [Depth Estimation](docs/api/api.md#depth-estimation--yolosdepth) and [Semantic Segmentation](docs/api/api.md#semantic-segmentation--yolossem).

### Core Capabilities

- **🚀 High Performance**: Zero-copy preprocessing, optimized NMS, GPU acceleration
- **🎯 Precision Matched**: Identical results to Ultralytics Python (validated by 56 parity tests)
- **📦 Self-Contained**: No Python runtime, no external dependencies at runtime
- **🔌 Easy Integration**: Header-based library, modern C++17 API
- **⚙️ Flexible**: CPU/GPU, dynamic/static input shapes, configurable thresholds
- **📚 Batch Inference**: Multiple images per ONNX Runtime call, with automatic per-image fallback for fixed-batch exports
- **🔐 In-Memory Models**: Load ONNX bytes directly — no file on disk required
- **📐 Metric Depth**: YOLO26 monocular depth estimation returning per-pixel meters
- **⬜ Grayscale Inputs**: Single-channel models are detected from the input tensor and preprocessed accordingly

---

## 📖 API Reference

### Object Detection

```cpp
#include <opencv2/imgcodecs.hpp>  // cv::imread
#include "yolos/yolos.hpp"

// Initialize
yolos::det::YOLODetector detector("model.onnx", "coco.names", /*gpu=*/true);

// Detect
cv::Mat frame = cv::imread("image.jpg");
auto detections = detector.detect(frame, /*conf=*/0.25f, /*iou=*/0.45f);

// Process results
for (const auto& det : detections) {
    std::cout << "Class: " << det.className 
              << " Conf: " << det.confidence 
              << " Box: " << det.box << std::endl;
}

// Visualize
detector.drawDetections(frame, detections);
```

### Instance Segmentation

```cpp
yolos::seg::YOLOSegDetector detector("yolo11n-seg.onnx", "coco.names", true);
auto segments = detector.segment(frame);
detector.drawSegmentations(frame, segments, /*maskAlpha=*/0.5f);
```

### Semantic Segmentation

```cpp
yolos::sem::YOLOSemanticSegmenter segmenter("yolo26n-sem.onnx", "", /*gpu=*/true);
cv::Mat classMap = segmenter.segment(frame);         // CV_8UC1 (or CV_32SC1 if nc > 256)
segmenter.drawSemantic(frame, classMap, /*alpha=*/0.5f);
```

```bash
./build/image_semantic_inference models/yolo26n-sem.onnx data/dog.jpg
```

### Pose Estimation

```cpp
yolos::pose::YOLOPoseDetector detector("yolo11n-pose.onnx", "", true);
auto poses = detector.detect(frame);
detector.drawPoses(frame, poses);
```

### Oriented Bounding Boxes (OBB)

```cpp
yolos::obb::YOLOOBBDetector detector("yolo11n-obb.onnx", "dota.names", true);
auto boxes = detector.detect(frame);
detector.drawOBBs(frame, boxes);
```

### Image Classification

```cpp
yolos::cls::YOLOClassifier classifier("yolo11n-cls.onnx", "imagenet.names", true);
auto result = classifier.classify(frame);
std::cout << "Predicted: " << result.className << " (" << result.confidence * 100 << "%)" << std::endl;
```

### Batch Inference

One ONNX Runtime call for many images — the throughput win on GPU. Requires a model
exported with `dynamic=True`; fixed-batch exports fall back to a per-image loop
automatically, so the call works either way. See
[Batch Inference](docs/api/api.md#batch-inference).

```cpp
std::vector<cv::Mat> images = {cv::imread("a.jpg"), cv::imread("b.jpg"), cv::imread("c.jpg")};

yolos::det::YOLODetector detector("yolo11n.onnx", "coco.names", /*gpu=*/true);

// One result vector per input image, in input order
auto results = detector.batchDetect(images, /*conf=*/0.25f, /*iou=*/0.45f);

// Also: batchSegment(), batchClassify(), and batchDetect() for pose and OBB
```

```bash
./build/batch_image_inference models/yolo11n.onnx data/ models/coco.names
```

### In-Memory Model Loading

For encrypted stores, network streams and resources embedded in the binary — the model
never needs to exist as a file. See
[In-Memory Model Loading](docs/api/api.md#in-memory-model-loading).

```cpp
// Bytes from anywhere: decryption, download, embedded array
std::vector<uint8_t> bytes = yolos::utils::readFileBytes("yolo11n.onnx");

// Class names come in as a vector, so no labels file is needed either
yolos::det::YOLODetector detector(bytes.data(), bytes.size(), {"person", "bicycle", "car"});

// ONNX Runtime copied the buffer during construction — safe to wipe it now
auto detections = detector.detect(frame);
```

### TensorRT (NVIDIA)

Off by default. Needs an ONNX Runtime build that includes TensorRT. See
[Device Selection](docs/api/api.md#device-selection).

```cpp
yolos::DeviceOptions device;
device.useTensorRT = true;
device.fp16 = true;                    // half precision
device.cachePath = "/tmp/trt_cache";   // skip the engine build on later starts

yolos::det::YOLODetector detector("yolo11n.onnx", "coco.names", device);
```

### Depth Estimation

```cpp
yolos::depth::YOLODepthEstimator estimator("yolo26n-depth.onnx", true);
cv::Mat depth = estimator.estimate(frame);          // CV_32FC1, meters
std::cout << depth.at<float>(y, x) << " m" << std::endl;
estimator.drawDepth(frame, depth);
```

```bash
./build/image_depth_inference models/yolo26n-depth.onnx data/dog.jpg
```

Unlike the tasks above, depth takes no labels file and no confidence/IoU thresholds —
the model outputs a single dense per-pixel map, not classes to filter. See [Depth
Estimation](docs/api/api.md#depth-estimation--yolosdepth) for the units and colormap
options.


### YOLOE (open-vocabulary segmentation)

See [Model Guide — YOLOE](docs/guides/models.md#yoloe-open-vocabulary-detection-segmentation) for export and benchmarks.

```cpp
#include "yolos/tasks/yoloe.hpp"
yolos::yoloe::YOLOESegDetector det("models/yoloe-26s-seg-text.onnx",
    {"person", "car", "bus", "bicycle", "motorcycle", "truck"}, /*gpu=*/true);
auto segs = det.segment(frame);
det.drawSegmentations(frame, segs);
```

```bash
# Image → image (JPEG/PNG …)
./build/image_yoloe_seg data/photo.jpg out.jpg models/yoloe-26n-seg.onnx "person,car,bus" 0

# Video → MP4
./build/video_yoloe_seg data/Transmission.mp4 out.mp4 models/yoloe-26n-seg.onnx "person,car,bus" 1
```

---

## 📊 Benchmarks

Tested on Intel i7-12700H (CPU) / NVIDIA RTX 3060 (GPU), 640×640 input:

| Model | Task | Device | FPS | Latency | Memory |
|-------|------|--------|----:|--------:|-------:|
| YOLOv11n | Detection | CPU | 15 | 67ms | 48MB |
| YOLOv11n | Detection | GPU | 97 | 10ms | 412MB |
| YOLOv8n | Detection | GPU | 86 | 12ms | 398MB |
| YOLO26n | Detection | GPU | 78 | 13ms | 425MB |
| YOLOv11n-seg | Segmentation | GPU | 65 | 15ms | 524MB |
| YOLOv11n-pose | Pose | GPU | 80 | 12ms | 445MB |

<details>
<summary><strong>Run Your Own Benchmarks</strong></summary>

```bash
cd benchmarks
./auto_bench.sh 1.20.1 0 yolo11n,yolov8n,yolo26n
```

Results are saved to `benchmarks/results/`.

</details>

---

## 🏗️ Architecture

```
YOLOs-CPP/
├── include/yolos/           # Core library
│   ├── core/                # Shared utilities
│   │   ├── types.hpp        # Detection, Segmentation result types
│   │   ├── preprocessing.hpp # Letterbox, normalization
│   │   ├── nms.hpp          # Non-maximum suppression
│   │   ├── drawing.hpp      # Visualization utilities
│   │   └── version.hpp      # YOLO version detection
│   ├── tasks/               # Task implementations
│   │   ├── detection.hpp    # Object detection
│   │   ├── segmentation.hpp # Instance segmentation
│   │   ├── pose.hpp         # Pose estimation
│   │   ├── obb.hpp          # Oriented bounding boxes
│   │   ├── classification.hpp
│   │   ├── depth.hpp        # Monocular metric depth (YOLO26)
│   │   ├── semantic.hpp     # Semantic segmentation (YOLO26)
│   │   └── yoloe.hpp        # YOLOE open-vocabulary (det/seg)
│   └── yolos.hpp            # Main include (includes all)
├── src/                     # Example applications
├── examples/                # Task-specific examples
├── tests/                   # Automated test suite
├── benchmarks/              # Performance benchmarking
└── models/                  # Sample models & labels
```

---

## 📚 Documentation

| Guide | Description |
|-------|-------------|
| [Installation](docs/guides/getting-started.md) | System requirements, build options, troubleshooting |
| [Usage Guide](docs/examples/examples.md) | API reference, code examples, best practices |
| [Model Guide](docs/guides/models.md) | Supported models, ONNX export, quantization |
| [Development](docs/guides/architecture.md) | Architecture, extending the library, debugging |
| [Contributing](docs/contributing.md) | Code style, PR process, testing |
| [Windows Setup](docs/YOLOs-CPP_on_Windows_11.md) | Windows-specific build instructions |

---

## 🧪 Testing

YOLOs-CPP includes a comprehensive test suite that validates C++ inference against Ultralytics Python:

```bash
cd tests
./test_all.sh        # Run all suites
./test_detection.sh  # Run detection only
```

Two kinds of test run in every suite. **Parity** tests compare C++ output against a
fresh Ultralytics Python run on the same weights and images. **Self-contained** tests
assert library behaviour directly against synthetic ONNX models or fixed reference
values — no downloaded weights and no Ultralytics reference run. 76 of the 170 need
nothing but the compiler; the other 94 use Python only to generate a synthetic model.

| Task | Parity | Self-contained | Total | Status |
|------|-------:|---------------:|------:|:------:|
| Detection | 7 | 3 | 10 | ✅ |
| Segmentation | 8 | — | 8 | ✅ |
| Pose | 7 | — | 7 | ✅ |
| OBB | 7 | — | 7 | ✅ |
| Classification | 6 | 7 | 13 | ✅ |
| Depth | 7 | 34 | 41 | ✅ |
| Semantic | 6 | 17 | 23 | ✅ |
| YOLOE | 8 | — | 8 | ✅ |
| API (batch, in-memory, model checks) | — | 93 | 93 | ✅ |
| NMS | — | 16 | 16 | ✅ |
| **Total** | **56** | **170** | **226** | ✅ |

Each suite runs as its own CI job across the ten tasks above.

---

## 🤝 Contributing

We welcome contributions! See our [Contributing Guide](docs/contributing.md) for details.

```bash
# Fork, clone, branch
git checkout -b feature/amazing-feature

# Make changes, test
./tests/test_all.sh

# Commit and PR
git commit -m "feat: add amazing feature"
git push origin feature/amazing-feature
```

---

## 📄 License

This project is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [LICENSE](LICENSE) for details.

For commercial licensing options, please contact the maintainers.

---

## 🙏 Acknowledgments

YOLOs-CPP builds on the shoulders of giants:

- [Ultralytics](https://github.com/ultralytics/ultralytics) — YOLO models and training
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) — High-performance inference
- [OpenCV](https://github.com/opencv/opencv) — Computer vision primitives

---

<p align="center">
  <strong>⭐ If YOLOs-CPP helps your project, consider giving it a star!</strong>
</p>

<p align="center">
  Made with ❤️ by the <a href="https://github.com/Geekgineer/YOLOs-CPP/graphs/contributors">YOLOs-CPP Team</a>
</p>
