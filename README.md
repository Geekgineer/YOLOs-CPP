<p align="center">
  <img src="https://raw.githubusercontent.com/Geekgineer/YOLOs-CPP/main/data/cover.png" alt="YOLOs-CPP" width="100%"/>
</p>

<h1 align="center">YOLOs-CPP</h1>
<h3 align="center">Run YOLO models in C++ with one simple API</h3>

<p align="center">
  <em>YOLOv5 through YOLO26 and YOLOE: detection, segmentation, pose, OBB, classification and depth, on CPU or NVIDIA GPU</em>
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
  <a href="#-supported-models">Models</a> · 
  <a href="#-usage">Usage</a> · 
  <a href="#-benchmarks">Benchmarks</a> · 
  <a href="#-documentation">Docs</a>
</p>

---

YOLOs-CPP is a header-only C++17 library that runs YOLO models exported to ONNX. It needs only OpenCV and ONNX Runtime, with no Python at inference time.

```cpp
#include "yolos/yolos.hpp"

yolos::det::YOLODetector detector("yolo11n.onnx", "coco.names");
auto detections = detector.detect(frame);
detector.drawDetections(frame, detections);
```

- **One API for every version.** The model format is detected for you, so changing models means changing a file name.
- **Eight tasks.** Detection, instance and semantic segmentation, pose, oriented boxes, classification, metric depth, and open-vocabulary YOLOE.
- **Checked against Ultralytics.** Parity tests in CI compare the C++ results with Ultralytics Python, [within set tolerances](tests/README.md#tolerance-settings).
- **Ready for real applications.** [Batch inference](#batch-inference), [loading models from memory](#load-a-model-from-memory), dynamic input sizes and grayscale models.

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

## 📰 Latest News

* **[2026.12.23]** Released [**v1.2.0**](https://github.com/Geekgineer/YOLOs-CPP/releases/tag/v1.2.0) with semantic segmentation for YOLO26, a `yolos::yolos` CMake target, and accuracy fixes for depth, YOLOv7 and NMS.
* **[2026.08.23]** Released [ros2_yolos_trt](https://github.com/Geekgineer/ros2_yolos_trt), YOLO for ROS 2 on NVIDIA TensorRT.
* **[2026.08.02]** Released [**v1.1.0**](https://github.com/Geekgineer/YOLOs-CPP/releases/tag/v1.1.0) with depth estimation, batch inference and loading models from memory.
* **[2026.04.11]** Added [YOLOE](docs/guides/models.md#yoloe-open-vocabulary-detection--segmentation) open-vocabulary detection and segmentation.
* **[2026.01.22]** Released [YOLOs-CPP-TensorRT](https://github.com/Geekgineer/YOLOs-CPP-TensorRT), [ros2_yolos_cpp](https://github.com/Geekgineer/ros2_yolos_cpp) and [motcpp](https://github.com/Geekgineer/motcpp).
* **[2026.01.18]** Released **v1.0.0**. [Watch the demo](https://www.youtube.com/watch?v=Ax5vaYJ-mVQ).

Older versions are on the [releases page](https://github.com/Geekgineer/YOLOs-CPP/releases).

---

## ⚡ Quick Start

You need a C++17 compiler (GCC 9+, Clang 10+ or MSVC 2019+), CMake 3.16+, OpenCV 4.5+ and ONNX Runtime 1.16+ (CI tests 1.20.1). On Linux and macOS, the build script downloads ONNX Runtime for you.

**1. Build**

```bash
sudo apt install -y build-essential cmake libopencv-dev

git clone https://github.com/Geekgineer/YOLOs-CPP.git
cd YOLOs-CPP
./build.sh 1.20.1 0   # CPU
./build.sh 1.20.1 1   # or NVIDIA GPU (needs CUDA 12)
```

**2. Get a model.** Model files are not included in the repository. Export one with Ultralytics:

```bash
pip install ultralytics onnx
yolo export model=yolo11n.pt format=onnx opset=12
mv yolo11n.onnx models/
```

**3. Run**

```bash
./build/image_inference models/yolo11n.onnx data/dog.jpg models/coco.names
```

A window opens with the detections. Press any key to close it.

<details>
<summary><strong>🍎 macOS</strong></summary>

```bash
brew install cmake opencv

git clone https://github.com/Geekgineer/YOLOs-CPP.git
cd YOLOs-CPP
./build.sh 1.20.1 0
```

</details>

<details>
<summary><strong>🪟 Windows</strong></summary>

```powershell
.\build.ps1        # CPU
.\build.ps1 -GPU   # NVIDIA GPU
```

See [Getting Started](docs/guides/getting-started.md#windows-quick-start) for OpenCV setup and a manual build.

</details>

<details>
<summary><strong>🐳 Docker</strong></summary>

```bash
docker build -f Dockerfile.cpu -t yolos-cpp:cpu .   # CPU
docker build -t yolos-cpp:gpu .                     # GPU (needs the NVIDIA Container Toolkit)

# Prints the detections for data/dog.jpg. The image has no models, so mount the folder with yours.
docker run --rm -v "$PWD/models:/app/models" yolos-cpp:cpu
docker run --rm --gpus all -v "$PWD/models:/app/models" yolos-cpp:gpu
```

See the [Docker guide](Dockerize.md) for videos, cameras and other settings.

</details>

### Use it in your CMake project

```cmake
set(ONNXRUNTIME_DIR "/path/to/onnxruntime-linux-x64-1.20.1")
add_subdirectory(YOLOs-CPP)
target_link_libraries(my_app PRIVATE yolos::yolos)
```

`yolos::yolos` brings in the headers, C++17, ONNX Runtime, and OpenCV `core` and `imgproc`. If you call `cv::imread`, `cv::VideoCapture` or `cv::imshow`, link `imgcodecs`, `videoio` or `highgui` yourself. On Windows, copy `onnxruntime.dll` next to your executable.

---

## 🎯 Supported Models

| Version | Detection | Segmentation | Semantic | Pose | OBB | Classification | Depth |
|---------|:---------:|:------------:|:--------:|:----:|:---:|:--------------:|:-----:|
| YOLOv5, v6, v7 | ✅ | — | — | — | — | — | — |
| YOLOv8 | ✅ | ✅ | — | ✅ | ✅ | ✅ | — |
| YOLOv9 | ✅ | ✅ | — | — | — | — | — |
| YOLOv10 | ✅ | — | — | — | — | — | — |
| YOLO11 | ✅ | ✅ | — | ✅ | ✅ | ✅ | — |
| YOLOv12 | ✅ | — | — | — | — | — | — |
| **YOLO26** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| YOLO-NAS | ✅ | — | — | — | — | — | — |
| **[YOLOE](docs/guides/models.md#yoloe-open-vocabulary-detection--segmentation)** (open-vocabulary) | ✅ | ✅ | — | — | — | — | — |

CI compares each of these with Ultralytics, except YOLOv7, YOLO-NAS, YOLOv9 segmentation and YOLOE detection. The [Model Guide](docs/guides/models.md) covers exporting.

---

## 📖 Usage

The `true` in these examples turns on the GPU. If your ONNX Runtime has no CUDA support, the CPU is used instead. The examples below assume `cv::Mat frame` holds a BGR image.

### Object Detection

```cpp
#include <iostream>
#include <opencv2/imgcodecs.hpp>  // cv::imread
#include "yolos/yolos.hpp"

int main() {
    yolos::det::YOLODetector detector("yolo11n.onnx", "coco.names", /*useGPU=*/true);

    cv::Mat frame = cv::imread("image.jpg");
    auto detections = detector.detect(frame, /*conf=*/0.25f, /*iou=*/0.45f);

    for (const auto& det : detections) {
        std::cout << detector.getClassNames()[det.classId] << " " << det.conf
                  << " at " << det.box.x << "," << det.box.y << std::endl;
    }

    detector.drawDetections(frame, detections);
    cv::imwrite("result.jpg", frame);
}
```

### Instance Segmentation

```cpp
yolos::seg::YOLOSegDetector detector("yolo11n-seg.onnx", "coco.names", true);
auto segments = detector.segment(frame);          // box, class and mask per object
detector.drawSegmentations(frame, segments);
```

### Semantic Segmentation

```cpp
yolos::sem::YOLOSemanticSegmenter segmenter("yolo26n-sem.onnx", "", true);
cv::Mat classMap = segmenter.segment(frame);      // one class ID per pixel
segmenter.drawSemantic(frame, classMap);
```

### Pose Estimation

```cpp
yolos::pose::YOLOPoseDetector detector("yolo11n-pose.onnx", "", true);
auto poses = detector.detect(frame);
detector.drawPoses(frame, poses);
```

### Oriented Bounding Boxes (OBB)

```cpp
yolos::obb::YOLOOBBDetector detector("yolo11n-obb.onnx", "Dota.names", true);
auto boxes = detector.detect(frame);
detector.drawDetections(frame, boxes);
```

### Image Classification

```cpp
yolos::cls::YOLOClassifier classifier("yolo11n-cls.onnx", "ImageNet.names", true);
auto result = classifier.classify(frame);
std::cout << result.className << " " << result.confidence << std::endl;
```

### Depth Estimation

```cpp
yolos::depth::YOLODepthEstimator estimator("yolo26n-depth.onnx", true);
cv::Mat depth = estimator.estimate(frame);        // CV_32FC1, meters
estimator.drawDepth(frame, depth);
```

### YOLOE (open vocabulary)

```cpp
yolos::yoloe::YOLOESegDetector detector("yoloe-26s-seg-text.onnx", {"person", "car", "bus"}, true);
auto segments = detector.segment(frame);
detector.drawSegmentations(frame, segments);
```

Classes are fixed when you export the model, so pass the same names in the same order. See the [YOLOE guide](docs/guides/models.md#yoloe-open-vocabulary-detection--segmentation).

### Batch Inference

```cpp
std::vector<cv::Mat> images = {cv::imread("a.jpg"), cv::imread("b.jpg")};
yolos::det::YOLODetector detector("yolo11n.onnx", "coco.names", true);
auto results = detector.batchDetect(images);      // one result list per image, in order
```

Export with `dynamic=True` to run the images in one call. Other models still work, one image at a time. See [Batch Inference](docs/api/api.md#batch-inference) for the other tasks.

### Load a Model From Memory

```cpp
std::vector<uint8_t> bytes = yolos::utils::readFileBytes("yolo11n.onnx");  // or decrypt, download, embed
std::vector<std::string> names = yolos::utils::getClassNames("coco.names");
yolos::det::YOLODetector detector(bytes.data(), bytes.size(), names);
```

ONNX Runtime copies the bytes, so you can clear the buffer afterwards. See [In-Memory Model Loading](docs/api/api.md#in-memory-model-loading).

More: [API reference](docs/api/api.md) · [sample programs](src) · [image, video and camera examples for each task](examples/README.md)

---

## 📊 Benchmarks

Detection on a **laptop CPU** (Intel Core i7-1185G7), 320×320 input, FP32, ONNX Runtime 1.20.1, 100 runs, measured in January 2026:

| Model | FPS | Average latency | Peak memory |
|-------|----:|----------------:|------------:|
| YOLO11n | 97 | 10.3 ms | 119 MB |
| YOLOv8n | 86 | 11.7 ms | 117 MB |
| YOLOv12n | 81 | 12.3 ms | 121 MB |
| YOLO26n | 78 | 12.8 ms | 120 MB |
| YOLOv5nu | 77 | 13.0 ms | 110 MB |
| YOLOv6n | 77 | 13.0 ms | 121 MB |
| YOLOv10n | 69 | 14.4 ms | 111 MB |
| YOLOv9t | 46 | 21.6 ms | 123 MB |

Larger inputs are slower. The [full report](benchmarks/results/BENCHMARK_REPORT.md) has the details and YOLOE results at 640×640. To measure your own machine:

```bash
cd benchmarks
./auto_bench.sh 1.20.1 0 yolo11n,yolov8n,yolo26n
```

---

## 📚 Documentation

| Guide | What it covers |
|-------|----------------|
| [Getting Started](docs/guides/getting-started.md) | Install, build options, troubleshooting |
| [Code Examples](docs/examples/examples.md) | Short examples for each task |
| [API Reference](docs/api/api.md) | Classes, parameters and result types |
| [Model Guide](docs/guides/models.md) | Exporting models, YOLOE |
| [Quantization](docs/guides/quantization.md) | Smaller, faster models |
| [Development](docs/guides/architecture.md) | How the code is organized and extended |

**Related projects:** [ros2_yolos_cpp](https://github.com/Geekgineer/ros2_yolos_cpp) (ROS 2) · [YOLOs-CPP-TensorRT](https://github.com/Geekgineer/YOLOs-CPP-TensorRT) · [ros2_yolos_trt](https://github.com/Geekgineer/ros2_yolos_trt) (ROS 2 with TensorRT) · [motcpp](https://github.com/Geekgineer/motcpp) (object tracking)

---

## 🧪 Testing

```bash
cd tests
./test_all.sh        # everything
./test_detection.sh  # one task
```

CI runs 212 tests on Linux: 56 compare results with Ultralytics Python, and 156 check the library on its own. The [test guide](tests/README.md) lists them by task.

---

## 🤝 Contributing

Bug reports, ideas and pull requests are welcome. Start with the [Contributing Guide](docs/contributing.md).

## 📄 License

[AGPL-3.0](LICENSE). For commercial licensing, please contact the maintainers.

## 🙏 Acknowledgments

Built on [Ultralytics](https://github.com/ultralytics/ultralytics), [ONNX Runtime](https://github.com/microsoft/onnxruntime) and [OpenCV](https://github.com/opencv/opencv).

<p align="center">
  <strong>⭐ If YOLOs-CPP helps your project, consider giving it a star!</strong>
</p>

<p align="center">
  Made with ❤️ by the <a href="https://github.com/Geekgineer/YOLOs-CPP/graphs/contributors">YOLOs-CPP Team</a>
</p>
