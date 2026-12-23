---
title: YOLO in C++ with ONNX Runtime and OpenCV
description: "Run YOLOv5 to YOLO26 and YOLOE models in C++ with ONNX Runtime and OpenCV: detection, segmentation, pose, oriented boxes, classification and depth, on CPU or NVIDIA GPU."
---

# YOLOs-CPP

<div style="text-align: center; margin: 2em 0;">
  <p style="font-size: 1.2em; color: #666; margin-top: 0.5em;">
    Modern C++ YOLO Library
  </p>
</div>

Welcome to the official documentation for **YOLOs-CPP** - a high-performance, production-ready C++ library for running YOLO models with ONNX Runtime and OpenCV.

## Quick Navigation

| Section | Description |
|---------|-------------|
| [Getting Started](guides/getting-started.md) | Installation and first steps |
| [API Reference](api/api.md) | Complete API documentation |
| [Examples](examples/examples.md) | Code examples |
| [Models](guides/models.md) | Available YOLO models |
| [Architecture](guides/architecture.md) | System design |
| [Benchmarks](guides/benchmarks.md) | Benchmark evaluation |
| [Contributing](contributing.md) | How to contribute |

## Features

- **Multiple YOLO Models** — YOLOv5 to YOLO26, and YOLOE
- **Multiple Tasks** — Detection, instance and semantic segmentation, pose, oriented boxes, classification, depth and open-vocabulary detection
- **High Performance** — Optimized C++17 implementation
- **Modern API** — Clean, intuitive interface with ONNX Runtime and OpenCV
- **Cross-Platform** — Linux, macOS, Windows
- **Well Tested** — Compared with Ultralytics on the same models and images

## Quick Example

```cpp
#include <iostream>
#include <opencv2/opencv.hpp>
#include "yolos/yolos.hpp"

int main() {
    // Set the last argument to true to run on an NVIDIA GPU
    yolos::det::YOLODetector detector("models/yolo11n.onnx", "models/coco.names", false);

    cv::Mat image = cv::imread("data/dog.jpg");
    auto detections = detector.detect(image);

    for (const auto& det : detections) {
        std::cout << detector.getClassNames()[det.classId] << " " << det.conf << std::endl;
    }

    detector.drawDetections(image, detections);
    cv::imwrite("result.jpg", image);
}
```

See [Getting Started](guides/getting-started.md) to build the library and export a model, and
[Examples](examples/examples.md) for the other tasks.

## License

YOLOs-CPP is licensed under the [GNU Affero General Public License v3.0](https://github.com/Geekgineer/YOLOs-CPP/blob/main/LICENSE).

## Citation

```bibtex
@software{YOLOs-CPP2026,
  author = {YOLOs-CPP contributors},
  title = {YOLOs-CPP: Modern C++ YOLO Library},
  year = {2026},
  url = {https://github.com/Geekgineer/YOLOs-CPP},
  license = {AGPL-3.0}
}
```
