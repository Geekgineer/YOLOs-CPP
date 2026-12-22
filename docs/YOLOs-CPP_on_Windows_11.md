---
title: Run YOLO in C++ on Windows
description: "Build and run YOLO models in C++ on Windows 10 and 11 with Visual Studio, OpenCV and ONNX Runtime."
---

# Windows Setup Guide

Build and run YOLOs-CPP on Windows 10 or 11 (x64).

## 1. Install the Tools

- [Visual Studio 2022](https://visualstudio.microsoft.com/downloads/) with the **Desktop development with C++** workload
- [CMake](https://cmake.org/download/) 3.16 or newer, added to `PATH`
- [Git](https://git-scm.com/download/win)
- Python 3, to export models

For an NVIDIA GPU, also install CUDA 12 and cuDNN 9, and add their `bin` folders to `PATH`.

## 2. Install OpenCV

1. Download the Windows package (4.5 or newer) from [opencv.org/releases](https://opencv.org/releases/).
2. Extract it to `C:\`, which creates `C:\opencv`.
3. Tell CMake and Windows where it is:

```powershell
[Environment]::SetEnvironmentVariable("OpenCV_DIR", "C:\opencv\build", "User")
$path = [Environment]::GetEnvironmentVariable("Path", "User")
[Environment]::SetEnvironmentVariable("Path", "$path;C:\opencv\build\x64\vc16\bin", "User")
```

Open a new terminal afterwards so the changes take effect.

## 3. Build

```powershell
git clone https://github.com/Geekgineer/YOLOs-CPP.git
cd YOLOs-CPP

.\build.ps1          # CPU
.\build.ps1 -GPU     # NVIDIA GPU
.\build.ps1 -Clean   # Delete the build folder first
```

The script downloads ONNX Runtime and builds the programs into `build\Release`. From the
Command Prompt, use `build.bat` or `build.bat gpu` instead.

If PowerShell refuses to run the script, allow it for this one run:

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1
```

For a GPU build, also copy the CUDA libraries next to the programs. The build copies only
`onnxruntime.dll`:

```powershell
copy onnxruntime-win-x64-gpu-1.20.1\lib\onnxruntime_providers_*.dll build\Release\
```

## 4. Get a Model

Model files are not included in the repository. Export one with Ultralytics:

```powershell
pip install ultralytics onnx
yolo export model=yolo11n.pt format=onnx opset=12
move yolo11n.onnx models\
```

See the [Model Guide](guides/models.md) for other tasks and export options.

## 5. Run

```powershell
# Image: opens a window, press any key to close it
.\build\Release\image_inference.exe models\yolo11n.onnx data\dog.jpg models\coco.names

# Folder of images, without windows
.\build\Release\batch_image_inference.exe models\yolo11n.onnx data models\coco.names --no-display

# Video: model, input, output, labels
.\build\Release\video_inference.exe models\yolo11n.onnx input.mp4 output.mp4 models\coco.names
```

`camera_inference` opens the camera through V4L2, so it only works on Linux.

## Troubleshooting

| Problem | Solution |
|---------|----------|
| CMake cannot find OpenCV | Check that `OpenCV_DIR` is the folder that contains `OpenCVConfig.cmake`, then open a new terminal |
| `opencv_world*.dll was not found` | Add `C:\opencv\build\x64\vc16\bin` to `PATH` |
| `onnxruntime.dll` missing, or the wrong version is loaded | Copy `onnxruntime.dll` from the `lib` folder of the downloaded ONNX Runtime next to the program. Windows ships an older copy in `System32` |
| `GPU requested but CUDA not available` | You are running a CPU build. Run `.\build.ps1 -GPU -Clean` |
| Error loading `onnxruntime_providers_cuda.dll` | Copy the provider libraries (step 3), and check that CUDA 12 and cuDNN 9 are on `PATH` |

## Next Steps

- [Examples](examples/examples.md) — Use the library in your own code
- [API Reference](api/api.md)
