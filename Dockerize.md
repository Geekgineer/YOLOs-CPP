# Docker Guide for YOLOs-CPP

## Prerequisites

- [Docker](https://docs.docker.com/get-started/get-docker/)
- For NVIDIA GPUs, the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). After installing it, connect it to Docker:

  ```bash
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
  ```

## Quick Start

**1. Build an image**

```bash
docker build -t yolos-cpp:cpu -f Dockerfile.cpu .   # CPU: x64 and ARM64
docker build -t yolos-cpp:gpu .                     # NVIDIA GPU: x64
```

**2. Get a model.** Models are not included in the image. Export one with Ultralytics:

```bash
pip install ultralytics onnx
yolo export model=yolo11n.pt format=onnx opset=12
mv yolo11n.onnx models/
```

**3. Run it.** This prints the detections for `data/dog.jpg` and needs no display:

```bash
docker run --rm -v "$PWD/models:/app/models" yolos-cpp:cpu
docker run --rm --gpus all -v "$PWD/models:/app/models" yolos-cpp:gpu
```

## Configuration

| Variable | Description | Default |
|----------|-------------|---------|
| `INFERENCE_TARGET` | Program to run | `batch_image_inference` |
| `MODEL_PATH` | ONNX model | `models/yolo11n.onnx` |
| `INPUT_PATH` | Input image, folder, video or camera | `data/dog.jpg` |
| `LABELS_PATH` | Class names | `models/coco.names` |
| `OUTPUT_PATH` | Output file, `video_inference` only | `data/output.mp4` |

Paths are relative to `/app`. Mount every folder that holds your files.

```bash
# Every image in a folder
docker run --rm \
    -v "$PWD/models:/app/models" -v "/path/to/images:/app/data" \
    -e INPUT_PATH=data \
    yolos-cpp:cpu

# Video: reads data/input.mp4 and writes data/output.mp4
docker run --rm \
    -v "$PWD/models:/app/models" -v "$PWD/data:/app/data" \
    -e INFERENCE_TARGET=video_inference \
    -e INPUT_PATH=data/input.mp4 \
    yolos-cpp:cpu
```

## Showing Windows

`image_inference` and `camera_inference` open a window, so the container needs access to your display.

**Linux**

```bash
xhost +local:docker

# Image
docker run --rm -it \
    -e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v "$PWD/models:/app/models" \
    -e INFERENCE_TARGET=image_inference \
    yolos-cpp:cpu

# Camera
docker run --rm -it \
    -e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v "$PWD/models:/app/models" \
    --device=/dev/video0 \
    -e INFERENCE_TARGET=camera_inference \
    -e INPUT_PATH=/dev/video0 \
    yolos-cpp:cpu
```

**macOS:** install [XQuartz](https://www.xquartz.org/), allow connections from network clients in its settings, and run `xhost +localhost`. Then use the image command with `-e DISPLAY=host.docker.internal:0` and without the `/tmp/.X11-unix` mount.

**Windows:** start [VcXsrv](https://sourceforge.net/projects/vcxsrv/) with "Disable access control" checked. Then use the image command with `-e DISPLAY=host.docker.internal:0.0` and without the `/tmp/.X11-unix` mount.

## Docker Compose

```yaml
services:
  yolos:
    build: .
    volumes:
      - ./models:/app/models
      - ./data:/app/data
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

```bash
docker compose up --build
```

For CPU, replace `build: .` with the lines below and remove `deploy`:

```yaml
    build:
      context: .
      dockerfile: Dockerfile.cpu
```

## Development

Use another ONNX Runtime version:

```bash
docker build --build-arg ONNXRUNTIME_VERSION=1.19.2 -t yolos-cpp:custom -f Dockerfile.cpu .
```

Compile your working copy inside the build stage, which has the compiler and OpenCV headers:

```bash
docker build --target builder -t yolos-cpp:dev -f Dockerfile.cpu .
docker run --rm -it -v "$PWD:/workspace" -w /workspace yolos-cpp:dev bash

# Inside the container
cmake -S . -B build-docker -DONNXRUNTIME_DIR=/opt/onnxruntime
cmake --build build-docker -j4
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `No model at /app/models/...` | Mount the folder that contains your model, and check `MODEL_PATH` |
| `GPU requested but CUDA not available` | You are running the CPU image. It works, on the CPU |
| GPU not found | Check that `docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi` lists your GPU |
| `cannot open display` | See [Showing Windows](#showing-windows), or use `batch_image_inference` |
