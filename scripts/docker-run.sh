#!/bin/sh
# Default command of the Docker images: runs $INFERENCE_TARGET with the paths
# from the environment. See Dockerize.md.
set -eu

if [ ! -f "$MODEL_PATH" ]; then
    echo "No model at /app/$MODEL_PATH. Models are not included in the image." >&2
    echo "Export one, then mount the folder that contains it:" >&2
    echo "  docker run --rm -v \"\$PWD/models:/app/models\" <image>" >&2
    echo "Use -e MODEL_PATH=models/<file>.onnx for another file name." >&2
    exit 1
fi

case "$INFERENCE_TARGET" in
batch_image_inference)
    exec ./batch_image_inference "$MODEL_PATH" "$INPUT_PATH" "$LABELS_PATH" --no-display
    ;;
video_inference)
    exec ./video_inference "$MODEL_PATH" "$INPUT_PATH" "$OUTPUT_PATH" "$LABELS_PATH"
    ;;
*)
    exec "./$INFERENCE_TARGET" "$MODEL_PATH" "$INPUT_PATH" "$LABELS_PATH"
    ;;
esac
