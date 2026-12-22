#!/bin/bash
# ============================================================================
# YOLOs-CPP Semantic Segmentation Test Runner
# ============================================================================
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/test_utils.sh"

print_header "YOLOs-CPP Semantic Segmentation Test"

# ============================================================================
# Setup
# ============================================================================
cd "$SCRIPT_DIR/semantic"
echo "Working directory: $(pwd)"

print_header "Checking Test Images"
download_test_images "$(pwd)/data/images" "semantic"

print_header "Installing Dependencies"
install_uv
install_python_packages ultralytics onnx numpy tqdm onnxruntime onnxslim

# ============================================================================
# Synthetic models for the self-contained tests
# ============================================================================
print_header "Generating Synthetic ONNX Models"
python3 make_synthetic_models.py models || {
    print_error "Failed to generate synthetic models"
    exit 1
}
print_success "Synthetic models generated"

# ============================================================================
# Download and Export Real Models
# ============================================================================
print_header "Preparing Models"
cd models

if [ ! -f "yolo26n-sem.pt" ]; then
    echo "Downloading test models..."
    ./download_test_models.sh
fi

python3 export_onnx_yolo26_semantic.py cpu || {
    print_error "Failed to export semantic model to ONNX"
    exit 1
}

# ============================================================================
# Generate Python Ground Truth
# ============================================================================
print_header "Generating Python Ground Truth"
cd "$SCRIPT_DIR/semantic"
echo "Running Ultralytics inference..."
python3 inference_semantic_ultralytics.py || {
    print_error "Failed to generate Python ground truth"
    exit 1
}
print_success "Python ground truth generated"

# ============================================================================
# Build and Run Tests
# ============================================================================
print_header "Building Test Suite"
cd "$SCRIPT_DIR"
./build_test.sh 9

print_header "Running C++ Inference"
cd build
./inference_semantic_cpp cpu

print_header "Running Comparison Tests"
./compare_semantic_results

print_success "Semantic segmentation tests completed!"
