#!/bin/bash
# ============================================================================
# YOLOs-CPP NMS Test Runner
# ============================================================================
# Self-contained: no model weights, Python or ONNX Runtime needed.
# ============================================================================
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/test_utils.sh"

print_header "YOLOs-CPP NMS Test"

print_header "Building Test Suite"
cd "$SCRIPT_DIR"
./build_test.sh 10

print_header "Running NMS Tests"
cd build
./test_nms

print_success "NMS tests completed!"
