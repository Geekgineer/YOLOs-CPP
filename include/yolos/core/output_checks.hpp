#pragma once

/**
 * @file output_checks.hpp
 * @brief Validation of output tensors before their data is read
 */

#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace yolos {
namespace outputs {

/// @brief "float32[1, 84, 8400]" style description of a tensor
inline std::string describe(ONNXTensorElementDataType type, const std::vector<int64_t>& shape) {
    std::string text;
    switch (type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:   text = "float32"; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: text = "float16"; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:  text = "float64"; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:   text = "uint8"; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:    text = "int8"; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:   text = "int32"; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:   text = "int64"; break;
        default: text = "element type " + std::to_string(static_cast<int>(type)); break;
    }
    text += "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) text += ", ";
        text += std::to_string(shape[i]);
    }
    return text + "]";
}

/// @brief Shape of a float32 output tensor that the decoder can read
/// @param expected Human readable form of what the decoder reads
/// @param fits Predicate on the shape
/// @throws std::runtime_error if the element type or the shape does not fit
template <typename Fits>
std::vector<int64_t> checkedShape(const Ort::Value& tensor, const char* expected, Fits fits) {
    const auto info = tensor.GetTensorTypeAndShapeInfo();
    const ONNXTensorElementDataType type = info.GetElementType();
    const std::vector<int64_t> shape = info.GetShape();
    if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || !fits(shape)) {
        throw std::runtime_error(std::string("Unexpected model output: expected float32 ") +
                                 expected + ", got " + describe(type, shape));
    }
    return shape;
}

} // namespace outputs
} // namespace yolos
