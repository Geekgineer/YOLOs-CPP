#pragma once

// ============================================================================
// YOLO Semantic Segmentation
// ============================================================================
// Per-pixel semantic segmentation using YOLO26-sem models.
//
// Ultralytics' SemanticSegment head exports ONNX models with a single baked
// class-ID output [B, H, W] (uint8 when nc <= 256, else int32). Custom exports
// that emit unbaked 4D float logits [B, nc, H, W] are also supported.
//
// Author: YOLOs-CPP Team, https://github.com/Geekgineer/YOLOs-CPP
// ============================================================================

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "yolos/core/drawing.hpp"
#include "yolos/core/preprocessing.hpp"
#include "yolos/core/session_base.hpp"
#include "yolos/core/types.hpp"
#include "yolos/core/utils.hpp"

namespace yolos {
namespace sem {

// ============================================================================
// YOLOSemanticSegmenter
// ============================================================================

/// @brief Semantic segmentation segmenter for YOLO26-sem models
///
/// Produces a single-channel dense class-ID map (CV_8UC1 or CV_32SC1) sized to
/// the original input image, with no bounding boxes or NMS thresholds.
class YOLOSemanticSegmenter : public OrtSessionBase {
public:
    /// @brief Constructor loading from an ONNX file on disk
    /// @param modelPath Path to the ONNX model file
    /// @param labelsPath Optional path to class names file; empty uses ONNX `names` metadata
    /// @param device CPU, CUDA or TensorRT; `true` means CUDA (see DeviceOptions)
    /// @throws std::runtime_error if the model does not look like a semantic export
    explicit YOLOSemanticSegmenter(const std::string& modelPath,
                                   const std::string& labelsPath = "",
                                   const DeviceOptions& device = {})
        : OrtSessionBase(modelPath, device) {

        validateSemanticOutput();

        const std::string trimmedLabels = utils::trimString(labelsPath);
        classNames_ = trimmedLabels.empty()
            ? getExportedClassNamesFromMetadata()
            : utils::getClassNames(trimmedLabels);
        initPalette();

        buffer_.ensureCapacity(inputShape_.height, inputShape_.width, inputChannels_);
    }

    /// @brief Constructor loading the model from memory instead of a file
    /// @param modelData Pointer to the serialized ONNX model bytes
    /// @param modelSize Size of the buffer in bytes
    /// @param classNames Class names in class-id order; empty uses ONNX `names` metadata
    /// @param device CPU, CUDA or TensorRT; `true` means CUDA (see DeviceOptions)
    /// @note ONNX Runtime copies the buffer during session creation, so
    ///       @p modelData may be freed once the constructor returns.
    YOLOSemanticSegmenter(const void* modelData,
                          size_t modelSize,
                          const std::vector<std::string>& classNames = {},
                          const DeviceOptions& device = {})
        : OrtSessionBase(modelData, modelSize, device) {

        validateSemanticOutput();

        classNames_ = classNames.empty() ? getExportedClassNamesFromMetadata() : classNames;
        initPalette();

        buffer_.ensureCapacity(inputShape_.height, inputShape_.width, inputChannels_);
    }

    virtual ~YOLOSemanticSegmenter() = default;

    /// @brief Run semantic segmentation on a single image
    /// @param image Input image (BGR or grayscale depending on model input channels)
    /// @return Dense class-ID map (CV_8UC1 or CV_32SC1) sized to @p image; empty if @p image is empty
    cv::Mat segment(const cv::Mat& image) {
        if (image.empty()) {
            return cv::Mat();
        }
        preprocessing::validateInputImage(image, inputChannels_);
        if (modelBatchSize_ > 1 && allOutputsAreSliceable()) {
            return batchSegment({image})[0];
        }

        cv::Size actualSize;
        preprocessing::letterBoxToBlob(image, buffer_, inputChannels_, inputShape_,
                                       actualSize, isDynamicInputShape_);

        const std::vector<int64_t> inputTensorShape = {
            1, static_cast<int64_t>(inputChannels_), actualSize.height, actualSize.width
        };
        Ort::Value inputTensor = createInputTensor(buffer_.blob.data(), inputTensorShape);

        std::vector<Ort::Value> outputTensors = runInference(inputTensor);

        return postprocess(image.size(), actualSize, outputTensors);
    }

    /// @brief Run semantic segmentation on several images with a single ONNX Runtime call
    /// @param images Input images
    /// @return One dense class-ID map per input image, in input order
    /// @note Packs the batch into one N*C*H*W tensor when the model accepts the
    ///       batch size and output types are sliceable; otherwise falls back to
    ///       per-image segment().
    virtual std::vector<cv::Mat> batchSegment(const std::vector<cv::Mat>& images) {
        std::vector<cv::Mat> results;
        if (images.empty()) {
            return results;
        }
        preprocessing::validateInputImages(images, inputChannels_);

        const bool hasEmpty = std::any_of(images.begin(), images.end(),
                                          [](const cv::Mat& img) { return img.empty(); });

        if (!hasEmpty && modelBatchSize_ > 1 && allOutputsAreSliceable()) {
            return preprocessing::runInFixedBatches(images, modelBatchSize_, [&](const auto& chunk) {
                return batchSegmentPacked(chunk);
            });
        }

        if (!hasEmpty && supportsBatchSize(images.size()) && allOutputsAreSliceable()) {
            try {
                return batchSegmentPacked(images);
            } catch (const Ort::Exception& e) {
                std::cerr << "[WARNING] Batched semantic inference failed (" << e.what()
                          << "). Falling back to per-image inference." << std::endl;
            }
        }

        results.reserve(images.size());
        for (const auto& image : images) {
            results.push_back(segment(image));
        }
        return results;
    }

    /// @brief Blend a colorized semantic class map over an image in place
    /// @param image Image to draw on, modified in place (CV_8UC3)
    /// @param classMap Class-ID map returned by segment()
    /// @param alpha Overlay opacity in [0, 1]
    /// @param ignoreIndex Class ID left unblended; negative disables (default -1; e.g., pass 255 for void)
    void drawSemantic(cv::Mat& image,
                      const cv::Mat& classMap,
                      float alpha = 0.5f,
                      int ignoreIndex = -1) const {
        drawing::drawSemanticMask(image, classMap, classColors_, alpha, ignoreIndex);
    }

    /// @brief Get class names
    [[nodiscard]] const std::vector<std::string>& getClassNames() const noexcept { return classNames_; }

    /// @brief Get BGR class colors
    [[nodiscard]] const std::vector<cv::Scalar>& getClassColors() const noexcept { return classColors_; }

    /// @brief Override the BGR color palette used for visualization
    void setClassColors(const std::vector<cv::Scalar>& colors) {
        classColors_ = colors.empty() ? drawing::detail::defaultSemanticPalette() : colors;
    }

protected:
    std::vector<std::string> classNames_;
    std::vector<cv::Scalar> classColors_;

    mutable preprocessing::InferenceBuffer buffer_;
    std::vector<float> batchBlob_;

    /// @brief Single batched ONNX call plus per-image postprocessing
    std::vector<cv::Mat> batchSegmentPacked(const std::vector<cv::Mat>& images) {
        const int64_t batchSize = static_cast<int64_t>(images.size());

        cv::Size letterboxSize;
        std::vector<Ort::Value> outputTensors = runBatchInference(images, batchBlob_, letterboxSize);

        std::vector<cv::Mat> results;
        results.reserve(images.size());
        for (int64_t i = 0; i < batchSize; ++i) {
            std::vector<Ort::Value> itemTensors = sliceOutputBatch(outputTensors, i, batchSize);
            results.push_back(postprocess(images[static_cast<size_t>(i)].size(),
                                          letterboxSize,
                                          itemTensors));
        }

        return results;
    }

    /// @brief Convert baked [1, H, W] or logit [1, nc, H, W] output to original image size
    cv::Mat postprocess(const cv::Size& originalSize,
                        const cv::Size& inputSize,
                        const std::vector<Ort::Value>& outputTensors) {
        if (outputTensors.empty()) {
            return cv::Mat();
        }

        const auto info = outputTensors[0].GetTensorTypeAndShapeInfo();
        const std::vector<int64_t> shape = info.GetShape();
        const auto elemType = info.GetElementType();

        if (shape.size() == 3) {
            return postprocessBakedClassMap(originalSize, inputSize, outputTensors[0], shape, elemType);
        }
        if (shape.size() == 4 && elemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            return postprocessLogits(originalSize, inputSize, outputTensors[0], shape);
        }

        throw std::runtime_error(
            "Unexpected semantic output tensor shape/dtype in postprocess().");
    }

private:
    void initPalette() {
        classColors_ = classNames_.empty()
            ? drawing::detail::defaultSemanticPalette()
            : drawing::generateColors(classNames_);
    }

    static std::string formatShape(const std::vector<int64_t>& shape) {
        std::string s = "[";
        for (size_t i = 0; i < shape.size(); ++i) {
            s += std::to_string(shape[i]);
            if (i + 1 < shape.size()) s += ", ";
        }
        s += "]";
        return s;
    }

    /// @brief Fail fast when handed a model that is not a semantic segmentation export
    void validateSemanticOutput() {
        std::string task;
        try {
            task = utils::trimString(onnxmeta::tryGetCustomMetadata(session_, "task"));
        } catch (...) {
            task.clear();
        }
        if (!task.empty()) {
            std::string lowerTask = task;
            std::transform(lowerTask.begin(), lowerTask.end(), lowerTask.begin(),
                           [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
            if (lowerTask != "semantic") {
                throw std::runtime_error(
                    "ONNX model metadata reports task '" + task +
                    "', expected 'semantic'. Use the task-specific class for this model.");
            }
        }

        if (numOutputNodes_ != 1) {
            throw std::runtime_error(
                "Expected 1 output node for a semantic segmentation model, got " +
                std::to_string(numOutputNodes_) +
                ". Instance segmentation models (2 outputs) use YOLOSegDetector.");
        }

        const Ort::TypeInfo info = session_.GetOutputTypeInfo(0);
        if (info.GetONNXType() != ONNX_TYPE_TENSOR) {
            throw std::runtime_error("Semantic model output 0 is not a tensor.");
        }

        const auto tensorInfo = info.GetTensorTypeAndShapeInfo();
        const std::vector<int64_t> shape = tensorInfo.GetShape();
        const auto elemType = tensorInfo.GetElementType();

        const bool isBakedIntMap =
            shape.size() == 3 &&
            (elemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ||
             elemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ||
             elemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);

        const bool isFloatLogits =
            shape.size() == 4 &&
            elemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
            (shape[1] == -1 || shape[1] >= 1);

        if (!isBakedIntMap && !isFloatLogits) {
            throw std::runtime_error(
                "Model output shape " + formatShape(shape) + " (elemType=" +
                std::to_string(static_cast<int>(elemType)) +
                ") is not a semantic segmentation output. Expected baked integer map [B, H, W] "
                "(uint8/int32/int64) or float32 logits [B, nc, H, W].");
        }
    }

    cv::Mat postprocessBakedClassMap(const cv::Size& originalSize,
                                     const cv::Size& inputSize,
                                     const Ort::Value& tensor,
                                     const std::vector<int64_t>& shape,
                                     ONNXTensorElementDataType elemType) const {
        const int mapH = static_cast<int>(shape[1]);
        const int mapW = static_cast<int>(shape[2]);
        if (mapH <= 0 || mapW <= 0) {
            throw std::runtime_error("Semantic class map has non-positive spatial dimensions.");
        }

        cv::Mat rawMap;
        if (elemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
            rawMap = cv::Mat(mapH, mapW, CV_8UC1,
                             const_cast<uint8_t*>(tensor.GetTensorData<uint8_t>()));
        } else if (elemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
            rawMap = cv::Mat(mapH, mapW, CV_32SC1,
                             const_cast<int32_t*>(tensor.GetTensorData<int32_t>()));
        } else if (elemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
            const int64_t* src = tensor.GetTensorData<int64_t>();
            rawMap.create(mapH, mapW, CV_32SC1);
            int32_t* dst = rawMap.ptr<int32_t>();
            const size_t total = static_cast<size_t>(mapH) * static_cast<size_t>(mapW);
            for (size_t i = 0; i < total; ++i) {
                dst[i] = static_cast<int32_t>(src[i]);
            }
        } else {
            throw std::runtime_error("Unsupported baked class-map element type.");
        }

        cv::Mat alignedMap = rawMap;
        if (mapH != inputSize.height || mapW != inputSize.width) {
            cv::resize(rawMap, alignedMap, inputSize, 0, 0, cv::INTER_NEAREST);
        }

        cv::Mat result;
        preprocessing::cropLetterboxAndResize(alignedMap, result, originalSize, cv::INTER_NEAREST);
        return result;
    }

    cv::Mat postprocessLogits(const cv::Size& originalSize,
                              const cv::Size& inputSize,
                              const Ort::Value& tensor,
                              const std::vector<int64_t>& shape) const {
        const int nc = static_cast<int>(shape[1]);
        const int mapH = static_cast<int>(shape[2]);
        const int mapW = static_cast<int>(shape[3]);
        if (nc <= 0 || mapH <= 0 || mapW <= 0) {
            throw std::runtime_error("Semantic logits tensor has non-positive dimensions.");
        }

        const float* logits = tensor.GetTensorData<float>();
        const size_t planeElems = static_cast<size_t>(mapH) * static_cast<size_t>(mapW);
        const bool needUpsample = (mapH != inputSize.height || mapW != inputSize.width);

        auto rescaleChannel = [&](int c) -> cv::Mat {
            const cv::Mat rawChan(mapH, mapW, CV_32FC1,
                                  const_cast<float*>(logits + static_cast<size_t>(c) * planeElems));
            cv::Mat upChan;
            if (needUpsample) {
                cv::resize(rawChan, upChan, inputSize, 0, 0, cv::INTER_LINEAR);
            } else {
                upChan = rawChan;
            }
            cv::Mat rescaled;
            preprocessing::cropLetterboxAndResize(upChan, rescaled, originalSize, cv::INTER_LINEAR);
            return rescaled;
        };

        if (nc == 1) {
            const cv::Mat scores = rescaleChannel(0);
            cv::Mat classMap(originalSize, CV_8UC1, cv::Scalar(0));
            for (int y = 0; y < originalSize.height; ++y) {
                const float* sRow = scores.ptr<float>(y);
                uchar* cRow = classMap.ptr<uchar>(y);
                for (int x = 0; x < originalSize.width; ++x) {
                    cRow[x] = (sRow[x] > 0.0f) ? 1 : 0;
                }
            }
            return classMap;
        }

        const int outType = (nc <= 256) ? CV_8UC1 : CV_32SC1;
        cv::Mat classMap(originalSize, outType, cv::Scalar(0));
        cv::Mat bestVal = rescaleChannel(0);

        for (int c = 1; c < nc; ++c) {
            const cv::Mat cand = rescaleChannel(c);
            for (int y = 0; y < originalSize.height; ++y) {
                const float* candRow = cand.ptr<float>(y);
                float* bestRow = bestVal.ptr<float>(y);
                if (outType == CV_8UC1) {
                    uchar* clsRow = classMap.ptr<uchar>(y);
                    for (int x = 0; x < originalSize.width; ++x) {
                        if (candRow[x] > bestRow[x]) {
                            bestRow[x] = candRow[x];
                            clsRow[x] = static_cast<uchar>(c);
                        }
                    }
                } else {
                    int32_t* clsRow = classMap.ptr<int32_t>(y);
                    for (int x = 0; x < originalSize.width; ++x) {
                        if (candRow[x] > bestRow[x]) {
                            bestRow[x] = candRow[x];
                            clsRow[x] = static_cast<int32_t>(c);
                        }
                    }
                }
            }
        }

        return classMap;
    }
};

// ============================================================================
// Factory Function
// ============================================================================

/// @brief Create a semantic segmenter
/// @param modelPath Path to the ONNX model
/// @param labelsPath Optional path to class names file
/// @param device CPU, CUDA or TensorRT; `true` means CUDA (see DeviceOptions)
/// @return Unique pointer to segmenter
inline std::unique_ptr<YOLOSemanticSegmenter> createSemanticSegmenter(
    const std::string& modelPath,
    const std::string& labelsPath = "",
    const DeviceOptions& device = {}) {
    return std::make_unique<YOLOSemanticSegmenter>(modelPath, labelsPath, device);
}

} // namespace sem
} // namespace yolos
