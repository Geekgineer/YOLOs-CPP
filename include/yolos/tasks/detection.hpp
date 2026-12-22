#pragma once

// ============================================================================
// YOLO Object Detection
// ============================================================================
// Object detection using YOLO models with support for multiple versions
// (v7, v8, v10, v11, NAS) through runtime auto-detection or explicit selection.
//
// Author: YOLOs-CPP Team, https://github.com/Geekgineer/YOLOs-CPP
// ============================================================================

#include <opencv2/core.hpp>
#include <vector>
#include <string>
#include <memory>
#include <cfloat>

#include "yolos/core/types.hpp"
#include "yolos/core/version.hpp"
#include "yolos/core/utils.hpp"
#include "yolos/core/preprocessing.hpp"
#include "yolos/core/nms.hpp"
#include "yolos/core/drawing.hpp"
#include "yolos/core/session_base.hpp"
#include "yolos/core/output_checks.hpp"

namespace yolos {
namespace det {

// ============================================================================
// Detection Result Structure
// ============================================================================

/// @brief Detection result containing bounding box, confidence, and class ID
struct Detection {
    BoundingBox box;    ///< Axis-aligned bounding box
    float conf{0.0f};   ///< Confidence score
    int classId{-1};    ///< Class ID

    Detection() = default;
    Detection(const BoundingBox& box_, float conf_, int classId_)
        : box(box_), conf(conf_), classId(classId_) {}
};

// ============================================================================
// YOLODetector Base Class
// ============================================================================

/// @brief Base YOLO detector with runtime version auto-detection
class YOLODetector : public OrtSessionBase {
public:
    /// @brief Constructor
    /// @param modelPath Path to the ONNX model file
    /// @param labelsPath Path to the class names file
    /// @param device CPU, CUDA or TensorRT; `true` means CUDA (see DeviceOptions)
    /// @param version YOLO version (Auto for runtime detection)
    YOLODetector(const std::string& modelPath,
                 const std::string& labelsPath,
                 const DeviceOptions& device = {},
                 YOLOVersion version = YOLOVersion::Auto)
        : OrtSessionBase(modelPath, device),
          version_(version) {
        classNames_ = utils::getClassNames(labelsPath);
        classColors_ = drawing::generateColors(classNames_);

        // Pre-allocate inference buffer
        buffer_.ensureCapacity(inputShape_.height, inputShape_.width, inputChannels_);
    }

    /// @brief Constructor loading the model from memory instead of a file
    /// @param modelData Pointer to the serialized ONNX model bytes
    /// @param modelSize Size of the buffer in bytes
    /// @param classNames Class names in class-id order; when empty, the
    ///        Ultralytics `names` entry from the ONNX metadata is used
    /// @param device CPU, CUDA or TensorRT; `true` means CUDA (see DeviceOptions)
    /// @param version YOLO version (Auto for runtime detection)
    /// @note ONNX Runtime copies the buffer during session creation, so
    ///       @p modelData may be freed once the constructor returns.
    YOLODetector(const void* modelData,
                 size_t modelSize,
                 const std::vector<std::string>& classNames,
                 const DeviceOptions& device = {},
                 YOLOVersion version = YOLOVersion::Auto)
        : OrtSessionBase(modelData, modelSize, device),
          version_(version) {
        classNames_ = classNames.empty() ? getExportedClassNamesFromMetadata() : classNames;
        classColors_ = drawing::generateColors(classNames_);

        // Pre-allocate inference buffer
        buffer_.ensureCapacity(inputShape_.height, inputShape_.width, inputChannels_);
    }

    virtual ~YOLODetector() = default;

    /// @brief Run detection on an image (optimized with buffer reuse)
    /// @param image Input image (BGR format)
    /// @param confThreshold Confidence threshold
    /// @param iouThreshold IoU threshold for NMS
    /// @return Vector of detections
    virtual std::vector<Detection> detect(const cv::Mat& image,
                                          float confThreshold = 0.4f,
                                          float iouThreshold = 0.45f) {
        // Optimized preprocessing with buffer reuse
        preprocessing::validateInputImage(image, inputChannels_);
        if (modelBatchSize_ > 1 && !image.empty()) {
            return batchDetect({image}, confThreshold, iouThreshold)[0];
        }
        cv::Size actualSize;
        preprocessing::letterBoxToBlob(image, buffer_, inputChannels_, inputShape_, actualSize, isDynamicInputShape_);

        // Create input tensor (uses pre-allocated blob)
        std::vector<int64_t> inputTensorShape = {1, static_cast<int64_t>(inputChannels_), actualSize.height, actualSize.width};
        Ort::Value inputTensor = createInputTensor(buffer_.blob.data(), inputTensorShape);

        // Run inference
        std::vector<Ort::Value> outputTensors = runInference(inputTensor);

        // Determine version if auto
        YOLOVersion effectiveVersion = version_;
        if (effectiveVersion == YOLOVersion::Auto) {
            effectiveVersion = detectVersion(outputTensors);
        }

        // Postprocess based on version
        return postprocess(image.size(), actualSize, outputTensors, effectiveVersion, confThreshold, iouThreshold);
    }

    /// @brief Run detection on several images with a single ONNX Runtime call
    /// @param images Input images (BGR format)
    /// @param confThreshold Confidence threshold
    /// @param iouThreshold IoU threshold for NMS
    /// @return One detection vector per input image, in input order
    /// @note Packs the batch into one N*C*H*W tensor when the model accepts the
    ///       batch size (dynamic batch dimension, or a fixed one that matches
    ///       images.size()), which is what improves GPU throughput. Otherwise it
    ///       falls back to calling detect() per image, so the results are always
    ///       produced regardless of how the model was exported.
    /// @note Batched runs letterbox every image to the model input shape, so a
    ///       dynamic-input-shape model can return slightly different boxes than
    ///       detect(), which picks a per-image stride-aligned shape.
    virtual std::vector<std::vector<Detection>> batchDetect(const std::vector<cv::Mat>& images,
                                                            float confThreshold = 0.4f,
                                                            float iouThreshold = 0.45f) {
        std::vector<std::vector<Detection>> results;
        if (images.empty()) return results;
        preprocessing::validateInputImages(images, inputChannels_);

        if (modelBatchSize_ > 1) {
            return preprocessing::runInFixedBatches(images, modelBatchSize_, [&](const auto& chunk) {
                return batchDetectPacked(chunk, confThreshold, iouThreshold);
            });
        }

        if (supportsBatchSize(images.size()) && allOutputsAreFloat()) {
            try {
                return batchDetectPacked(images, confThreshold, iouThreshold);
            } catch (const Ort::Exception& e) {
                // Some exports declare a dynamic batch dimension the graph cannot
                // actually run (hard-coded Reshape targets, for instance).
                std::cerr << "[WARNING] Batched inference failed (" << e.what()
                          << "). Falling back to per-image inference." << std::endl;
            }
        }

        results.reserve(images.size());
        for (const auto& image : images) {
            results.push_back(detect(image, confThreshold, iouThreshold));
        }
        return results;
    }

    /// @brief Draw detections on an image
    /// @param image Image to draw on
    /// @param detections Vector of detections
    void drawDetections(cv::Mat& image, const std::vector<Detection>& detections) const {
        for (const auto& det : detections) {
            std::string label = drawing::classLabel(classNames_, det.classId) + ": " +
                               std::to_string(static_cast<int>(det.conf * 100)) + "%";
            const cv::Scalar& color = drawing::classColor(classColors_, det.classId);
            drawing::drawBoundingBox(image, det.box, label, color);
        }
    }

    /// @brief Draw detections with semi-transparent mask fill
    void drawDetectionsWithMask(cv::Mat& image, const std::vector<Detection>& detections, float alpha = 0.4f) const {
        for (const auto& det : detections) {
            std::string label = drawing::classLabel(classNames_, det.classId) + ": " +
                               std::to_string(static_cast<int>(det.conf * 100)) + "%";
            const cv::Scalar& color = drawing::classColor(classColors_, det.classId);
            drawing::drawBoundingBoxWithMask(image, det.box, label, color, alpha);
        }
    }

    /// @brief Get class names
    [[nodiscard]] const std::vector<std::string>& getClassNames() const { return classNames_; }

    /// @brief Get class colors
    [[nodiscard]] const std::vector<cv::Scalar>& getClassColors() const { return classColors_; }

    /// @brief Enable or disable class-agnostic NMS (recommended for large vocabularies)
    /// When true, NMS ignores class IDs and suppresses overlapping boxes across classes.
    void setAgnosticNMS(bool enable) { agnosticNms_ = enable; }

    /// @brief Check whether agnostic NMS is enabled
    [[nodiscard]] bool isAgnosticNMS() const { return agnosticNms_; }

protected:
    YOLOVersion version_{YOLOVersion::Auto};
    bool agnosticNms_{false};

    /// @brief Class-aware NMS, or class-agnostic (across all classes) if enabled
    void applyNms(const std::vector<BoundingBox>& boxes, const std::vector<float>& confs,
                  const std::vector<int>& classIds, float confThreshold, float iouThreshold,
                  std::vector<int>& indices) const {
        if (agnosticNms_) {
            nms::NMSBoxes(boxes, confs, confThreshold, iouThreshold, indices);
        } else {
            nms::NMSBoxesBatched(boxes, confs, classIds, confThreshold, iouThreshold, indices);
        }
    }
    std::vector<std::string> classNames_;
    std::vector<cv::Scalar> classColors_;
    
    // Pre-allocated buffer for inference (avoids per-frame allocations)
    mutable preprocessing::InferenceBuffer buffer_;

    // Pre-allocated N*C*H*W buffer reused across batchDetect() calls
    std::vector<float> batchBlob_;

    /// @brief Single batched ONNX call plus per-image postprocessing
    /// Throws Ort::Exception if the model cannot run the requested batch size.
    std::vector<std::vector<Detection>> batchDetectPacked(const std::vector<cv::Mat>& images,
                                                          float confThreshold,
                                                          float iouThreshold) {
        const int64_t batchSize = static_cast<int64_t>(images.size());

        cv::Size letterboxSize;
        std::vector<Ort::Value> outputTensors = runBatchInference(images, batchBlob_, letterboxSize);

        // Determine version once from the batched output shape
        YOLOVersion effectiveVersion = version_;
        if (effectiveVersion == YOLOVersion::Auto) {
            effectiveVersion = detectVersion(outputTensors);
        }

        std::vector<std::vector<Detection>> results;
        results.reserve(images.size());
        for (int64_t i = 0; i < batchSize; ++i) {
            // Zero-copy [1, ...] views so the regular postprocessing runs unchanged
            std::vector<Ort::Value> itemTensors = sliceOutputBatch(outputTensors, i, batchSize);
            results.push_back(postprocess(images[static_cast<size_t>(i)].size(), letterboxSize,
                                          itemTensors, effectiveVersion, confThreshold, iouThreshold));
        }

        return results;
    }

    /// @brief Detect YOLO version from output tensors
    YOLOVersion detectVersion(const std::vector<Ort::Value>& outputTensors) {
        const std::vector<int64_t> outputShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();
        return version::detectFromOutputShape(outputShape, outputTensors.size());
    }

    /// @brief Postprocess based on detected version
    virtual std::vector<Detection> postprocess(const cv::Size& originalSize,
                                               const cv::Size& resizedShape,
                                               const std::vector<Ort::Value>& outputTensors,
                                               YOLOVersion version,
                                               float confThreshold,
                                               float iouThreshold) {
        switch (version) {
            case YOLOVersion::V7:
                return postprocessV7(originalSize, resizedShape, outputTensors, confThreshold, iouThreshold);
            case YOLOVersion::V10:
            case YOLOVersion::V26:
                return postprocessV10(originalSize, resizedShape, outputTensors, confThreshold, iouThreshold);
            case YOLOVersion::NAS:
                return postprocessNAS(originalSize, resizedShape, outputTensors, confThreshold, iouThreshold);
            default:
                return postprocessStandard(originalSize, resizedShape, outputTensors, confThreshold, iouThreshold);
        }
    }

    /// @brief Standard postprocess for YOLOv8/v11 format [batch, features, boxes]
    /// Optimized: single box storage with batched NMS
    virtual std::vector<Detection> postprocessStandard(const cv::Size& originalSize,
                                                       const cv::Size& resizedShape,
                                                       const std::vector<Ort::Value>& outputTensors,
                                                       float confThreshold,
                                                       float iouThreshold) {
        std::vector<Detection> detections;
        const std::vector<int64_t> outputShape = outputs::checkedShape(
            outputTensors[0], "[1, 4+classes, detections]",
            [](const std::vector<int64_t>& s) { return s.size() == 3 && s[0] >= 1 && s[1] > 4; });
        const float* rawOutput = outputTensors[0].GetTensorData<float>();

        const size_t numFeatures = outputShape[1];
        const size_t numDetections = outputShape[2];

        if (numDetections == 0) return detections;

        const int numClasses = static_cast<int>(numFeatures) - 4;
        if (numClasses <= 0) return detections;

        // Pre-compute scale and padding once
        float scale, padX, padY;
        preprocessing::getScalePad(originalSize, resizedShape, scale, padX, padY);
        const float invScale = 1.0f / scale;

        std::vector<BoundingBox> boxes;
        std::vector<float> confs;
        std::vector<int> classIds;
        boxes.reserve(256);  // Reasonable initial capacity
        confs.reserve(256);
        classIds.reserve(256);

        for (size_t d = 0; d < numDetections; ++d) {
            // Quick reject: check if any class score could exceed threshold
            // by checking box coordinates are valid first
            const float centerX = rawOutput[0 * numDetections + d];
            const float centerY = rawOutput[1 * numDetections + d];
            const float width = rawOutput[2 * numDetections + d];
            const float height = rawOutput[3 * numDetections + d];

            // Find max class score
            int classId = 0;
            float maxScore = rawOutput[4 * numDetections + d];
            for (int c = 1; c < numClasses; ++c) {
                const float score = rawOutput[(4 + c) * numDetections + d];
                if (score > maxScore) {
                    maxScore = score;
                    classId = c;
                }
            }

            if (maxScore > confThreshold) {
                // Convert center to corner and descale in one step
                const float left = (centerX - width * 0.5f - padX) * invScale;
                const float top = (centerY - height * 0.5f - padY) * invScale;
                const float w = width * invScale;
                const float h = height * invScale;

                // Clip to image bounds
                BoundingBox box;
                box.x = utils::clamp(static_cast<int>(left), 0, originalSize.width - 1);
                box.y = utils::clamp(static_cast<int>(top), 0, originalSize.height - 1);
                box.width = utils::clamp(static_cast<int>(w), 1, originalSize.width - box.x);
                box.height = utils::clamp(static_cast<int>(h), 1, originalSize.height - box.y);

                boxes.push_back(box);
                confs.push_back(maxScore);
                classIds.push_back(classId);
            }
        }

        std::vector<int> indices;
        applyNms(boxes, confs, classIds, confThreshold, iouThreshold, indices);

        detections.reserve(indices.size());
        for (int idx : indices) {
            detections.emplace_back(boxes[idx], confs[idx], classIds[idx]);
        }

        return detections;
    }

    /// @brief Postprocess for YOLOv7 format [batch, boxes, features]
    virtual std::vector<Detection> postprocessV7(const cv::Size& originalSize,
                                                 const cv::Size& resizedShape,
                                                 const std::vector<Ort::Value>& outputTensors,
                                                 float confThreshold,
                                                 float iouThreshold) {
        std::vector<Detection> detections;
        const std::vector<int64_t> outputShape = outputs::checkedShape(
            outputTensors[0], "[1, detections, 5+classes]",
            [](const std::vector<int64_t>& s) { return s.size() == 3 && s[0] >= 1 && s[2] > 5; });
        const float* rawOutput = outputTensors[0].GetTensorData<float>();

        const size_t numDetections = outputShape[1];
        const size_t numFeatures = outputShape[2];

        if (numDetections == 0) return detections;

        const int numClasses = static_cast<int>(numFeatures) - 5;
        if (numClasses <= 0) return detections;

        // Pre-compute scale and padding
        float scale, padX, padY;
        preprocessing::getScalePad(originalSize, resizedShape, scale, padX, padY);
        const float invScale = 1.0f / scale;

        std::vector<BoundingBox> boxes;
        std::vector<float> confs;
        std::vector<int> classIds;
        boxes.reserve(256);
        confs.reserve(256);
        classIds.reserve(256);

        for (size_t d = 0; d < numDetections; ++d) {
            const float objConf = rawOutput[d * numFeatures + 4];
            if (objConf <= confThreshold) continue;

            const float centerX = rawOutput[d * numFeatures + 0];
            const float centerY = rawOutput[d * numFeatures + 1];
            const float width = rawOutput[d * numFeatures + 2];
            const float height = rawOutput[d * numFeatures + 3];

            int classId = 0;
            float maxScore = rawOutput[d * numFeatures + 5];
            for (int c = 1; c < numClasses; ++c) {
                const float score = rawOutput[d * numFeatures + 5 + c];
                if (score > maxScore) {
                    maxScore = score;
                    classId = c;
                }
            }

            // As in YOLOv7: a single-class model does not train its class score
            const float confidence = numClasses > 1 ? objConf * maxScore : objConf;
            if (confidence <= confThreshold) continue;

            // Convert and descale in one step
            const float left = (centerX - width * 0.5f - padX) * invScale;
            const float top = (centerY - height * 0.5f - padY) * invScale;

            BoundingBox box;
            box.x = utils::clamp(static_cast<int>(left), 0, originalSize.width - 1);
            box.y = utils::clamp(static_cast<int>(top), 0, originalSize.height - 1);
            box.width = utils::clamp(static_cast<int>(width * invScale), 1, originalSize.width - box.x);
            box.height = utils::clamp(static_cast<int>(height * invScale), 1, originalSize.height - box.y);

            boxes.push_back(box);
            confs.push_back(confidence);
            classIds.push_back(classId);
        }

        std::vector<int> indices;
        applyNms(boxes, confs, classIds, confThreshold, iouThreshold, indices);

        detections.reserve(indices.size());
        for (int idx : indices) {
            detections.emplace_back(boxes[idx], confs[idx], classIds[idx]);
        }

        return detections;
    }

    /// @brief Postprocess for YOLOv10 format [batch, boxes, 6] (end-to-end, no NMS needed)
    virtual std::vector<Detection> postprocessV10(const cv::Size& originalSize,
                                                  const cv::Size& resizedShape,
                                                  const std::vector<Ort::Value>& outputTensors,
                                                  float confThreshold,
                                                  float /*iouThreshold*/) {
        std::vector<Detection> detections;
        const std::vector<int64_t> outputShape = outputs::checkedShape(
            outputTensors[0], "[1, detections, 6]",
            [](const std::vector<int64_t>& s) { return s.size() == 3 && s[0] >= 1 && s[2] == 6; });
        const float* rawOutput = outputTensors[0].GetTensorData<float>();

        const int numDetections = static_cast<int>(outputShape[1]);

        // Pre-compute scale and padding
        float scale, padX, padY;
        preprocessing::getScalePad(originalSize, resizedShape, scale, padX, padY);
        const float invScale = 1.0f / scale;

        detections.reserve(numDetections);

        for (int i = 0; i < numDetections; ++i) {
            const float confidence = rawOutput[i * 6 + 4];
            if (confidence <= confThreshold) continue;

            const float x1 = (rawOutput[i * 6 + 0] - padX) * invScale;
            const float y1 = (rawOutput[i * 6 + 1] - padY) * invScale;
            const float x2 = (rawOutput[i * 6 + 2] - padX) * invScale;
            const float y2 = (rawOutput[i * 6 + 3] - padY) * invScale;
            const int classId = static_cast<int>(rawOutput[i * 6 + 5]);

            BoundingBox box;
            box.x = utils::clamp(static_cast<int>(x1), 0, originalSize.width - 1);
            box.y = utils::clamp(static_cast<int>(y1), 0, originalSize.height - 1);
            box.width = utils::clamp(static_cast<int>(x2 - x1), 1, originalSize.width - box.x);
            box.height = utils::clamp(static_cast<int>(y2 - y1), 1, originalSize.height - box.y);

            detections.emplace_back(box, confidence, classId);
        }

        return detections;
    }

    /// @brief Postprocess for YOLO-NAS format (two outputs: boxes and scores)
    virtual std::vector<Detection> postprocessNAS(const cv::Size& originalSize,
                                                  const cv::Size& resizedShape,
                                                  const std::vector<Ort::Value>& outputTensors,
                                                  float confThreshold,
                                                  float iouThreshold) {
        std::vector<Detection> detections;

        if (outputTensors.size() < 2) {
            return postprocessStandard(originalSize, resizedShape, outputTensors, confThreshold, iouThreshold);
        }

        const std::vector<int64_t> boxShape = outputs::checkedShape(
            outputTensors[0], "[1, detections, 4]",
            [](const std::vector<int64_t>& s) { return s.size() == 3 && s[0] >= 1 && s[2] == 4; });
        const std::vector<int64_t> scoreShape = outputs::checkedShape(
            outputTensors[1], "[1, detections, classes] matching the boxes",
            [&](const std::vector<int64_t>& s) {
                return s.size() == 3 && s[0] >= 1 && s[1] == boxShape[1] && s[2] >= 1;
            });
        const float* boxOutput = outputTensors[0].GetTensorData<float>();
        const float* scoreOutput = outputTensors[1].GetTensorData<float>();

        const int numDetections = static_cast<int>(boxShape[1]);
        const int numClasses = static_cast<int>(scoreShape[2]);

        // Pre-compute scale and padding
        float scale, padX, padY;
        preprocessing::getScalePad(originalSize, resizedShape, scale, padX, padY);
        const float invScale = 1.0f / scale;

        std::vector<BoundingBox> boxes;
        std::vector<float> confs;
        std::vector<int> classIds;
        boxes.reserve(256);
        confs.reserve(256);
        classIds.reserve(256);

        for (int i = 0; i < numDetections; ++i) {
            // Find max class first (allows early continue if below threshold)
            int classId = 0;
            float maxScore = scoreOutput[i * numClasses];
            for (int c = 1; c < numClasses; ++c) {
                const float score = scoreOutput[i * numClasses + c];
                if (score > maxScore) {
                    maxScore = score;
                    classId = c;
                }
            }

            if (maxScore <= confThreshold) continue;

            const float x1 = (boxOutput[i * 4 + 0] - padX) * invScale;
            const float y1 = (boxOutput[i * 4 + 1] - padY) * invScale;
            const float x2 = (boxOutput[i * 4 + 2] - padX) * invScale;
            const float y2 = (boxOutput[i * 4 + 3] - padY) * invScale;

            BoundingBox box;
            box.x = utils::clamp(static_cast<int>(x1), 0, originalSize.width - 1);
            box.y = utils::clamp(static_cast<int>(y1), 0, originalSize.height - 1);
            box.width = utils::clamp(static_cast<int>(x2 - x1), 1, originalSize.width - box.x);
            box.height = utils::clamp(static_cast<int>(y2 - y1), 1, originalSize.height - box.y);

            boxes.push_back(box);
            confs.push_back(maxScore);
            classIds.push_back(classId);
        }

        std::vector<int> indices;
        applyNms(boxes, confs, classIds, confThreshold, iouThreshold, indices);

        detections.reserve(indices.size());
        for (int idx : indices) {
            detections.emplace_back(boxes[idx], confs[idx], classIds[idx]);
        }

        return detections;
    }
};

// ============================================================================
// Version-Specific Detector Subclasses
// ============================================================================

/// @brief YOLOv7 detector (forces V7 postprocessing)
class YOLOv7Detector : public YOLODetector {
public:
    YOLOv7Detector(const std::string& modelPath, const std::string& labelsPath, const DeviceOptions& device = {})
        : YOLODetector(modelPath, labelsPath, device, YOLOVersion::V7) {}

    YOLOv7Detector(const void* modelData, size_t modelSize,
                   const std::vector<std::string>& classNames, const DeviceOptions& device = {})
        : YOLODetector(modelData, modelSize, classNames, device, YOLOVersion::V7) {}
};

/// @brief YOLOv8 detector (forces standard postprocessing)
class YOLOv8Detector : public YOLODetector {
public:
    YOLOv8Detector(const std::string& modelPath, const std::string& labelsPath, const DeviceOptions& device = {})
        : YOLODetector(modelPath, labelsPath, device, YOLOVersion::V8) {}

    YOLOv8Detector(const void* modelData, size_t modelSize,
                   const std::vector<std::string>& classNames, const DeviceOptions& device = {})
        : YOLODetector(modelData, modelSize, classNames, device, YOLOVersion::V8) {}
};

/// @brief YOLOv10 detector (forces V10 end-to-end postprocessing)
class YOLOv10Detector : public YOLODetector {
public:
    YOLOv10Detector(const std::string& modelPath, const std::string& labelsPath, const DeviceOptions& device = {})
        : YOLODetector(modelPath, labelsPath, device, YOLOVersion::V10) {}

    YOLOv10Detector(const void* modelData, size_t modelSize,
                    const std::vector<std::string>& classNames, const DeviceOptions& device = {})
        : YOLODetector(modelData, modelSize, classNames, device, YOLOVersion::V10) {}
};

/// @brief YOLOv11 detector (forces standard postprocessing)
class YOLOv11Detector : public YOLODetector {
public:
    YOLOv11Detector(const std::string& modelPath, const std::string& labelsPath, const DeviceOptions& device = {})
        : YOLODetector(modelPath, labelsPath, device, YOLOVersion::V11) {}

    YOLOv11Detector(const void* modelData, size_t modelSize,
                    const std::vector<std::string>& classNames, const DeviceOptions& device = {})
        : YOLODetector(modelData, modelSize, classNames, device, YOLOVersion::V11) {}
};

/// @brief YOLO-NAS detector (forces NAS postprocessing)
class YOLONASDetector : public YOLODetector {
public:
    YOLONASDetector(const std::string& modelPath, const std::string& labelsPath, const DeviceOptions& device = {})
        : YOLODetector(modelPath, labelsPath, device, YOLOVersion::NAS) {}

    YOLONASDetector(const void* modelData, size_t modelSize,
                    const std::vector<std::string>& classNames, const DeviceOptions& device = {})
        : YOLODetector(modelData, modelSize, classNames, device, YOLOVersion::NAS) {}
};

/// @brief YOLOv26 detector (forces V26 end-to-end postprocessing)
class YOLO26Detector : public YOLODetector {
public:
    YOLO26Detector(const std::string& modelPath, const std::string& labelsPath, const DeviceOptions& device = {})
        : YOLODetector(modelPath, labelsPath, device, YOLOVersion::V26) {}

    YOLO26Detector(const void* modelData, size_t modelSize,
                   const std::vector<std::string>& classNames, const DeviceOptions& device = {})
        : YOLODetector(modelData, modelSize, classNames, device, YOLOVersion::V26) {}
};

// ============================================================================
// Factory Function
// ============================================================================

/// @brief Create a detector with explicit version selection
/// @param modelPath Path to the ONNX model
/// @param labelsPath Path to the class names file
/// @param version YOLO version (Auto for runtime detection)
/// @param device CPU, CUDA or TensorRT; `true` means CUDA (see DeviceOptions)
/// @return Unique pointer to detector
inline std::unique_ptr<YOLODetector> createDetector(const std::string& modelPath,
                                                    const std::string& labelsPath,
                                                    YOLOVersion version = YOLOVersion::Auto,
                                                    const DeviceOptions& device = {}) {
    switch (version) {
        case YOLOVersion::V7:
            return std::make_unique<YOLOv7Detector>(modelPath, labelsPath, device);
        case YOLOVersion::V8:
            return std::make_unique<YOLOv8Detector>(modelPath, labelsPath, device);
        case YOLOVersion::V10:
            return std::make_unique<YOLOv10Detector>(modelPath, labelsPath, device);
        case YOLOVersion::V11:
            return std::make_unique<YOLOv11Detector>(modelPath, labelsPath, device);
        case YOLOVersion::V26:
            return std::make_unique<YOLO26Detector>(modelPath, labelsPath, device);
        case YOLOVersion::NAS:
            return std::make_unique<YOLONASDetector>(modelPath, labelsPath, device);
        default:
            return std::make_unique<YOLODetector>(modelPath, labelsPath, device, YOLOVersion::Auto);
    }
}

/// @brief Create a detector from a model held in memory
/// @param modelData Pointer to the serialized ONNX model bytes
/// @param modelSize Size of the buffer in bytes
/// @param classNames Class names in class-id order (empty = read ONNX metadata)
/// @param version YOLO version (Auto for runtime detection)
/// @param device CPU, CUDA or TensorRT; `true` means CUDA (see DeviceOptions)
/// @return Unique pointer to detector
inline std::unique_ptr<YOLODetector> createDetectorFromMemory(const void* modelData,
                                                              size_t modelSize,
                                                              const std::vector<std::string>& classNames,
                                                              YOLOVersion version = YOLOVersion::Auto,
                                                              const DeviceOptions& device = {}) {
    switch (version) {
        case YOLOVersion::V7:
            return std::make_unique<YOLOv7Detector>(modelData, modelSize, classNames, device);
        case YOLOVersion::V8:
            return std::make_unique<YOLOv8Detector>(modelData, modelSize, classNames, device);
        case YOLOVersion::V10:
            return std::make_unique<YOLOv10Detector>(modelData, modelSize, classNames, device);
        case YOLOVersion::V11:
            return std::make_unique<YOLOv11Detector>(modelData, modelSize, classNames, device);
        case YOLOVersion::V26:
            return std::make_unique<YOLO26Detector>(modelData, modelSize, classNames, device);
        case YOLOVersion::NAS:
            return std::make_unique<YOLONASDetector>(modelData, modelSize, classNames, device);
        default:
            return std::make_unique<YOLODetector>(modelData, modelSize, classNames, device, YOLOVersion::Auto);
    }
}

} // namespace det
} // namespace yolos
