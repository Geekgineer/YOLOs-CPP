/**
 * @file test_model_io.cpp
 * @brief API tests for input image checks, output tensor checks and fixed batches
 *
 * Uses the synthetic models from make_synthetic_models.py and
 * make_model_io_models.py, so no real weights are needed.
 */

#include <gtest/gtest.h>

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "yolos/tasks/depth.hpp"
#include "yolos/yolos.hpp"

#define STRING(x) #x
#define XSTRING(x) STRING(x)

namespace {

const std::string kModelDir = std::string(XSTRING(BASE_PATH_API)) + "models/";

std::string modelPath(const std::string& name) { return kModelDir + name; }

cv::Mat image(int type = CV_8UC3, int value = 90) {
    return cv::Mat(480, 640, type, cv::Scalar::all(value));
}

/// The call must throw std::invalid_argument naming the expected and actual type.
template <typename Call>
void expectRejected(Call call, const std::string& expected, const std::string& actual) {
    try {
        call();
        ADD_FAILURE() << "accepted " << actual;
    } catch (const std::invalid_argument& e) {
        const std::string message = e.what();
        EXPECT_NE(std::string::npos, message.find("expected " + expected)) << message;
        EXPECT_NE(std::string::npos, message.find("got " + actual)) << message;
    } catch (const std::exception& e) {
        ADD_FAILURE() << "wrong exception for " << actual << ": " << e.what();
    }
}

/// Run `single` and `batch` against every unsupported type for a 3-channel model.
template <typename Single, typename Batch>
void expectBadImagesRejected(Single single, Batch batch,
                             const std::vector<int>& types = {CV_8UC1, CV_8UC4, CV_16UC3, CV_32FC3}) {
    for (const int type : types) {
        const std::string actual = cv::typeToString(type);
        expectRejected([&] { single(image(type)); }, "CV_8UC3", actual);
        // The bad image is not the first one: every image must be checked.
        expectRejected([&] { batch({image(), image(type)}); }, "CV_8UC3", actual);
    }
}

/// The call must throw std::runtime_error reporting the actual type and shape.
template <typename Call>
void expectBadOutput(Call call, const std::string& actual) {
    try {
        call();
        ADD_FAILURE() << "accepted " << actual;
    } catch (const std::runtime_error& e) {
        const std::string message = e.what();
        EXPECT_NE(std::string::npos, message.find("got " + actual)) << message;
    } catch (const std::exception& e) {
        ADD_FAILURE() << "wrong exception for " << actual << ": " << e.what();
    }
}

/// Both the single and the batched path of a detection-like model must reject it.
template <typename Model>
void expectBadDetectionOutput(const std::string& file, const std::string& actual) {
    Model model(modelPath(file), "", false);
    expectBadOutput([&] { model.detect(image()); }, actual);
    expectBadOutput([&] { model.batchDetect({image(), image()}); }, actual);
}

void expectBadSegmentationOutput(const std::string& file, const std::string& actual) {
    yolos::seg::YOLOSegDetector model(modelPath(file), "", false);
    expectBadOutput([&] { model.segment(image()); }, actual);
    expectBadOutput([&] { model.batchSegment({image(), image()}); }, actual);
}

void expectBadClassificationOutput(const std::string& file, const std::string& actual) {
    yolos::cls::YOLOClassifier model(modelPath(file), "", false);
    expectBadOutput([&] { model.classify(image()); }, actual);
    expectBadOutput([&] { model.batchClassify({image(), image()}); }, actual);
}

} // namespace

// ============================================================================
// Input image checks
// ============================================================================

TEST(InputImageCheck, Detection) {
    yolos::det::YOLODetector model(modelPath("det_dynamic.onnx"), "", false);
    expectBadImagesRejected([&](const cv::Mat& m) { model.detect(m); },
                            [&](const std::vector<cv::Mat>& m) { model.batchDetect(m); });
}

TEST(InputImageCheck, DetectionFixedBatchFallback) {
    yolos::det::YOLODetector model(modelPath("det_batch1.onnx"), "", false);
    expectBadImagesRejected([&](const cv::Mat& m) { model.detect(m); },
                            [&](const std::vector<cv::Mat>& m) { model.batchDetect(m); });
}

TEST(InputImageCheck, Segmentation) {
    yolos::seg::YOLOSegDetector model(modelPath("seg_dynamic.onnx"), "", false);
    expectBadImagesRejected([&](const cv::Mat& m) { model.segment(m); },
                            [&](const std::vector<cv::Mat>& m) { model.batchSegment(m); });
}

TEST(InputImageCheck, Pose) {
    yolos::pose::YOLOPoseDetector model(modelPath("pose_dynamic.onnx"), "", false);
    expectBadImagesRejected([&](const cv::Mat& m) { model.detect(m); },
                            [&](const std::vector<cv::Mat>& m) { model.batchDetect(m); });
}

TEST(InputImageCheck, Obb) {
    yolos::obb::YOLOOBBDetector model(modelPath("obb_dynamic.onnx"), "", false);
    expectBadImagesRejected([&](const cv::Mat& m) { model.detect(m); },
                            [&](const std::vector<cv::Mat>& m) { model.batchDetect(m); });
}

TEST(InputImageCheck, Classification) {
    yolos::cls::YOLOClassifier model(modelPath("cls_dynamic.onnx"), "", false);
    expectBadImagesRejected([&](const cv::Mat& m) { model.classify(m); },
                            [&](const std::vector<cv::Mat>& m) { model.batchClassify(m); },
                            {CV_8UC1, CV_16UC3, CV_32FC3});
    // An empty slot sends the batch down the per-image path; still checked.
    expectRejected([&] { model.batchClassify({cv::Mat(), image(CV_32FC3)}); },
                   "CV_8UC3", "CV_32FC3");
}

TEST(InputImageCheck, ClassificationAcceptsBgraLikeBgr) {
    yolos::cls::YOLOClassifier model(modelPath("cls_dynamic.onnx"), "", false);
    const auto bgr = model.classify(image(CV_8UC3));
    const auto bgra = model.classify(image(CV_8UC4));
    EXPECT_EQ(bgr.classId, bgra.classId);
    EXPECT_FLOAT_EQ(bgr.confidence, bgra.confidence);
    EXPECT_EQ(2u, model.batchClassify({image(CV_8UC3), image(CV_8UC4)}).size());
}

TEST(InputImageCheck, Depth) {
    yolos::depth::YOLODepthEstimator model(modelPath("io_depth.onnx"), false);
    for (const int type : {CV_8UC1, CV_8UC4, CV_16UC3, CV_32FC3}) {
        expectRejected([&] { model.estimate(image(type)); }, "CV_8UC3", cv::typeToString(type));
    }
    EXPECT_FALSE(model.estimate(image()).empty());
}

TEST(InputImageCheck, GrayscaleModelTakesGrayscaleOnly) {
    yolos::det::YOLODetector model(modelPath("io_det_gray.onnx"), "", false);
    EXPECT_FALSE(model.detect(image(CV_8UC1)).empty());
    EXPECT_EQ(2u, model.batchDetect({image(CV_8UC1), image(CV_8UC1)}).size());
    expectRejected([&] { model.detect(image(CV_8UC3)); }, "CV_8UC1", "CV_8UC3");
}

TEST(InputImageCheck, EmptyImagesAreNotReportedAsInvalidArgument) {
    yolos::cls::YOLOClassifier classifier(modelPath("cls_dynamic.onnx"), "", false);
    EXPECT_NO_THROW(classifier.classify(cv::Mat()));
    yolos::depth::YOLODepthEstimator depth(modelPath("io_depth.onnx"), false);
    EXPECT_TRUE(depth.estimate(cv::Mat()).empty());
}

// ============================================================================
// Output tensor checks
// ============================================================================

using Detector = yolos::det::YOLODetector;
using Pose = yolos::pose::YOLOPoseDetector;
using Obb = yolos::obb::YOLOOBBDetector;

TEST(OutputCheck, DetectionFloat16) {
    expectBadDetectionOutput<Detector>("io_det_fp16.onnx", "float16[1, 6, 100]");
}

TEST(OutputCheck, DetectionV7Float16) {
    expectBadDetectionOutput<yolos::det::YOLOv7Detector>("io_det_fp16.onnx", "float16[1, 6, 100]");
}

TEST(OutputCheck, DetectionRank2) {
    expectBadDetectionOutput<Detector>("io_det_rank2.onnx", "float32[1, 6]");
}

TEST(OutputCheck, DetectionWithoutClasses) {
    expectBadDetectionOutput<Detector>("io_det_noclass.onnx", "float32[1, 4, 100]");
}

TEST(OutputCheck, DetectionV7WithoutClasses) {
    expectBadDetectionOutput<Detector>("io_det_v7_noclass.onnx", "float32[1, 100, 5]");
}

TEST(OutputCheck, DetectionV10WrongColumns) {
    expectBadDetectionOutput<yolos::det::YOLOv10Detector>("det_dynamic.onnx", "float32[1, 6, 100]");
}

TEST(OutputCheck, NasBoxes) {
    expectBadDetectionOutput<Detector>("io_nas_badboxes.onnx", "float32[1, 100, 3]");
}

TEST(OutputCheck, NasScores) {
    expectBadDetectionOutput<Detector>("io_nas_badscores.onnx", "float32[1, 50, 2]");
}

TEST(OutputCheck, SegmentationFloat16) {
    expectBadSegmentationOutput("io_seg_fp16.onnx", "float16[1, ");
}

TEST(OutputCheck, SegmentationWithoutCoefficients) {
    expectBadSegmentationOutput("io_seg_nocoeffs.onnx", "float32[1, 36, 100]");
}

TEST(OutputCheck, SegmentationPrototypes) {
    expectBadSegmentationOutput("io_seg_badprotos.onnx", "float32[1, 16, 160, 160]");
}

TEST(OutputCheck, PoseFloat16) {
    expectBadDetectionOutput<Pose>("io_pose_fp16.onnx", "float16[1, 56, 100]");
}

TEST(OutputCheck, PoseShape) {
    expectBadDetectionOutput<Pose>("io_pose_badshape.onnx", "float32[1, 50, 100]");
}

TEST(OutputCheck, ObbFloat16) {
    expectBadDetectionOutput<Obb>("io_obb_fp16.onnx", "float16[1, 20, 100]");
}

TEST(OutputCheck, ObbRank2) {
    expectBadDetectionOutput<Obb>("io_obb_rank2.onnx", "float32[1, 20]");
}

TEST(OutputCheck, ClassificationFloat16) {
    expectBadClassificationOutput("io_cls_fp16.onnx", "float16[");
}

TEST(OutputCheck, ClassificationRank4) {
    expectBadClassificationOutput("io_cls_rank4.onnx", "float32[");
}

TEST(OutputCheck, DepthFloat16) {
    yolos::depth::YOLODepthEstimator model(modelPath("io_depth_fp16.onnx"), false);
    expectBadOutput([&] { model.estimate(image()); }, "float16[1, 1, 64, 64]");
}

// ============================================================================
// Fixed-batch models (exported with batch N > 1)
// ============================================================================

namespace {

/// Everything a result carries, flattened so two runs can be compared.
std::vector<float> values(const yolos::det::Detection& r) {
    return {float(r.box.x), float(r.box.y), float(r.box.width), float(r.box.height),
            r.conf, float(r.classId)};
}
std::vector<float> values(const yolos::seg::Segmentation& r) {
    return {float(r.box.x), float(r.box.y), float(r.box.width), float(r.box.height),
            r.conf, float(r.classId), float(cv::countNonZero(r.mask))};
}
std::vector<float> values(const yolos::pose::PoseResult& r) {
    std::vector<float> v = {float(r.box.x), float(r.box.y), float(r.box.width),
                            float(r.box.height), r.conf, float(r.classId)};
    for (const auto& k : r.keypoints) v.insert(v.end(), {k.x, k.y, k.confidence});
    return v;
}
std::vector<float> values(const yolos::obb::OBBResult& r) {
    return {r.box.x, r.box.y, r.box.width, r.box.height, r.box.angle, r.conf, float(r.classId)};
}
std::vector<float> values(const yolos::cls::ClassificationResult& r) {
    return {r.confidence, float(r.classId)};
}
template <typename T>
std::vector<float> values(const std::vector<T>& results) {
    std::vector<float> all;
    for (const auto& r : results) {
        const auto v = values(r);
        all.insert(all.end(), v.begin(), v.end());
    }
    return all;
}

void expectSame(const std::vector<float>& expected, const std::vector<float>& actual) {
    ASSERT_EQ(expected.size(), actual.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(expected[i], actual[i], 1e-3f) << "value " << i;
    }
}

/// A batch-3 model must give the same results as its dynamic-batch twin for any
/// image count, through both the single and the batched call.
template <typename Model, typename Single, typename Batch>
void expectFixedBatchMatches(const std::string& task, Single single, Batch batch) {
    Model reference(modelPath("io_" + task + "_dyn.onnx"), "", false);
    Model fixed(modelPath("io_" + task + "_b3.onnx"), "", false);

    // Distinct brightness per image, so a misaligned or padded result shows up.
    std::vector<cv::Mat> images;
    std::vector<std::vector<float>> expected;
    for (int i = 0; i < 7; ++i) {
        images.push_back(image(CV_8UC3, 100 + 20 * i));
        expected.push_back(values(single(reference, images.back())));
        ASSERT_FALSE(expected.back().empty()) << "reference found nothing in image " << i;
        if (i > 0) ASSERT_NE(expected[i - 1], expected[i]);
    }

    expectSame(expected[1], values(single(fixed, images[1])));

    for (const size_t count : {1u, 2u, 3u, 4u, 7u}) {
        SCOPED_TRACE("count " + std::to_string(count));
        const auto results = batch(fixed, {images.begin(), images.begin() + count});
        ASSERT_EQ(count, results.size());
        for (size_t i = 0; i < count; ++i) {
            SCOPED_TRACE("image " + std::to_string(i));
            expectSame(expected[i], values(results[i]));
        }
    }
}

const auto detectOne = [](auto& m, const cv::Mat& img) { return m.detect(img); };
const auto detectMany = [](auto& m, const std::vector<cv::Mat>& imgs) { return m.batchDetect(imgs); };

}  // namespace

TEST(FixedBatch, Detection) {
    expectFixedBatchMatches<Detector>("det", detectOne, detectMany);
}

TEST(FixedBatch, Segmentation) {
    expectFixedBatchMatches<yolos::seg::YOLOSegDetector>(
        "seg",
        [](auto& m, const cv::Mat& img) { return m.segment(img); },
        [](auto& m, const std::vector<cv::Mat>& imgs) { return m.batchSegment(imgs); });
}

TEST(FixedBatch, Pose) {
    expectFixedBatchMatches<Pose>("pose", detectOne, detectMany);
}

TEST(FixedBatch, Obb) {
    expectFixedBatchMatches<Obb>("obb", detectOne, detectMany);
}

TEST(FixedBatch, Classification) {
    expectFixedBatchMatches<yolos::cls::YOLOClassifier>(
        "cls",
        [](auto& m, const cv::Mat& img) { return m.classify(img); },
        [](auto& m, const std::vector<cv::Mat>& imgs) { return m.batchClassify(imgs); });
}

TEST(FixedBatch, ClassificationKeepsEmptyImagePositions) {
    yolos::cls::YOLOClassifier model(modelPath("io_cls_b3.onnx"), "", false);
    const auto results = model.batchClassify({image(), cv::Mat()});
    ASSERT_EQ(2u, results.size());
    EXPECT_GE(results[0].classId, 0);
    EXPECT_EQ(-1, results[1].classId);
}

TEST(FixedBatch, BadOutputTypeIsReported) {
    Detector model(modelPath("io_det_b3_fp16.onnx"), "", false);
    expectBadOutput([&] { model.detect(image()); }, "float16[3, 6, 100]");
    expectBadOutput([&] { model.batchDetect({image(), image()}); }, "float16[3, 6, 100]");
}
