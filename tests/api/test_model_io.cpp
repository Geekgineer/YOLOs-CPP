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
void expectBadImagesRejected(Single single, Batch batch) {
    for (const int type : {CV_8UC1, CV_8UC4, CV_16UC3, CV_32FC3}) {
        const std::string actual = cv::typeToString(type);
        expectRejected([&] { single(image(type)); }, "CV_8UC3", actual);
        // The bad image is not the first one: every image must be checked.
        expectRejected([&] { batch({image(), image(type)}); }, "CV_8UC3", actual);
    }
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
                            [&](const std::vector<cv::Mat>& m) { model.batchClassify(m); });
    // An empty slot sends the batch down the per-image path; still checked.
    expectRejected([&] { model.batchClassify({cv::Mat(), image(CV_32FC3)}); },
                   "CV_8UC3", "CV_32FC3");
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
