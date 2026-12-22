/**
 * @file test_yolov7_confidence.cpp
 * @brief Confidence scoring of the YOLOv7-format decoder
 *
 * Runs against the synthetic models from make_synthetic_yolov7_models.py. A
 * white image of the model's size reproduces the values written there.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include "yolos/yolos.hpp"

#define STRING(x) #x
#define XSTRING(x) STRING(x)

namespace {

const std::string kModelDir = std::string(XSTRING(BASE_PATH_API)) + "models/";

const cv::Mat kWhite(64, 64, CV_8UC3, cv::Scalar(255, 255, 255));

/// Detections ordered left to right, then top to bottom
std::vector<yolos::det::Detection> sorted(std::vector<yolos::det::Detection> dets) {
    std::sort(dets.begin(), dets.end(), [](const auto& a, const auto& b) {
        return a.box.x != b.box.x ? a.box.x < b.box.x : a.box.y < b.box.y;
    });
    return dets;
}

class YOLOv7ConfidenceTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        ASSERT_TRUE(std::filesystem::exists(kModelDir + "det_v7.onnx"))
            << "Synthetic models missing from " << kModelDir
            << "\nRun: python3 tests/api/make_synthetic_yolov7_models.py tests/api/models";
    }

    yolos::det::YOLOv7Detector multi_{kModelDir + "det_v7.onnx", "", false};
};

TEST_F(YOLOv7ConfidenceTest, ReportsObjectnessTimesBestClassScore) {
    const auto dets = sorted(multi_.detect(kWhite, 0.25f, 0.45f));
    ASSERT_EQ(3u, dets.size());

    // Box at the left: objectness 0.9, best class 1 at 0.5
    EXPECT_EQ(1, dets[0].classId);
    EXPECT_NEAR(0.45f, dets[0].conf, 1e-4f);

    // Box at the right: objectness 0.8, best class 2 at 0.95
    EXPECT_EQ(2, dets[2].classId);
    EXPECT_NEAR(0.76f, dets[2].conf, 1e-4f);
}

TEST_F(YOLOv7ConfidenceTest, ThresholdAppliesToTheProduct) {
    // Every row has objectness >= 0.7; only two products exceed 0.6
    const auto dets = sorted(multi_.detect(kWhite, 0.6f, 0.45f));
    ASSERT_EQ(2u, dets.size());
    EXPECT_EQ(0, dets[0].classId);
    EXPECT_EQ(2, dets[1].classId);
}

TEST_F(YOLOv7ConfidenceTest, NmsKeepsTheHigherProductNotTheHigherObjectness) {
    const auto dets = multi_.detect(kWhite, 0.25f, 0.45f);
    std::vector<yolos::det::Detection> classZero;
    for (const auto& det : dets) {
        if (det.classId == 0) classZero.push_back(det);
    }

    ASSERT_EQ(1u, classZero.size());
    EXPECT_NEAR(0.63f, classZero[0].conf, 1e-4f);
    EXPECT_EQ(14, classZero[0].box.x);  // cx 22, not the cx 20 box
}

TEST_F(YOLOv7ConfidenceTest, SingleClassUsesObjectnessAlone) {
    // [1, 16, 6] would auto-detect as V10, so the version must be explicit
    yolos::det::YOLODetector detector(kModelDir + "det_v7_single.onnx", "", false,
                                      yolos::YOLOVersion::V7);

    const auto dets = detector.detect(kWhite, 0.7f, 0.45f);
    ASSERT_EQ(1u, dets.size());
    EXPECT_EQ(0, dets[0].classId);
    EXPECT_NEAR(0.9f, dets[0].conf, 1e-4f);
}

TEST_F(YOLOv7ConfidenceTest, BatchMatchesSingleImage) {
    // The model scales with the image mean, so each image scores differently
    const std::vector<cv::Mat> images = {
        kWhite,
        cv::Mat(64, 64, CV_8UC3, cv::Scalar(220, 220, 220)),
        cv::Mat(128, 96, CV_8UC3, cv::Scalar(250, 240, 230)),
    };
    ASSERT_TRUE(multi_.isDynamicBatchSize());

    const auto batched = multi_.batchDetect(images, 0.25f, 0.45f);
    ASSERT_EQ(images.size(), batched.size());

    for (size_t i = 0; i < images.size(); ++i) {
        const auto single = sorted(multi_.detect(images[i], 0.25f, 0.45f));
        const auto batch = sorted(batched[i]);
        ASSERT_FALSE(single.empty()) << "image " << i;
        ASSERT_EQ(single.size(), batch.size()) << "image " << i;
        for (size_t d = 0; d < single.size(); ++d) {
            EXPECT_EQ(single[d].classId, batch[d].classId) << "image " << i;
            EXPECT_NEAR(single[d].conf, batch[d].conf, 1e-4f) << "image " << i;
            EXPECT_EQ(single[d].box.x, batch[d].box.x) << "image " << i;
            EXPECT_EQ(single[d].box.y, batch[d].box.y) << "image " << i;
            EXPECT_EQ(single[d].box.width, batch[d].box.width) << "image " << i;
            EXPECT_EQ(single[d].box.height, batch[d].box.height) << "image " << i;
        }
    }
    // Anchor the batched path to the expected product, not just to detect()
    EXPECT_NEAR(0.45f, sorted(batched[0])[0].conf, 1e-4f);
}

} // namespace
