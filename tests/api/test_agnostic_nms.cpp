/**
 * @file test_agnostic_nms.cpp
 * @brief setAgnosticNMS in the YOLOv7 and YOLO-NAS decoders
 *
 * Runs against the synthetic models from
 * make_synthetic_agnostic_nms_models.py.
 */

#include <gtest/gtest.h>

#include <filesystem>
#include <string>

#include "yolos/yolos.hpp"

#define STRING(x) #x
#define XSTRING(x) STRING(x)

namespace {

const std::string kModelDir = std::string(XSTRING(BASE_PATH_API)) + "models/";

const cv::Mat kWhite(64, 64, CV_8UC3, cv::Scalar(255, 255, 255));

/// Two overlapping boxes of classes 0 (score 0.9) and 1 (score 0.8)
template <typename Detector>
void expectAgnosticSettingHonoured(const std::string& model) {
    ASSERT_TRUE(std::filesystem::exists(kModelDir + model))
        << "Synthetic models missing from " << kModelDir
        << "\nRun: python3 tests/api/make_synthetic_agnostic_nms_models.py tests/api/models";
    Detector detector(kModelDir + model, "", false);

    EXPECT_EQ(2u, detector.detect(kWhite, 0.25f, 0.45f).size()) << "default is class-aware";

    detector.setAgnosticNMS(true);
    const auto dets = detector.detect(kWhite, 0.25f, 0.45f);
    ASSERT_EQ(1u, dets.size());
    EXPECT_EQ(0, dets[0].classId);
    EXPECT_NEAR(0.9f, dets[0].conf, 1e-4f);
}

TEST(AgnosticNms, YOLOv7) {
    expectAgnosticSettingHonoured<yolos::det::YOLOv7Detector>("det_v7_overlap.onnx");
}

TEST(AgnosticNms, YOLONAS) {
    expectAgnosticSettingHonoured<yolos::det::YOLONASDetector>("det_nas_overlap.onnx");
}

}  // namespace
