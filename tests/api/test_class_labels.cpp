// Drawing when the class names are missing or fewer than the model's classes.
// Models come from make_synthetic_models.py and make_synthetic_yolov7_models.py.

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "yolos/tasks/detection.hpp"
#include "yolos/tasks/obb.hpp"
#include "yolos/tasks/segmentation.hpp"

#define XSTRING(x) STRINGIFY(x)
#define STRINGIFY(x) #x

namespace {

const std::string kModelDir = std::string(XSTRING(BASE_PATH_API)) + "models/";

cv::Mat blank() { return cv::Mat::zeros(128, 128, CV_8UC3); }

bool drawnOn(const cv::Mat& image) { return cv::countNonZero(image.reshape(1)) > 0; }

/// Names file with a single entry, so class 3 is past the end of the list.
std::string shortNamesFile() {
    const auto path = std::filesystem::temp_directory_path() / "yolos_short.names";
    std::ofstream(path) << "only\n";
    return path.string();
}

const std::string kMissingNames = "/nonexistent/classes.names";

const yolos::BoundingBox kBox(20, 40, 50, 50);

TEST(ClassLabels, DetectionIsDrawnWithoutUsableNames) {
    for (const std::string& names : {std::string(), kMissingNames, shortNamesFile()}) {
        yolos::det::YOLOv7Detector detector(kModelDir + "det_v7.onnx", names, false);
        const std::vector<yolos::det::Detection> detections{{kBox, 0.9f, 3}};

        cv::Mat boxed = blank();
        detector.drawDetections(boxed, detections);
        EXPECT_TRUE(drawnOn(boxed)) << "names: " << names;

        cv::Mat masked = blank();
        detector.drawDetectionsWithMask(masked, detections);
        EXPECT_TRUE(drawnOn(masked)) << "names: " << names;
    }
}

TEST(ClassLabels, SegmentationIsDrawnWithoutUsableNames) {
    for (const std::string& names : {kMissingNames, shortNamesFile()}) {
        yolos::seg::YOLOSegDetector detector(kModelDir + "seg_dynamic.onnx", names, false);
        yolos::seg::Segmentation result;
        result.box = kBox;
        result.conf = 0.9f;
        result.classId = 3;

        cv::Mat image = blank();
        detector.drawSegmentations(image, {result});
        EXPECT_TRUE(drawnOn(image)) << "names: " << names;

        result.mask = cv::Mat(128, 128, CV_8UC1, cv::Scalar(255));
        cv::Mat masksOnly = blank();
        detector.drawMasksOnly(masksOnly, {result});
        EXPECT_TRUE(drawnOn(masksOnly)) << "names: " << names;
    }
}

TEST(ClassLabels, OrientedBoxIsDrawnWithoutUsableNames) {
    for (const std::string& names : {kMissingNames, shortNamesFile()}) {
        yolos::obb::YOLOOBBDetector detector(kModelDir + "obb_dynamic.onnx", names, false);
        yolos::obb::OBBResult result;
        result.box.x = 60;
        result.box.y = 60;
        result.box.width = 40;
        result.box.height = 30;
        result.box.angle = 0.3f;
        result.conf = 0.9f;
        result.classId = 3;

        cv::Mat image = blank();
        detector.drawDetections(image, {result});
        EXPECT_TRUE(drawnOn(image)) << "names: " << names;
    }
}

TEST(ClassLabels, FallsBackToClassId) {
    const std::vector<std::string> names{"person"};
    EXPECT_EQ(yolos::drawing::classLabel(names, 0), "person");
    EXPECT_EQ(yolos::drawing::classLabel(names, 3), "class_3");
    EXPECT_EQ(yolos::drawing::classLabel({}, 0), "class_0");
}

}  // namespace
