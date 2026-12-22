/**
 * @file test_postprocessing.cpp
 * @brief Self-contained tests for semantic segmentation postprocessing, visualization, and API
 *
 * Needs no downloaded weights and no Python runtime at test time: exercises
 * nearest-neighbor letterbox unpadding, palette colorization/overlay, baked
 * uint8/int32 outputs, 4D float logits, batchSegment, in-memory loading,
 * metadata names parsing, and constructor validation against non-semantic models.
 */

#include <gtest/gtest.h>

#include <opencv2/opencv.hpp>

#include <cstdint>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include "yolos/core/drawing.hpp"
#include "yolos/core/preprocessing.hpp"
#include "yolos/core/utils.hpp"
#include "yolos/tasks/semantic.hpp"

#define STRING(x) #x
#define XSTRING(x) STRING(x)

namespace {

const std::string kSemanticModelDir = std::string(XSTRING(BASE_PATH_SEMANTIC)) + "models/";

std::string semanticModelPath(const std::string& name) { return kSemanticModelDir + name; }

cv::Mat uint8StripesMap(int rows, int cols) {
    cv::Mat m(rows, cols, CV_8UC1);
    const int band = std::max(1, cols / 5);
    for (int y = 0; y < rows; ++y) {
        uchar* row = m.ptr<uchar>(y);
        for (int x = 0; x < cols; ++x) {
            row[x] = static_cast<uchar>(std::min(4, x / band));
        }
    }
    return m;
}

cv::Mat int32IndexMap(int rows, int cols) {
    cv::Mat m(rows, cols, CV_32SC1);
    for (int y = 0; y < rows; ++y) {
        int32_t* row = m.ptr<int32_t>(y);
        for (int x = 0; x < cols; ++x) {
            row[x] = (x < cols / 2) ? 0 : 300;
        }
    }
    return m;
}

} // namespace

// ============================================================================
// cropLetterboxAndResize (discrete class maps with INTER_NEAREST)
// ============================================================================

TEST(SemanticCropLetterboxAndResize, PreservesExactUint8ClassIds) {
    // 640x640 letterbox holding a 640x480 landscape image -> vertical padding [80, 560)
    const cv::Mat src = uint8StripesMap(640, 640);
    cv::Mat out;
    yolos::preprocessing::cropLetterboxAndResize(src, out, cv::Size(640, 480), cv::INTER_NEAREST);

    ASSERT_EQ(480, out.rows);
    ASSERT_EQ(640, out.cols);
    ASSERT_EQ(CV_8UC1, out.type());

    // Every value must be an exact class ID from {0,1,2,3,4} with zero interpolation smearing
    for (int y = 0; y < out.rows; ++y) {
        const uchar* row = out.ptr<uchar>(y);
        for (int x = 0; x < out.cols; ++x) {
            EXPECT_LE(row[x], 4);
        }
    }
    EXPECT_EQ(0, out.at<uchar>(100, 10));
    EXPECT_EQ(4, out.at<uchar>(100, 620));
}

TEST(SemanticCropLetterboxAndResize, PreservesInt32ClassIdsAbove255) {
    const cv::Mat src = int32IndexMap(320, 320);
    cv::Mat out;
    yolos::preprocessing::cropLetterboxAndResize(src, out, cv::Size(640, 480), cv::INTER_NEAREST);

    ASSERT_EQ(480, out.rows);
    ASSERT_EQ(640, out.cols);
    ASSERT_EQ(CV_32SC1, out.type());
    EXPECT_EQ(0, out.at<int32_t>(240, 50));
    EXPECT_EQ(300, out.at<int32_t>(240, 590));
}

TEST(SemanticCropLetterboxAndResize, CropsHorizontalPaddingForPortrait) {
    // 300x900 portrait in 320x320 letterbox: crops center columns [106, 213)
    const cv::Mat src = uint8StripesMap(320, 320);  // bands of 64px: [0..63]=0, [64..127]=1, [128..191]=2, [192..255]=3
    cv::Mat out;
    yolos::preprocessing::cropLetterboxAndResize(src, out, cv::Size(300, 900), cv::INTER_NEAREST);

    ASSERT_EQ(900, out.rows);
    ASSERT_EQ(300, out.cols);
    // Columns 0..105 (class 0) and 213..319 (part of class 3, all of class 4) were letterbox padding
    EXPECT_EQ(1, out.at<uchar>(450, 0));
    EXPECT_EQ(3, out.at<uchar>(450, 299));
}

// ============================================================================
// colorizeSemanticMask & drawSemanticMask
// ============================================================================

TEST(SemanticDrawing, ColorizeMapsClassesAndIgnoreIndex) {
    cv::Mat classMap = (cv::Mat_<uchar>(2, 2) << 0, 1, 255, 2);
    const std::vector<cv::Scalar> colors = {
        cv::Scalar(10, 20, 30),
        cv::Scalar(40, 50, 60),
        cv::Scalar(70, 80, 90),
    };

    const cv::Mat colored = yolos::drawing::colorizeSemanticMask(classMap, colors, 255);
    ASSERT_EQ(CV_8UC3, colored.type());
    EXPECT_EQ(cv::Vec3b(10, 20, 30), colored.at<cv::Vec3b>(0, 0));
    EXPECT_EQ(cv::Vec3b(40, 50, 60), colored.at<cv::Vec3b>(0, 1));
    EXPECT_EQ(cv::Vec3b(0, 0, 0), colored.at<cv::Vec3b>(1, 0));  // ignoreIndex -> black
    EXPECT_EQ(cv::Vec3b(70, 80, 90), colored.at<cv::Vec3b>(1, 1));
}

TEST(SemanticDrawing, ColorizeSupportsInt32IdsAbove255) {
    cv::Mat classMap = (cv::Mat_<int32_t>(1, 3) << 0, 300, -1);
    const std::vector<cv::Scalar> colors = {
        cv::Scalar(1, 2, 3),
        cv::Scalar(4, 5, 6),
    };

    const cv::Mat colored = yolos::drawing::colorizeSemanticMask(classMap, colors, 255);
    EXPECT_EQ(cv::Vec3b(1, 2, 3), colored.at<cv::Vec3b>(0, 0));
    EXPECT_EQ(cv::Vec3b(1, 2, 3), colored.at<cv::Vec3b>(0, 1));  // 300 % 2 == 0
    EXPECT_EQ(cv::Vec3b(0, 0, 0), colored.at<cv::Vec3b>(0, 2));  // negative -> black
}

TEST(SemanticDrawing, DrawLeavesIgnoredPixelsUntouchedAndResizesNearest) {
    cv::Mat image(4, 4, CV_8UC3, cv::Scalar(100, 100, 100));
    cv::Mat classMap = (cv::Mat_<uchar>(2, 2) << 0, 255, 255, 0);
    const std::vector<cv::Scalar> colors = {cv::Scalar(0, 200, 0)};

    yolos::drawing::drawSemanticMask(image, classMap, colors, 0.5f, 255);

    // Top-left quadrant is class 0 -> blended toward (0, 200, 0)
    EXPECT_EQ(cv::Vec3b(50, 150, 50), image.at<cv::Vec3b>(0, 0));
    // Top-right quadrant is ignoreIndex 255 -> untouched
    EXPECT_EQ(cv::Vec3b(100, 100, 100), image.at<cv::Vec3b>(0, 3));
    EXPECT_EQ(cv::Vec3b(100, 100, 100), image.at<cv::Vec3b>(3, 0));
    EXPECT_EQ(cv::Vec3b(50, 150, 50), image.at<cv::Vec3b>(3, 3));
}

TEST(SemanticDrawing, DefaultIgnoreIndexDrawsClass255) {
    cv::Mat image(2, 2, CV_8UC3, cv::Scalar(100, 100, 100));
    cv::Mat classMap = (cv::Mat_<uchar>(2, 2) << 0, 255, 255, 0);
    std::vector<cv::Scalar> colors(256, cv::Scalar(0, 0, 0));
    colors[0] = cv::Scalar(0, 200, 0);
    colors[255] = cv::Scalar(200, 0, 0);

    const cv::Mat colored = yolos::drawing::colorizeSemanticMask(classMap, colors);
    EXPECT_EQ(cv::Vec3b(200, 0, 0), colored.at<cv::Vec3b>(0, 1));
    EXPECT_EQ(cv::Vec3b(200, 0, 0), colored.at<cv::Vec3b>(1, 0));

    yolos::drawing::drawSemanticMask(image, classMap, colors, 0.5f);
    EXPECT_EQ(cv::Vec3b(150, 50, 50), image.at<cv::Vec3b>(0, 1));
    EXPECT_EQ(cv::Vec3b(150, 50, 50), image.at<cv::Vec3b>(1, 0));
}

TEST(SemanticDrawing, EmptyMaskIsNoOp) {
    cv::Mat image(8, 8, CV_8UC3, cv::Scalar(12, 34, 56));
    const cv::Mat before = image.clone();

    yolos::drawing::drawSemanticMask(image, cv::Mat(), {});
    EXPECT_EQ(0, cv::countNonZero(cv::Mat(before != image).reshape(1)));
}

// ============================================================================
// YOLOSemanticSegmenter (synthetic ONNX models)
// ============================================================================

class SyntheticSemanticTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        ASSERT_TRUE(std::filesystem::exists(semanticModelPath("semantic_uint8_synthetic.onnx")))
            << "Synthetic models missing from " << kSemanticModelDir
            << "\nRun: python3 tests/semantic/make_synthetic_models.py tests/semantic/models";
    }
};

TEST_F(SyntheticSemanticTest, BakedUint8ReadsMetadataAndReturnsExactClassBands) {
    yolos::sem::YOLOSemanticSegmenter seg(semanticModelPath("semantic_uint8_synthetic.onnx"), "", false);

    const std::vector<std::string> expectedNames = {"road", "sidewalk", "building", "sky", "car"};
    EXPECT_EQ(expectedNames, seg.getClassNames());

    // Landscape 640x480: all 5 vertical bands survive untouched
    const cv::Mat landscape(480, 640, CV_8UC3, cv::Scalar(50, 100, 150));
    const cv::Mat mask = seg.segment(landscape);
    ASSERT_FALSE(mask.empty());
    EXPECT_EQ(480, mask.rows);
    EXPECT_EQ(640, mask.cols);
    EXPECT_EQ(CV_8UC1, mask.type());

    EXPECT_EQ(0, mask.at<uchar>(240, 10));
    EXPECT_EQ(1, mask.at<uchar>(240, 180));
    EXPECT_EQ(2, mask.at<uchar>(240, 320));
    EXPECT_EQ(3, mask.at<uchar>(240, 460));
    EXPECT_EQ(4, mask.at<uchar>(240, 620));

    // Portrait 300x900: horizontal letterbox trims outer bands [0] and [4]
    const cv::Mat portrait(900, 300, CV_8UC3, cv::Scalar(50, 100, 150));
    const cv::Mat pMask = seg.segment(portrait);
    ASSERT_EQ(900, pMask.rows);
    ASSERT_EQ(300, pMask.cols);
    EXPECT_EQ(1, pMask.at<uchar>(450, 0));
    EXPECT_EQ(3, pMask.at<uchar>(450, 299));
}

TEST_F(SyntheticSemanticTest, InMemoryConstructorMatchesDiskConstructor) {
    const std::vector<uint8_t> bytes =
        yolos::utils::readFileBytes(semanticModelPath("semantic_uint8_synthetic.onnx"));
    ASSERT_FALSE(bytes.empty());

    yolos::sem::YOLOSemanticSegmenter fromDisk(
        semanticModelPath("semantic_uint8_synthetic.onnx"), "", false);
    yolos::sem::YOLOSemanticSegmenter fromMem(bytes.data(), bytes.size(), {}, false);

    EXPECT_EQ(fromDisk.getClassNames(), fromMem.getClassNames());

    const cv::Mat image(480, 640, CV_8UC3, cv::Scalar(20, 40, 60));
    const cv::Mat a = fromDisk.segment(image);
    const cv::Mat b = fromMem.segment(image);

    cv::Mat diff;
    cv::absdiff(a, b, diff);
    EXPECT_EQ(0, cv::countNonZero(diff));
}

TEST_F(SyntheticSemanticTest, BakedInt32PreservesClassIdsAbove255) {
    yolos::sem::YOLOSemanticSegmenter seg(semanticModelPath("semantic_int32_synthetic.onnx"), "", false);

    const cv::Mat image(320, 320, CV_8UC3, cv::Scalar(10, 20, 30));
    const cv::Mat mask = seg.segment(image);

    ASSERT_EQ(CV_32SC1, mask.type());
    EXPECT_EQ(0, mask.at<int32_t>(160, 50));
    EXPECT_EQ(300, mask.at<int32_t>(160, 160));
    EXPECT_EQ(512, mask.at<int32_t>(160, 280));
}

TEST_F(SyntheticSemanticTest, FloatLogits4DOneEighthScaleArgmax) {
    yolos::sem::YOLOSemanticSegmenter seg(semanticModelPath("semantic_logits_synthetic.onnx"), "", false);

    const cv::Mat image(480, 640, CV_8UC3, cv::Scalar(0, 0, 0));
    const cv::Mat mask = seg.segment(image);

    ASSERT_EQ(480, mask.rows);
    ASSERT_EQ(640, mask.cols);
    ASSERT_EQ(CV_8UC1, mask.type());

    // Sample well inside each quadrant (away from center bilinear transition)
    EXPECT_EQ(0, mask.at<uchar>(60, 80));
    EXPECT_EQ(1, mask.at<uchar>(60, 560));
    EXPECT_EQ(2, mask.at<uchar>(420, 80));
    EXPECT_EQ(3, mask.at<uchar>(420, 560));
}

TEST_F(SyntheticSemanticTest, BinaryFloatLogitsUsesGreaterThanZero) {
    yolos::sem::YOLOSemanticSegmenter seg(semanticModelPath("semantic_binary_logits.onnx"), "", false);

    const cv::Mat image(320, 320, CV_8UC3, cv::Scalar(0, 0, 0));
    const cv::Mat mask = seg.segment(image);

    ASSERT_EQ(CV_8UC1, mask.type());
    EXPECT_EQ(0, mask.at<uchar>(160, 40));
    EXPECT_EQ(1, mask.at<uchar>(160, 280));
}

TEST_F(SyntheticSemanticTest, BatchSegmentMatchesPerImageAndFallsBackOnFixedBatch) {
    const cv::Mat img0(480, 640, CV_8UC3, cv::Scalar(25, 25, 25));   // mean ~0.098 -> +1
    const cv::Mat img1(300, 400, CV_8UC3, cv::Scalar(128, 128, 128)); // mean ~0.502 -> +5

    // Dynamic batch model (exercises packed batchSegment + sliceOutputBatch for uint8)
    yolos::sem::YOLOSemanticSegmenter dynSeg(
        semanticModelPath("semantic_uint8_dynamic_batch.onnx"), "", false);
    ASSERT_TRUE(dynSeg.isDynamicBatchSize());

    const cv::Mat ref0 = dynSeg.segment(img0);
    const cv::Mat ref1 = dynSeg.segment(img1);
    const std::vector<cv::Mat> batched = dynSeg.batchSegment({img0, img1});
    ASSERT_EQ(2u, batched.size());

    cv::Mat diff0, diff1;
    cv::absdiff(ref0, batched[0], diff0);
    cv::absdiff(ref1, batched[1], diff1);
    EXPECT_EQ(0, cv::countNonZero(diff0));
    EXPECT_EQ(0, cv::countNonZero(diff1));

    // Confirm batch items actually got distinct per-image offsets (not aliased to item 0)
    EXPECT_NE(batched[0].at<uchar>(240, 10), batched[1].at<uchar>(150, 10));

    // Fixed batch=1 model (exercises automatic fallback to per-image segment())
    yolos::sem::YOLOSemanticSegmenter fixedSeg(
        semanticModelPath("semantic_uint8_synthetic.onnx"), "", false);
    EXPECT_FALSE(fixedSeg.isDynamicBatchSize());
    const std::vector<cv::Mat> fallback = fixedSeg.batchSegment({img0, img1});
    ASSERT_EQ(2u, fallback.size());
    EXPECT_EQ(img0.size(), fallback[0].size());
    EXPECT_EQ(img1.size(), fallback[1].size());
}

TEST_F(SyntheticSemanticTest, EmptyImageReturnsEmpty) {
    yolos::sem::YOLOSemanticSegmenter seg(semanticModelPath("semantic_uint8_synthetic.onnx"), "", false);
    EXPECT_TRUE(seg.segment(cv::Mat()).empty());
    EXPECT_TRUE(seg.batchSegment({}).empty());
}

TEST_F(SyntheticSemanticTest, RejectsNonSemanticModels) {
    EXPECT_THROW(
        yolos::sem::YOLOSemanticSegmenter(semanticModelPath("not_semantic_det.onnx"), "", false),
        std::runtime_error);
    EXPECT_THROW(
        yolos::sem::YOLOSemanticSegmenter(semanticModelPath("not_semantic_instseg.onnx"), "", false),
        std::runtime_error);
    EXPECT_THROW(
        yolos::sem::YOLOSemanticSegmenter(semanticModelPath("not_semantic_depth.onnx"), "", false),
        std::runtime_error);
}

TEST_F(SyntheticSemanticTest, FactoryAndOverlayWork) {
    auto seg = yolos::sem::createSemanticSegmenter(
        semanticModelPath("semantic_uint8_synthetic.onnx"), "", false);
    ASSERT_NE(nullptr, seg);

    cv::Mat image(480, 640, CV_8UC3, cv::Scalar(50, 100, 150));
    const cv::Mat classMap = seg->segment(image);
    ASSERT_FALSE(classMap.empty());

    const cv::Mat before = image.clone();
    seg->drawSemantic(image, classMap, 0.5f);
    cv::Mat diff;
    cv::absdiff(before, image, diff);
    EXPECT_GT(cv::sum(diff)[0] + cv::sum(diff)[1] + cv::sum(diff)[2], 0.0);
}
