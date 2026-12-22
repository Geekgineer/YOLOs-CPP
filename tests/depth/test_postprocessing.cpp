/**
 * @file test_postprocessing.cpp
 * @brief Self-contained tests for depth postprocessing and visualization
 *
 * These need no Python: they pin the align_corners resize and stretch
 * preprocessing of depth estimation, the letterbox crop geometry
 * (ops.scale_masks) and the depth colorizer (plotting.colorize_depth).
 * SyntheticDepthTest uses the small models from make_synthetic_models.py.
 */

#include <gtest/gtest.h>

#include <opencv2/opencv.hpp>

#include <cmath>

#include "yolos/core/preprocessing.hpp"

namespace {

/// @brief Dense map with a horizontal ramp, so a crop is detectable by value
cv::Mat rampMap(int rows, int cols) {
    cv::Mat m(rows, cols, CV_32FC1);
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            m.at<float>(y, x) = static_cast<float>(x) + 1000.0f * static_cast<float>(y);
        }
    }
    return m;
}

} // namespace

// ----------------------------------------------------------------------------
// resizeBilinearAlignCorners
// ----------------------------------------------------------------------------

namespace {

cv::Mat alignCorners(const cv::Mat& src, int width, int height) {
    cv::Mat out;
    yolos::preprocessing::resizeBilinearAlignCorners(src, out, cv::Size(width, height));
    return out;
}

void expectValues(const cv::Mat& got, const std::vector<float>& expected) {
    ASSERT_EQ(expected.size(), got.total());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(expected[i], got.ptr<float>()[i], 1e-5) << "index " << i;
    }
}

}  // namespace

TEST(ResizeAlignCorners, MidpointsAreAveragesAndCornersAreKept) {
    const cv::Mat src = (cv::Mat_<float>(2, 2) << 1, 3, 5, 11);
    const cv::Mat out = alignCorners(src, 3, 3);
    ASSERT_EQ(cv::Size(3, 3), out.size());
    expectValues(out, {1, 2, 3,
                       3, 5, 7,
                       5, 8, 11});
}

TEST(ResizeAlignCorners, NonSquareUpscaleUsesEndToEndSteps) {
    // Source step is (3-1)/(5-1) = 0.5 across and (2-1)/(4-1) = 1/3 down.
    const cv::Mat src = (cv::Mat_<float>(2, 3) << 0, 6, 0,
                                                  3, 9, 30);
    expectValues(alignCorners(src, 5, 4), {0, 3, 6, 3, 0,
                                           1, 4, 7, 8.5f, 10,
                                           2, 5, 8, 14, 20,
                                           3, 6, 9, 19.5f, 30});
}

TEST(ResizeAlignCorners, DownscaleSamplesBothEnds) {
    // Step (4-1)/(3-1) = 1.5: samples at 0, 1.5, 3.
    const cv::Mat src = (cv::Mat_<float>(1, 4) << 2, 4, 10, 20);
    expectValues(alignCorners(src, 3, 1), {2, 7, 20});
}

TEST(ResizeAlignCorners, SizeOneDimensions) {
    // One source sample is repeated; one destination sample takes the first
    // (PyTorch uses scale 0 when the output size is 1).
    expectValues(alignCorners((cv::Mat_<float>(1, 1) << 7), 3, 2), {7, 7, 7, 7, 7, 7});
    expectValues(alignCorners((cv::Mat_<float>(2, 1) << 1, 5), 2, 3), {1, 1, 3, 3, 5, 5});
    expectValues(alignCorners((cv::Mat_<float>(2, 2) << 4, 8, 6, 9), 1, 1), {4});
}

TEST(ResizeAlignCorners, IdenticalSizeReturnsIndependentCopy) {
    const cv::Mat src = rampMap(8, 8);
    cv::Mat out = alignCorners(src, 8, 8);
    EXPECT_EQ(0.0, cv::norm(src, out, cv::NORM_INF));
    EXPECT_NE(src.data, out.data);
}

// ============================================================================
// cropLetterboxAndResize
// ============================================================================

TEST(CropLetterboxAndResize, ReturnsRequestedSize) {
    // 640x640 letterbox holding a 640x480 image: gain = 1.0, padH = 80, padW = 0
    cv::Mat out;
    yolos::preprocessing::cropLetterboxAndResize(rampMap(640, 640), out, cv::Size(640, 480));

    EXPECT_EQ(480, out.rows);
    EXPECT_EQ(640, out.cols);
    EXPECT_EQ(CV_32FC1, out.type());
}

TEST(CropLetterboxAndResize, CropsVerticalPaddingForLandscapeSource) {
    // gain = min(640/480, 640/640) = 1.0; round(480*1.0)=480 -> padH = (640-480)/2 = 80
    // top = nearbyint(79.9) = 80, bottom = 640 - nearbyint(80.1) = 640 - 80 = 560
    // The crop is exactly rows [80, 560), which is 480 rows -> no rescale in y.
    cv::Mat out;
    yolos::preprocessing::cropLetterboxAndResize(rampMap(640, 640), out, cv::Size(640, 480));

    // Row 0 of the output must come from row 80 of the input (value 1000*80 + x)
    EXPECT_NEAR(80000.0f, out.at<float>(0, 0), 1e-3f);
    EXPECT_NEAR(80000.0f + 100.0f, out.at<float>(0, 100), 1e-3f);
}

TEST(CropLetterboxAndResize, CropsHorizontalPaddingForPortraitSource) {
    // 480x640 original in a 640x640 letterbox: gain = 1.0, padW = 80, padH = 0
    cv::Mat out;
    yolos::preprocessing::cropLetterboxAndResize(rampMap(640, 640), out, cv::Size(480, 640));

    EXPECT_EQ(640, out.rows);
    EXPECT_EQ(480, out.cols);
    // Column 0 of the output must come from column 80 of the input
    EXPECT_NEAR(80.0f, out.at<float>(0, 0), 1e-3f);
}

TEST(CropLetterboxAndResize, IdenticalSizeReturnsIndependentCopy) {
    const cv::Mat src = rampMap(64, 64);

    cv::Mat out;
    yolos::preprocessing::cropLetterboxAndResize(src, out, cv::Size(64, 64));

    cv::Mat diff;
    cv::absdiff(src, out, diff);
    EXPECT_EQ(0, cv::countNonZero(diff));
    EXPECT_NE(src.data, out.data) << "must not alias the source";
}

TEST(CropLetterboxAndResize, UpscalesReducedResolutionMap) {
    // A map emitted at a quarter of the input resolution still rescales correctly,
    // because gain and padding come from the map's own dimensions.
    cv::Mat out;
    yolos::preprocessing::cropLetterboxAndResize(rampMap(160, 160), out, cv::Size(640, 480));

    EXPECT_EQ(480, out.rows);
    EXPECT_EQ(640, out.cols);
    // Pins that gain/padding came from the map's own 160x160 dims: crop is rows
    // [20, 140), so output row 0 must come from map row 20 (ramp value 1000*20).
    EXPECT_NEAR(20000.0f, out.at<float>(0, 0), 1.0f);
}

TEST(CropLetterboxAndResize, RoundsHalfToEvenWhenScalingTheTargetSize) {
    // 320x320 map, 640x241 target: gain = 0.5 so dstH * gain is exactly 120.5.
    // Python round() gives 120 (half-to-even), so padH = 100 and the crop is rows
    // [100, 220) -> 120 rows. Half-away-from-zero rounding would give 121 rows and
    // shift every value in the rescaled map.
    cv::Mat out;
    yolos::preprocessing::cropLetterboxAndResize(rampMap(320, 320), out, cv::Size(640, 241));

    ASSERT_EQ(241, out.rows);
    ASSERT_EQ(640, out.cols);

    // Row 0 must come from map row 100 (value 1000*100), not row 99.
    // cv::resize maps output row 0 to a source row < 0.5, which clamps to source row 0.
    EXPECT_NEAR(100000.0f, out.at<float>(0, 0), 1.0f);
}

TEST(CropLetterboxAndResize, DegenerateGeometryDoesNotThrowOrEmpty) {
    // A 1x1 map is pathological; the helper must clamp rather than build an invalid ROI.
    cv::Mat out;
    ASSERT_NO_THROW(
        yolos::preprocessing::cropLetterboxAndResize(rampMap(1, 1), out, cv::Size(32, 32)));
    EXPECT_FALSE(out.empty());
    EXPECT_EQ(32, out.rows);
    EXPECT_EQ(32, out.cols);
}

#include "yolos/core/drawing.hpp"

namespace {

/// @brief Depth map ramping 1..10 m left to right, with one invalid column
cv::Mat depthRamp(int rows = 16, int cols = 32) {
    cv::Mat d(rows, cols, CV_32FC1);
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            d.at<float>(y, x) = 1.0f + 9.0f * static_cast<float>(x) / (cols - 1);
        }
    }
    d.col(0).setTo(0.0f);  // invalid pixels
    return d;
}

} // namespace

// ============================================================================
// colorizeDepth
// ============================================================================

TEST(ColorizeDepth, ReturnsBgrImageAtInputSize) {
    const cv::Mat colored = yolos::drawing::colorizeDepth(depthRamp());

    EXPECT_EQ(16, colored.rows);
    EXPECT_EQ(32, colored.cols);
    EXPECT_EQ(CV_8UC3, colored.type());
}

TEST(ColorizeDepth, NonPositivePixelsAreBlack) {
    const cv::Mat colored = yolos::drawing::colorizeDepth(depthRamp());

    for (int y = 0; y < colored.rows; ++y) {
        EXPECT_EQ(cv::Vec3b(0, 0, 0), colored.at<cv::Vec3b>(y, 0))
            << "invalid pixel at row " << y << " must be black";
    }
}

TEST(ColorizeDepth, ValidPixelsAreNotAllBlack) {
    const cv::Mat colored = yolos::drawing::colorizeDepth(depthRamp());

    int nonBlack = 0;
    for (int y = 0; y < colored.rows; ++y) {
        for (int x = 1; x < colored.cols; ++x) {
            if (colored.at<cv::Vec3b>(y, x) != cv::Vec3b(0, 0, 0)) ++nonBlack;
        }
    }
    EXPECT_GT(nonBlack, 0);
}

TEST(ColorizeDepth, ConstantDepthProducesUniformColour) {
    // vmax == vmin is guarded with a 1e-6 bump, exactly as Ultralytics does. The guard
    // itself is not directly observable (the [0,1] clamp launders the 0/0 NaN to 0), so
    // what this pins is the observable consequence: a constant-depth map must colorize
    // to a single uniform colour. A NaN leaking through per-pixel would break that.
    cv::Mat flat(8, 8, CV_32FC1, cv::Scalar(3.0f));

    cv::Mat colored;
    ASSERT_NO_THROW(colored = yolos::drawing::colorizeDepth(flat));
    ASSERT_EQ(CV_8UC3, colored.type());

    const cv::Vec3b first = colored.at<cv::Vec3b>(0, 0);
    for (int y = 0; y < colored.rows; ++y) {
        for (int x = 0; x < colored.cols; ++x) {
            ASSERT_EQ(first, colored.at<cv::Vec3b>(y, x))
                << "non-uniform colour at (" << y << "," << x << ") for constant depth";
        }
    }
}

TEST(ColorizeDepth, AllInvalidDepthIsAllBlack) {
    cv::Mat zeros(8, 8, CV_32FC1, cv::Scalar(0.0f));

    cv::Mat colored;
    ASSERT_NO_THROW(colored = yolos::drawing::colorizeDepth(zeros));
    EXPECT_EQ(0, cv::countNonZero(colored.reshape(1)));
}

TEST(ColorizeDepth, ExplicitRangeIsHonoured) {
    using yolos::drawing::DepthColormap;
    using yolos::drawing::DepthNorm;
    const cv::Mat d = depthRamp();

    // Two different explicit ranges must colorize the same map differently. If vmin/vmax
    // were ignored and the percentiles recomputed, both calls would return the same image.
    const cv::Mat narrow = yolos::drawing::colorizeDepth(
        d, DepthColormap::Jet, DepthNorm::Disparity, 0.10f, 0.20f);
    const cv::Mat wide = yolos::drawing::colorizeDepth(
        d, DepthColormap::Jet, DepthNorm::Disparity, 0.10f, 1.00f);

    cv::Mat diff;
    cv::absdiff(narrow, wide, diff);
    EXPECT_GT(cv::sum(diff)[0] + cv::sum(diff)[1] + cv::sum(diff)[2], 0.0)
        << "vmin/vmax appear to be ignored";

    // And a narrow explicit range must differ from the derived (percentile) range.
    const cv::Mat derived = yolos::drawing::colorizeDepth(d);
    cv::absdiff(narrow, derived, diff);
    EXPECT_GT(cv::sum(diff)[0] + cv::sum(diff)[1] + cv::sum(diff)[2], 0.0)
        << "explicit range produced the same result as the derived range";

    // Secondary property, and the reason the parameters exist: with a pinned range, a
    // far outlier in one frame cannot shift the colours of the rest of the image.
    cv::Mat outlier = d.clone();
    outlier.at<float>(0, 5) = 500.0f;
    const cv::Mat pinned = yolos::drawing::colorizeDepth(
        outlier, DepthColormap::Jet, DepthNorm::Disparity, 0.10f, 1.00f);
    EXPECT_EQ(wide.at<cv::Vec3b>(8, 20), pinned.at<cv::Vec3b>(8, 20));
}

TEST(ColorizeDepth, MetricModeDiffersFromDisparityMode) {
    const cv::Mat disp = yolos::drawing::colorizeDepth(
        depthRamp(), yolos::drawing::DepthColormap::Jet, yolos::drawing::DepthNorm::Disparity);
    const cv::Mat metric = yolos::drawing::colorizeDepth(
        depthRamp(), yolos::drawing::DepthColormap::Jet, yolos::drawing::DepthNorm::Metric);

    cv::Mat diff;
    cv::absdiff(disp, metric, diff);
    EXPECT_GT(cv::sum(diff)[0] + cv::sum(diff)[1] + cv::sum(diff)[2], 0.0);
}

// ============================================================================
// drawDepthMap
// ============================================================================

TEST(DrawDepthMap, BlendsInPlaceKeepingSizeAndType) {
    cv::Mat image(16, 32, CV_8UC3, cv::Scalar(10, 20, 30));
    const cv::Mat before = image.clone();

    yolos::drawing::drawDepthMap(image, depthRamp());

    EXPECT_EQ(16, image.rows);
    EXPECT_EQ(32, image.cols);
    EXPECT_EQ(CV_8UC3, image.type());

    cv::Mat diff;
    cv::absdiff(before, image, diff);
    EXPECT_GT(cv::sum(diff)[0] + cv::sum(diff)[1] + cv::sum(diff)[2], 0.0)
        << "overlay must change the image";
}

TEST(DrawDepthMap, ResizesDepthToImageWhenSizesDiffer) {
    cv::Mat image(32, 64, CV_8UC3, cv::Scalar(10, 20, 30));

    ASSERT_NO_THROW(yolos::drawing::drawDepthMap(image, depthRamp(16, 32)));
    EXPECT_EQ(32, image.rows);
    EXPECT_EQ(64, image.cols);
}

TEST(DrawDepthMap, EmptyDepthLeavesImageUnchanged) {
    cv::Mat image(16, 32, CV_8UC3, cv::Scalar(10, 20, 30));
    const cv::Mat before = image.clone();

    yolos::drawing::drawDepthMap(image, cv::Mat());

    cv::Mat diff;
    cv::absdiff(before, image, diff);
    EXPECT_EQ(0, cv::countNonZero(diff.reshape(1)));
}

#include <filesystem>
#include <string>

#include "yolos/tasks/depth.hpp"

#define STRING(x) #x
#define XSTRING(x) STRING(x)

namespace {

const std::string kDepthModelDir = std::string(XSTRING(BASE_PATH_DEPTH)) + "models/";

std::string depthModelPath(const std::string& name) { return kDepthModelDir + name; }

} // namespace

// ============================================================================
// YOLODepthEstimator
// ============================================================================

class SyntheticDepthTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        ASSERT_TRUE(std::filesystem::exists(depthModelPath("depth_synthetic.onnx")))
            << "Synthetic models missing from " << kDepthModelDir
            << "\nRun: python3 tests/depth/make_synthetic_models.py tests/depth/models";
    }
};

TEST_F(SyntheticDepthTest, EstimateReturnsMetricDepthAtOriginalSize) {
    yolos::depth::YOLODepthEstimator estimator(depthModelPath("depth_synthetic.onnx"), false);

    const cv::Mat image(480, 640, CV_8UC3, cv::Scalar(50, 100, 150));
    const cv::Mat depth = estimator.estimate(image);

    ASSERT_FALSE(depth.empty());
    EXPECT_EQ(480, depth.rows);
    EXPECT_EQ(640, depth.cols);
    EXPECT_EQ(CV_32FC1, depth.type());
}

TEST_F(SyntheticDepthTest, EstimatePassesMetresThroughUnscaled) {
    // The synthetic model emits a 1..10 m ramp. Resizing back to the image size
    // must not change the value range, so a stray /255 or exp() shows up.
    yolos::depth::YOLODepthEstimator estimator(depthModelPath("depth_synthetic.onnx"), false);

    const cv::Mat image(480, 640, CV_8UC3, cv::Scalar(50, 100, 150));
    const cv::Mat depth = estimator.estimate(image);

    double lo = 0.0;
    double hi = 0.0;
    cv::minMaxLoc(depth, &lo, &hi);
    EXPECT_NEAR(1.0, lo, 0.05);
    EXPECT_NEAR(10.0, hi, 0.05);
}

TEST_F(SyntheticDepthTest, EstimateIncreasesLeftToRight) {
    yolos::depth::YOLODepthEstimator estimator(depthModelPath("depth_synthetic.onnx"), false);

    const cv::Mat image(480, 640, CV_8UC3, cv::Scalar(50, 100, 150));
    const cv::Mat depth = estimator.estimate(image);

    EXPECT_LT(depth.at<float>(240, 10), depth.at<float>(240, 320));
    EXPECT_LT(depth.at<float>(240, 320), depth.at<float>(240, 630));
}

TEST_F(SyntheticDepthTest, EstimateHandlesPortraitAndSquareImages) {
    yolos::depth::YOLODepthEstimator estimator(depthModelPath("depth_synthetic.onnx"), false);

    // The synthetic ramp runs 1..10 m across the width of the 320x320 model output.
    // The input is stretched, so there is no padding to crop: every aspect ratio
    // keeps the full range, and align_corners=True keeps both end values exactly.
    const cv::Size sizes[] = {cv::Size(300, 900), cv::Size(500, 500), cv::Size(1280, 720)};

    for (const cv::Size& size : sizes) {
        const cv::Mat image(size, CV_8UC3, cv::Scalar(50, 100, 150));
        const cv::Mat depth = estimator.estimate(image);

        ASSERT_FALSE(depth.empty()) << size.width << "x" << size.height;
        EXPECT_EQ(size.height, depth.rows);
        EXPECT_EQ(size.width, depth.cols);

        double lo = 0.0;
        double hi = 0.0;
        cv::minMaxLoc(depth, &lo, &hi);
        EXPECT_NEAR(1.0, lo, 1e-5) << size.width << "x" << size.height;
        EXPECT_NEAR(10.0, hi, 1e-5) << size.width << "x" << size.height;
    }
}

TEST_F(SyntheticDepthTest, EstimateResizesOutputWithAlignedCorners) {
    yolos::depth::YOLODepthEstimator estimator(depthModelPath("depth_synthetic.onnx"), false);

    const cv::Mat image(480, 640, CV_8UC3, cv::Scalar(50, 100, 150));
    const cv::Mat depth = estimator.estimate(image);

    // A linear ramp stays linear from corner to corner; half-pixel resizing would
    // instead flatten it at both ends.
    for (int x : {0, 1, 2, 213, 320, 638, 639}) {
        EXPECT_NEAR(1.0 + 9.0 * x / 639.0, depth.at<float>(240, x), 1e-5) << "x=" << x;
    }
}

TEST_F(SyntheticDepthTest, EstimateStretchesNonSquareImageIntoStaticInput) {
    yolos::depth::YOLODepthEstimator estimator(depthModelPath("depth_mean.onnx"), false);

    // Pure red in BGR: the model's channel 0 (red, after BGR->RGB) is 1 everywhere
    // only if no 114-grey padding reached the network.
    for (const cv::Size& size : {cv::Size(900, 300), cv::Size(300, 900)}) {
        const cv::Mat image(size, CV_8UC3, cv::Scalar(0, 0, 255));
        const cv::Mat depth = estimator.estimate(image);

        ASSERT_EQ(size, depth.size());
        EXPECT_NEAR(1.0, depth.at<float>(0, 0), 1e-5) << size.width << "x" << size.height;
    }
}

TEST_F(SyntheticDepthTest, EstimateStretchesNonSquareImageIntoDynamicInput) {
    yolos::depth::YOLODepthEstimator estimator(depthModelPath("depth_mean_dynamic.onnx"), false);

    const cv::Mat image(300, 900, CV_8UC3, cv::Scalar(0, 0, 255));
    const cv::Mat depth = estimator.estimate(image);

    ASSERT_EQ(image.size(), depth.size());
    EXPECT_NEAR(1.0, depth.at<float>(0, 0), 1e-5);
}

TEST_F(SyntheticDepthTest, EstimateDoesNotModifyTheInputImage) {
    yolos::depth::YOLODepthEstimator estimator(depthModelPath("depth_mean.onnx"), false);

    // An image already at the model size is used without resizing; a following
    // call with another size must not write through to it.
    const cv::Mat exact(320, 320, CV_8UC3, cv::Scalar(10, 20, 30));
    const cv::Mat before = exact.clone();
    estimator.estimate(exact);
    estimator.estimate(cv::Mat(100, 200, CV_8UC3, cv::Scalar(200, 200, 200)));

    EXPECT_EQ(0.0, cv::norm(exact, before, cv::NORM_INF));
}

TEST_F(SyntheticDepthTest, EstimateOnEmptyImageReturnsEmpty) {
    yolos::depth::YOLODepthEstimator estimator(depthModelPath("depth_synthetic.onnx"), false);
    EXPECT_TRUE(estimator.estimate(cv::Mat()).empty());
}

TEST_F(SyntheticDepthTest, RejectsNonDepthModel) {
    // Pointing the estimator at a detection export must fail loudly at construction,
    // not silently produce garbage depth.
    EXPECT_THROW(
        yolos::depth::YOLODepthEstimator(depthModelPath("not_depth.onnx"), false),
        std::runtime_error);
}

TEST_F(SyntheticDepthTest, DrawDepthBlendsOntoImage) {
    yolos::depth::YOLODepthEstimator estimator(depthModelPath("depth_synthetic.onnx"), false);

    cv::Mat image(480, 640, CV_8UC3, cv::Scalar(50, 100, 150));
    const cv::Mat depth = estimator.estimate(image);
    const cv::Mat before = image.clone();

    estimator.drawDepth(image, depth);

    cv::Mat diff;
    cv::absdiff(before, image, diff);
    EXPECT_GT(cv::sum(diff)[0] + cv::sum(diff)[1] + cv::sum(diff)[2], 0.0);
}

TEST_F(SyntheticDepthTest, FactoryReturnsUsableEstimator) {
    auto estimator = yolos::depth::createDepthEstimator(depthModelPath("depth_synthetic.onnx"), false);

    ASSERT_NE(nullptr, estimator);
    const cv::Mat image(480, 640, CV_8UC3, cv::Scalar(50, 100, 150));
    EXPECT_FALSE(estimator->estimate(image).empty());
}
