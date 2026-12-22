/**
 * @file test_nms.cpp
 * @brief Tests for class-aware and class-agnostic NMS.
 *
 * Pure geometry: needs OpenCV and GoogleTest, but no models or ONNX Runtime.
 */

#include <gtest/gtest.h>

#include <vector>

#include "yolos/core/nms.hpp"

namespace {

using yolos::BoundingBox;
using yolos::OrientedBoundingBox;

/// Run class-aware NMS for the box type under test
std::vector<int> batched(const std::vector<BoundingBox>& boxes,
                         const std::vector<float>& scores,
                         const std::vector<int>& classIds) {
    std::vector<int> indices;
    yolos::nms::NMSBoxesBatched(boxes, scores, classIds, 0.25f, 0.5f, indices);
    return indices;
}

std::vector<int> batched(const std::vector<cv::Rect2f>& boxes,
                         const std::vector<float>& scores,
                         const std::vector<int>& classIds) {
    std::vector<int> indices;
    yolos::nms::NMSBoxesFBatched(boxes, scores, classIds, 0.25f, 0.5f, indices);
    return indices;
}

/// Run class-agnostic NMS for the box type under test
std::vector<int> agnostic(const std::vector<BoundingBox>& boxes,
                          const std::vector<float>& scores,
                          float iouThreshold = 0.5f) {
    std::vector<int> indices;
    yolos::nms::NMSBoxes(boxes, scores, 0.25f, iouThreshold, indices);
    return indices;
}

std::vector<int> agnostic(const std::vector<cv::Rect2f>& boxes,
                          const std::vector<float>& scores,
                          float iouThreshold = 0.5f) {
    std::vector<int> indices;
    yolos::nms::NMSBoxesF(boxes, scores, 0.25f, iouThreshold, indices);
    return indices;
}

template <typename Box>
class AxisAlignedNMSTest : public ::testing::Test {};

using BoxTypes = ::testing::Types<BoundingBox, cv::Rect2f>;
TYPED_TEST_SUITE(AxisAlignedNMSTest, BoxTypes);

TYPED_TEST(AxisAlignedNMSTest, BatchedKeepsDistantBoxesOfDifferentClasses) {
    const std::vector<TypeParam> boxes{{7740, 7740, 100, 100}, {60, 60, 100, 100}};

    EXPECT_EQ(batched(boxes, {0.9f, 0.8f}, {0, 1}), (std::vector<int>{0, 1}));
}

TYPED_TEST(AxisAlignedNMSTest, BatchedKeepsIdenticalBoxesOfDifferentClasses) {
    const std::vector<TypeParam> boxes{{60, 60, 100, 100}, {60, 60, 100, 100}};

    EXPECT_EQ(batched(boxes, {0.9f, 0.8f}, {0, 1}), (std::vector<int>{0, 1}));
}

TYPED_TEST(AxisAlignedNMSTest, BatchedSuppressesOverlappingBoxOfSameClass) {
    const std::vector<TypeParam> boxes{{65, 65, 100, 100}, {60, 60, 100, 100}};

    EXPECT_EQ(batched(boxes, {0.8f, 0.9f}, {3, 3}), (std::vector<int>{1}));
}

TYPED_TEST(AxisAlignedNMSTest, BatchedReturnsOriginalIndicesByDescendingScore) {
    const std::vector<TypeParam> boxes{
        {60, 60, 100, 100},   // class 0, kept (third)
        {500, 500, 100, 100}, // below score threshold
        {62, 62, 100, 100},   // class 1, kept (first)
        {61, 61, 100, 100},   // class 0, suppressed by index 0
        {900, 900, 100, 100}  // class 0, kept (second)
    };

    EXPECT_EQ(batched(boxes, {0.5f, 0.1f, 0.9f, 0.4f, 0.7f}, {0, 0, 1, 0, 0}),
              (std::vector<int>{2, 4, 0}));
}

TYPED_TEST(AxisAlignedNMSTest, AgnosticSuppressesAcrossClasses) {
    const std::vector<TypeParam> boxes{
        {65, 65, 100, 100}, {60, 60, 100, 100}, {900, 900, 100, 100},
        {500, 500, 100, 100}};

    EXPECT_EQ(agnostic(boxes, {0.8f, 0.9f, 0.7f, 0.1f}), (std::vector<int>{1, 2}));
}

TYPED_TEST(AxisAlignedNMSTest, AgnosticKeepsBoxAtExactlyTheIoUThreshold) {
    // Intersection 100x50, union 100x100: IoU is exactly 0.5
    const std::vector<TypeParam> boxes{{0, 0, 100, 100}, {0, 0, 100, 50}};

    EXPECT_EQ(agnostic(boxes, {0.9f, 0.8f}, 0.5f), (std::vector<int>{0, 1}));
}

// Oriented boxes are {center x, center y, width, height, angle}

TEST(RotatedNMSTest, BatchedKeepsDistantBoxesOfDifferentClasses) {
    const std::vector<OrientedBoundingBox> boxes{
        {7740, 7740, 100, 100, 0.3f}, {60, 60, 100, 100, 0.3f}};

    EXPECT_EQ(yolos::nms::NMSRotatedBatched(boxes, {0.9f, 0.8f}, {0, 1}),
              (std::vector<int>{0, 1}));
}

TEST(RotatedNMSTest, BatchedKeepsIdenticalBoxesOfDifferentClasses) {
    const std::vector<OrientedBoundingBox> boxes{
        {60, 60, 100, 100, 0.3f}, {60, 60, 100, 100, 0.3f}};

    EXPECT_EQ(yolos::nms::NMSRotatedBatched(boxes, {0.9f, 0.8f}, {0, 1}),
              (std::vector<int>{0, 1}));
}

TEST(RotatedNMSTest, BatchedSuppressesSameClassAndCapsDetectionsGlobally) {
    const std::vector<OrientedBoundingBox> boxes{
        {62, 62, 100, 100, 0.3f},   // class 0, suppressed by index 1
        {60, 60, 100, 100, 0.3f},   // class 0
        {60, 60, 100, 100, 0.3f},   // class 1
        {900, 900, 100, 100, 0.3f}  // class 0
    };
    const std::vector<float> scores{0.6f, 0.9f, 0.7f, 0.8f};
    const std::vector<int> classIds{0, 0, 1, 0};

    EXPECT_EQ(yolos::nms::NMSRotatedBatched(boxes, scores, classIds),
              (std::vector<int>{1, 3, 2}));
    EXPECT_EQ(yolos::nms::NMSRotatedBatched(boxes, scores, classIds, 0.45f, 2),
              (std::vector<int>{1, 3}));
}

TEST(RotatedNMSTest, AgnosticSuppressesAcrossClasses) {
    const std::vector<OrientedBoundingBox> boxes{
        {60, 60, 100, 100, 0.3f}, {60, 60, 100, 100, 0.3f}};

    EXPECT_EQ(yolos::nms::NMSRotated(boxes, {0.8f, 0.9f}), (std::vector<int>{1}));
}

}  // namespace
