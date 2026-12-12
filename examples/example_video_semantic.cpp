/**
 * @file example_video_semantic.cpp
 * @brief Semantic segmentation on video using YOLO26-sem models
 * @details Overlays consistent per-class semantic colors across frames
 */

#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <filesystem>
#include "yolos/tasks/semantic.hpp"
#include "utils.hpp"

using namespace yolos::sem;

int main(int argc, char* argv[]) {
    std::string modelPath = "../../models/yolo26n-sem.onnx";
    std::string inputPath = "../../data/video.mp4";
    std::string labelsPath = "";
    std::string outputDir = "../../outputs/semantic/";

    if (argc > 1) modelPath = argv[1];
    if (argc > 2) inputPath = argv[2];
    if (argc > 3) labelsPath = argv[3];

    utils::printUsage(argv[0], "Semantic Segmentation (video)", modelPath, inputPath,
                      labelsPath.empty() ? "(ONNX metadata)" : labelsPath);

    cv::VideoCapture cap(inputPath);
    if (!cap.isOpened()) {
        std::cerr << "❌ Could not open video: " << inputPath << std::endl;
        return -1;
    }

    const int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    const double fps = cap.get(cv::CAP_PROP_FPS) > 0 ? cap.get(cv::CAP_PROP_FPS) : 30.0;

    std::string outputPath = utils::getVideoOutputPath(inputPath, outputDir);
    cv::VideoWriter writer(outputPath, cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                           fps, cv::Size(width, height));

    if (!writer.isOpened()) {
        std::cerr << "❌ Could not open video writer for: " << outputPath << std::endl;
        cap.release();
        return -1;
    }

    bool useGPU = false;
    std::cout << "🔄 Loading semantic model: " << modelPath << std::endl;

    try {
        YOLOSemanticSegmenter segmenter(modelPath, labelsPath, useGPU);
        std::cout << "✅ Model loaded successfully!" << std::endl;

        cv::Mat frame;
        long frameIndex = 0;
        while (cap.read(frame)) {
            auto start = std::chrono::high_resolution_clock::now();
            cv::Mat classMap = segmenter.segment(frame);
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::high_resolution_clock::now() - start);

            segmenter.drawSemantic(frame, classMap, 0.5f);

            writer.write(frame);
            cv::imshow("YOLO Semantic Segmentation (video)", frame);

            if (frameIndex % 30 == 0) {
                utils::printMetrics("Semantic Segmentation", duration.count());
            }
            ++frameIndex;

            if (cv::waitKey(1) == 27) break;  // Esc
        }

        cap.release();
        writer.release();
        cv::destroyAllWindows();
        std::cout << "\n💾 Saved video to: " << outputPath << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "❌ Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
