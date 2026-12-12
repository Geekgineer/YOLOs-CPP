/**
 * @file example_camera_semantic.cpp
 * @brief Live semantic segmentation from a camera using YOLO26-sem models
 */

#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <sstream>
#include "yolos/tasks/semantic.hpp"
#include "utils.hpp"

using namespace yolos::sem;

int main(int argc, char* argv[]) {
    std::string modelPath = "../../models/yolo26n-sem.onnx";
    int cameraIndex = 0;
    std::string labelsPath = "";

    if (argc > 1) modelPath = argv[1];
    if (argc > 2) cameraIndex = std::stoi(argv[2]);
    if (argc > 3) labelsPath = argv[3];

    utils::printUsage(argv[0], "Semantic Segmentation (camera)", modelPath,
                      "camera " + std::to_string(cameraIndex),
                      labelsPath.empty() ? "(ONNX metadata)" : labelsPath);

    cv::VideoCapture cap(cameraIndex);
    if (!cap.isOpened()) {
        std::cerr << "❌ Could not open camera " << cameraIndex << std::endl;
        return -1;
    }
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);

    bool useGPU = false;
    std::cout << "🔄 Loading semantic model: " << modelPath << std::endl;

    try {
        YOLOSemanticSegmenter segmenter(modelPath, labelsPath, useGPU);
        std::cout << "✅ Model loaded. Press Esc to quit." << std::endl;

        cv::Mat frame;
        while (cap.read(frame)) {
            auto start = std::chrono::high_resolution_clock::now();
            cv::Mat classMap = segmenter.segment(frame);
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::high_resolution_clock::now() - start);

            segmenter.drawSemantic(frame, classMap, 0.5f);

            std::ostringstream hud;
            hud << duration.count() << " ms";
            cv::putText(frame, hud.str(), cv::Point(12, 32), cv::FONT_HERSHEY_SIMPLEX,
                        0.8, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);

            cv::imshow("YOLO Semantic Segmentation (camera)", frame);

            if (cv::waitKey(1) == 27) break;  // Esc
        }

        cap.release();
        cv::destroyAllWindows();

    } catch (const std::exception& e) {
        std::cerr << "❌ Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
