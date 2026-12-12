/**
 * @file example_image_semantic.cpp
 * @brief Semantic segmentation on images using YOLO26-sem models
 * @details Produces a per-pixel class-ID map and a colorized overlay
 */

#include <opencv2/opencv.hpp>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <filesystem>
#include <set>
#include <vector>
#include "yolos/tasks/semantic.hpp"
#include "utils.hpp"

using namespace yolos::sem;

int main(int argc, char* argv[]) {
    namespace fs = std::filesystem;

    // Default configuration (labelsPath empty = read ONNX `names` metadata if exported)
    std::string modelPath = "../../models/yolo26n-sem.onnx";
    std::string inputPath = "../../data/dog.jpg";
    std::string labelsPath = "";
    std::string outputDir = "../../outputs/semantic/";

    if (argc > 1) modelPath = argv[1];
    if (argc > 2) inputPath = argv[2];
    if (argc > 3) labelsPath = argv[3];

    utils::printUsage(argv[0], "Semantic Segmentation", modelPath, inputPath,
                      labelsPath.empty() ? "(ONNX metadata)" : labelsPath);

    // Collect image files
    std::vector<std::string> imageFiles;
    if (fs::is_directory(inputPath)) {
        for (const auto& entry : fs::directory_iterator(inputPath)) {
            if (entry.is_regular_file() && utils::isImageFile(entry.path().string())) {
                imageFiles.push_back(fs::absolute(entry.path()).string());
            }
        }
        if (imageFiles.empty()) {
            std::cerr << "❌ No image files found in: " << inputPath << std::endl;
            return -1;
        }
    } else if (fs::is_regular_file(inputPath)) {
        imageFiles.push_back(inputPath);
    } else {
        std::cerr << "❌ Invalid path: " << inputPath << std::endl;
        return -1;
    }

    bool useGPU = false;
    std::cout << "🔄 Loading semantic model: " << modelPath << std::endl;

    try {
        YOLOSemanticSegmenter segmenter(modelPath, labelsPath, useGPU);
        std::cout << "✅ Model loaded successfully!" << std::endl;

        for (const auto& imgPath : imageFiles) {
            std::cout << "\n📷 Processing: " << imgPath << std::endl;

            cv::Mat image = cv::imread(imgPath);
            if (image.empty()) {
                std::cerr << "❌ Could not load image: " << imgPath << std::endl;
                continue;
            }

            auto start = std::chrono::high_resolution_clock::now();
            cv::Mat classMap = segmenter.segment(image);
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::high_resolution_clock::now() - start);

            std::set<int> uniqueClasses;
            for (int y = 0; y < classMap.rows; ++y) {
                if (classMap.type() == CV_8UC1) {
                    const uchar* row = classMap.ptr<uchar>(y);
                    for (int x = 0; x < classMap.cols; ++x) uniqueClasses.insert(row[x]);
                } else {
                    const int32_t* row = classMap.ptr<int32_t>(y);
                    for (int x = 0; x < classMap.cols; ++x) uniqueClasses.insert(row[x]);
                }
            }

            std::cout << "✅ Semantic segmentation completed! Unique classes: "
                      << uniqueClasses.size() << std::endl;

            cv::Mat resultImage = image.clone();
            segmenter.drawSemantic(resultImage, classMap, 0.5f);

            std::string outputPath = utils::saveImage(resultImage, imgPath, outputDir);
            std::cout << "💾 Saved result to: " << outputPath << std::endl;

            utils::printMetrics("Semantic Segmentation", duration.count());

            cv::imshow("YOLO Semantic Segmentation", resultImage);
            std::cout << "Press any key to continue..." << std::endl;
            cv::waitKey(0);
        }

        cv::destroyAllWindows();
        std::cout << "\n✅ All images processed successfully!" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "❌ Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
