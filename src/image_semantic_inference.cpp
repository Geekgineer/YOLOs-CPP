/**
 * @file image_semantic_inference.cpp
 * @brief Semantic segmentation on images using YOLO26-sem models.
 *
 * Prints per-class pixel coverage and writes a colorized overlay next to a
 * side-by-side view. Output classMap.at<uchar>(y, x) (or <int32_t> when nc > 256)
 * holds the predicted class ID.
 *
 * Usage:
 *   ./image_semantic_inference [model.onnx] [image_or_folder] [labels.names] [--save-raw] [--no-display]
 *
 * Author: YOLOs-CPP Team, https://github.com/Geekgineer/YOLOs-CPP
 */

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "yolos/tasks/semantic.hpp"

namespace fs = std::filesystem;

namespace {

bool isImageFile(const fs::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" ||
           ext == ".bmp" || ext == ".tiff" || ext == ".tif";
}

std::vector<std::string> collectImageFiles(const std::string& inputPath) {
    std::vector<std::string> files;
    if (fs::is_directory(inputPath)) {
        for (const auto& entry : fs::directory_iterator(inputPath)) {
            if (entry.is_regular_file() && isImageFile(entry.path())) {
                files.push_back(fs::absolute(entry.path()).string());
            }
        }
        std::sort(files.begin(), files.end());
    } else if (fs::is_regular_file(inputPath)) {
        files.push_back(inputPath);
    }
    return files;
}

std::map<int, size_t> countClasses(const cv::Mat& classMap) {
    std::map<int, size_t> counts;
    for (int y = 0; y < classMap.rows; ++y) {
        if (classMap.type() == CV_8UC1) {
            const uchar* row = classMap.ptr<uchar>(y);
            for (int x = 0; x < classMap.cols; ++x) {
                ++counts[static_cast<int>(row[x])];
            }
        } else {
            const int32_t* row = classMap.ptr<int32_t>(y);
            for (int x = 0; x < classMap.cols; ++x) {
                ++counts[static_cast<int>(row[x])];
            }
        }
    }
    return counts;
}

/// @brief Write a semantic class map as raw uint8 or int32 binary
void saveRawSemantic(const cv::Mat& classMap, const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        std::cerr << "Could not open " << path << " for writing" << std::endl;
        return;
    }
    const size_t elemSize = classMap.elemSize1();
    for (int y = 0; y < classMap.rows; ++y) {
        out.write(reinterpret_cast<const char*>(classMap.ptr(y)),
                  static_cast<std::streamsize>(static_cast<size_t>(classMap.cols) * elemSize));
    }
    out.close();
    if (!out) {
        std::cerr << "Failed writing raw semantic map to " << path << std::endl;
        return;
    }
    std::cout << "Wrote raw " << (classMap.type() == CV_8UC1 ? "uint8" : "int32")
              << " class map (" << classMap.cols << "x" << classMap.rows
              << ") to: " << path << std::endl;
}

} // namespace

int main(int argc, char* argv[]) {
    std::string modelPath = "../models/yolo26n-sem.onnx";
    std::string inputPath = "../data/dog.jpg";
    std::string labelsPath;
    bool saveRaw = false;
    bool showWindows = true;

    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--save-raw") {
            saveRaw = true;
        } else if (arg == "--no-display") {
            showWindows = false;
        } else if (arg == "-h" || arg == "--help") {
            std::cout << "Usage: " << argv[0]
                      << " [model.onnx] [image_or_folder] [labels.names] [--save-raw] [--no-display]\n";
            return 0;
        } else {
            positional.push_back(arg);
        }
    }
    if (positional.size() > 0) modelPath = positional[0];
    if (positional.size() > 1) inputPath = positional[1];
    if (positional.size() > 2) labelsPath = positional[2];

    const std::vector<std::string> imageFiles = collectImageFiles(inputPath);
    if (imageFiles.empty()) {
        std::cerr << "No image files found at: " << inputPath << std::endl;
        return -1;
    }

    const bool useGPU = false;

    try {
        yolos::sem::YOLOSemanticSegmenter segmenter(modelPath, labelsPath, useGPU);
        const auto& names = segmenter.getClassNames();

        for (const auto& imgPath : imageFiles) {
            cv::Mat image = cv::imread(imgPath);
            if (image.empty()) {
                std::cerr << "Could not read image: " << imgPath << std::endl;
                continue;
            }

            const auto start = std::chrono::high_resolution_clock::now();
            const cv::Mat classMap = segmenter.segment(image);
            const auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::high_resolution_clock::now() - start);

            const auto counts = countClasses(classMap);
            const double totalPixels = static_cast<double>(classMap.rows) * classMap.cols;

            std::cout << "\nImage: " << imgPath << " size: " << image.size() << std::endl;
            std::cout << "Inference: " << duration.count() << " ms" << std::endl;
            std::cout << "Predicted classes (" << counts.size() << "):" << std::endl;
            for (const auto& kv : counts) {
                const std::string label =
                    (kv.first >= 0 && static_cast<size_t>(kv.first) < names.size())
                        ? names[static_cast<size_t>(kv.first)]
                        : ("class_" + std::to_string(kv.first));
                const double pct = 100.0 * static_cast<double>(kv.second) / totalPixels;
                std::cout << "  [" << kv.first << "] " << label << ": "
                          << std::fixed << std::setprecision(1) << pct << "%" << std::endl;
            }

            cv::Mat overlay = image.clone();
            segmenter.drawSemantic(overlay, classMap);

            const cv::Mat colorized = yolos::drawing::colorizeSemanticMask(
                classMap, segmenter.getClassColors());

            if (saveRaw) {
                saveRawSemantic(classMap, fs::path(imgPath).stem().string() + "_semantic.bin");
            }

            if (showWindows) {
                cv::Mat sideBySide;
                cv::hconcat(overlay, colorized, sideBySide);
                cv::imshow("YOLO Semantic - overlay | mask", sideBySide);
                std::cout << "Press any key to continue..." << std::endl;
                cv::waitKey(0);
            }
        }

        if (showWindows) {
            cv::destroyAllWindows();
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
