/**
 * @file inference_semantic_cpp.cpp
 * @brief Semantic segmentation inference for the YOLOs-CPP parity suite
 * @details Writes one raw int32 class map per image plus a JSON index, matching
 *          the layout inference_semantic_ultralytics.py produces.
 */

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "yolos/tasks/semantic.hpp"

#define STRING(x) #x
#define XSTRING(x) STRING(x)

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

const std::string kSemanticSubdir = "results/semantic/cpp";

std::vector<std::string> listImages(const std::string& dir) {
    std::vector<std::string> files;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (!entry.is_regular_file()) continue;
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") {
            files.push_back(fs::absolute(entry.path()).string());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

void writeRawInt32(const cv::Mat& classMap, const std::string& path) {
    cv::Mat map32;
    if (classMap.type() == CV_32SC1) {
        map32 = classMap;
    } else {
        classMap.convertTo(map32, CV_32SC1);
    }
    std::ofstream out(path, std::ios::binary);
    for (int y = 0; y < map32.rows; ++y) {
        out.write(reinterpret_cast<const char*>(map32.ptr<int32_t>(y)),
                  static_cast<std::streamsize>(static_cast<size_t>(map32.cols) * sizeof(int32_t)));
    }
}

} // namespace

int main(int argc, char* argv[]) {
    std::cout << "=== YOLOs-CPP Semantic Segmentation Test ===" << std::endl;
    const bool isGPU = argc > 1 && std::string(argv[1]) == "gpu";

    const std::string basePath = XSTRING(BASE_PATH_SEMANTIC);
    const std::string imagesPath = basePath + "data/images/";
    const std::string weightsPath = basePath + "models/";
    const std::string resultsPath = basePath + "results/";
    const std::string semDir = basePath + kSemanticSubdir + "/";

    if (!fs::exists(imagesPath) || !fs::exists(weightsPath)) {
        std::cerr << "Missing images or models directory under " << basePath << std::endl;
        return -1;
    }

    const std::vector<std::string> imageFiles = listImages(imagesPath);
    if (imageFiles.empty()) {
        std::cerr << "No images found in " << imagesPath << std::endl;
        return -1;
    }

    fs::create_directories(semDir);

    // Keep in sync with PARITY_MODELS in inference_semantic_ultralytics.py
    const std::vector<std::string> parityModels = {"yolo26n-sem"};

    json out;
    for (const std::string& modelStem : parityModels) {
        const std::string modelPath = weightsPath + modelStem + ".onnx";
        if (!fs::exists(modelPath)) {
            std::cout << "Skipping " << modelStem << ": " << modelPath << " not found." << std::endl;
            continue;
        }
        std::cout << "\n======== Running: " << modelStem << " ========" << std::endl;

        yolos::sem::YOLOSemanticSegmenter segmenter(modelPath, "", isGPU);

        json entries = json::array();
        for (const auto& imgPath : imageFiles) {
            cv::Mat image = cv::imread(imgPath);
            if (image.empty()) {
                std::cerr << "Could not read " << imgPath << std::endl;
                continue;
            }

            const cv::Mat classMap = segmenter.segment(image);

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

            const std::string stem = fs::path(imgPath).stem().string();
            const std::string rel = kSemanticSubdir + "/" + modelStem + "__" + stem + ".bin";
            writeRawInt32(classMap, basePath + rel);

            entries.push_back({
                {"image_path", imgPath},
                {"semantic_file", rel},
                {"height", classMap.rows},
                {"width", classMap.cols},
                {"num_unique_classes", uniqueClasses.size()},
            });

            std::cout << "  " << stem << ": " << classMap.cols << "x" << classMap.rows
                      << " unique_classes=" << uniqueClasses.size() << std::endl;
        }

        out[modelStem] = {
            {"weights_path", fs::absolute(modelPath).string()},
            {"task", "semantic"},
            {"results", entries},
        };
    }

    const std::string resultsFile = resultsPath + "results_cpp.json";
    std::ofstream file(resultsFile);
    file << std::setw(2) << out << std::endl;

    std::cout << "\nResults saved to: " << resultsFile << std::endl;
    return 0;
}
