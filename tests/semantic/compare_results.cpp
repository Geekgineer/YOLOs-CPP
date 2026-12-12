/**
 * @file compare_results.cpp
 * @brief Compare YOLOs-CPP semantic class maps against the Ultralytics reference
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#define STRING(x) #x
#define XSTRING(x) STRING(x)

using json = nlohmann::json;

namespace {

// Baked [B, H, W] class maps use identical nearest-neighbor unpadding and
// ONNX Runtime inference; tiny rounding tie differences on boundary pixels are
// absorbed by requiring >= 99.5% pixel-wise agreement.
constexpr double PIXEL_AGREEMENT_MIN = 0.995;

json readJson(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) throw std::runtime_error("File not found: " + path);
    json j;
    f >> j;
    return j;
}

std::vector<int32_t> readRawInt32(const std::string& path, size_t count) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) throw std::runtime_error("Semantic file not found: " + path);
    std::vector<int32_t> data(count);
    f.read(reinterpret_cast<char*>(data.data()),
           static_cast<std::streamsize>(count * sizeof(int32_t)));
    if (!f) throw std::runtime_error("Short read on semantic file: " + path);
    return data;
}

} // namespace

class ResultsFixtureSemantic : public ::testing::Test {
protected:
    json ultra;
    json cpp;
    std::string basePath = XSTRING(BASE_PATH_SEMANTIC);

    void SetUp() override {
        const std::string ultraPath = basePath + "results/results_ultralytics.json";
        const std::string cppPath = basePath + "results/results_cpp.json";
        if (!std::ifstream(ultraPath).good() || !std::ifstream(cppPath).good()) {
            GTEST_SKIP() << "Parity results missing. Run tests/test_semantic.sh to generate "
                         << ultraPath << " and " << cppPath;
        }
        ASSERT_NO_THROW(ultra = readJson(ultraPath));
        ASSERT_NO_THROW(cpp = readJson(cppPath));
    }
};

TEST_F(ResultsFixtureSemantic, ResultsNotEmpty) {
    ASSERT_FALSE(ultra.empty()) << "results_ultralytics is empty";
    ASSERT_FALSE(cpp.empty()) << "results_cpp is empty";
}

TEST_F(ResultsFixtureSemantic, CompareModelsNames) {
    for (auto& el : ultra.items()) {
        ASSERT_TRUE(cpp.contains(el.key())) << "Model " << el.key() << " missing in results_cpp";
    }
}

TEST_F(ResultsFixtureSemantic, CompareImagesCounts) {
    for (auto& el : ultra.items()) {
        ASSERT_EQ(el.value()["results"].size(), cpp[el.key()]["results"].size())
            << "Result count mismatch for " << el.key();
    }
}

TEST_F(ResultsFixtureSemantic, EachModelHasAtLeastOneResult) {
    for (auto& el : ultra.items()) {
        ASSERT_FALSE(el.value()["results"].empty())
            << "Model " << el.key() << " produced no results";
    }
}

TEST_F(ResultsFixtureSemantic, CompareSemanticMapShapes) {
    for (auto& el : ultra.items()) {
        auto& u = el.value()["results"];
        auto& c = cpp[el.key()]["results"];
        for (size_t i = 0; i < u.size(); ++i) {
            ASSERT_EQ(u[i].value("height", -1), c[i].value("height", -2))
                << "Height mismatch for " << el.key() << " image " << i;
            ASSERT_EQ(u[i].value("width", -1), c[i].value("width", -2))
                << "Width mismatch for " << el.key() << " image " << i;
        }
    }
}

TEST_F(ResultsFixtureSemantic, ComparePerPixelClasses) {
    for (auto& el : ultra.items()) {
        auto& u = el.value()["results"];
        auto& c = cpp[el.key()]["results"];
        ASSERT_FALSE(u.empty()) << "no results to compare for " << el.key();

        for (size_t i = 0; i < u.size(); ++i) {
            const int h = u[i].value("height", 0);
            const int w = u[i].value("width", 0);
            ASSERT_GT(h * w, 0);
            const size_t count = static_cast<size_t>(h) * static_cast<size_t>(w);

            std::vector<int32_t> ref, got;
            ASSERT_NO_THROW(ref = readRawInt32(basePath + u[i].value("semantic_file", ""), count));
            ASSERT_NO_THROW(got = readRawInt32(basePath + c[i].value("semantic_file", ""), count));

            size_t matches = 0;
            for (size_t p = 0; p < count; ++p) {
                if (ref[p] == got[p]) ++matches;
            }
            const double agreement = static_cast<double>(matches) / static_cast<double>(count);

            std::cout << "[metrics] " << el.key() << " " << u[i].value("image_path", "")
                      << " pixel_agreement=" << agreement << std::endl;

            EXPECT_GE(agreement, PIXEL_AGREEMENT_MIN)
                << el.key() << " image " << i << " (" << u[i].value("image_path", "")
                << "): pixel agreement " << agreement;
        }
    }
}
