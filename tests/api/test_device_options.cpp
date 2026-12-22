// Choosing between TensorRT, CUDA and CPU, and falling back when one fails.
// None of this needs a GPU: the provider lists are passed in, and the models from
// make_synthetic_models.py are loaded with an ONNX Runtime that has no TensorRT.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <string>
#include <type_traits>
#include <vector>

#include "yolos/yolos.hpp"

#define XSTRING(x) STRINGIFY(x)
#define STRINGIFY(x) #x

namespace {

using yolos::DeviceOptions;
using yolos::Provider;
using Providers = std::vector<Provider>;

const std::string kModelDir = std::string(XSTRING(BASE_PATH_API)) + "models/";

const std::vector<std::string> kCpuBuild{"CPUExecutionProvider"};
const std::vector<std::string> kCudaBuild{"CUDAExecutionProvider", "CPUExecutionProvider"};
const std::vector<std::string> kTensorRTBuild{
    "TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"};

DeviceOptions tensorRT() {
    DeviceOptions device;
    device.useTensorRT = true;
    return device;
}

bool hasProvider(const std::string& name) {
    const std::vector<std::string> all = Ort::GetAvailableProviders();
    return std::find(all.begin(), all.end(), name) != all.end();
}

// Every constructor and factory that took `bool useGPU` still takes one.
static_assert(std::is_convertible_v<bool, DeviceOptions>);
static_assert(std::is_convertible_v<int, DeviceOptions>);
static_assert(std::is_convertible_v<std::vector<bool>::reference, DeviceOptions>);
static_assert(std::is_convertible_v<std::atomic<bool>&, DeviceOptions>);
static_assert(!std::is_convertible_v<std::string, DeviceOptions>);

TEST(DeviceOptions, DefaultsToCpu) {
    const DeviceOptions device;
    EXPECT_FALSE(device.useGPU);
    EXPECT_FALSE(device.useTensorRT);
    EXPECT_FALSE(device.fp16);
    EXPECT_TRUE(device.cachePath.empty());
}

TEST(DeviceOptions, BoolSelectsTheGpuWithoutTensorRT) {
    const DeviceOptions on = true;
    EXPECT_TRUE(on.useGPU);
    EXPECT_FALSE(on.useTensorRT);
    const DeviceOptions off = false;
    EXPECT_FALSE(off.useGPU);
}

TEST(ProvidersToTry, CpuUnlessAGpuIsRequested) {
    EXPECT_EQ(yolos::providersToTry(false, kTensorRTBuild), Providers{Provider::CPU});
}

TEST(ProvidersToTry, GpuNeverPicksTensorRTByItself) {
    EXPECT_EQ(yolos::providersToTry(true, kTensorRTBuild), Providers{Provider::CUDA});
}

TEST(ProvidersToTry, GpuUsesCpuWhenCudaIsMissing) {
    EXPECT_EQ(yolos::providersToTry(true, kCpuBuild), Providers{Provider::CPU});
}

TEST(ProvidersToTry, TensorRTIsFollowedByCudaThenCpu) {
    EXPECT_EQ(yolos::providersToTry(tensorRT(), kTensorRTBuild),
              (Providers{Provider::TensorRT, Provider::CUDA, Provider::CPU}));
}

TEST(ProvidersToTry, MissingTensorRTLeavesCudaThenCpu) {
    EXPECT_EQ(yolos::providersToTry(tensorRT(), kCudaBuild), (Providers{Provider::CUDA, Provider::CPU}));
}

TEST(FirstWorkingProvider, MovesOnWhenOneFails) {
    Providers tried;
    const Provider used = yolos::firstWorkingProvider(
        {Provider::TensorRT, Provider::CUDA, Provider::CPU}, [&](Provider provider) {
            tried.push_back(provider);
            if (provider == Provider::TensorRT) throw Ort::Exception("no engine", ORT_EP_FAIL);
        });
    EXPECT_EQ(used, Provider::CUDA);
    EXPECT_EQ(tried, (Providers{Provider::TensorRT, Provider::CUDA}));
}

TEST(FirstWorkingProvider, ReportsTheLastFailure) {
    const auto alwaysFails = [](Provider provider) {
        throw Ort::Exception(provider == Provider::CPU ? "bad model" : "no engine", ORT_FAIL);
    };
    try {
        yolos::firstWorkingProvider({Provider::TensorRT, Provider::CPU}, alwaysFails);
        FAIL() << "expected Ort::Exception";
    } catch (const Ort::Exception& e) {
        EXPECT_STREQ(e.what(), "bad model");
    }
}

TEST(TensorRTFallback, SetupFailureIsAnOrtException) {
    if (hasProvider("TensorrtExecutionProvider")) GTEST_SKIP() << "TensorRT is available";
    Ort::SessionOptions options;
    EXPECT_THROW(yolos::appendTensorRT(options, tensorRT()), Ort::Exception);
}

TEST(TensorRTFallback, DetectorLoadsOnCpu) {
    if (hasProvider("TensorrtExecutionProvider") || hasProvider("CUDAExecutionProvider")) {
        GTEST_SKIP() << "this ONNX Runtime build has a GPU provider";
    }
    yolos::det::YOLODetector detector(kModelDir + "det_dynamic.onnx", "", tensorRT());
    EXPECT_EQ(detector.getDevice(), "cpu");
    EXPECT_NO_THROW(detector.detect(cv::Mat::zeros(64, 64, CV_8UC3)));
}

TEST(TensorRTFallback, DetectorLoadsFromMemory) {
    const std::vector<uint8_t> bytes = yolos::utils::readFileBytes(kModelDir + "det_dynamic.onnx");
    yolos::det::YOLODetector detector(bytes.data(), bytes.size(), {"a", "b"}, tensorRT());
    EXPECT_NO_THROW(detector.detect(cv::Mat::zeros(64, 64, CV_8UC3)));
}

TEST(TensorRTFallback, ClassifierLoads) {
    const auto classifier = yolos::cls::createClassifier(
        kModelDir + "cls_dynamic.onnx", "", yolos::YOLOVersion::V11, tensorRT());
    EXPECT_GE(classifier->classify(cv::Mat::zeros(64, 64, CV_8UC3)).classId, 0);
}

TEST(TensorRTFallback, MissingModelStillThrows) {
    EXPECT_THROW(yolos::det::YOLODetector("/nonexistent/model.onnx", "", tensorRT()), Ort::Exception);
}

}  // namespace
