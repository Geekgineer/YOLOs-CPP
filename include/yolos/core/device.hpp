#pragma once

// ============================================================================
// Device selection
// ============================================================================
// Which ONNX Runtime execution provider a model runs on: TensorRT, CUDA or CPU.
//
// Author: YOLOs-CPP Team, https://github.com/Geekgineer/YOLOs-CPP
// ============================================================================

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace yolos {

/// @brief Where a model runs. Converts from bool, so `true` still means CUDA and `false` CPU.
struct DeviceOptions {
    bool useGPU{false};       ///< Run on the GPU with CUDA
    bool useTensorRT{false};  ///< Run on the GPU with TensorRT; implies useGPU
    bool fp16{false};         ///< TensorRT only: compute in half precision
    /// TensorRT only: folder for built engines, so later starts skip the build.
    /// Its parent must exist. Empty turns the cache off.
    std::string cachePath{};

    DeviceOptions() = default;

    /// Accepts whatever a `bool` parameter accepts, such as std::atomic<bool>.
    template <typename T, std::enable_if_t<std::is_convertible_v<T, bool>, int> = 0>
    DeviceOptions(T&& gpu) : useGPU(static_cast<bool>(gpu)) {}
};

/// @brief ONNX Runtime execution providers this library can use
enum class Provider { CPU, CUDA, TensorRT };

inline const char* providerName(Provider provider) {
    switch (provider) {
        case Provider::TensorRT: return "GPU (TensorRT)";
        case Provider::CUDA: return "GPU (CUDA)";
        default: return "CPU";
    }
}

/// @brief Providers to try for @p device, best first
/// @param available Provider names from Ort::GetAvailableProviders()
/// @note Without TensorRT there is a single entry, so a CUDA failure is reported
///       to the caller instead of silently running on the CPU.
inline std::vector<Provider> providersToTry(const DeviceOptions& device,
                                            const std::vector<std::string>& available) {
    const auto has = [&](const char* name) {
        return std::find(available.begin(), available.end(), name) != available.end();
    };

    std::vector<Provider> providers;
    if (device.useTensorRT) {
        if (has("TensorrtExecutionProvider")) {
            providers.push_back(Provider::TensorRT);
        } else {
            std::cout << "[WARNING] TensorRT requested but this ONNX Runtime build does not include it."
                      << std::endl;
        }
    }
    if (device.useGPU || device.useTensorRT) {
        if (has("CUDAExecutionProvider")) {
            providers.push_back(Provider::CUDA);
        } else {
            std::cout << "[WARNING] GPU requested but CUDA not available. Falling back to CPU." << std::endl;
        }
    }
    if (providers.empty() || device.useTensorRT) providers.push_back(Provider::CPU);
    return providers;
}

/// @brief Call @p attempt with each provider until one does not throw Ort::Exception
/// @return The provider that worked; if none did, the last exception is rethrown
template <typename Attempt>
Provider firstWorkingProvider(const std::vector<Provider>& providers, Attempt&& attempt) {
    for (size_t i = 0;; ++i) {
        try {
            attempt(providers.at(i));
            return providers[i];
        } catch (const Ort::Exception& e) {
            if (i + 1 >= providers.size()) throw;
            std::cout << "[WARNING] " << providerName(providers[i]) << " failed: " << e.what()
                      << " Trying " << providerName(providers[i + 1]) << "." << std::endl;
        }
    }
}

/// @brief Add TensorRT to @p options
/// @note Only uses keys known to ONNX Runtime 1.16 and later.
inline void appendTensorRT(Ort::SessionOptions& options, const DeviceOptions& device) {
    const OrtApi& api = Ort::GetApi();
    OrtTensorRTProviderOptionsV2* raw = nullptr;
    Ort::ThrowOnError(api.CreateTensorRTProviderOptions(&raw));
    const std::unique_ptr<OrtTensorRTProviderOptionsV2, decltype(api.ReleaseTensorRTProviderOptions)>
        tensorRT(raw, api.ReleaseTensorRTProviderOptions);

    std::vector<const char*> keys{"trt_fp16_enable"};
    std::vector<const char*> values{device.fp16 ? "1" : "0"};
    if (!device.cachePath.empty()) {
        keys.insert(keys.end(), {"trt_engine_cache_enable", "trt_engine_cache_path"});
        values.insert(values.end(), {"1", device.cachePath.c_str()});
    }
    Ort::ThrowOnError(
        api.UpdateTensorRTProviderOptions(tensorRT.get(), keys.data(), values.data(), keys.size()));
    options.AppendExecutionProvider_TensorRT_V2(*tensorRT);
}

/// @brief Create a session on the first provider that can load the model
/// @param options Common session options; the chosen provider is added to them
/// @param makeSession Callable returning an Ort::Session for the given Ort::SessionOptions
/// @return The provider in use
template <typename MakeSession>
Provider openSession(Ort::Session& session, Ort::SessionOptions& options,
                     const DeviceOptions& device, MakeSession&& makeSession) {
    const std::vector<std::string> available = Ort::GetAvailableProviders();
    const std::vector<Provider> providers = providersToTry(device, available);
    const bool hasCuda = std::find(providers.begin(), providers.end(), Provider::CUDA) != providers.end();

    return firstWorkingProvider(providers, [&](Provider provider) {
        Ort::SessionOptions attempt = options.Clone();
        if (provider == Provider::TensorRT) appendTensorRT(attempt, device);
        // CUDA also runs the parts of a model that TensorRT does not support.
        if (provider == Provider::CUDA || (provider == Provider::TensorRT && hasCuda)) {
            attempt.AppendExecutionProvider_CUDA(OrtCUDAProviderOptions{});
        }
        session = makeSession(attempt);
        options = std::move(attempt);
    });
}

} // namespace yolos
