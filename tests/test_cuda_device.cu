#include "core/cuda_context.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

__global__ void __launch_bounds__(256)
saxpyKernel(const float* __restrict__ x, float* __restrict__ y, float a, uint32_t n) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = a * x[idx] + y[idx];
    }
}

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("Test assertion failed: ") + msg);
    }
}

} // namespace

int main() {
    try {
        // 1. Device selection & RTX-class compute capability sanity (Turing sm_75+ for DXR 1.1)
        const grass::CudaDeviceInfo info = grass::selectCudaDeviceByLuid(0, 0);
        std::cout << "[test_cuda_device] GPU: " << info.name
                  << " (sm_" << info.major << info.minor
                  << ", SMs=" << info.sm_count
                  << ", VRAM=" << (info.total_global_mem / (1024ULL * 1024ULL)) << " MiB)\n";

        require(info.major > 7 || (info.major == 7 && info.minor >= 5),
                "Expected DXR-capable NVIDIA GPU (Compute Capability >= 7.5)");
        require(info.sm_count > 0, "SM count must be > 0");

        // 2. Non-blocking stream & SoA DeviceBuffer lifecycle + move semantics
        grass::CudaStream stream;
        constexpr uint32_t kN = 1u << 16; // 65,536 elements
        grass::DeviceBuffer<float> d_x(kN);
        grass::DeviceBuffer<float> d_y_orig(kN);
        grass::DeviceBuffer<float> d_y = std::move(d_y_orig);
        require(d_y_orig.data() == nullptr && d_y_orig.size() == 0,
                "Moved-from DeviceBuffer must be empty");

        // 3. Out-of-bounds upload/download guard
        bool caught_oob = false;
        try {
            std::vector<float> dummy(kN + 1, 0.0f);
            d_x.uploadAsync(dummy.data(), dummy.size(), stream.get());
        } catch (const std::out_of_range&) {
            caught_oob = true;
        }
        require(caught_oob, "uploadAsync must throw std::out_of_range on oversized copy");

        // 4. Zero-init + upload + coalesced kernel + download verification
        std::vector<float> h_x(kN);
        std::vector<float> h_y(kN);
        for (uint32_t i = 0; i < kN; ++i) {
            h_x[i] = static_cast<float>(i) * 0.25f;
            h_y[i] = 1.5f;
        }

        d_x.zeroAsync(stream.get());
        d_x.uploadAsync(h_x.data(), kN, stream.get());
        d_y.uploadAsync(h_y.data(), kN, stream.get());

        constexpr float kAlpha = 2.0f;
        constexpr uint32_t kThreads = 256;
        const uint32_t blocks = (kN + kThreads - 1) / kThreads;
        saxpyKernel<<<blocks, kThreads, 0, stream.get()>>>(d_x.data(), d_y.data(), kAlpha, kN);
        GRASS_CUDA_CHECK(cudaGetLastError());

        std::vector<float> h_out(kN, 0.0f);
        d_y.downloadAsync(h_out.data(), kN, stream.get());
        stream.synchronize();

        for (uint32_t i = 0; i < kN; ++i) {
            const float expected = kAlpha * h_x[i] + h_y[i];
            if (std::fabs(h_out[i] - expected) > 1e-5f) {
                throw std::runtime_error("SAXPY mismatch at index " + std::to_string(i));
            }
        }

        std::cout << "[test_cuda_device] PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[test_cuda_device] FAILED: " << e.what() << "\n";
        return 1;
    }
}
