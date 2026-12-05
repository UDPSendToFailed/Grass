#include "core/cuda_context.h"
#include "core/dx12_context.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

__global__ void __launch_bounds__(256)
writePatternKernel(float* __restrict__ dst, uint32_t n, float scale, float bias) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = static_cast<float>(idx) * scale + bias;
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
        // 1. Headless DX12 + DXR 1.1 capability check
        grass::Dx12Context dx12(/*enable_debug_layer=*/false);
        const auto& adapter = dx12.adapterInfo();
        std::wcout << L"[test_dx12_interop] DX12 Adapter: " << adapter.description
                   << L" (RT Tier=" << static_cast<int>(adapter.raytracing_tier) << L")\n";

        require(dx12.supportsRaytracing1_1(), "GPU must support DXR Tier 1.1");

        // 2. Match CUDA device to the exact same DXGI Adapter LUID
        const grass::CudaDeviceInfo cuda_info =
            grass::selectCudaDeviceByLuid(adapter.luid.LowPart, adapter.luid.HighPart);
        std::cout << "[test_dx12_interop] Matched CUDA GPU [" << cuda_info.device_id
                  << "]: " << cuda_info.name << "\n";

        grass::CudaStream stream;

        // 3. Create DX12 shared buffer & shared fence, import into CUDA (zero-copy)
        constexpr uint32_t kCount = 4096;
        constexpr size_t kSizeBytes = kCount * sizeof(float);

        grass::SharedDx12Buffer dx12_buf =
            dx12.createSharedBuffer(kSizeBytes, cuda_info.node_mask);
        grass::CudaExternalBuffer cuda_buf(
            dx12_buf.shared_handle, dx12_buf.allocation_size, dx12_buf.requested_size);
        dx12_buf.shared_handle = nullptr; // Ownership transferred & closed by CudaExternalBuffer

        grass::SharedDx12Fence dx12_fence = dx12.createSharedFence(0);
        grass::CudaExternalFence cuda_fence(dx12_fence.shared_handle);
        dx12_fence.shared_handle = nullptr; // Ownership transferred & closed by CudaExternalFence

        // 4. Pass 1: CUDA writes directly to DX12 heap -> CUDA signals fence=1 -> DX12 waits & reads back
        constexpr uint32_t kThreads = 256;
        const uint32_t blocks = (kCount + kThreads - 1) / kThreads;
        float* d_shared = static_cast<float*>(cuda_buf.devicePtr());

        writePatternKernel<<<blocks, kThreads, 0, stream.get()>>>(d_shared, kCount, 1.25f, 3.5f);
        GRASS_CUDA_CHECK(cudaGetLastError());
        cuda_fence.signalAsync(1, stream.get());

        // DX12 command queue waits on GPU for CUDA fence=1 (no CPU-side cudaStreamSynchronize!)
        if (FAILED(dx12.commandQueue()->Wait(dx12_fence.fence.Get(), 1))) {
            throw std::runtime_error("DX12 CommandQueue::Wait(1) failed");
        }

        std::vector<float> h_pass1(kCount, 0.0f);
        dx12.readbackBuffer(dx12_buf.resource.Get(), D3D12_RESOURCE_STATE_COMMON, h_pass1.data(), kSizeBytes);

        for (uint32_t i = 0; i < kCount; ++i) {
            const float expected = static_cast<float>(i) * 1.25f + 3.5f;
            if (std::fabs(h_pass1[i] - expected) > 1e-5f) {
                throw std::runtime_error("Pass 1 zero-copy mismatch at index " + std::to_string(i));
            }
        }

        // 5. Pass 2 (Bidirectional sync): DX12 signals fence=2 -> CUDA waits on 2 -> mutates -> signals 3 -> DX12 verifies
        if (FAILED(dx12.commandQueue()->Signal(dx12_fence.fence.Get(), 2))) {
            throw std::runtime_error("DX12 CommandQueue::Signal(2) failed");
        }

        cuda_fence.waitAsync(2, stream.get());
        writePatternKernel<<<blocks, kThreads, 0, stream.get()>>>(d_shared, kCount, -0.5f, 100.0f);
        GRASS_CUDA_CHECK(cudaGetLastError());
        cuda_fence.signalAsync(3, stream.get());

        if (FAILED(dx12.commandQueue()->Wait(dx12_fence.fence.Get(), 3))) {
            throw std::runtime_error("DX12 CommandQueue::Wait(3) failed");
        }

        std::vector<float> h_pass2(kCount, 0.0f);
        dx12.readbackBuffer(dx12_buf.resource.Get(), D3D12_RESOURCE_STATE_COMMON, h_pass2.data(), kSizeBytes);

        for (uint32_t i = 0; i < kCount; ++i) {
            const float expected = static_cast<float>(i) * -0.5f + 100.0f;
            if (std::fabs(h_pass2[i] - expected) > 1e-5f) {
                throw std::runtime_error("Pass 2 bidirectional sync mismatch at index " + std::to_string(i));
            }
        }

        std::cout << "[test_dx12_interop] PASSED (DXR 1.1 + zero-copy heap + bidirectional fence sync verified)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[test_dx12_interop] FAILED: " << e.what() << "\n";
        return 1;
    }
}
