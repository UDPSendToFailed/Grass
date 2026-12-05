#pragma once

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstddef>
#include <string>

namespace grass {

struct Dx12AdapterInfo {
    std::wstring description;
    LUID luid{};
    size_t dedicated_video_memory = 0;
    D3D12_RAYTRACING_TIER raytracing_tier = D3D12_RAYTRACING_TIER_NOT_SUPPORTED;
};

struct SharedDx12Buffer {
    Microsoft::WRL::ComPtr<ID3D12Resource> resource;
    HANDLE shared_handle = nullptr; // Ownership transferred to CudaExternalBuffer (or caller closes)
    size_t requested_size = 0;
    size_t allocation_size = 0;
};

struct SharedDx12Fence {
    Microsoft::WRL::ComPtr<ID3D12Fence> fence;
    HANDLE shared_handle = nullptr; // Ownership transferred to CudaExternalFence (or caller closes)
};

// Headless-capable DirectX 12 + DXR 1.1 context.
// Works both in full interactive rendering and in automated headless CTests.
class Dx12Context {
public:
    explicit Dx12Context(bool enable_debug_layer = false);
    ~Dx12Context();

    Dx12Context(const Dx12Context&) = delete;
    Dx12Context& operator=(const Dx12Context&) = delete;

    ID3D12Device5* device() const noexcept { return device_.Get(); }
    ID3D12CommandQueue* commandQueue() const noexcept { return command_queue_.Get(); }
    const Dx12AdapterInfo& adapterInfo() const noexcept { return adapter_info_; }
    bool supportsRaytracing1_1() const noexcept {
        return adapter_info_.raytracing_tier >= D3D12_RAYTRACING_TIER_1_1;
    }

    // Creates a D3D12_HEAP_FLAG_SHARED GPU buffer and exports its Win32 NT handle for CUDA.
    SharedDx12Buffer createSharedBuffer(size_t size_bytes,
                                        uint32_t node_mask = 0,
                                        D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) const;

    // Creates a D3D12_FENCE_FLAG_SHARED fence and exports its Win32 NT handle for CUDA.
    SharedDx12Fence createSharedFence(uint64_t initial_value = 0) const;

    // Helper for CTests/diagnostics: copies a GPU default-heap buffer to a readback buffer and reads bytes on CPU.
    void readbackBuffer(ID3D12Resource* src_resource,
                        D3D12_RESOURCE_STATES current_state,
                        void* dst_host,
                        size_t size_bytes) const;

private:
    Microsoft::WRL::ComPtr<IDXGIFactory6> factory_;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter_;
    Microsoft::WRL::ComPtr<ID3D12Device5> device_;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> command_queue_;
    Dx12AdapterInfo adapter_info_{};
};

} // namespace grass
