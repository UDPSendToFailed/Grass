#include "core/dx12_context.h"

#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace grass {

namespace {

void throwIfFailed(HRESULT hr, const char* expr, const char* file, int line) {
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << "DX12 error HRESULT=0x" << std::hex << std::setw(8) << std::setfill('0')
            << static_cast<uint32_t>(hr) << std::dec << " at " << file << ":" << line
            << " [" << expr << "]";
        throw std::runtime_error(oss.str());
    }
}

#define GRASS_DX12_CHECK(expr) throwIfFailed((expr), #expr, __FILE__, __LINE__)

D3D12_RESOURCE_DESC makeBufferDesc(size_t size_bytes, D3D12_RESOURCE_FLAGS flags) {
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Alignment = 0;
    desc.Width = size_bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count = 1;
    desc.SampleDesc.Quality = 0;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    return desc;
}

D3D12_HEAP_PROPERTIES makeHeapProps(D3D12_HEAP_TYPE type) {
    D3D12_HEAP_PROPERTIES props{};
    props.Type = type;
    props.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    props.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    props.CreationNodeMask = 1;
    props.VisibleNodeMask = 1;
    return props;
}

} // namespace

Dx12Context::Dx12Context(bool enable_debug_layer) {
    UINT dxgi_flags = 0;
    if (enable_debug_layer) {
        Microsoft::WRL::ComPtr<ID3D12Debug> debug_controller;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug_controller)))) {
            debug_controller->EnableDebugLayer();
            dxgi_flags |= DXGI_CREATE_FACTORY_DEBUG;
        }
    }

    GRASS_DX12_CHECK(CreateDXGIFactory2(dxgi_flags, IID_PPV_ARGS(&factory_)));

    // Prefer highest-performance hardware GPU.
    for (UINT idx = 0;; ++idx) {
        Microsoft::WRL::ComPtr<IDXGIAdapter1> candidate;
        HRESULT hr = factory_->EnumAdapterByGpuPreference(
            idx, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&candidate));
        if (hr == DXGI_ERROR_NOT_FOUND) {
            break;
        }
        GRASS_DX12_CHECK(hr);

        DXGI_ADAPTER_DESC1 desc{};
        GRASS_DX12_CHECK(candidate->GetDesc1(&desc));
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) {
            continue;
        }

        Microsoft::WRL::ComPtr<ID3D12Device5> dev5;
        if (SUCCEEDED(D3D12CreateDevice(candidate.Get(), D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&dev5)))) {
            adapter_ = candidate;
            device_ = dev5;
            adapter_info_.description = desc.Description;
            adapter_info_.luid = desc.AdapterLuid;
            adapter_info_.dedicated_video_memory = desc.DedicatedVideoMemory;
            break;
        }
    }

    if (!device_) {
        throw std::runtime_error("Failed to find a hardware DX12 Device5 (Feature Level 12.1) adapter");
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS5 opts5{};
    if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &opts5, sizeof(opts5)))) {
        adapter_info_.raytracing_tier = opts5.RaytracingTier;
    }

    D3D12_COMMAND_QUEUE_DESC queue_desc{};
    queue_desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    queue_desc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
    queue_desc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    queue_desc.NodeMask = 0;
    GRASS_DX12_CHECK(device_->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&command_queue_)));
}

Dx12Context::~Dx12Context() = default;

SharedDx12Buffer Dx12Context::createSharedBuffer(size_t size_bytes,
                                                 uint32_t node_mask,
                                                 D3D12_RESOURCE_FLAGS flags) const {
    if (size_bytes == 0) {
        throw std::invalid_argument("Dx12Context::createSharedBuffer: size_bytes must be > 0");
    }

    const D3D12_HEAP_PROPERTIES heap_props = makeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
    const D3D12_RESOURCE_DESC res_desc = makeBufferDesc(size_bytes, flags);

    SharedDx12Buffer out{};
    out.requested_size = size_bytes;

    GRASS_DX12_CHECK(device_->CreateCommittedResource(
        &heap_props,
        D3D12_HEAP_FLAG_SHARED,
        &res_desc,
        D3D12_RESOURCE_STATE_COMMON,
        nullptr,
        IID_PPV_ARGS(&out.resource)));

    const D3D12_RESOURCE_ALLOCATION_INFO alloc_info =
        device_->GetResourceAllocationInfo(node_mask, 1, &res_desc);
    out.allocation_size = static_cast<size_t>(alloc_info.SizeInBytes);

    GRASS_DX12_CHECK(device_->CreateSharedHandle(
        out.resource.Get(),
        nullptr,
        GENERIC_ALL,
        nullptr,
        &out.shared_handle));

    return out;
}

SharedDx12Fence Dx12Context::createSharedFence(uint64_t initial_value) const {
    SharedDx12Fence out{};
    GRASS_DX12_CHECK(device_->CreateFence(
        initial_value,
        D3D12_FENCE_FLAG_SHARED,
        IID_PPV_ARGS(&out.fence)));

    GRASS_DX12_CHECK(device_->CreateSharedHandle(
        out.fence.Get(),
        nullptr,
        GENERIC_ALL,
        nullptr,
        &out.shared_handle));

    return out;
}

void Dx12Context::readbackBuffer(ID3D12Resource* src_resource,
                                 D3D12_RESOURCE_STATES current_state,
                                 void* dst_host,
                                 size_t size_bytes) const {
    if (!src_resource || !dst_host || size_bytes == 0) {
        throw std::invalid_argument("Dx12Context::readbackBuffer: invalid arguments");
    }

    const D3D12_HEAP_PROPERTIES rb_heap = makeHeapProps(D3D12_HEAP_TYPE_READBACK);
    const D3D12_RESOURCE_DESC rb_desc = makeBufferDesc(size_bytes, D3D12_RESOURCE_FLAG_NONE);

    Microsoft::WRL::ComPtr<ID3D12Resource> readback_res;
    GRASS_DX12_CHECK(device_->CreateCommittedResource(
        &rb_heap,
        D3D12_HEAP_FLAG_NONE,
        &rb_desc,
        D3D12_RESOURCE_STATE_COPY_DEST,
        nullptr,
        IID_PPV_ARGS(&readback_res)));

    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
    GRASS_DX12_CHECK(device_->CreateCommandAllocator(
        D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)));

    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> cmd_list;
    GRASS_DX12_CHECK(device_->CreateCommandList(
        0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&cmd_list)));

    if (current_state != D3D12_RESOURCE_STATE_COPY_SOURCE) {
        D3D12_RESOURCE_BARRIER to_copy{};
        to_copy.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        to_copy.Transition.pResource = src_resource;
        to_copy.Transition.StateBefore = current_state;
        to_copy.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        to_copy.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        cmd_list->ResourceBarrier(1, &to_copy);
    }

    cmd_list->CopyBufferRegion(readback_res.Get(), 0, src_resource, 0, size_bytes);

    if (current_state != D3D12_RESOURCE_STATE_COPY_SOURCE) {
        D3D12_RESOURCE_BARRIER back{};
        back.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        back.Transition.pResource = src_resource;
        back.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        back.Transition.StateAfter = current_state;
        back.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        cmd_list->ResourceBarrier(1, &back);
    }

    GRASS_DX12_CHECK(cmd_list->Close());

    ID3D12CommandList* lists[] = {cmd_list.Get()};
    command_queue_->ExecuteCommandLists(1, lists);

    Microsoft::WRL::ComPtr<ID3D12Fence> fence;
    GRASS_DX12_CHECK(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
    GRASS_DX12_CHECK(command_queue_->Signal(fence.Get(), 1));

    HANDLE evt = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    if (!evt) {
        throw std::runtime_error("CreateEvent failed in Dx12Context::readbackBuffer");
    }
    struct HandleGuard {
        HANDLE h;
        ~HandleGuard() { if (h) CloseHandle(h); }
    } evt_guard{evt};
    GRASS_DX12_CHECK(fence->SetEventOnCompletion(1, evt));
    WaitForSingleObject(evt, INFINITE);

    void* mapped = nullptr;
    const D3D12_RANGE read_range{0, size_bytes};
    GRASS_DX12_CHECK(readback_res->Map(0, &read_range, &mapped));
    std::memcpy(dst_host, mapped, size_bytes);
    const D3D12_RANGE written_range{0, 0};
    readback_res->Unmap(0, &written_range);
}

} // namespace grass
