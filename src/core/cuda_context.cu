#include "core/cuda_context.h"

#include <windows.h>
#include <cstring>
#include <sstream>

namespace grass {

CudaDeviceInfo selectCudaDeviceByLuid(uint32_t luid_low, int32_t luid_high) {
    int count = 0;
    GRASS_CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0) {
        throw std::runtime_error("No CUDA-capable GPU detected");
    }

    const bool match_luid = !(luid_low == 0 && luid_high == 0);
    int selected = -1;
    cudaDeviceProp chosen_prop{};

    for (int id = 0; id < count; ++id) {
        cudaDeviceProp prop{};
        GRASS_CUDA_CHECK(cudaGetDeviceProperties(&prop, id));

        if (!match_luid) {
            selected = id;
            chosen_prop = prop;
            break;
        }

        uint32_t dev_low = 0;
        int32_t dev_high = 0;
        std::memcpy(&dev_low, prop.luid, sizeof(dev_low));
        std::memcpy(&dev_high, prop.luid + sizeof(dev_low), sizeof(dev_high));

        if (dev_low == luid_low && dev_high == luid_high) {
            selected = id;
            chosen_prop = prop;
            break;
        }
    }

    if (selected < 0) {
        std::ostringstream oss;
        oss << "No CUDA device matched DXGI Adapter LUID (" << luid_high << ":" << luid_low << ")";
        throw std::runtime_error(oss.str());
    }

    GRASS_CUDA_CHECK(cudaSetDevice(selected));

    CudaDeviceInfo info{};
    info.device_id = selected;
    info.name = chosen_prop.name;
    info.major = chosen_prop.major;
    info.minor = chosen_prop.minor;
    info.sm_count = chosen_prop.multiProcessorCount;
    info.total_global_mem = chosen_prop.totalGlobalMem;
    std::memcpy(&info.luid_low, chosen_prop.luid, sizeof(info.luid_low));
    std::memcpy(&info.luid_high, chosen_prop.luid + sizeof(info.luid_low), sizeof(info.luid_high));
    info.node_mask = chosen_prop.luidDeviceNodeMask;
    return info;
}

// ---------------------------------------------------------------------------
// CudaStream (non-blocking)
// ---------------------------------------------------------------------------
CudaStream::CudaStream() {
    GRASS_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
}

CudaStream::~CudaStream() {
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

CudaStream::CudaStream(CudaStream&& other) noexcept : stream_(other.stream_) {
    other.stream_ = nullptr;
}

CudaStream& CudaStream::operator=(CudaStream&& other) noexcept {
    if (this != &other) {
        if (stream_) {
            cudaStreamDestroy(stream_);
        }
        stream_ = other.stream_;
        other.stream_ = nullptr;
    }
    return *this;
}

void CudaStream::synchronize() const {
    if (stream_) {
        GRASS_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

// ---------------------------------------------------------------------------
// CudaExternalBuffer (DX12 D3D12_HEAP_FLAG_SHARED committed resource import)
// ---------------------------------------------------------------------------
CudaExternalBuffer::CudaExternalBuffer(void* nt_handle,
                                       size_t allocation_size_bytes,
                                       size_t mapped_size_bytes,
                                       size_t offset_bytes) {
    if (!nt_handle) {
        throw std::invalid_argument("CudaExternalBuffer: null NT handle");
    }

    cudaExternalMemoryHandleDesc mem_desc{};
    mem_desc.type = cudaExternalMemoryHandleTypeD3D12Resource;
    mem_desc.handle.win32.handle = nt_handle;
    mem_desc.size = allocation_size_bytes;
    mem_desc.flags = cudaExternalMemoryDedicated;

    const cudaError_t import_err = cudaImportExternalMemory(&ext_mem_, &mem_desc);
    // Always close the NT handle once imported (or on failure) per CUDA Programming Guide 6.2.16.3.
    CloseHandle(static_cast<HANDLE>(nt_handle));
    GRASS_CUDA_CHECK(import_err);

    cudaExternalMemoryBufferDesc buf_desc{};
    buf_desc.offset = offset_bytes;
    buf_desc.size = mapped_size_bytes;
    buf_desc.flags = 0;

    const cudaError_t map_err = cudaExternalMemoryGetMappedBuffer(&mapped_ptr_, ext_mem_, &buf_desc);
    if (map_err != cudaSuccess) {
        cudaDestroyExternalMemory(ext_mem_);
        ext_mem_ = nullptr;
        GRASS_CUDA_CHECK(map_err);
    }

    mapped_size_ = mapped_size_bytes;
}

CudaExternalBuffer::~CudaExternalBuffer() {
    release();
}

CudaExternalBuffer::CudaExternalBuffer(CudaExternalBuffer&& other) noexcept
    : ext_mem_(other.ext_mem_), mapped_ptr_(other.mapped_ptr_), mapped_size_(other.mapped_size_) {
    other.ext_mem_ = nullptr;
    other.mapped_ptr_ = nullptr;
    other.mapped_size_ = 0;
}

CudaExternalBuffer& CudaExternalBuffer::operator=(CudaExternalBuffer&& other) noexcept {
    if (this != &other) {
        release();
        ext_mem_ = other.ext_mem_;
        mapped_ptr_ = other.mapped_ptr_;
        mapped_size_ = other.mapped_size_;
        other.ext_mem_ = nullptr;
        other.mapped_ptr_ = nullptr;
        other.mapped_size_ = 0;
    }
    return *this;
}

void CudaExternalBuffer::release() noexcept {
    // Mapped buffer pointer must be freed before destroying external memory object.
    if (mapped_ptr_) {
        cudaFree(mapped_ptr_);
        mapped_ptr_ = nullptr;
    }
    if (ext_mem_) {
        cudaDestroyExternalMemory(ext_mem_);
        ext_mem_ = nullptr;
    }
    mapped_size_ = 0;
}

// ---------------------------------------------------------------------------
// CudaExternalFence (DX12 D3D12_FENCE_FLAG_SHARED import)
// ---------------------------------------------------------------------------
CudaExternalFence::CudaExternalFence(void* nt_handle) {
    if (!nt_handle) {
        throw std::invalid_argument("CudaExternalFence: null NT handle");
    }

    cudaExternalSemaphoreHandleDesc sem_desc{};
    sem_desc.type = cudaExternalSemaphoreHandleTypeD3D12Fence;
    sem_desc.handle.win32.handle = nt_handle;
    sem_desc.flags = 0;

    const cudaError_t err = cudaImportExternalSemaphore(&ext_sem_, &sem_desc);
    // Always close the NT handle after import per CUDA Programming Guide 6.2.16.3.5.
    CloseHandle(static_cast<HANDLE>(nt_handle));
    GRASS_CUDA_CHECK(err);
}

CudaExternalFence::~CudaExternalFence() {
    release();
}

CudaExternalFence::CudaExternalFence(CudaExternalFence&& other) noexcept
    : ext_sem_(other.ext_sem_) {
    other.ext_sem_ = nullptr;
}

CudaExternalFence& CudaExternalFence::operator=(CudaExternalFence&& other) noexcept {
    if (this != &other) {
        release();
        ext_sem_ = other.ext_sem_;
        other.ext_sem_ = nullptr;
    }
    return *this;
}

void CudaExternalFence::signalAsync(uint64_t value, cudaStream_t stream) const {
    if (!ext_sem_) {
        throw std::runtime_error("CudaExternalFence::signalAsync called on empty fence");
    }
    cudaExternalSemaphoreSignalParams params{};
    params.params.fence.value = value;
    GRASS_CUDA_CHECK(cudaSignalExternalSemaphoresAsync(&ext_sem_, &params, 1, stream));
}

void CudaExternalFence::waitAsync(uint64_t value, cudaStream_t stream) const {
    if (!ext_sem_) {
        throw std::runtime_error("CudaExternalFence::waitAsync called on empty fence");
    }
    cudaExternalSemaphoreWaitParams params{};
    params.params.fence.value = value;
    GRASS_CUDA_CHECK(cudaWaitExternalSemaphoresAsync(&ext_sem_, &params, 1, stream));
}

void CudaExternalFence::release() noexcept {
    if (ext_sem_) {
        cudaDestroyExternalSemaphore(ext_sem_);
        ext_sem_ = nullptr;
    }
}

} // namespace grass
