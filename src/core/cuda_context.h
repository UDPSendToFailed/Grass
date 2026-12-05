#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace grass {

inline void checkCuda(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("CUDA error (") + cudaGetErrorName(err) + "): " +
            cudaGetErrorString(err) + " at " + file + ":" + std::to_string(line) +
            " [" + expr + "]");
    }
}

#define GRASS_CUDA_CHECK(expr) ::grass::checkCuda((expr), #expr, __FILE__, __LINE__)

struct CudaDeviceInfo {
    int device_id = -1;
    std::string name;
    int major = 0;
    int minor = 0;
    int sm_count = 0;
    size_t total_global_mem = 0;
    uint32_t luid_low = 0;
    int32_t luid_high = 0;
    uint32_t node_mask = 0;
};

// Selects a CUDA device matching a specific DXGI Adapter LUID (or device 0 if luid_low==0 && luid_high==0).
CudaDeviceInfo selectCudaDeviceByLuid(uint32_t luid_low, int32_t luid_high);

// RAII non-blocking CUDA stream (avoids implicit sync with legacy default stream 0).
class CudaStream {
public:
    CudaStream();
    ~CudaStream();

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    CudaStream(CudaStream&& other) noexcept;
    CudaStream& operator=(CudaStream&& other) noexcept;

    cudaStream_t get() const noexcept { return stream_; }
    void synchronize() const;

private:
    cudaStream_t stream_ = nullptr;
};

// RAII 1D GPU buffer for Structure-of-Arrays (SoA) simulation state.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t count) { allocate(count); }
    ~DeviceBuffer() { reset(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    void allocate(size_t count) {
        reset();
        if (count == 0) return;
        GRASS_CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
        count_ = count;
    }

    void reset() noexcept {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    void zeroAsync(cudaStream_t stream) {
        if (ptr_ && count_ > 0) {
            GRASS_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, count_ * sizeof(T), stream));
        }
    }

    void uploadAsync(const T* host_src, size_t count, cudaStream_t stream) {
        if (count > count_) {
            throw std::out_of_range("DeviceBuffer::uploadAsync exceeds allocated capacity");
        }
        if (count == 0) return;
        GRASS_CUDA_CHECK(cudaMemcpyAsync(ptr_, host_src, count * sizeof(T), cudaMemcpyHostToDevice, stream));
    }

    void downloadAsync(T* host_dst, size_t count, cudaStream_t stream) const {
        if (count > count_) {
            throw std::out_of_range("DeviceBuffer::downloadAsync exceeds allocated capacity");
        }
        if (count == 0) return;
        GRASS_CUDA_CHECK(cudaMemcpyAsync(host_dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return count_; }
    size_t sizeBytes() const noexcept { return count_ * sizeof(T); }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

// RAII CUDA import of a DX12 D3D12_HEAP_FLAG_SHARED committed resource.
// Takes ownership of closing the Win32 NT handle after cudaImportExternalMemory
// as required by CUDA C++ Programming Guide section 6.2.16.3.
class CudaExternalBuffer {
public:
    CudaExternalBuffer() = default;
    CudaExternalBuffer(void* nt_handle, size_t allocation_size_bytes, size_t mapped_size_bytes, size_t offset_bytes = 0);
    ~CudaExternalBuffer();

    CudaExternalBuffer(const CudaExternalBuffer&) = delete;
    CudaExternalBuffer& operator=(const CudaExternalBuffer&) = delete;
    CudaExternalBuffer(CudaExternalBuffer&& other) noexcept;
    CudaExternalBuffer& operator=(CudaExternalBuffer&& other) noexcept;

    void* devicePtr() const noexcept { return mapped_ptr_; }
    size_t sizeBytes() const noexcept { return mapped_size_; }

private:
    void release() noexcept;

    cudaExternalMemory_t ext_mem_ = nullptr;
    void* mapped_ptr_ = nullptr;
    size_t mapped_size_ = 0;
};

// RAII CUDA import of a DX12 D3D12_FENCE_FLAG_SHARED fence.
// Takes ownership of closing the Win32 NT handle after cudaImportExternalSemaphore.
class CudaExternalFence {
public:
    CudaExternalFence() = default;
    explicit CudaExternalFence(void* nt_handle);
    ~CudaExternalFence();

    CudaExternalFence(const CudaExternalFence&) = delete;
    CudaExternalFence& operator=(const CudaExternalFence&) = delete;
    CudaExternalFence(CudaExternalFence&& other) noexcept;
    CudaExternalFence& operator=(CudaExternalFence&& other) noexcept;

    void signalAsync(uint64_t value, cudaStream_t stream) const;
    void waitAsync(uint64_t value, cudaStream_t stream) const;

private:
    void release() noexcept;

    cudaExternalSemaphore_t ext_sem_ = nullptr;
};

} // namespace grass
