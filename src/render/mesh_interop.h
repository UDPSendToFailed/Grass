#pragma once

#include "core/cuda_context.h"
#include "core/dx12_context.h"
#include "plant/cellular_grass.h"
#include "plant/root_system.h"
#include "soil/rain_particles.h"
#include "soil/richards_solver.h"

#include <cstdint>

namespace grass {

// 48-byte GPU vertex written directly by CUDA into DX12 shared heaps (zero CPU copy).
struct alignas(16) RtVertex {
    float px, py, pz, pad0;
    float nx, ny, nz, pad1;
    // attr: x = turgor_norm / moisture, y = chlorophyll / roughness, z = material_id (0=soil,1=grass,2=root), w = cell_hash
    float attr0, attr1, attr2, attr3;
};

struct FixedMeshStats {
    uint32_t vertex_count = 0;
    uint32_t index_count = 0;
    uint32_t triangle_count = 0;
};

// Manages fixed-capacity CUDA-DX12 shared vertex/index buffers + DXR 1.1 BLAS/TLAS.
// Inactive (unborn/mowed) cells emit NaN vertices so DXR hardware skips them while
// keeping topology 100% locked for fast in-place BLAS refits (PERFORM_UPDATE).
class ZeroCopyRtScene {
public:
    ZeroCopyRtScene(const Dx12Context& dx12,
                    uint32_t cuda_node_mask,
                    uint32_t max_grass_cells,
                    uint32_t max_root_nodes,
                    uint32_t soil_grid_nx,
                    uint32_t soil_grid_nz,
                    uint32_t max_grass_blades = 512);
    ~ZeroCopyRtScene();

    ZeroCopyRtScene(const ZeroCopyRtScene&) = delete;
    ZeroCopyRtScene& operator=(const ZeroCopyRtScene&) = delete;

    // CUDA kernels mutate DX12 shared vertex buffers directly in VRAM (zero CPU readback).
    void updateGrassMeshCuda(const CellularGrassSim& grass, float max_z_m, cudaStream_t stream);
    void updateRootMeshCuda(const RootSystemSim& roots, float max_z_m, cudaStream_t stream);
    void updateSoilMeshCuda(const RichardsSolver3D& richards,
                            float cutaway_z_fraction,
                            cudaStream_t stream);
    void updateRainMeshCuda(const RainParticleSim& rain, cudaStream_t stream);

    // Synchronize CUDA -> DX12 via shared fence and build/refit DXR 1.1 BLAS + TLAS on GPU.
    void syncAndUpdateAccelerationStructures(const Dx12Context& dx12,
                                             ID3D12GraphicsCommandList4* cmd_list,
                                             cudaStream_t stream,
                                             bool force_full_rebuild = false);

    // Wait on CUDA side for DX12 to finish reading before next CUDA frame mutation.
    void waitForDx12OnCuda(const Dx12Context& dx12, cudaStream_t stream);

    ID3D12Resource* tlasResource() const noexcept { return tlas_res_.Get(); }
    ID3D12Resource* grassVertexBuffer() const noexcept { return grass_vb_.resource.Get(); }
    ID3D12Resource* grassIndexBuffer() const noexcept { return grass_ib_.resource.Get(); }
    ID3D12Resource* rootVertexBuffer() const noexcept { return root_vb_.resource.Get(); }
    ID3D12Resource* rootIndexBuffer() const noexcept { return root_ib_.resource.Get(); }
    ID3D12Resource* soilVertexBuffer() const noexcept { return soil_vb_.resource.Get(); }
    ID3D12Resource* soilIndexBuffer() const noexcept { return soil_ib_.resource.Get(); }

    FixedMeshStats grassStats() const noexcept { return grass_stats_; }
    FixedMeshStats rootStats() const noexcept { return root_stats_; }
    FixedMeshStats soilStats() const noexcept { return soil_stats_; }

    // Phase 13: Toggle 7x7 DXR TLAS hardware-instanced surrounding meadow (zero extra cell sim cost!)
    void setMeadowTiling(bool enabled, float tile_size_m);
    uint32_t activeTlasInstances() const noexcept { return active_tlas_instances_; }

    bool blasBuilt() const noexcept { return blas_initialized_; }

private:
    struct BlasResources {
        Microsoft::WRL::ComPtr<ID3D12Resource> result;
        Microsoft::WRL::ComPtr<ID3D12Resource> scratch;
        D3D12_RAYTRACING_GEOMETRY_DESC geom_desc{};
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
    };

    void initStaticIndexBuffers(cudaStream_t stream);
    void allocateAccelerationStructures(const Dx12Context& dx12);
    void createBlasForMesh(const Dx12Context& dx12,
                           ID3D12Resource* vb, uint32_t vcount,
                           ID3D12Resource* ib, uint32_t icount,
                           BlasResources& out_blas);

    uint32_t max_grass_cells_ = 0;
    uint32_t max_grass_blades_ = 512;
    uint32_t max_root_nodes_ = 0;
    uint32_t soil_nx_ = 0;
    uint32_t soil_nz_ = 0;

    FixedMeshStats grass_stats_{};
    FixedMeshStats root_stats_{};
    FixedMeshStats soil_stats_{};
    FixedMeshStats rain_stats_{};

    // Shared DX12 buffers + CUDA zero-copy mappings
    SharedDx12Buffer grass_vb_, grass_ib_;
    SharedDx12Buffer root_vb_, root_ib_;
    SharedDx12Buffer soil_vb_, soil_ib_;
    SharedDx12Buffer rain_vb_, rain_ib_;

    CudaExternalBuffer cuda_grass_vb_, cuda_grass_ib_;
    CudaExternalBuffer cuda_root_vb_, cuda_root_ib_;
    CudaExternalBuffer cuda_soil_vb_, cuda_soil_ib_;
    CudaExternalBuffer cuda_rain_vb_, cuda_rain_ib_;

    // Bidirectional GPU-GPU sync fence
    SharedDx12Fence shared_fence_;
    CudaExternalFence cuda_fence_;
    uint64_t fence_val_ = 0;

    // DXR 1.1 BLAS (grass, roots, soil, rain) + TLAS
    BlasResources grass_blas_;
    BlasResources root_blas_;
    BlasResources soil_blas_;
    BlasResources rain_blas_;
    Microsoft::WRL::ComPtr<ID3D12Resource> tlas_res_;
    Microsoft::WRL::ComPtr<ID3D12Resource> tlas_scratch_;
    Microsoft::WRL::ComPtr<ID3D12Resource> instance_descs_;
    bool blas_initialized_ = false;
    uint32_t active_tlas_instances_ = 4;
};

} // namespace grass
