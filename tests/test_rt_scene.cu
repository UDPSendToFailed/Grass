#include "render/mesh_interop.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("ZeroCopyRtScene CTest failed: " + msg);
    }
}

void executeAndWait(const grass::Dx12Context& dx12, ID3D12GraphicsCommandList4* cmd_list) {
    if (FAILED(cmd_list->Close())) {
        throw std::runtime_error("CommandList::Close failed");
    }
    ID3D12CommandList* lists[] = {cmd_list};
    dx12.commandQueue()->ExecuteCommandLists(1, lists);

    Microsoft::WRL::ComPtr<ID3D12Fence> fence;
    dx12.device()->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    dx12.commandQueue()->Signal(fence.Get(), 1);
    HANDLE evt = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    fence->SetEventOnCompletion(1, evt);
    WaitForSingleObject(evt, INFINITE);
    CloseHandle(evt);
}

} // namespace

int main() {
    try {
        grass::Dx12Context dx12(false);
        require(dx12.supportsRaytracing1_1(), "DXR 1.1 required");

        const auto& adapter = dx12.adapterInfo();
        const grass::CudaDeviceInfo cuda_info =
            grass::selectCudaDeviceByLuid(adapter.luid.LowPart, adapter.luid.HighPart);
        grass::CudaStream stream;

        // 1. Spin up full coupled simulation stack (Phases 1 + 2 + 3 + 4)
        grass::RichardsSolverConfig rcfg{};
        rcfg.nx = 16; rcfg.ny = 12; rcfg.nz = 16;
        rcfg.dx = 0.20f / 16.0f; rcfg.dy = 0.15f / 12.0f; rcfg.dz = 0.20f / 16.0f;
        grass::RichardsSolver3D soil(rcfg, grass::SoilHydraulicParams::loam());
        soil.initializeUniform(-0.3f, 1.0f, stream.get());

        const uint32_t soil_mesh_nx = 24;
        const uint32_t soil_mesh_nz = 24;

        grass::CellularGrassConfig gcfg{};
        gcfg.max_cells = 1024; gcfg.num_blades = 3; gcfg.initial_rows = 12; gcfg.cross_sec_cells = 5;
        grass::GrassPhysiologyParams gphys{};
        gphys.lockhart_extensibility = 1.8e-6f;
        gphys.xylem_conductance = 2.0e-13f;
        grass::CellularGrassSim grass_sim(gcfg, gphys);
        grass_sim.initializeBlades(0.08f, 0.115f, 0.10f, 0.02f, stream.get());

        grass::RootSystemConfig root_cfg{};
        root_cfg.max_nodes = 1024; root_cfg.initial_roots = 6;
        grass::RootSystemSim root_sim(root_cfg, grass::RootPhysiologyParams{});
        root_sim.initializeCrown(0.10f, 0.115f, 0.10f, stream.get());

        // 2. Create ZeroCopyRtScene with fixed-capacity DX12 shared heaps + DXR 1.1 BLAS/TLAS
        grass::ZeroCopyRtScene rt_scene(dx12, cuda_info.node_mask,
                                        gcfg.max_cells, root_cfg.max_nodes,
                                        soil_mesh_nx, soil_mesh_nz);

        Microsoft::WRL::ComPtr<ID3D12CommandAllocator> alloc;
        Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList4> cmd;
        dx12.device()->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc));
        dx12.device()->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&cmd));

        // 3. Frame 0: Full BLAS + TLAS build on RT Cores
        rt_scene.updateSoilMeshCuda(soil, 0.85f, stream.get());
        rt_scene.updateGrassMeshCuda(grass_sim, 0.20f, stream.get());
        rt_scene.updateRootMeshCuda(root_sim, 0.20f, stream.get());
        rt_scene.syncAndUpdateAccelerationStructures(dx12, cmd.Get(), stream.get(), /*force_full_rebuild=*/false);
        executeAndWait(dx12, cmd.Get());
        require(rt_scene.blasBuilt(), "Initial BLAS build must succeed");

        // Verify all shared-vertex curved Lolium strip & litter vertices are finite (zero NaNs -> glitch-free PERFORM_UPDATE!)
        std::vector<grass::RtVertex> h_grass(rt_scene.grassStats().vertex_count);
        dx12.readbackBuffer(rt_scene.grassVertexBuffer(), D3D12_RESOURCE_STATE_COMMON,
                            h_grass.data(), h_grass.size() * sizeof(grass::RtVertex));
        float max_y_before = -1e9f;
        for (const auto& v : h_grass) {
            require(std::isfinite(v.px) && std::isfinite(v.py) && std::isfinite(v.pz),
                    "Grass/litter strip vertex must be finite (no NaN/Inf)");
            if (v.py > max_y_before) max_y_before = v.py;
        }
        require(max_y_before > 0.125f, "Active curved Lolium blade strips must extend above crown");

        // 4. Frame 1: Step simulation + mow grass -> in-place BLAS refit (PERFORM_UPDATE) with locked topology!
        rt_scene.waitForDx12OnCuda(dx12, stream.get());
        grass::GrassEnvironment env{};
        env.wind_x = 1.0f;
        for (int s = 0; s < 10; ++s) {
            grass_sim.step(0.05f, env, stream.get());
        }
        grass_sim.shearAtHeight(0.123f, stream.get(), /*delete_cut_cells=*/true);

        rt_scene.updateSoilMeshCuda(soil, 0.70f, stream.get());
        rt_scene.updateGrassMeshCuda(grass_sim, 0.20f, stream.get());
        rt_scene.updateRootMeshCuda(root_sim, 0.20f, stream.get());

        alloc->Reset();
        cmd->Reset(alloc.Get(), nullptr);
        rt_scene.syncAndUpdateAccelerationStructures(dx12, cmd.Get(), stream.get(), /*force_full_rebuild=*/false);
        executeAndWait(dx12, cmd.Get());

        // Verify mowed blade strips cleanly shortened while keeping 100% finite vertices during in-place refit
        dx12.readbackBuffer(rt_scene.grassVertexBuffer(), D3D12_RESOURCE_STATE_COMMON,
                            h_grass.data(), h_grass.size() * sizeof(grass::RtVertex));
        float max_y_after = -1e9f;
        for (const auto& v : h_grass) {
            require(std::isfinite(v.px) && std::isfinite(v.py) && std::isfinite(v.pz),
                    "Post-mow grass/litter vertex must remain finite during PERFORM_UPDATE");
            if (v.py > max_y_after) max_y_after = v.py;
        }
        require(max_y_after < max_y_before - 0.004f && max_y_after <= 0.125f,
                "Mowed curved blade strips did not shorten cleanly during in-place BLAS refit");

        std::cout << "[test_rt_scene] PASSED (DXR 1.1 BLAS+TLAS build & in-place refit: max blade Y "
                  << max_y_before << " m -> " << max_y_after << " m after mow)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[test_rt_scene] FAILED: " << e.what() << "\n";
        return 1;
    }
}
