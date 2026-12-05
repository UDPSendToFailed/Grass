#include "core/cuda_context.h"
#include "core/dx12_context.h"
#include "render/mesh_interop.h"
#include "soil/rain_particles.h"
#include "soil/richards_solver.h"

#include <cmath>
#include <iostream>
#include <vector>

namespace {

bool require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        return false;
    }
    std::cout << "[PASS] " << msg << "\n";
    return true;
}

} // namespace

int main() {
    try {
        grass::CudaStream stream;
        bool ok = true;
        std::cout << "=== PHASE 14 CTEST: 3D CUDA RAINDROP PARTICLES & DXR BLAS/TLAS ===\n";

        grass::RichardsSolverConfig rcfg{};
        rcfg.nx = 24; rcfg.ny = 16; rcfg.nz = 24;
        rcfg.dx = 0.20f / 24.0f; rcfg.dy = 0.15f / 16.0f; rcfg.dz = 0.20f / 24.0f;
        grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
        richards.initializeUniform(-0.40f, 1.0f, stream.get());

        grass::RainParticleSim rain;
        rain.initialize(0.10f, 0.10f, 0.20f, 0.117f, stream.get());

        // 1. Dry weather -> 0 active drops
        rain.step(0.016f, 0.0f, 0.2f, 0.0f, 0.10f, 0.10f, 0.20f, 0.117f, richards, stream.get());
        ok &= require(rain.activeDrops() == 0u, "Zero active 3D raindrop particles when rainfall is 0 mm/hr");

        // 2. Heavy storm (35 mm/hr) + wind -> physical terminal velocity, wind drift, and soil collisions
        for (int s = 0; s < 30; ++s) {
            rain.step(0.020f, 35.0f, 1.5f, 0.3f, 0.10f, 0.10f, 0.20f, 0.117f, richards, stream.get());
        }
        const uint32_t hits = rain.queryHitCount(stream.get());
        std::vector<float> vx(rain.activeDrops()), vy(rain.activeDrops());
        GRASS_CUDA_CHECK(cudaMemcpyAsync(vx.data(), rain.velXDevicePtr(), vx.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
        GRASS_CUDA_CHECK(cudaMemcpyAsync(vy.data(), rain.velYDevicePtr(), vy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
        GRASS_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

        double mean_vx = 0.0, mean_vy = 0.0;
        for (size_t i = 0; i < vx.size(); ++i) { mean_vx += vx[i]; mean_vy += vy[i]; }
        mean_vx /= static_cast<double>(vx.size());
        mean_vy /= static_cast<double>(vy.size());

        std::cout << "[INFO] Storm 3D drops=" << rain.activeDrops() << ", ground_hits=" << hits
                  << ", mean_vel=(" << mean_vx << ", " << mean_vy << ") m/s\n";
        ok &= require(rain.activeDrops() > 8000u && hits > 500u && mean_vy < -4.0 && mean_vx > 0.8,
                      "3D raindrops fall at Gunn-Kinzer terminal velocity, drift with wind, and collide with live soil");

        // 3. Zero-Copy DXR 1.1 Rain BLAS + 4-instance TLAS update
        grass::Dx12Context dx12(false);
        if (dx12.supportsRaytracing1_1()) {
            const auto cinfo = grass::selectCudaDeviceByLuid(dx12.adapterInfo().luid.LowPart, dx12.adapterInfo().luid.HighPart);
            grass::ZeroCopyRtScene rt_scene(dx12, cinfo.node_mask, 16384, 1024, 24, 24, 64);
            rt_scene.updateRainMeshCuda(rain, stream.get());
            ok &= require(rt_scene.activeTlasInstances() == 4u,
                          "ZeroCopyRtScene includes 4th DXR TLAS instance for live 3D CUDA raindrops");
        } else {
            ok &= require(false, "DXR 1.1 adapter is required for 3D raindrop TLAS check");
        }

        std::cout << (ok ? "[SUCCESS] ALL PHASE 14 CHECKS PASSED!\n" : "[FAILURE] One or more Phase 14 checks failed.\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[test_phase14] Fatal error: " << e.what() << "\n";
        return 1;
    }
}
