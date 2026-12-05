#include "core/cuda_context.h"
#include "core/dx12_context.h"
#include "plant/cellular_grass.h"
#include "plant/root_system.h"
#include "render/mesh_interop.h"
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
        std::cout << "=== PHASE 13 CTEST: HIGH-CAPACITY SEEDER, WALKING FOOTPRINTS & 7x7 DXR TLAS ===\n";

        // 1. High-Capacity Seeding (> 500 new seedlings planted into a 4096-blade pool without hitting early ceiling)
        {
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 24; rcfg.ny = 16; rcfg.nz = 24;
            rcfg.dx = 0.20f / 24.0f; rcfg.dy = 0.15f / 16.0f; rcfg.dz = 0.20f / 24.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.35f, 1.0f, stream.get());

            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 4096u * 168u;
            gcfg.num_blades = 120;
            gcfg.dormant_blades = 4096u - gcfg.num_blades;
            gcfg.initial_rows = 12;
            gcfg.cross_sec_cells = 5;
            grass::CellularGrassSim sim(gcfg, grass::GrassPhysiologyParams{});
            sim.initializeBlades(0.02f, 0.111f, 0.02f, 0.0f, stream.get(), 0.16f, 0.16f, true, 0.15f, 1301u);

            grass::RootSystemConfig root_cfg{};
            root_cfg.max_nodes = 16384;
            grass::RootSystemSim roots(root_cfg, grass::RootPhysiologyParams{});
            roots.initializeCrown(0.10f, 0.105f, 0.10f, stream.get());

            uint32_t total_planted = 0;
            for (int k = 0; k < 140; ++k) {
                const float x = 0.03f + 0.14f * ((k % 10) / 9.0f);
                const float z = 0.03f + 0.14f * (((k / 10) % 14) / 13.0f);
                total_planted += sim.sowSeedsAt(x, z, 0.020f, richards, roots, stream.get(), 4, 5000u + k);
            }
            std::cout << "[INFO] High-capacity seeder planted " << total_planted << " new seedlings\n";
            ok &= require(total_planted >= 500,
                          "High-capacity seeder plants >= 500 seedlings cleanly in 4096-blade pool");
        }

        // 2. Physical Walking Footprints (alternating left/right footfalls compact soil <= 6 mm & bend blades)
        {
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 32; rcfg.ny = 16; rcfg.nz = 32;
            rcfg.dx = 0.20f / 32.0f; rcfg.dy = 0.15f / 16.0f; rcfg.dz = 0.20f / 32.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.40f, 1.0f, stream.get());
            std::vector<float> surf_before;
            richards.downloadSurfaceHeight(surf_before, stream.get());

            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 32768; gcfg.num_blades = 64; gcfg.dormant_blades = 0;
            gcfg.initial_rows = 16; gcfg.cross_sec_cells = 5;
            grass::CellularGrassSim sim(gcfg, grass::GrassPhysiologyParams{});
            sim.initializeBlades(0.02f, 0.111f, 0.02f, 0.0f, stream.get(), 0.16f, 0.16f, true, 0.15f, 1302u);

            grass::GrassEnvironment env{};
            env.crown_water_potential_pa = -1.1e6f; // Slightly dry turf so plastic crease records clearly
            env.live_surface_y = richards.surfaceHeightDevicePtr();
            env.terrain_nx = rcfg.nx; env.terrain_nz = rcfg.nz;
            env.terrain_width_m = 0.20f; env.terrain_length_m = 0.20f; env.soil_depth_m = 0.15f;
            for (int s = 0; s < 10; ++s) sim.step(0.1f, env, stream.get(), 0.03f);

            // Simulate 6 walking footsteps across the plot
            for (int step = 0; step < 6; ++step) {
                const float fx = 0.04f + 0.022f * step;
                const float fz = 0.10f + ((step % 2 == 0) ? -0.025f : 0.025f);
                richards.applyStompImpulse(fx, fz, 0.055f, 680.0f, stream.get());
                sim.applyStompTrample(fx, fz, 0.065f, 680.0f, stream.get());
            }

            std::vector<float> surf_after, comp;
            richards.downloadSurfaceHeight(surf_after, stream.get());
            richards.downloadCompaction(comp, stream.get());
            float max_dep_mm = 0.0f, max_comp = 0.0f;
            for (size_t i = 0; i < surf_after.size(); ++i) {
                max_dep_mm = std::max(max_dep_mm, (surf_before[i] - surf_after[i]) * 1000.0f);
                max_comp = std::max(max_comp, comp[i]);
            }
            const float mean_bend = sim.queryMeanPlasticBend(stream.get());
            std::cout << "[INFO] 6-step walk footprint: max_dep=" << max_dep_mm
                      << " mm, max_comp=" << max_comp << ", mean_blade_bend=" << mean_bend << "\n";
            ok &= require(max_dep_mm > 0.5f && max_dep_mm <= 6.2f && max_comp > 0.35f && mean_bend > 0.01f,
                          "Walking footsteps compact soil (<= 6 mm depression, comp > 0.35) and bend grass blades");
        }

        // 3. 7x7 Hardware-Instanced DXR 1.1 Meadow TLAS
        {
            grass::Dx12Context dx12(false);
            if (dx12.supportsRaytracing1_1()) {
                const auto cinfo = grass::selectCudaDeviceByLuid(dx12.adapterInfo().luid.LowPart, dx12.adapterInfo().luid.HighPart);
                grass::ZeroCopyRtScene rt_scene(dx12, cinfo.node_mask, 16384, 1024, 24, 24, 64);
                rt_scene.setMeadowTiling(true, 0.20f);
                std::cout << "[INFO] 7x7 Meadow TLAS active instances=" << rt_scene.activeTlasInstances() << "\n";
                ok &= require(rt_scene.activeTlasInstances() >= 51,
                              "ZeroCopyRtScene configures >= 51 DXR TLAS instances (hero soil+grass+roots+rain + 48 meadow tiles)");
            } else {
                ok &= require(false, "DXR 1.1 adapter is required for TLAS meadow check");
            }
        }

        std::cout << (ok ? "[SUCCESS] ALL PHASE 13 CHECKS PASSED!\n" : "[FAILURE] One or more Phase 13 checks failed.\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[test_phase13] Fatal error: " << e.what() << "\n";
        return 1;
    }
}
