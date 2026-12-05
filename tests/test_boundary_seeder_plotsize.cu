#include "core/cuda_context.h"
#include "plant/cellular_grass.h"
#include "plant/root_system.h"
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
        std::cout << "=== PHASE 12 CTEST: BOUNDARY STABILITY, PATCH SEEDER & CUSTOM PLOT SIZE ===\n";

        // 1. Cube-Boundary Fallen Ribbon Stability (Zero Edge Wiggling)
        {
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 24; rcfg.ny = 16; rcfg.nz = 24;
            rcfg.dx = 0.20f / 24.0f; rcfg.dy = 0.15f / 16.0f; rcfg.dz = 0.20f / 24.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.40f, 1.0f, stream.get());

            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 16384; gcfg.num_blades = 24; gcfg.dormant_blades = 0;
            gcfg.initial_rows = 16; gcfg.cross_sec_cells = 5;
            grass::CellularGrassSim sim(gcfg, grass::GrassPhysiologyParams{});
            // Place blades right along the x=0.004 edge of the soil cube
            sim.initializeBlades(0.004f, 0.111f, 0.02f, 0.0f, stream.get(), 0.008f, 0.16f, true, 0.15f, 404u);

            grass::GrassEnvironment env{};
            env.crown_water_potential_pa = -0.05e6f;
            env.live_surface_y = richards.surfaceHeightDevicePtr();
            env.terrain_nx = rcfg.nx; env.terrain_nz = rcfg.nz;
            env.terrain_width_m = 0.20f; env.terrain_length_m = 0.20f; env.soil_depth_m = 0.15f;

            sim.shearAtHeight(0.120f, stream.get(), false);
            for (int s = 0; s < 50; ++s) sim.step(0.05f, env, stream.get(), 0.03f);
            const auto s1 = sim.downloadSnapshot(stream.get());
            for (int s = 0; s < 10; ++s) sim.step(0.05f, env, stream.get(), 0.03f);
            const auto s2 = sim.downloadSnapshot(stream.get());

            float max_edge_wiggle_mm = 0.0f;
            int cnt = 0;
            const uint32_t nn = std::min(s1.total_allocated, s2.total_allocated);
            for (uint32_t i = 0; i < nn; ++i) {
                if (s1.active[i] && s2.active[i] &&
                    s1.lifecycle[i] == static_cast<uint8_t>(grass::CellLifecycleState::SettledLitter) &&
                    s2.lifecycle[i] == static_cast<uint8_t>(grass::CellLifecycleState::SettledLitter)) {
                    const float dx = s2.px[i] - s1.px[i];
                    const float dy = s2.py[i] - s1.py[i];
                    const float dz = s2.pz[i] - s1.pz[i];
                    max_edge_wiggle_mm = std::max(max_edge_wiggle_mm, std::sqrt(dx*dx + dy*dy + dz*dz) * 1000.0f);
                    ++cnt;
                }
            }
            std::cout << "[INFO] Edge-boundary settled litter (" << cnt << " cells) max wiggle: "
                      << max_edge_wiggle_mm << " mm\n";
            ok &= require(cnt > 0 && max_edge_wiggle_mm < 0.1f,
                          "Fallen ribbons next to cube boundary rest completely still (< 0.1 mm wiggle)");
        }

        // 2. Interactive Patch Seed Sower + Unified Root Spawning
        {
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 24; rcfg.ny = 16; rcfg.nz = 24;
            rcfg.dx = 0.20f / 24.0f; rcfg.dy = 0.15f / 16.0f; rcfg.dz = 0.20f / 24.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.30f, 1.0f, stream.get());

            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 32768; gcfg.num_blades = 12; gcfg.dormant_blades = 24;
            gcfg.initial_rows = 12; gcfg.cross_sec_cells = 5;
            grass::CellularGrassSim sim(gcfg, grass::GrassPhysiologyParams{});
            sim.initializeBlades(0.02f, 0.111f, 0.02f, 0.0f, stream.get(), 0.04f, 0.04f, true, 0.15f, 505u);

            grass::RootSystemConfig root_cfg{};
            root_cfg.max_nodes = 4096;
            grass::RootSystemSim roots(root_cfg, grass::RootPhysiologyParams{});
            roots.initializeCrown(0.04f, 0.105f, 0.04f, stream.get());
            const uint32_t roots_before = roots.downloadSnapshot(stream.get()).total_nodes;

            // Sow 5 new seedlings onto bare dirt at (0.14, 0.14)
            const uint32_t planted = sim.sowSeedsAt(0.14f, 0.14f, 0.025f, richards, roots, stream.get(), 5, 777u);
            const uint32_t roots_after = roots.downloadSnapshot(stream.get()).total_nodes;
            std::vector<uint8_t> ba(sim.totalBladeCapacity());
            GRASS_CUDA_CHECK(cudaMemcpyAsync(ba.data(), sim.bladeActiveDevicePtr(), ba.size(), cudaMemcpyDeviceToHost, stream.get()));
            GRASS_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            int living = 0;
            for (uint8_t v : ba) if (v == 1) ++living;

            std::cout << "[INFO] Patch seeder planted=" << planted << ", living_blades=" << living
                      << ", roots=" << roots_before << " -> " << roots_after << "\n";
            ok &= require(planted == 5 && living == 17,
                          "Scatter Seeds activates dormant slots into living juvenile coleoptiles without resetting existing blades");
            ok &= require(roots_after == roots_before + 10,
                          "Scatter Seeds spawns matching juvenile roots for every planted seedling");

            // Also verify Scatter Seeds recycles humified cell slots when cur_cells is full!
            grass::CellularGrassConfig gcfg_full{};
            gcfg_full.max_cells = 12 * 12 * 5; // Exactly full at initialization!
            gcfg_full.num_blades = 12; gcfg_full.dormant_blades = 0;
            gcfg_full.initial_rows = 12; gcfg_full.cross_sec_cells = 5;
            grass::GrassPhysiologyParams gphys_full{};
            gphys_full.litter_dpm_decay_rate = 0.25f; gphys_full.litter_rpm_decay_rate = 0.20f;
            grass::CellularGrassSim sim_full(gcfg_full, gphys_full);
            sim_full.initializeBlades(0.02f, 0.111f, 0.02f, 0.0f, stream.get(), 0.16f, 0.16f, true, 0.15f, 808u);
            grass::GrassEnvironment env_kill{};
            env_kill.air_temp_c = 45.0f;
            for (int s = 0; s < 40; ++s) sim_full.step(0.4f, env_kill, stream.get(), 0.03f);
            for (int s = 0; s < 80; ++s) sim_full.stepLitterDecomposition(1.0f, richards, stream.get());
            env_kill.air_temp_c = 20.0f;
            sim_full.step(0.1f, env_kill, stream.get(), 0.02f);
            const uint32_t recycled_planted = sim_full.sowSeedsAt(0.10f, 0.10f, 0.04f, richards, roots, stream.get(), 3, 909u);
            std::cout << "[INFO] Full-pool humified recycle sowSeedsAt planted=" << recycled_planted << "\n";
            ok &= require(recycled_planted == 3,
                          "Scatter Seeds recycles humified free-list slots even when cell_count == max_cells");
        }

        // 3. Customizable 30 cm x 30 cm Soil Plot Size
        {
            const float W = 0.30f, D = 0.18f;
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 32; rcfg.ny = 20; rcfg.nz = 32;
            rcfg.dx = W / 32.0f; rcfg.dy = D / 20.0f; rcfg.dz = W / 32.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.40f, 1.0f, stream.get());

            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 32768; gcfg.num_blades = 32; gcfg.dormant_blades = 0;
            gcfg.initial_rows = 12; gcfg.cross_sec_cells = 5;
            grass::CellularGrassSim sim(gcfg, grass::GrassPhysiologyParams{});
            sim.initializeBlades(0.012f, D * 0.74f, 0.012f, 0.0f, stream.get(), W - 0.024f, W - 0.024f, true, D, 606u);

            grass::GrassEnvironment env{};
            env.crown_water_potential_pa = -0.05e6f;
            env.live_surface_y = richards.surfaceHeightDevicePtr();
            env.terrain_nx = rcfg.nx; env.terrain_nz = rcfg.nz;
            env.terrain_width_m = W; env.terrain_length_m = W; env.soil_depth_m = D;
            for (int s = 0; s < 5; ++s) sim.step(0.1f, env, stream.get(), 0.03f);

            const auto snap = sim.downloadSnapshot(stream.get());
            float max_x = 0.0f, max_z = 0.0f;
            bool any_nan = false;
            for (uint32_t i = 0; i < snap.total_allocated; ++i) {
                if (!snap.active[i]) continue;
                if (!std::isfinite(snap.px[i]) || !std::isfinite(snap.py[i]) || !std::isfinite(snap.pz[i])) any_nan = true;
                max_x = std::max(max_x, snap.px[i]);
                max_z = std::max(max_z, snap.pz[i]);
            }
            std::cout << "[INFO] 30 cm custom plot: max_x=" << max_x * 100.0f << " cm, max_z=" << max_z * 100.0f << " cm\n";
            ok &= require(!any_nan && max_x > 0.22f && max_z > 0.22f,
                          "Custom 30 cm plot spans full [0..30 cm] domain cleanly with zero NaNs");

            // Verify large 1.0 m sparse stand computes true Beer-Lambert Basal R:FR (no 0.20 m LAD clamping!)
            grass::RichardsSolverConfig rcfg1{};
            rcfg1.nx = 32; rcfg1.ny = 16; rcfg1.nz = 32;
            rcfg1.dx = 1.0f / 32.0f; rcfg1.dy = 0.20f / 16.0f; rcfg1.dz = 1.0f / 32.0f;
            grass::RichardsSolver3D r1(rcfg1, grass::SoilHydraulicParams::loam());
            r1.initializeUniform(-0.40f, 1.0f, stream.get());
            grass::CellularGrassSim sim1(gcfg, grass::GrassPhysiologyParams{});
            sim1.initializeBlades(0.05f, 0.20f * 0.74f, 0.05f, 0.0f, stream.get(), 0.90f, 0.90f, true, 0.20f, 707u);
            grass::GrassEnvironment env1{};
            env1.crown_water_potential_pa = -0.05e6f;
            env1.live_surface_y = r1.surfaceHeightDevicePtr();
            env1.terrain_nx = rcfg1.nx; env1.terrain_nz = rcfg1.nz;
            env1.terrain_width_m = 1.0f; env1.terrain_length_m = 1.0f; env1.soil_depth_m = 0.20f;
            sim1.step(0.1f, env1, stream.get(), 0.03f);
            const auto stats1 = sim1.queryLiveStats(stream.get());
            std::cout << "[INFO] 1.0 m sparse stand Basal R:FR=" << stats1.basal_r_fr << "\n";
            ok &= require(stats1.basal_r_fr > 0.80f,
                          "1.0 m sparse stand reports realistic unshaded Basal R:FR (> 0.80) without 0.20 m LAD clamping");
        }

        std::cout << (ok ? "[SUCCESS] ALL PHASE 12 CHECKS PASSED!\n" : "[FAILURE] One or more Phase 12 checks failed.\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[test_phase12] Fatal error: " << e.what() << "\n";
        return 1;
    }
}
