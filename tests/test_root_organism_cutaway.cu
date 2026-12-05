#include "core/cuda_context.h"
#include "core/dx12_context.h"
#include "plant/cellular_grass.h"
#include "plant/root_system.h"
#include "render/mesh_interop.h"
#include "soil/mpm_soil.h"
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
        std::cout << "=== PHASE 16 CTEST: ONE-ORGANISM ROOT-SHOOT COUPLING & CUTAWAY EXPOSURE ===\n";

        // 1. Per-crown linking + Defoliation/Mowing root halting & dieback
        {
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 16; rcfg.ny = 16; rcfg.nz = 16;
            rcfg.dx = 0.20f / 16.0f; rcfg.dy = 0.15f / 16.0f; rcfg.dz = 0.20f / 16.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.40f, 1.0f, stream.get());

            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 2048;
            gcfg.num_blades = 2;
            gcfg.dormant_blades = 0;
            gcfg.initial_rows = 12;
            gcfg.cross_sec_cells = 5;
            grass::CellularGrassSim grass(gcfg, grass::GrassPhysiologyParams{});
            grass.initializeBlades(0.05f, 0.111f, 0.10f, 0.10f, stream.get(),
                                   0.0f, 0.0f, true, 0.15f, 1601u);

            const auto gsnap = grass.downloadSnapshot(stream.get());
            const uint32_t cpb = gcfg.initial_rows * gcfg.cross_sec_cells;
            const uint32_t mid = gcfg.cross_sec_cells / 2;
            std::vector<float> cx = {gsnap.px[mid], gsnap.px[cpb + mid]};
            std::vector<float> cy = {gsnap.py[mid] - 0.001f, gsnap.py[cpb + mid] - 0.001f};
            std::vector<float> cz = {gsnap.pz[mid], gsnap.pz[cpb + mid]};
            std::vector<int32_t> bids = {0, 1};

            grass::RootSystemConfig root_cfg{};
            root_cfg.max_nodes = 8192;
            grass::RootPhysiologyParams rphys{};
            rphys.growth_rate_m_s = 8.0e-4f;
            rphys.lateral_branch_prob = 0.35f;
            grass::RootSystemSim roots(root_cfg, rphys);
            roots.setLinkedBladeCapacity(grass.totalBladeCapacity());
            roots.initializeMultipleCrowns(cx, cy, cz, 3, stream.get(), bids);

            // Grow healthy root networks for both linked blades
            for (int k = 0; k < 20; ++k) {
                roots.stepCoupled(0.30f, -0.35e6f, richards, stream.get(), 1.0f,
                                  grass.bladeCarbonExportDevicePtr(), grass.bladeActiveDevicePtr(),
                                  grass.totalBladeCapacity());
            }
            const auto grown = roots.downloadSnapshot(stream.get());
            uint32_t active_before = 0;
            for (uint8_t a : grown.active) active_before += (a ? 1u : 0u);
            std::cout << "[INFO] Linked root nodes after healthy growth: " << active_before << "\n";
            ok &= require(active_before > 20u, "Linked crowns branched into >20 active root nodes");

            // Check per-blade root feedback buffers populated on device
            std::vector<float> b_psi(2, 0.0f), b_o2(2, 0.0f);
            GRASS_CUDA_CHECK(cudaMemcpyAsync(b_psi.data(), roots.bladeWaterPsiDevicePtr(), 2 * sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
            GRASS_CUDA_CHECK(cudaMemcpyAsync(b_o2.data(), roots.bladeO2DevicePtr(), 2 * sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
            GRASS_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            ok &= require(b_psi[0] < 0.0f && b_psi[1] < 0.0f && b_o2[0] > 0.05f,
                          "Per-blade root water potential and O2 feedback populated");

            // Scalp blade 0 near ground (x < 0.10) via 3D snipSphere while leaving blade 1 intact
            grass.snipSphere(cx[0], cy[0] + 0.005f, cz[0], 0.03f, stream.get());

            grass::GrassEnvironment genv{};
            genv.sunlight_intensity = 1.0f;
            genv.air_temp_c = 22.0f;
            genv.soil_depth_m = 0.15f;
            genv.blade_root_water_psi_pa = roots.bladeWaterPsiDevicePtr();
            genv.blade_root_nitrate_s = roots.bladeNitrateDevicePtr();
            genv.blade_root_o2_frac = roots.bladeO2DevicePtr();
            genv.linked_blade_count = roots.linkedBladeCapacity();

            for (int k = 0; k < 25; ++k) {
                grass.step(0.5f, genv, stream.get(), 0.02f);
                roots.stepCoupled(1.0f, -0.35e6f, richards, stream.get(), 1.0f,
                                  grass.bladeCarbonExportDevicePtr(), grass.bladeActiveDevicePtr(),
                                  grass.totalBladeCapacity());
            }

            std::vector<float> c_exp(2, 1.0f);
            GRASS_CUDA_CHECK(cudaMemcpyAsync(c_exp.data(), grass.bladeCarbonExportDevicePtr(), 2 * sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
            GRASS_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            std::cout << "[INFO] Carbon export after scalping blade 0: blade0=" << c_exp[0] << " blade1=" << c_exp[1] << "\n";
            ok &= require(c_exp[0] < c_exp[1] && c_exp[0] < 0.25f,
                          "Scalped blade 0 drops carbon export below halting threshold (< 0.25) while intact blade 1 stays higher");

            const auto post_mow = roots.downloadSnapshot(stream.get());
            uint32_t b0_roots = 0, b1_roots = 0;
            for (uint32_t i = 0; i < post_mow.total_nodes; ++i) {
                if (!post_mow.active[i]) continue;
                if (post_mow.px[i] < 0.10f) ++b0_roots;
                else ++b1_roots;
            }
            std::cout << "[INFO] Surviving roots after defoliation shock: blade0=" << b0_roots << " blade1=" << b1_roots << "\n";
            ok &= require(b0_roots < b1_roots,
                          "Defoliation starvation prunes scalped blade 0 fine roots relative to intact blade 1");
        }

        // 2. Tillering spawns new adventitious nodal roots
        {
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 16; rcfg.ny = 16; rcfg.nz = 16;
            rcfg.dx = 0.20f / 16.0f; rcfg.dy = 0.15f / 16.0f; rcfg.dz = 0.20f / 16.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.35f, 1.0f, stream.get());

            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 2048;
            gcfg.num_blades = 1;
            gcfg.dormant_blades = 3;
            gcfg.initial_rows = 12;
            gcfg.cross_sec_cells = 5;
            grass::CellularGrassSim grass(gcfg, grass::GrassPhysiologyParams{});
            grass.initializeBlades(0.10f, 0.111f, 0.10f, 0.0f, stream.get(),
                                   0.0f, 0.0f, true, 0.15f, 1602u);

            grass::RootSystemConfig root_cfg{};
            root_cfg.max_nodes = 4096;
            grass::RootSystemSim roots(root_cfg, grass::RootPhysiologyParams{});
            roots.setLinkedBladeCapacity(grass.totalBladeCapacity());
            roots.initializeMultipleCrowns({0.10f}, {0.110f}, {0.10f}, 3, stream.get(), {0});

            grass::GrassEnvironment genv{};
            genv.sunlight_intensity = 1.0f;
            genv.air_temp_c = 20.0f;
            genv.crown_water_potential_pa = -0.25e6f;
            genv.soil_depth_m = 0.15f;

            uint32_t spawned_tillers = 0;
            for (int k = 0; k < 5; ++k) {
                grass.step(0.25f, genv, stream.get(), 0.02f);
                std::vector<float> tx, ty, tz;
                std::vector<int32_t> tbids;
                grass.consumeNewlyTilleredCrowns(tx, ty, tz, tbids, stream.get());
                if (!tx.empty()) {
                    spawned_tillers += static_cast<uint32_t>(tx.size());
                    roots.spawnNodalRootsForBlades(tx, ty, tz, tbids, 2u, stream.get());
                }
            }
            const auto tsnap = roots.downloadSnapshot(stream.get());
            std::cout << "[INFO] Spawned tillers=" << spawned_tillers << ", total root nodes=" << tsnap.total_nodes << "\n";
            ok &= require(spawned_tillers > 0 && tsnap.total_nodes > 4u,
                          "Newly sprouted axillary tillers spawn linked adventitious nodal roots");
        }

        // 3. Cutaway recessed soil wall exposes connected roots in [z_soil, z_cut]
        {
            grass::Dx12Context dx12(false);
            const auto& adapter = dx12.adapterInfo();
            const uint32_t cuda_mask = grass::selectCudaDeviceByLuid(adapter.luid.LowPart, adapter.luid.HighPart).node_mask;

            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 16; rcfg.ny = 16; rcfg.nz = 16;
            rcfg.dx = 0.20f / 16.0f; rcfg.dy = 0.15f / 16.0f; rcfg.dz = 0.20f / 16.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.40f, 1.0f, stream.get());

            const uint32_t soil_mesh_nx = 24;
            const uint32_t soil_mesh_nz = 24;
            const float plot_length_m = 0.20f;

            grass::RootSystemConfig root_cfg{};
            root_cfg.max_nodes = 1024;
            grass::RootSystemSim roots(root_cfg, grass::RootPhysiologyParams{});
            // Place a crown right inside the 2.2 cm cutaway exposure band [0.128, 0.150] for cutaway_z = 0.75 (0.150 m)
            roots.initializeCrown(0.10f, 0.110f, 0.142f, stream.get());

            grass::ZeroCopyRtScene rt_scene(dx12, cuda_mask, 1024, root_cfg.max_nodes, soil_mesh_nx, soil_mesh_nz, 16);
            rt_scene.updateSoilMeshCuda(richards, 0.75f, stream.get());
            rt_scene.updateRootMeshCuda(roots, 0.75f * plot_length_m, stream.get());
            GRASS_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

            // Verify root vertices at z ~ 0.142 m are valid (not NaN) while cutaway soil face is recessed behind ~0.128 m
            const uint32_t root_vb_bytes = root_cfg.max_nodes * 8u * sizeof(grass::RtVertex);
            std::vector<grass::RtVertex> rverts(root_cfg.max_nodes * 8u);
            dx12.readbackBuffer(rt_scene.rootVertexBuffer(), D3D12_RESOURCE_STATE_COMMON, rverts.data(), root_vb_bytes);

            uint32_t valid_root_verts = 0;
            for (size_t i = 0; i < 64; ++i) {
                if (!std::isnan(rverts[i].px) && rverts[i].pz > 0.130f && rverts[i].pz <= 0.151f) {
                    ++valid_root_verts;
                }
            }
            std::cout << "[INFO] Valid exposed root vertices in cutaway band [0.130, 0.151]: " << valid_root_verts << "\n";
            ok &= require(valid_root_verts > 0,
                          "Cutaway slice keeps root geometry valid behind cutaway glass");

            // Verify front wall pad0 == 1.0 at cutaway 0.75, and pad0 == 0.0 (100% opaque solid dirt) at cutaway 1.0
            const uint32_t front_offset = soil_mesh_nx * soil_mesh_nz;
            std::vector<grass::RtVertex> sverts(front_offset + soil_mesh_nx * 24u);
            dx12.readbackBuffer(rt_scene.soilVertexBuffer(), D3D12_RESOURCE_STATE_COMMON,
                                sverts.data(), static_cast<uint32_t>(sverts.size() * sizeof(grass::RtVertex)));
            const float pad_cut = sverts[front_offset].pad0;

            rt_scene.updateSoilMeshCuda(richards, 1.0f, stream.get());
            GRASS_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            dx12.readbackBuffer(rt_scene.soilVertexBuffer(), D3D12_RESOURCE_STATE_COMMON,
                                sverts.data(), static_cast<uint32_t>(sverts.size() * sizeof(grass::RtVertex)));
            const float pad_full = sverts[front_offset].pad0;
            ok &= require(pad_cut > 0.5f && pad_full < 0.5f,
                          "Front soil wall is cutaway glass only when cutaway < 1.0 and 100% opaque at 1.0");
        }

        // 4. Resized Plot Size (0.35 m > default 0.20 m) updates root domain bounds & nitrate uptake stays finite
        {
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 16; rcfg.ny = 16; rcfg.nz = 16;
            rcfg.dx = 0.35f / 16.0f; rcfg.dy = 0.20f / 16.0f; rcfg.dz = 0.35f / 16.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.40f, 1.0f, stream.get());

            grass::RootSystemConfig root_cfg{};
            root_cfg.max_nodes = 2048;
            grass::RootPhysiologyParams rphys{};
            rphys.growth_rate_m_s = 1.0e-3f;
            grass::RootSystemSim roots(root_cfg, rphys);
            roots.setDomainSize(0.35f, 0.20f, 0.35f);
            roots.initializeCrown(0.30f, 0.150f, 0.30f, stream.get());

            grass::RootSystemSim::CouplingResult res{};
            for (int k = 0; k < 15; ++k) {
                res = roots.stepCoupled(0.30f, -0.35e6f, richards, stream.get());
            }
            const auto rsnap = roots.downloadSnapshot(stream.get());
            ok &= require(rsnap.total_nodes > 12u && std::isfinite(res.total_nitrate_uptake_s),
                          "Resized plot domain allows roots beyond 0.20 m to grow with finite nitrate uptake");
        }

        // 5. Dead root slot recycling guarantees Scatter Seeds always spawns roots even when node_count == max_nodes
        {
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 8; rcfg.ny = 8; rcfg.nz = 8;
            rcfg.dx = 0.20f / 8.0f; rcfg.dy = 0.15f / 8.0f; rcfg.dz = 0.20f / 8.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.40f, 1.0f, stream.get());

            grass::RootSystemConfig root_cfg{};
            root_cfg.max_nodes = 64;
            root_cfg.initial_roots = 3;
            grass::RootPhysiologyParams rphys{};
            rphys.growth_rate_m_s = 6.0e-3f;
            grass::RootSystemSim roots(root_cfg, rphys);
            // Fill all 64 slots (16 crowns * 4 nodes = 64)
            std::vector<float> fcx, fcy, fcz;
            std::vector<int32_t> fbid;
            for (int c = 0; c < 16; ++c) {
                fcx.push_back(0.03f + 0.01f * c);
                fcy.push_back(0.11f);
                fcz.push_back(0.10f);
                fbid.push_back(c);
            }
            roots.initializeMultipleCrowns(fcx, fcy, fcz, 3, stream.get(), fbid);
            // Kill all 16 crowns' roots (64 slots pushed to GPU lock-free free-list while node_count == max_nodes)
            roots.uprootRootsInCylinder(0.10f, 0.10f, 0.20f, stream.get());
            // Now spawn a new seedling at (0.05, 0.112, 0.10) and step it — must grow deeply via GPU free-list!
            roots.spawnSeedlingRootsAt({0.05f}, {0.112f}, {0.10f}, stream.get(), {-1});
            for (int k = 0; k < 25; ++k) {
                roots.stepCoupled(0.25f, -0.35e6f, richards, stream.get());
            }
            const auto rsnap = roots.downloadSnapshot(stream.get());
            uint32_t active_near_seed = 0;
            float min_y = 1.0f;
            for (uint32_t i = 0; i < rsnap.total_nodes; ++i) {
                if (rsnap.active[i] && std::fabs(rsnap.px[i] - 0.05f) < 0.025f) {
                    ++active_near_seed;
                    if (rsnap.py[i] < min_y) min_y = rsnap.py[i];
                }
            }
            ok &= require(active_near_seed >= 6u && min_y < 0.098f,
                          "GPU free-list recycling lets new seedlings grow deep roots even when node_count == max_nodes");
        }

        // 6. Newly sown seedling roots actively elongate & branch deeply (never freeze as 2.5 mm stubs on step 1!)
        {
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 16; rcfg.ny = 16; rcfg.nz = 16;
            rcfg.dx = 0.20f / 16.0f; rcfg.dy = 0.15f / 16.0f; rcfg.dz = 0.20f / 16.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.40f, 1.0f, stream.get());

            grass::RootSystemConfig root_cfg{};
            root_cfg.max_nodes = 4096;
            grass::RootPhysiologyParams rphys{};
            rphys.growth_rate_m_s = 6.0e-3f;
            rphys.lateral_branch_prob = 0.28f;
            grass::RootSystemSim roots(root_cfg, rphys);
            roots.initializeCrown(0.05f, 0.110f, 0.05f, stream.get());
            roots.spawnSeedlingRootsAt({0.14f}, {0.112f}, {0.14f}, stream.get(), {-1});

            for (int k = 0; k < 30; ++k) {
                roots.stepCoupled(0.25f, -0.35e6f, richards, stream.get());
            }
            const auto rsnap = roots.downloadSnapshot(stream.get());
            uint32_t seed_nodes = 0;
            float min_seed_y = 1.0f;
            for (uint32_t i = 0; i < rsnap.total_nodes; ++i) {
                if (rsnap.active[i] && rsnap.px[i] > 0.10f && rsnap.pz[i] > 0.10f) {
                    ++seed_nodes;
                    if (rsnap.py[i] < min_seed_y) min_seed_y = rsnap.py[i];
                }
            }
            std::cout << "[INFO] Sown seedling grown root nodes=" << seed_nodes << ", min_y=" << min_seed_y << "\n";
            ok &= require(seed_nodes >= 6u && min_seed_y < 0.098f,
                          "Newly sown seedling roots elongate >1.4 cm and branch instead of freezing as 2.5 mm stubs");
        }

        if (!ok) return 1;
        std::cout << "=== PHASE 16 CTEST PASSED ===\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FATAL] " << e.what() << "\n";
        return 1;
    }
}
