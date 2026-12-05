#include "core/cuda_context.h"
#include "core/dx12_context.h"
#include "core/mcp_http_bridge.h"
#include "plant/cellular_grass.h"
#include "plant/root_system.h"
#include "render/dxr_viewer.h"
#include "render/mesh_interop.h"
#include "soil/rain_particles.h"
#include "soil/richards_solver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    try {
        bool enable_mcp = false;
        uint16_t mcp_port = 7842;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--mcp") == 0) {
                enable_mcp = true;
            } else if (std::strcmp(argv[i], "--mcp-port") == 0 && i + 1 < argc) {
                enable_mcp = true;
                const int p = std::atoi(argv[++i]);
                if (p > 0 && p < 65536) mcp_port = static_cast<uint16_t>(p);
            }
        }
        grass::Dx12Context dx12(/*enable_debug_layer=*/false);
        if (!dx12.supportsRaytracing1_1()) {
            std::cerr << "Error: GPU does not support DXR Tier 1.1\n";
            return 1;
        }

        const auto& adapter = dx12.adapterInfo();
        const grass::CudaDeviceInfo cuda_info =
            grass::selectCudaDeviceByLuid(adapter.luid.LowPart, adapter.luid.HighPart);
        std::cout << "[grass_sim] Running on " << cuda_info.name
                  << " (sm_" << cuda_info.major << cuda_info.minor
                  << ", DXR Tier " << static_cast<int>(adapter.raytracing_tier) << ")\n";

        grass::CudaStream sim_stream;

        // Phase 1: 3D Volumetric Soil Hydrology + Nitrate Pool (Decoupled Implicit Richards)
        grass::RichardsSolverConfig rcfg{};
        rcfg.nx = 48; rcfg.ny = 36; rcfg.nz = 48;
        rcfg.dx = 0.20f / 48.0f; rcfg.dy = 0.15f / 36.0f; rcfg.dz = 0.20f / 48.0f;
        auto richards_ptr = std::make_unique<grass::RichardsSolver3D>(rcfg, grass::SoilHydraulicParams::loam());
        richards_ptr->initializeUniform(-0.50f, 1.0f, sim_stream.get()); // Field capacity loam (well-aerated AFP ~ 0.13)

        // Physical plot dimensions and soil surface mesh resolution
        struct PlotDomain {
            float width_m = 0.20f;
            float depth_m = 0.15f;
            float length_m = 0.20f;
            uint32_t grid_nx = 48;
            uint32_t grid_nz = 48;
        } mcfg{};

        // Configurable GPU blade pool (default 4,096 blades; scalable up to 65,535 blades in UI)
        uint32_t max_blades = 4096;
        uint32_t max_cells  = max_blades * 168u + 32768u;
        auto makeGrassConfig = [&](float density_pct, bool fp_mode) {
            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = max_cells;
            const float frac = std::clamp(density_pct * 0.01f, 0.05f, 0.92f);
            gcfg.num_blades = std::clamp(static_cast<uint32_t>(max_blades * frac), 120u, max_blades - 120u);
            gcfg.dormant_blades = (max_blades > gcfg.num_blades) ? (max_blades - gcfg.num_blades) : 0u;
            gcfg.initial_rows = fp_mode ? 20u : 24u;
            gcfg.cross_sec_cells = fp_mode ? 5u : 7u;
            gcfg.initial_cell_len_m = fp_mode ? 2.8e-3f : 2.3e-3f;
            gcfg.initial_cell_rad_m = 0.36e-3f;
            return gcfg;
        };
        grass::CellularGrassConfig gcfg = makeGrassConfig(45.0f, false);
        grass::GrassPhysiologyParams gphys{};
        gphys.lockhart_extensibility = 0.85e-6f; // Calibrated for 3rd-order RSA: ~2.0..2.7 mm/hr peak elongation (real Lolium: 1.3..2.8 mm/hr)
        gphys.xylem_conductance = 1.8e-13f;
        gphys.litter_dpm_decay_rate = 0.035f;   // Per physical hour: ~20h labile half-life
        gphys.litter_rpm_decay_rate = 0.018f;   // Per physical hour: ~38h structural half-life (full rot in ~5..7 warm moist days)
        float habit_lean_scale = 1.0f;
        grass::applyCultivarPreset(grass::LoliumCultivar::DiploidTurf, gcfg, gphys, habit_lean_scale);
        std::random_device rd;
        uint32_t lawn_seed = rd();
        auto grass_sim = std::make_unique<grass::CellularGrassSim>(gcfg, gphys);
        grass_sim->initializeBlades(0.012f, 0.111f, 0.012f, 0.0f, sim_stream.get(),
                                    /*spread_x_m=*/0.176f, /*spread_z_m=*/0.176f,
                                    /*embed_in_soil=*/true, /*soil_depth_m=*/mcfg.depth_m,
                                    lawn_seed);

        auto seedLinkedRootsForGrass = [&](grass::RootSystemSim& rsim,
                                           const grass::CellularGrassSim& gsim,
                                           grass::RichardsSolver3D& rsol) {
            const auto snap = gsim.downloadSnapshot(sim_stream.get());
            const auto& cfg = gsim.config();
            std::vector<float> cx, cy, cz;
            std::vector<int32_t> bids;
            const uint32_t cpb = cfg.initial_rows * cfg.cross_sec_cells;
            const uint32_t mid_c = cfg.cross_sec_cells / 2;
            // Every living grass blade gets its own linked root crown (zero unrooted upright blades!)
            for (uint32_t b = 0; b < cfg.num_blades; ++b) {
                const uint32_t ci = b * cpb + mid_c;
                if (ci < snap.total_allocated) {
                    cx.push_back(snap.px[ci]);
                    cy.push_back(snap.py[ci] - 0.001f);
                    cz.push_back(snap.pz[ci]);
                    bids.push_back(static_cast<int32_t>(b));
                }
            }
            const uint32_t rpc = (cfg.num_blades > 2500u) ? 2u : 3u;
            rsim.setLinkedBladeCapacity(gsim.totalBladeCapacity());
            rsim.initializeMultipleCrowns(cx, cy, cz, rpc, sim_stream.get(), bids);
            for (int pre = 0; pre < 32; ++pre) {
                rsim.stepCoupled(0.30f, -0.35e6f, rsol, sim_stream.get());
            }
        };

        // Phase 4, 6 & 16: Coupled 3D Cellular Root Network linked 1:1 to every grass crown
        grass::RootSystemConfig root_cfg{};
        root_cfg.max_nodes = 262144;
        root_cfg.initial_radius_m = 0.25e-3f; // 0.50 mm Lolium perenne nodal axis diameter
        grass::RootPhysiologyParams rphys{};
        rphys.radial_conductance_m_pa_s = 1.2e-13f;
        rphys.growth_rate_m_s = 6.0e-3f; // ~1.5 mm/hr real Lolium perenne root elongation (matches shoot pace)
        rphys.lateral_branch_prob = 0.28f;
        grass::RootSystemSim root_sim(root_cfg, rphys);
        seedLinkedRootsForGrass(root_sim, *grass_sim, *richards_ptr);

        // Phase 5, 6, 7 & 13: Zero-Copy CUDA-DX12 RT Scene (configurable blade pool + 7x7 TLAS meadow tiling)
        auto rt_scene = std::make_unique<grass::ZeroCopyRtScene>(
            dx12, cuda_info.node_mask,
            max_cells, root_cfg.max_nodes,
            mcfg.grid_nx, mcfg.grid_nz,
            max_blades);

        grass::DxrViewer viewer(dx12, *rt_scene, L"grass_rt.dxil", 1280, 720);
        viewer.state().cutaway_z = 1.0f;
        viewer.state().soil_top_y = mcfg.depth_m * 0.74f;
        grass::RainParticleSim rain_sim;
        rain_sim.initialize(mcfg.width_m * 0.5f, mcfg.length_m * 0.5f, mcfg.width_m, viewer.state().soil_top_y, sim_stream.get());

        grass::McpHttpBridge mcp_bridge(mcp_port);
        if (enable_mcp) {
            if (mcp_bridge.start()) {
                std::cout << "[grass_sim] MCP loopback bridge listening on http://127.0.0.1:" << mcp_port << "\n";
            }
        }
        viewer.state().stat_grass_cells = gcfg.num_blades * gcfg.initial_rows * gcfg.cross_sec_cells;
        viewer.state().stat_active_blades = gcfg.num_blades;
        viewer.state().stat_root_nodes = root_sim.downloadSnapshot(sim_stream.get()).total_nodes;

        float wall_time = 0.0f;
        float shoot_carbon_export = 1.0f;
        uint32_t frame = 0;
        auto prev_clock = std::chrono::steady_clock::now();

        while (!viewer.state().should_close) {
            const auto now_clock = std::chrono::steady_clock::now();
            const float real_dt = std::clamp(
                std::chrono::duration<float>(now_clock - prev_clock).count(), 0.001f, 0.05f);
            prev_clock = now_clock;

            viewer.pollEvents();
            viewer.stepFirstPersonCamera(real_dt);
            auto& st = viewer.state();
            {
                grass::McpCommand mcp_cmd;
                while (mcp_bridge.popCommand(mcp_cmd)) {
                    grass::McpHttpBridge::applyJsonCommand(mcp_cmd.raw_json, st);
                }
            }
            bool need_full_blas_rebuild = ((frame % 60) == 0); // Batched periodic rebuild for mitosis/humification

            if (st.blade_pool_changed) {
                sim_stream.synchronize();
                viewer.waitForIdle(dx12);
                max_blades = static_cast<uint32_t>(std::clamp(st.max_blade_pool, 1024, 65535));
                const uint32_t cells_per_b = st.fp_mode ? 105u : 172u;
                max_cells  = max_blades * cells_per_b + 65536u;
                rt_scene = std::make_unique<grass::ZeroCopyRtScene>(
                    dx12, cuda_info.node_mask,
                    max_cells, root_cfg.max_nodes,
                    mcfg.grid_nx, mcfg.grid_nz,
                    max_blades);
                rt_scene->setMeadowTiling(false, mcfg.width_m);
                viewer.rebindScene(dx12, *rt_scene);
                st.blade_pool_changed = false;
                st.request_reseed = true;
            }

            if (st.fp_mode_changed) {
                sim_stream.synchronize();
                viewer.waitForIdle(dx12);
                rt_scene->setMeadowTiling(false, mcfg.width_m);
                if (st.fp_mode) {
                    if (st.max_blade_pool < 24576) {
                        st.max_blade_pool = 40960;
                    }
                    max_blades = static_cast<uint32_t>(std::clamp(st.max_blade_pool, 1024, 65535));
                    max_cells  = max_blades * 105u + 65536u;
                    const float W = std::clamp(st.fp_plot_m, 1.0f, 8.0f);
                    const float D = 0.24f;
                    rcfg.nx = 128; rcfg.ny = 24; rcfg.nz = 128;
                    rcfg.dx = W / static_cast<float>(rcfg.nx);
                    rcfg.dy = D / static_cast<float>(rcfg.ny);
                    rcfg.dz = W / static_cast<float>(rcfg.nz);
                    mcfg.grid_nx = 128; mcfg.grid_nz = 128;
                    mcfg.width_m = W; mcfg.length_m = W; mcfg.depth_m = D;
                root_sim.setDomainSize(W, D, W);
                    grass::SoilHydraulicParams sp_cur = (st.soil_type == 1) ? grass::SoilHydraulicParams::sand()
                                                      : ((st.soil_type == 2) ? grass::SoilHydraulicParams::clay()
                                                                             : grass::SoilHydraulicParams::loam());
                    richards_ptr = std::make_unique<grass::RichardsSolver3D>(rcfg, sp_cur);
                    richards_ptr->initializeUniform(-0.50f, 1.0f, sim_stream.get());

                    rt_scene = std::make_unique<grass::ZeroCopyRtScene>(
                        dx12, cuda_info.node_mask,
                        max_cells, root_cfg.max_nodes,
                        mcfg.grid_nx, mcfg.grid_nz,
                        max_blades);
                    viewer.rebindScene(dx12, *rt_scene);

                    st.soil_top_y = D * 0.78f;
                    st.mow_height_m = st.soil_top_y + 0.022f;
                    st.fp_x = W * 0.5f;
                    st.fp_z = W * 0.58f;
                    st.fp_y = st.soil_top_y + (st.fp_crouch ? 0.24f : 0.72f);
                    st.fp_yaw = 3.14159f;
                    st.fp_pitch = -0.22f;
                    st.request_reseed = true;
                } else {
                    // Return to Terrarium Orbit at selected Plot Size (keeping turf density, weather, and soil settings!)
                    rcfg.nx = 48; rcfg.ny = 36; rcfg.nz = 48;
                    mcfg.grid_nx = 48; mcfg.grid_nz = 48;
                    max_blades = static_cast<uint32_t>(std::clamp(st.max_blade_pool, 1024, 65535));
                    max_cells  = max_blades * 172u + 65536u;
                    rt_scene = std::make_unique<grass::ZeroCopyRtScene>(
                        dx12, cuda_info.node_mask,
                        max_cells, root_cfg.max_nodes,
                        mcfg.grid_nx, mcfg.grid_nz,
                        max_blades);
                    viewer.rebindScene(dx12, *rt_scene);
                    st.plot_size_changed = true;
                }
                st.fp_mode_changed = false;
                need_full_blas_rebuild = true;
            }

            if (st.plot_size_changed) {
                const float W = st.fp_mode ? std::clamp(st.fp_plot_m, 1.0f, 8.0f)
                                           : std::clamp(st.orbit_plot_m, 0.15f, 1.0f);
                const float D = st.fp_mode ? 0.24f
                                           : std::clamp(0.12f + (W - 0.15f) * 0.14f, 0.12f, 0.26f);
                rcfg.dx = W / static_cast<float>(rcfg.nx);
                rcfg.dy = D / static_cast<float>(rcfg.ny);
                rcfg.dz = W / static_cast<float>(rcfg.nz);
                mcfg.width_m = W; mcfg.length_m = W; mcfg.depth_m = D;
                root_sim.setDomainSize(W, D, W);
                grass::SoilHydraulicParams sp_cur = (st.soil_type == 1) ? grass::SoilHydraulicParams::sand()
                                                  : ((st.soil_type == 2) ? grass::SoilHydraulicParams::clay()
                                                                         : grass::SoilHydraulicParams::loam());
                richards_ptr = std::make_unique<grass::RichardsSolver3D>(rcfg, sp_cur);
                richards_ptr->initializeUniform(-0.50f, 1.0f, sim_stream.get());
                st.target_x = W * 0.5f;
                st.target_y = D * 0.73f;
                st.target_z = W * 0.5f;
                st.soil_top_y = D * 0.78f;
                st.mow_height_m = st.soil_top_y + 0.022f;
                st.cam_distance = W * 1.70f;
                rt_scene->setMeadowTiling(false, W);
                st.plot_size_changed = false;
                st.request_reseed = true;
            }

            // Keep First-Person walker inside the real physical meadow plot
            if (st.fp_mode) {
                st.fp_x = std::clamp(st.fp_x, 0.10f, mcfg.width_m - 0.10f);
                st.fp_z = std::clamp(st.fp_z, 0.10f, mcfg.length_m - 0.10f);
            }

            auto& richards = *richards_ptr;

            if (st.request_reseed) {
                auto& r_ref = *richards_ptr;
                lawn_seed = rd();
                st.stat_sim_hours = 0.0;
                r_ref.initializeUniform(-0.50f, 1.0f, sim_stream.get());
                gcfg = makeGrassConfig(st.turf_density_pct, st.fp_mode);
                const auto cv = static_cast<grass::LoliumCultivar>(std::clamp(st.cultivar, 0, 2));
                grass::applyCultivarPreset(cv, gcfg, gphys, habit_lean_scale);
                grass_sim = std::make_unique<grass::CellularGrassSim>(gcfg, gphys);
                const float margin = st.fp_mode ? 0.010f : 0.012f;
                const float spread = std::max(0.05f, mcfg.width_m - 2.0f * margin);
                grass_sim->initializeBlades(margin, mcfg.depth_m * 0.74f, margin, 0.0f, sim_stream.get(),
                                            spread, spread, true, mcfg.depth_m, lawn_seed);
                seedLinkedRootsForGrass(root_sim, *grass_sim, r_ref);
                st.request_reseed = false;
                if (st.tool_mode != 0) {
                    need_full_blas_rebuild = true;
                }
            }

            if (st.soil_type_changed) {
                if (st.soil_type == 0) richards.setParams(grass::SoilHydraulicParams::loam());
                else if (st.soil_type == 1) richards.setParams(grass::SoilHydraulicParams::sand());
                else richards.setParams(grass::SoilHydraulicParams::clay());
                st.soil_type_changed = false;
            }

            if (st.request_mow) {
                grass_sim->shearAtHeight(st.mow_height_m, sim_stream.get(), /*delete_cut_cells=*/false);
                st.request_mow = false;
                if (st.tool_mode != 0) {
                    need_full_blas_rebuild = true;
                }
            }

            if (st.request_vernalize) {
                grass_sim->setVernalizationForTest(st.vernalize_value, sim_stream.get());
                st.request_vernalize = false;
            }
            if (st.request_soil_chem) {
                richards.setUniformSoilChemistry(st.target_soil_ph, st.target_soil_p, st.target_soil_k, sim_stream.get());
                st.request_soil_chem = false;
            }
            if (st.request_apply_lime) {
                richards.applyLime(mcfg.width_m * 0.5f, mcfg.length_m * 0.5f, 0.0f, 6.8f, sim_stream.get());
                st.target_soil_ph = 6.8f;
                st.request_apply_lime = false;
            }
            if (st.request_apply_npk) {
                richards.applyNpkFertilizer(mcfg.width_m * 0.5f, mcfg.length_m * 0.5f, 0.0f, 0.8f, 0.9f, 0.9f, sim_stream.get());
                st.target_soil_p = 1.0f; st.target_soil_k = 1.0f;
                st.request_apply_npk = false;
            }

            if (st.footfall_event) {
                if (st.footfall_x >= 0.0f && st.footfall_x <= mcfg.width_m &&
                    st.footfall_z >= 0.0f && st.footfall_z <= mcfg.length_m) {
                    richards.applyStompImpulse(st.footfall_x, st.footfall_z, 0.055f, 680.0f, sim_stream.get());
                    grass_sim->applyStompTrample(st.footfall_x, st.footfall_z, 0.065f, 680.0f, sim_stream.get());
                    need_full_blas_rebuild = true;
                }
                st.footfall_event = false;
            }

            if (st.scissors_firing) {
                if (st.tool_mode == 0) {
                    // Touch Grass: physically part & brush grass blades with elastic Cosserat spring-back
                    grass_sim->applyTouchGrass(st.scissors_x, st.scissors_y, st.scissors_z,
                                               st.scissors_radius, st.touch_dx, st.touch_dz, sim_stream.get());
                    st.touch_dx *= 0.5f;
                    st.touch_dz *= 0.5f;
                } else if (st.tool_mode == 1) {
                    grass_sim->snipSphere(st.scissors_x, st.scissors_y, st.scissors_z, st.scissors_radius, sim_stream.get());
                } else if (st.tool_mode == 2) {
                    // Dig / Scoop: smooth rounded crater, uprooting whole blade + root organisms together (zero floating roots!)
                    richards.applyDigImpulse(st.scissors_x, st.scissors_z, st.scissors_radius, 0.0045f, sim_stream.get());
                    root_sim.syncWithLiveSoilSurface(richards, sim_stream.get());
                    grass_sim->syncWithLiveSoilSurface(richards, root_sim, sim_stream.get());
                } else if (st.tool_mode == 3) {
                    // Trample / Compact: shallow <=6mm footprint, soil compaction (PR > 2 MPa) + Cosserat blade creasing!
                    richards.applyStompImpulse(st.scissors_x, st.scissors_z, st.scissors_radius, 550.0f, sim_stream.get());
                    grass_sim->applyStompTrample(st.scissors_x, st.scissors_z, st.scissors_radius, 550.0f, sim_stream.get());
                } else if (st.tool_mode == 4) {
                    // Pour Water: localized water stream that rushes downhill in real time into craters & footprints!
                    richards.applyWaterPour(st.scissors_x, st.scissors_z, st.scissors_radius, 0.0035f, sim_stream.get());
                } else if (st.tool_mode == 5) {
                    // Scatter Seeds: plant emerging Lolium coleoptiles + juvenile roots on bare/dug dirt!
                    grass_sim->sowSeedsAt(st.scissors_x, st.scissors_z, st.scissors_radius,
                                          richards, root_sim, sim_stream.get(), 3, frame * 2654435761u + 17u);
                }
                if (st.tool_mode != 0) {
                    need_full_blas_rebuild = true;
                }
            }

            const bool stepping = !st.paused;
            if (stepping) {
                wall_time += real_dt;
                st.weather_time_s = wall_time;
                if (st.rain_mm_hr > 0.5f) st.camera_moved = true; // Animate 3D rain streaks without temporal ghosting
                // True wall-clock physical time: 1x = 1 sim sec / real sec, 3600x = 1 hr/s, 86400x = 1 day/s
                const float sim_dt_sec = real_dt * st.time_scale;
                const float sim_dt_hr  = sim_dt_sec / 3600.0f;
                st.stat_sim_hours += static_cast<double>(sim_dt_hr);

                if (st.diurnal_cycle) {
                    const float prev_hr = st.time_of_day_hr;
                    st.time_of_day_hr = std::fmod(prev_hr + sim_dt_hr, 24.0f);
                    const float sun_ang = (st.time_of_day_hr - 6.0f) * (3.14159265f / 12.0f);
                    st.sunlight = std::max(0.0f, 1.35f * std::sin(sun_ang));
                    // Realistic diurnal air temperature swing (~+/-5 C, min ~03:00-05:00, max ~15:00)
                    // Applied differentially so the user's chosen seasonal base temperature is preserved
                    const float prev_t_ang = (prev_hr - 9.0f) * (3.14159265f / 12.0f);
                    const float next_t_ang = (st.time_of_day_hr - 9.0f) * (3.14159265f / 12.0f);
                    st.air_temp_c = std::clamp(st.air_temp_c + 5.0f * (std::sin(next_t_ang) - std::sin(prev_t_ang)), -15.0f, 45.0f);
                }

                // Substep if time-lapse step is large (keeps Richards Picard & physiology unconditionally stable)
                const int substeps = std::clamp(static_cast<int>(std::ceil(sim_dt_hr / 0.25f)), 1, 8);
                const float sub_sec = sim_dt_sec / static_cast<float>(substeps);
                const float sub_hr  = sim_dt_hr  / static_cast<float>(substeps);
                const float sub_mech_dt = real_dt / static_cast<float>(substeps);

                // Real-time shallow-water pooling & 3D raindrop particles run in wall-clock time (independent of Sim Speed!)
                richards.stepSurfaceWaterFlow(real_dt, sim_stream.get(), st.air_temp_c, st.vpd_kpa);
                const float r_cx = st.fp_mode ? st.fp_x : (mcfg.width_m * 0.5f);
                const float r_cz = st.fp_mode ? st.fp_z : (mcfg.length_m * 0.5f);
                const float r_span = st.fp_mode ? std::min(3.5f, mcfg.width_m) : mcfg.width_m;
                const float r_wx = st.wind_strength * (0.75f + 0.45f * std::sin(wall_time * 1.8f));
                const float r_wz = st.wind_strength * (0.35f * std::cos(wall_time * 1.2f));
                rain_sim.step(real_dt, st.rain_mm_hr, r_wx, r_wz, r_cx, r_cz, r_span, st.soil_top_y, richards, sim_stream.get());
                rain_sim.stepDewBeads(real_dt,
                                      grass_sim->totalBladeCapacity(),
                                      grass_sim->config().cross_sec_cells,
                                      grass_sim->config().max_cells,
                                      grass_sim->bladeActiveDevicePtr(),
                                      grass_sim->bladeBaseCellDevicePtr(),
                                      grass_sim->bladeDewMmDevicePtr(),
                                      grass_sim->activeDevicePtr(),
                                      grass_sim->nbUpDevicePtr(),
                                      grass_sim->nbDownDevicePtr(),
                                      grass_sim->posXDevicePtr(),
                                      grass_sim->posYDevicePtr(),
                                      grass_sim->posZDevicePtr(),
                                      richards, sim_stream.get());

                grass::RootSystemSim::CouplingResult coupling{};
                for (int sub = 0; sub < substeps; ++sub) {
                    // Transpiration pull scales realistically with VPD (never hard-fakes drought!)
                    const float shoot_suction = -0.25e6f - 0.35e6f * std::clamp(st.vpd_kpa, 0.2f, 6.0f);
                    coupling = root_sim.stepCoupled(
                        sub_hr * 0.25f, shoot_suction, richards, sim_stream.get(), shoot_carbon_export,
                        grass_sim->bladeCarbonExportDevicePtr(), grass_sim->bladeActiveDevicePtr(),
                        grass_sim->totalBladeCapacity());

                    grass::RichardsBoundaryConfig rbc{};
                    // Occult precipitation: canopy dew drip + hygroscopic vapor adsorption at near-saturated humidity
                    const float dew_drip_mm_hr = std::min(0.35f,
                        st.stat_dew_mm * 0.8f + std::max(0.0f, 0.12f - st.vpd_kpa) * 1.2f);
                    rbc.top_flux_m_s = (st.rain_mm_hr + dew_drip_mm_hr - st.evap_mm_hr) * 2.7778e-7f;
                    rbc.bottom_type = grass::BottomBoundaryType::FreeDrainage;
                    rbc.air_temp_c = st.air_temp_c;
                    rbc.solar_irradiance_w_m2 = st.sunlight * 500.0f;
                    richards.stepSurfacePondingAndSlump(sub_sec, st.rain_mm_hr, sim_stream.get());
                    richards.step(sub_sec, rbc, sim_stream.get());
                    root_sim.syncWithLiveSoilSurface(richards, sim_stream.get());
                    grass_sim->stepLitterDecomposition(sub_hr, richards, sim_stream.get());
                    grass_sim->syncWithLiveSoilSurface(richards, root_sim, sim_stream.get());

                    const auto& sp = richards.params();
                    const float beta_soil = std::fmin(1.0f, std::fmax(0.05f,
                        (coupling.mean_rootzone_theta - sp.theta_r) / std::fmax(sp.theta_s - sp.theta_r, 1e-3f)));

                    grass::GrassEnvironment genv{};
                    genv.sunlight_intensity = st.sunlight;
                    genv.vpd_kpa = st.vpd_kpa;
                    genv.air_temp_c = st.air_temp_c;
                    genv.soil_moisture_beta = beta_soil;
                    genv.root_o2_frac = coupling.mean_rootzone_o2;
                    genv.wind_x = st.wind_strength * (0.75f + 0.45f * std::sin(wall_time * 1.8f));
                    genv.wind_z = st.wind_strength * (0.35f * std::cos(wall_time * 1.2f));
                    genv.crown_water_potential_pa = coupling.effective_crown_psi_pa;
                    genv.crown_nitrate_supply = static_cast<float>(coupling.total_nitrate_uptake_s) * 0.05f;
                    genv.soil_depth_m = mcfg.depth_m;
                    genv.live_surface_y = richards.surfaceHeightDevicePtr();
                    genv.terrain_nx = rcfg.nx;
                    genv.terrain_nz = rcfg.nz;
                    genv.terrain_width_m = mcfg.width_m;
                    genv.terrain_length_m = mcfg.length_m;
                    genv.blade_root_water_psi_pa = root_sim.bladeWaterPsiDevicePtr();
                    genv.blade_root_nitrate_s = root_sim.bladeNitrateDevicePtr();
                    genv.blade_root_o2_frac = root_sim.bladeO2DevicePtr();
                    genv.linked_blade_count = root_sim.linkedBladeCapacity();
                    genv.day_length_hours = 14.5f;
                    genv.enable_reproduction = true;
                    genv.rainfall_mm_hr = st.rain_mm_hr;
                    genv.sim_time_s = wall_time;
                    genv.enable_honami_wind = true;
                    genv.soil_p_avail = coupling.mean_p_avail;
                    genv.soil_k_avail = coupling.mean_k_avail;
                    genv.enable_epichloe_endophyte = st.enable_epichloe_endophyte;
                    genv.habit_lean_scale = habit_lean_scale;
                    grass_sim->step(sub_hr, genv, sim_stream.get(), sub_mech_dt);
                }

                // Phase 19: Natural reseeding — shed mature seeds germinate on moist soil with linked roots
                {
                    std::vector<float> shed_x, shed_z;
                    grass_sim->consumeShedSeeds(shed_x, shed_z, sim_stream.get());
                    for (size_t si = 0; si < shed_x.size(); ++si) {
                        grass_sim->sowSeedsAt(shed_x[si], shed_z[si], 0.008f, richards, root_sim,
                                              sim_stream.get(), 1u, static_cast<uint32_t>(wall_time * 60.0f) * 31u + static_cast<uint32_t>(si));
                    }
                }

                // Spawn adventitious nodal roots for any newly sprouted axillary tillers
                {
                    std::vector<float> tx, ty, tz;
                    std::vector<int32_t> tbids;
                    grass_sim->consumeNewlyTilleredCrowns(tx, ty, tz, tbids, sim_stream.get());
                    if (!tx.empty()) {
                        root_sim.spawnNodalRootsForBlades(tx, ty, tz, tbids, 2u, sim_stream.get());
                    }
                }

                st.stat_crown_psi_mpa = coupling.effective_crown_psi_pa * 1e-6f;
                st.stat_nitrate_uptake = static_cast<float>(coupling.total_nitrate_uptake_s);
                st.stat_soil_o2_pct = coupling.mean_rootzone_o2 * 100.0f;
                st.stat_soil_ph = coupling.mean_soil_ph;
                st.stat_amf_pct = coupling.mean_amf_colonization * 100.0f;
                st.stat_root_nodes = coupling.active_root_nodes;

                if ((frame % 8) == 0) {
                    const auto live = grass_sim->queryLiveStats(sim_stream.get());
                    st.stat_grass_cells = live.living_cells;
                    st.stat_litter_cells = live.litter_cells;
                    st.stat_active_blades = live.active_blades;
                    st.stat_dead_blades = live.dead_blades;
                    st.stat_mean_height_cm = live.mean_blade_height_m * 100.0f;
                    st.stat_basal_r_fr = live.basal_r_fr;
                    st.stat_mean_wsc = live.mean_wsc;
                    st.stat_mean_health = live.mean_health;
                    shoot_carbon_export = live.shoot_carbon_export;
                    const auto ext_s = grass_sim->queryExtStats(sim_stream.get());
                    st.stat_leaf_temp_c = ext_s.mean_leaf_temp_c;
                    st.stat_dew_mm = ext_s.mean_dew_mm;
                    st.stat_frost_mm = ext_s.mean_frost_mm;
                    st.stat_bolting_blades = ext_s.bolting_or_heading_blades;
                    st.stat_shedding_blades = ext_s.shedding_blades;
                    st.stat_p_status = ext_s.mean_p_status;
                    st.stat_k_status = ext_s.mean_k_status;
                }
            }

            const float z_cut_m = st.cutaway_z * mcfg.length_m;
            rt_scene->updateSoilMeshCuda(richards, st.cutaway_z, sim_stream.get());
            rt_scene->updateGrassMeshCuda(*grass_sim, z_cut_m, sim_stream.get());
            rt_scene->updateRootMeshCuda(root_sim, z_cut_m, sim_stream.get());
            rt_scene->updateRainMeshCuda(rain_sim, sim_stream.get());

            viewer.renderFrame(dx12, *rt_scene, sim_stream.get(), stepping, need_full_blas_rebuild);
            mcp_bridge.updateTelemetry(st, mcfg.width_m, rain_sim.activeDrops());
            ++frame;
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[grass_sim] Fatal error: " << e.what() << "\n";
        return 1;
    }
}
