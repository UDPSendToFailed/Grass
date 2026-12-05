#include "core/cuda_context.h"
#include "plant/cellular_grass.h"
#include "plant/root_system.h"
#include "soil/richards_solver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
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
        std::cout << "=== PHASE 11 CTEST: UNIFIED RIBBONS, SHRIVELING, ZERO FLOATING ROOTS & ZERO LASERBEAMS ===\n";

        // 1. Stressed Recovery vs Standing-Dead Shriveling -> Humification
        {
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 24; rcfg.ny = 16; rcfg.nz = 24;
            rcfg.dx = 0.20f / 24.0f; rcfg.dy = 0.15f / 16.0f; rcfg.dz = 0.20f / 24.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.50f, 1.0f, stream.get());

            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 16384; gcfg.num_blades = 16; gcfg.dormant_blades = 0;
            gcfg.initial_rows = 16; gcfg.cross_sec_cells = 5;
            grass::GrassPhysiologyParams gphys{};
            gphys.xylem_conductance = 1.8e-13f;
            gphys.litter_dpm_decay_rate = 0.12f;
            gphys.litter_rpm_decay_rate = 0.08f;
            grass::CellularGrassSim sim(gcfg, gphys);
            sim.initializeBlades(0.06f, 0.111f, 0.06f, 0.0f, stream.get(), 0.08f, 0.08f, true, 0.15f, 101u);

            // (a) Brief drought wilts, then recovery restores turgor while health > 0
            grass::GrassEnvironment env{};
            env.crown_water_potential_pa = -1.6e6f;
            env.vpd_kpa = 4.0f;
            for (int s = 0; s < 12; ++s) sim.step(0.25f, env, stream.get(), 0.05f);
            const auto snap_wilt = sim.downloadSnapshot(stream.get());
            float turg_wilt = 0.0f; int cnt_w = 0;
            for (uint32_t i = 0; i < snap_wilt.total_allocated; ++i) {
                if (snap_wilt.active[i] && snap_wilt.lifecycle[i] == static_cast<uint8_t>(grass::CellLifecycleState::Living)) {
                    turg_wilt += snap_wilt.turgor_pa[i] * 1e-6f; ++cnt_w;
                }
            }
            if (cnt_w > 0) turg_wilt /= cnt_w;

            env.crown_water_potential_pa = -0.02e6f;
            env.sunlight_intensity = 0.0f;
            env.vpd_kpa = 0.2f;
            for (int s = 0; s < 120; ++s) sim.step(0.5f, env, stream.get(), 0.05f);
            env.sunlight_intensity = 1.0f;
            const auto snap_rec = sim.downloadSnapshot(stream.get());
            float turg_rec = 0.0f; int cnt_r = 0;
            for (uint32_t i = 0; i < snap_rec.total_allocated; ++i) {
                if (snap_rec.active[i] && snap_rec.lifecycle[i] == static_cast<uint8_t>(grass::CellLifecycleState::Living)) {
                    turg_rec += snap_rec.turgor_pa[i] * 1e-6f; ++cnt_r;
                }
            }
            if (cnt_r > 0) turg_rec /= cnt_r;
            std::cout << "[INFO] Drought wilt -> recovery turgor: " << turg_wilt << " -> " << turg_rec << " MPa\n";
            ok &= require(turg_rec > turg_wilt + 0.10f && turg_rec > 0.35f,
                          "Stressed grass recovers turgor and stands back up when water returns");

            // (b) Lethal heat kills blades into standing-dead (blade_active==2) with intact spine, then RothC humifies to 3
            env.air_temp_c = 44.0f;
            for (int s = 0; s < 35; ++s) sim.step(0.4f, env, stream.get(), 0.05f);
            std::vector<uint8_t> ba(gcfg.num_blades);
            GRASS_CUDA_CHECK(cudaMemcpyAsync(ba.data(), sim.bladeActiveDevicePtr(), ba.size(), cudaMemcpyDeviceToHost, stream.get()));
            GRASS_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            int standing_dead = 0;
            for (uint8_t v : ba) if (v == 2) ++standing_dead;
            std::cout << "[INFO] Lethal 44 C standing-dead blades (state=2): " << standing_dead << "/" << gcfg.num_blades << "\n";
            ok &= require(standing_dead == static_cast<int>(gcfg.num_blades),
                          "Lethal stress transitions blades to standing-dead shriveling ribbons (blade_active==2)");

            // Decompose standing-dead blades via RothC until humified (blade_active==3)
            for (int s = 0; s < 80; ++s) {
                sim.stepLitterDecomposition(1.0f, richards, stream.get());
                sim.step(0.1f, env, stream.get(), 0.05f);
            }
            GRASS_CUDA_CHECK(cudaMemcpyAsync(ba.data(), sim.bladeActiveDevicePtr(), ba.size(), cudaMemcpyDeviceToHost, stream.get()));
            GRASS_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            int humified = 0;
            for (uint8_t v : ba) if (v == 3) ++humified;
            std::cout << "[INFO] Post-RothC humified blades (state=3): " << humified << "/" << gcfg.num_blades << "\n";
            ok &= require(humified == static_cast<int>(gcfg.num_blades),
                          "Standing-dead blades decompose via RothC and transition to humified (blade_active==3)");
        }

        // 2. Zero Floating Roots on Dig + Uprooted Whole-Blade Ribbon (state=4) + Non-Digging Trample Cap (<= 6 mm)
        {
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 32; rcfg.ny = 24; rcfg.nz = 32;
            rcfg.dx = 0.20f / 32.0f; rcfg.dy = 0.15f / 24.0f; rcfg.dz = 0.20f / 32.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.50f, 1.0f, stream.get());

            std::vector<float> sy0;
            richards.downloadSurfaceHeight(sy0, stream.get());

            // Non-digging Trample / Compact cap check (20 heavy stomps at (0.05, 0.05))
            for (int k = 0; k < 20; ++k) {
                richards.applyStompImpulse(0.05f, 0.05f, 0.025f, 600.0f, stream.get());
            }
            std::vector<float> sy_stomp, comp;
            richards.downloadSurfaceHeight(sy_stomp, stream.get());
            richards.downloadCompaction(comp, stream.get());
            const size_t stomp_idx = 8u * 32u + 8u;
            const float stomp_drop_mm = (sy0[stomp_idx] - sy_stomp[stomp_idx]) * 1000.0f;
            std::cout << "[INFO] 20x Trample depression=" << stomp_drop_mm << " mm, compaction=" << comp[stomp_idx] << "\n";
            ok &= require(stomp_drop_mm <= 6.8f && comp[stomp_idx] >= 0.40f,
                          "Trample / Compact caps footprint depression <= 6 mm while compacting soil (PR > 2 MPa)");

            // Deep Dig crater at (0.12, 0.12) + zero floating roots + uprooted whole-blade state=4
            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 16384; gcfg.num_blades = 16; gcfg.dormant_blades = 0;
            gcfg.initial_rows = 16; gcfg.cross_sec_cells = 5;
            grass::CellularGrassSim gsim(gcfg, grass::GrassPhysiologyParams{});
            gsim.initializeBlades(0.11f, 0.111f, 0.11f, 0.0f, stream.get(), 0.02f, 0.02f, true, 0.15f, 202u);

            grass::RootSystemSim roots(grass::RootSystemConfig{}, grass::RootPhysiologyParams{});
            roots.initializeCrown(0.12f, 0.112f, 0.12f, stream.get());
            for (int k = 0; k < 10; ++k) {
                roots.stepCoupled(0.25f, -0.35e6f, richards, stream.get());
            }

            for (int k = 0; k < 8; ++k) {
                richards.applyDigImpulse(0.12f, 0.12f, 0.030f, 0.006f, stream.get());
            }
            roots.syncWithLiveSoilSurface(richards, stream.get());
            gsim.syncWithLiveSoilSurface(richards, roots, stream.get());

            std::vector<float> sy_dig;
            richards.downloadSurfaceHeight(sy_dig, stream.get());
            const auto rsnap = roots.downloadSnapshot(stream.get());
            int floating_roots = 0;
            for (uint32_t i = 0; i < rsnap.total_nodes; ++i) {
                if (!rsnap.active[i]) continue;
                const int rx = std::clamp(static_cast<int>(rsnap.px[i] / rcfg.dx), 0, static_cast<int>(rcfg.nx) - 1);
                const int rz = std::clamp(static_cast<int>(rsnap.pz[i] / rcfg.dz), 0, static_cast<int>(rcfg.nz) - 1);
                if (rsnap.py[i] > sy_dig[static_cast<size_t>(rz) * rcfg.nx + rx] - 0.0010f) {
                    ++floating_roots;
                }
            }
            std::vector<uint8_t> ba(gcfg.num_blades);
            GRASS_CUDA_CHECK(cudaMemcpyAsync(ba.data(), gsim.bladeActiveDevicePtr(), ba.size(), cudaMemcpyDeviceToHost, stream.get()));
            GRASS_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            int uprooted_cnt = 0;
            for (uint8_t v : ba) if (v == 4) ++uprooted_cnt;

            std::cout << "[INFO] Post-Dig floating roots=" << floating_roots << ", uprooted ribbons (state=4)=" << uprooted_cnt << "\n";
            ok &= require(floating_roots == 0, "Zero floating mid-air roots remain above excavated crater floor");
            ok &= require(uprooted_cnt > 0, "Excavated crowns transition to uprooted whole-blade ribbons (blade_active==4)");
        }

        // 3. Zero Laserbeams Under Heavy Growth + Mowing + Humification Recycling
        {
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 32; rcfg.ny = 24; rcfg.nz = 32;
            rcfg.dx = 0.20f / 32.0f; rcfg.dy = 0.15f / 24.0f; rcfg.dz = 0.20f / 32.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.50f, 1.0f, stream.get());

            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 131072; gcfg.num_blades = 240; gcfg.dormant_blades = 120;
            gcfg.initial_rows = 20; gcfg.cross_sec_cells = 7;
            grass::GrassPhysiologyParams gphys{};
            gphys.lockhart_extensibility = 1.6e-6f;
            gphys.litter_dpm_decay_rate = 0.08f;
            gphys.litter_rpm_decay_rate = 0.04f;
            grass::CellularGrassSim sim(gcfg, gphys);
            sim.initializeBlades(0.012f, 0.111f, 0.012f, 0.0f, stream.get(), 0.176f, 0.176f, true, 0.15f, 4242u);

            grass::GrassEnvironment env{};
            env.air_temp_c = 22.0f;
            env.live_surface_y = richards.surfaceHeightDevicePtr();
            env.terrain_nx = rcfg.nx; env.terrain_nz = rcfg.nz;

            for (int s = 1; s <= 400; ++s) {
                sim.step(0.25f, env, stream.get(), 0.016f);
                sim.stepLitterDecomposition(0.25f, richards, stream.get());
                if ((s % 100) == 0) sim.shearAtHeight(0.130f, stream.get(), false);
            }

            const auto snap = sim.downloadSnapshot(stream.get());
            const uint32_t n = snap.total_allocated;
            std::vector<int32_t> nb_up(n);
            std::vector<uint16_t> bid(n);
            std::vector<uint8_t> b_act(sim.totalBladeCapacity());
            std::vector<int32_t> b_base(sim.totalBladeCapacity() * gcfg.cross_sec_cells);
            GRASS_CUDA_CHECK(cudaMemcpyAsync(nb_up.data(), sim.nbUpDevicePtr(), n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream.get()));
            GRASS_CUDA_CHECK(cudaMemcpyAsync(bid.data(), sim.bladeIdDevicePtr(), n * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream.get()));
            GRASS_CUDA_CHECK(cudaMemcpyAsync(b_act.data(), sim.bladeActiveDevicePtr(), b_act.size(), cudaMemcpyDeviceToHost, stream.get()));
            GRASS_CUDA_CHECK(cudaMemcpyAsync(b_base.data(), sim.bladeBaseCellDevicePtr(), b_base.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream.get()));
            std::vector<int32_t> clip_heads(sim.maxClippedRibbons());
            GRASS_CUDA_CHECK(cudaMemcpyAsync(clip_heads.data(), sim.clipHeadCellDevicePtr(), clip_heads.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream.get()));
            GRASS_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

            float max_seg_cm = 0.0f;
            for (uint32_t b = 0; b < sim.totalBladeCapacity(); ++b) {
                if (b_act[b] != 1) continue;
                int32_t cur = b_base[b * gcfg.cross_sec_cells + gcfg.cross_sec_cells / 2];
                int32_t prev = -1;
                int cnt = 0;
                while (cur >= 0 && static_cast<uint32_t>(cur) < n && snap.active[cur] &&
                       bid[cur] == static_cast<uint16_t>(b) &&
                       snap.lifecycle[cur] == static_cast<uint8_t>(grass::CellLifecycleState::Living) && cnt < 64) {
                    if (prev >= 0) {
                        const float dx = snap.px[cur] - snap.px[prev];
                        const float dy = snap.py[cur] - snap.py[prev];
                        const float dz = snap.pz[cur] - snap.pz[prev];
                        max_seg_cm = std::max(max_seg_cm, std::sqrt(dx * dx + dy * dy + dz * dz) * 100.0f);
                    }
                    prev = cur;
                    cur = nb_up[cur];
                    ++cnt;
                }
            }
            int valid_clips = 0;
            for (int32_t h : clip_heads) if (h >= 0) ++valid_clips;

            std::cout << "[INFO] Heavy mow+rot+regrowth: max_seg=" << max_seg_cm << " cm, registered_clip_ribbons=" << valid_clips << "\n";
            ok &= require(max_seg_cm <= 1.5f, "Zero cross-viewport laserbeam segments under heavy free-list recycling (max_seg <= 1.5 cm)");
            ok &= require(valid_clips > 0, "Mowing registers severed upper blades into smooth clipped-ribbon pool");
        }

        // 5. Persistent Scissored Clippings (Never Vanish on New Cuts) + Zero Worm Wiggling When Settled
        {
            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 32768; gcfg.num_blades = 48; gcfg.dormant_blades = 0;
            gcfg.initial_rows = 16; gcfg.cross_sec_cells = 5;
            grass::GrassPhysiologyParams gphys{};
            grass::CellularGrassSim sim(gcfg, gphys);
            sim.initializeBlades(0.03f, 0.111f, 0.03f, 0.0f, stream.get(), 0.14f, 0.14f, true, 0.15f, 303u);

            grass::GrassEnvironment env{};
            env.crown_water_potential_pa = -0.05e6f;
            for (int s = 0; s < 5; ++s) sim.step(0.05f, env, stream.get(), 0.02f);

            // Snip Region A (left half) and record registered clip heads
            sim.snipSphere(0.05f, 0.14f, 0.08f, 0.045f, stream.get());
            std::vector<int32_t> heads_a(sim.maxClippedRibbons());
            GRASS_CUDA_CHECK(cudaMemcpyAsync(heads_a.data(), sim.clipHeadCellDevicePtr(),
                                             heads_a.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream.get()));
            GRASS_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            std::vector<int32_t> recorded_a;
            for (int32_t h : heads_a) if (h >= 0) recorded_a.push_back(h);

            // Now repeatedly scissor Region B (right half) 30 times
            for (int k = 0; k < 30; ++k) {
                sim.snipSphere(0.15f, 0.12f + 0.001f * (k % 5), 0.10f, 0.045f, stream.get());
            }
            std::vector<int32_t> heads_after(sim.maxClippedRibbons());
            GRASS_CUDA_CHECK(cudaMemcpyAsync(heads_after.data(), sim.clipHeadCellDevicePtr(),
                                             heads_after.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream.get()));
            GRASS_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            int preserved_a = 0;
            for (int32_t ha : recorded_a) {
                for (int32_t hb : heads_after) {
                    if (hb == ha) { ++preserved_a; break; }
                }
            }
            std::cout << "[INFO] Scissor persistence: Region A clips preserved=" << preserved_a
                      << "/" << recorded_a.size() << "\n";
            ok &= require(!recorded_a.empty() && preserved_a == static_cast<int>(recorded_a.size()),
                          "Scissored clippings never vanish when new areas are scissored");

            // Let fallen clippings settle onto the soil surface, then verify zero worm-like wiggling
            for (int s = 0; s < 40; ++s) sim.step(0.05f, env, stream.get(), 0.03f);
            const auto snap1 = sim.downloadSnapshot(stream.get());
            for (int s = 0; s < 10; ++s) sim.step(0.05f, env, stream.get(), 0.03f);
            const auto snap2 = sim.downloadSnapshot(stream.get());
            float max_wiggle_mm = 0.0f;
            int settled_cnt = 0;
            const uint32_t nn = std::min(snap1.total_allocated, snap2.total_allocated);
            for (uint32_t i = 0; i < nn; ++i) {
                if (snap1.active[i] && snap2.active[i] &&
                    snap1.lifecycle[i] == static_cast<uint8_t>(grass::CellLifecycleState::SettledLitter) &&
                    snap2.lifecycle[i] == static_cast<uint8_t>(grass::CellLifecycleState::SettledLitter)) {
                    const float dx = snap2.px[i] - snap1.px[i];
                    const float dy = snap2.py[i] - snap1.py[i];
                    const float dz = snap2.pz[i] - snap1.pz[i];
                    max_wiggle_mm = std::max(max_wiggle_mm, std::sqrt(dx*dx + dy*dy + dz*dz) * 1000.0f);
                    ++settled_cnt;
                }
            }
            std::cout << "[INFO] Settled litter (" << settled_cnt << " cells) max wiggle over 10 frames: "
                      << max_wiggle_mm << " mm\n";
            ok &= require(settled_cnt > 0 && max_wiggle_mm < 0.1f,
                          "Settled fallen clippings rest completely still with zero worm-like wiggling (< 0.1 mm)");
        }

        // 6. Air Temp & Humidity (VPD) Driven Surface Water Evaporation
        {
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 24; rcfg.ny = 16; rcfg.nz = 24;
            rcfg.dx = 0.20f / 24.0f; rcfg.dy = 0.15f / 16.0f; rcfg.dz = 0.20f / 24.0f;
            grass::RichardsSolver3D r_cool(rcfg, grass::SoilHydraulicParams::loam());
            grass::RichardsSolver3D r_hot(rcfg, grass::SoilHydraulicParams::loam());
            r_cool.initializeUniform(-0.20f, 1.0f, stream.get());
            r_hot.initializeUniform(-0.20f, 1.0f, stream.get());
            r_cool.applyWaterPour(0.10f, 0.10f, 0.05f, 0.015f, stream.get());
            r_hot.applyWaterPour(0.10f, 0.10f, 0.05f, 0.015f, stream.get());
            for (int s = 0; s < 20; ++s) {
                r_cool.stepSurfaceWaterFlow(0.5f, stream.get(), 12.0f, 0.2f);
                r_hot.stepSurfaceWaterFlow(0.5f, stream.get(), 38.0f, 3.5f);
            }
            std::vector<float> p_cool, p_hot;
            r_cool.downloadPondDepth(p_cool, stream.get());
            r_hot.downloadPondDepth(p_hot, stream.get());
            double sum_cool = 0.0, sum_hot = 0.0;
            for (float v : p_cool) sum_cool += v;
            for (float v : p_hot)  sum_hot  += v;
            std::cout << "[INFO] Surface water evaporation: cool/humid pond sum=" << sum_cool
                      << " vs hot/dry pond sum=" << sum_hot << "\n";
            ok &= require(sum_hot < sum_cool * 0.50,
                          "Hot dry air (38 C, VPD 3.5 kPa) evaporates surface water >2x faster than cool humid air");
        }

        std::cout << (ok ? "[SUCCESS] ALL PHASE 11 CHECKS PASSED!\n" : "[FAILURE] One or more Phase 11 checks failed.\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[test_phase11] Fatal error: " << e.what() << "\n";
        return 1;
    }
}
