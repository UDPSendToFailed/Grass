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
        std::cout << "=== PHASE 10 CTEST: DISTURBANCE BIOMECHANICS & SURFACE PONDING ===\n";

        // -------------------------------------------------------------------
        // 1. Fredlund-Morgenstern Suction Cohesion + Wu-Waldron RAR Oracle
        // -------------------------------------------------------------------
        {
            const auto loam = grass::SoilHydraulicParams::loam();
            const float tau_sat  = grass::RichardsSolver3D::evalFredlundShearStrengthKPaHost(0.0f,   2.0f, 0.0f, loam);
            const float tau_damp = grass::RichardsSolver3D::evalFredlundShearStrengthKPaHost(150.0f, 2.0f, 0.0f, loam);
            const float tau_rar  = grass::RichardsSolver3D::evalFredlundShearStrengthKPaHost(0.0f,   2.0f, 0.0006f, loam);
            const float tr_thick = grass::RootSystemSim::evalRootTensileStrengthMPaHost(0.45f);
            const float tr_fine  = grass::RootSystemSim::evalRootTensileStrengthMPaHost(0.10f);

            std::cout << "[INFO] Fredlund tau: sat=" << tau_sat << " kPa, damp(150kPa)=" << tau_damp
                      << " kPa, rooted(0.06% RAR)=" << tau_rar << " kPa (+" << ((tau_rar / tau_sat - 1.0f) * 100.0f) << "%)\n";
            std::cout << "[INFO] Root tensile strength: d=0.45mm -> " << tr_thick
                      << " MPa, d=0.10mm -> " << tr_fine << " MPa\n";

            ok &= require(tau_damp > tau_sat * 4.0f,
                          "Fredlund-Morgenstern damp suction (150 kPa) strongly increases cohesion over saturated mud");
            ok &= require(tau_rar > tau_sat * 2.2f,
                          "Wu-Waldron 0.06% Lolium RAR boosts shear strength > +120% over bare saturated loam");
            ok &= require(std::fabs(tr_thick - 7.92f) < 0.05f && tr_fine > 300.0f,
                          "Lolium root tensile power-law matches 7.92 MPa structural and ~365 MPa fine roots");
        }

        // -------------------------------------------------------------------
        // 2. Anisotropic Cosserat Trampling: Turgid Elastic Recovery vs Dry Permanent Crease
        // -------------------------------------------------------------------
        {
            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 16384;
            gcfg.num_blades = 24;
            gcfg.dormant_blades = 0;
            gcfg.initial_rows = 16;
            gcfg.cross_sec_cells = 5;
            grass::GrassPhysiologyParams gphys{};

            // (a) Hydrated turgid grass
            grass::CellularGrassSim sim_wet(gcfg, gphys);
            sim_wet.initializeBlades(0.06f, 0.111f, 0.06f, 0.0f, stream.get(), 0.08f, 0.08f, true, 0.15f, 77u);
            grass::GrassEnvironment env_wet{};
            env_wet.crown_water_potential_pa = -0.02e6f;
            env_wet.vpd_kpa = 0.5f;
            sim_wet.applyStompTrample(0.10f, 0.10f, 0.05f, 600.0f, stream.get());
            const float wet_bend0 = sim_wet.queryMeanPlasticBend(stream.get());
            const float wet_twist = sim_wet.queryMeanTwistAbs(stream.get());
            for (int s = 0; s < 25; ++s) sim_wet.step(0.3f, env_wet, stream.get());
            const float wet_bend1 = sim_wet.queryMeanPlasticBend(stream.get());

            // (b) Dry wilted grass (turgor collapsed)
            grass::CellularGrassSim sim_dry(gcfg, gphys);
            sim_dry.initializeBlades(0.06f, 0.111f, 0.06f, 0.0f, stream.get(), 0.08f, 0.08f, true, 0.15f, 77u);
            grass::GrassEnvironment env_dry{};
            env_dry.crown_water_potential_pa = -2.2e6f;
            env_dry.vpd_kpa = 5.0f;
            env_dry.enable_mortality = false;
            for (int s = 0; s < 20; ++s) sim_dry.step(0.3f, env_dry, stream.get()); // Wilt blades first
            sim_dry.applyStompTrample(0.10f, 0.10f, 0.05f, 600.0f, stream.get());
            const float dry_bend0 = sim_dry.queryMeanPlasticBend(stream.get());
            for (int s = 0; s < 25; ++s) sim_dry.step(0.3f, env_dry, stream.get());
            const float dry_bend1 = sim_dry.queryMeanPlasticBend(stream.get());

            std::cout << "[INFO] Cosserat Stomp: wet bend " << wet_bend0 << " -> " << wet_bend1
                      << " (twist=" << wet_twist << "), dry crease " << dry_bend0 << " -> " << dry_bend1 << "\n";
            ok &= require(wet_twist > 0.05f, "Anisotropic open-strip Cosserat torsion twists blades on stomp");
            ok &= require(wet_bend1 < wet_bend0 * 0.45f, "Turgid stomped grass recovers elastically over hours");
            ok &= require(dry_bend1 > wet_bend1 * 2.5f && dry_bend1 >= dry_bend0 * 0.85f,
                          "Dry wilted grass exceeds 3% strain yield and retains permanent plastic crease");
        }

        // -------------------------------------------------------------------
        // 3. Unified Organism Pullout vs. Stem Snap Tug-of-War
        // -------------------------------------------------------------------
        {
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 32; rcfg.ny = 24; rcfg.nz = 32;
            rcfg.dx = 0.20f / 32.0f; rcfg.dy = 0.15f / 24.0f; rcfg.dz = 0.20f / 32.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.50f, 1.0f, stream.get());

            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 16384; gcfg.num_blades = 24; gcfg.dormant_blades = 0;
            gcfg.initial_rows = 16; gcfg.cross_sec_cells = 5;
            grass::CellularGrassSim grass_sim(gcfg, grass::GrassPhysiologyParams{});
            grass_sim.initializeBlades(0.06f, 0.111f, 0.06f, 0.0f, stream.get(), 0.08f, 0.08f, true, 0.15f, 99u);

            grass::RootSystemConfig root_cfg{};
            grass::RootSystemSim roots(root_cfg, grass::RootPhysiologyParams{});
            roots.initializeCrown(0.10f, 0.110f, 0.10f, stream.get());

            // (a) Pull in loose moist loam -> F_pullout < F_break -> UPROOT INTACT
            const auto pull_loose = grass_sim.applyPullUproot(0.08f, 0.08f, 0.03f, 0.1f, richards, roots, stream.get());

            // (b) Stomp heavily on another spot (compaction -> PR > 2.0 MPa), then pull -> F_pullout >= F_break -> SNAP!
            for (int k = 0; k < 4; ++k) {
                richards.applyStompImpulse(0.12f, 0.12f, 0.035f, 800.0f, stream.get());
            }
            const auto pull_comp = grass_sim.applyPullUproot(0.12f, 0.12f, 0.03f, 0.7f, richards, roots, stream.get());

            std::cout << "[INFO] Pull loose loam: uprooted=" << pull_loose.uprooted_blades
                      << " snapped=" << pull_loose.snapped_blades
                      << " | Pull compacted: uprooted=" << pull_comp.uprooted_blades
                      << " snapped=" << pull_comp.snapped_blades << "\n";
            ok &= require(pull_loose.uprooted_blades > 0 && pull_loose.snapped_blades == 0,
                          "Pulling in loose moist loam uproots tufts intact (F_pullout < F_break)");
            ok &= require(pull_comp.snapped_blades > 0 && pull_comp.uprooted_blades == 0,
                          "Pulling in stomped compacted soil snaps stems while roots stay locked underground");
        }

        // -------------------------------------------------------------------
        // 4. Dig Excavation, Downhill Water Pooling & Localized Puddle Hypoxia
        // -------------------------------------------------------------------
        {
            grass::RichardsSolverConfig rcfg{};
            rcfg.nx = 32; rcfg.ny = 24; rcfg.nz = 32;
            rcfg.dx = 0.20f / 32.0f; rcfg.dy = 0.15f / 24.0f; rcfg.dz = 0.20f / 32.0f;
            grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
            richards.initializeUniform(-0.50f, 1.0f, stream.get());

            std::vector<float> sy0;
            richards.downloadSurfaceHeight(sy0, stream.get());
            const size_t c_idx = 16u * 32u + 16u; // Center (0.10, 0.10)
            const size_t rim_idx = 16u * 32u + 22u; // Rim (~3.75 cm away)
            const size_t far_idx = 4u * 32u + 4u; // Far dry corner

            // Dig crater at center
            for (int k = 0; k < 4; ++k) {
                richards.applyDigImpulse(0.10f, 0.10f, 0.030f, 0.008f, stream.get());
            }
            std::vector<float> sy1;
            richards.downloadSurfaceHeight(sy1, stream.get());

            // Pour water slightly off-center -> should run downhill and pool inside the dug crater!
            richards.applyWaterPour(0.112f, 0.10f, 0.025f, 0.025f, stream.get());
            grass::RichardsBoundaryConfig rbc{};
            rbc.top_flux_m_s = 0.0f;
            rbc.bottom_type = grass::BottomBoundaryType::FreeDrainage;
            for (int s = 0; s < 40; ++s) {
                richards.stepSurfacePondingAndSlump(120.0f, 0.0f, stream.get());
                richards.step(120.0f, rbc, stream.get());
            }

            std::vector<float> pond, o2, theta;
            richards.downloadPondDepth(pond, stream.get());
            richards.downloadO2(o2, stream.get());
            richards.downloadTheta(theta, stream.get());

            const size_t ry_top  = 23u;
            const size_t ry_root = 18u;
            const float o2_puddle_top  = o2[(ry_top  * 32u + 16u) * 32u + 16u] * 100.0f;
            const float th_puddle_top  = theta[(ry_top * 32u + 16u) * 32u + 16u];
            const float o2_puddle_root = o2[(ry_root * 32u + 16u) * 32u + 16u] * 100.0f;
            const float th_puddle_root = theta[(ry_root * 32u + 16u) * 32u + 16u];
            const float o2_dry         = o2[(ry_top  * 32u + 4u)  * 32u + 4u]  * 100.0f;

            std::cout << "[INFO] Dig center dy=" << ((sy1[c_idx] - sy0[c_idx]) * 1000.0f)
                      << " mm, rim dy=+" << ((sy1[rim_idx] - sy0[rim_idx]) * 1000.0f) << " mm\n";
            std::cout << "[INFO] Puddle depth center=" << (pond[c_idx] * 1000.0f)
                      << " mm, far=" << (pond[far_idx] * 1000.0f)
                      << " mm | Top(y=23) theta=" << th_puddle_top << " O2=" << o2_puddle_top
                      << "% | Root(y=18) theta=" << th_puddle_root << " O2=" << o2_puddle_root
                      << "% | Dry corner O2=" << o2_dry << "%\n";

            ok &= require(sy1[c_idx] < sy0[c_idx] - 0.010f && sy1[rim_idx] > sy0[rim_idx] + 0.001f,
                          "Dig impulse excavates crater and piles displaced dirt onto rim");
            ok &= require(pond[c_idx] > 0.002f && pond[far_idx] < 1e-4f,
                          "Poured water flows downhill and pools inside the dug hole");
            ok &= require(o2_puddle_top < 5.0f && o2_dry > 16.0f,
                          "Localized puddle triggers hypoxia ONLY under the puddle while dry ground stays >16% O2");

            // 5. Real-time wall-clock water flow (1.0s) + Live-heightfield fallen litter collision
            richards.applyWaterPour(0.130f, 0.10f, 0.020f, 0.020f, stream.get());
            for (int f = 0; f < 60; ++f) {
                richards.stepSurfaceWaterFlow(0.016f, stream.get()); // 1 real second @ 60 FPS
            }
            std::vector<float> pond_rt;
            richards.downloadPondDepth(pond_rt, stream.get());
            const size_t pour_idx = 16u * 32u + 21u;
            std::cout << "[INFO] Real-time 1.0s water flow: pour_rim=" << (pond_rt[pour_idx] * 1000.0f)
                      << " mm -> crater_center=" << (pond_rt[c_idx] * 1000.0f) << " mm\n";
            ok &= require(pond_rt[c_idx] > pond_rt[pour_idx] * 4.0f,
                          "Real-time shallow-water flow rushes off rim into crater within 1.0 real second");

            grass::CellularGrassConfig lcfg{};
            lcfg.max_cells = 8192; lcfg.num_blades = 12; lcfg.dormant_blades = 0;
            lcfg.initial_rows = 16; lcfg.cross_sec_cells = 5;
            grass::CellularGrassSim lsim(lcfg, grass::GrassPhysiologyParams{});
            lsim.initializeBlades(0.098f, 0.111f, 0.098f, 0.0f, stream.get(), 0.004f, 0.004f, true, 0.15f, 55u);
            lsim.shearAtHeight(0.112f, stream.get(), false); // Cut blades above crater
            grass::GrassEnvironment lenv{};
            lenv.live_surface_y = richards.surfaceHeightDevicePtr();
            lenv.terrain_nx = rcfg.nx; lenv.terrain_nz = rcfg.nz;
            lenv.terrain_width_m = 0.20f; lenv.terrain_length_m = 0.20f;
            for (int f = 0; f < 60; ++f) lsim.step(0.016f, lenv, stream.get(), 0.016f);
            const auto lsnap = lsim.downloadSnapshot(stream.get());
            float min_lit_y = 1.0f;
            for (uint32_t i = 0; i < lsnap.total_allocated; ++i) {
                if (lsnap.active[i] &&
                    (lsnap.lifecycle[i] == static_cast<uint8_t>(grass::CellLifecycleState::DetachedFalling) ||
                     lsnap.lifecycle[i] == static_cast<uint8_t>(grass::CellLifecycleState::SettledLitter))) {
                    if (lsnap.py[i] < min_lit_y) min_lit_y = lsnap.py[i];
                }
            }
            std::vector<float> sy_post;
            richards.downloadSurfaceHeight(sy_post, stream.get());
            std::cout << "[INFO] Fallen litter min_y inside crater: " << (min_lit_y * 100.0f)
                      << " cm (live slumped crater floor=" << (sy_post[c_idx] * 100.0f) << " cm)\n";
            ok &= require(std::fabs(min_lit_y - sy_post[c_idx]) < 0.005f,
                          "Fallen blades collide with live dug/slumped crater floor instead of hovering mid-air");
        }

        std::cout << (ok ? "[SUCCESS] ALL PHASE 10 DISTURBANCE BIOMECHANICS CHECKS PASSED!\n"
                         : "[FAILURE] One or more Phase 10 checks failed.\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[test_phase10] Fatal error: " << e.what() << "\n";
        return 1;
    }
}
