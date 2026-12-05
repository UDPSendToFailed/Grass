#include "core/cuda_context.h"
#include "plant/cellular_grass.h"
#include "plant/root_system.h"
#include "soil/richards_solver.h"

#include <cmath>
#include <iostream>
#include <vector>

using namespace grass;

int main() {
    GRASS_CUDA_CHECK(cudaSetDevice(0));
    CudaStream stream;

    RichardsSolverConfig rcfg{};
    rcfg.nx = 16; rcfg.ny = 12; rcfg.nz = 16;
    rcfg.dx = 0.0125f; rcfg.dy = 0.0125f; rcfg.dz = 0.0125f;

    // 1. Aluminum (Al3+) toxicity at pH 4.6 vs optimal pH 6.5
    RichardsSolver3D soil_opt(rcfg, SoilHydraulicParams::loam());
    soil_opt.initializeUniform(-0.30f, 1.0f, stream.get());
    soil_opt.setUniformSoilChemistry(6.5f, 1.0f, 1.0f, stream.get());

    RichardsSolver3D soil_acid(rcfg, SoilHydraulicParams::loam());
    soil_acid.initializeUniform(-0.30f, 1.0f, stream.get());
    soil_acid.setUniformSoilChemistry(4.6f, 1.0f, 1.0f, stream.get());

    RootSystemConfig root_cfg{};
    root_cfg.max_nodes = 4096;
    RootPhysiologyParams rphys{};
    rphys.growth_rate_m_s = 6.0e-3f;

    RootSystemSim roots_opt(root_cfg, rphys);
    roots_opt.initializeMultipleCrowns({0.10f}, {0.13f}, {0.10f}, 4u, stream.get(), {0});

    RootSystemSim roots_acid(root_cfg, rphys);
    roots_acid.initializeMultipleCrowns({0.10f}, {0.13f}, {0.10f}, 4u, stream.get(), {0});

    RootSystemSim::CouplingResult c_opt{}, c_acid{};
    for (int i = 0; i < 40; ++i) {
        c_opt  = roots_opt.stepCoupled(0.25f, -0.35e6f, soil_opt, stream.get(), 1.0f);
        c_acid = roots_acid.stepCoupled(0.25f, -0.35e6f, soil_acid, stream.get(), 1.0f);
    }
    if (!(c_opt.active_root_nodes > c_acid.active_root_nodes * 2u)) {
        std::cerr << "FAIL: Al3+ toxicity at pH 4.6 did not stunt roots! opt=" << c_opt.active_root_nodes
                  << " acid=" << c_acid.active_root_nodes << "\n";
        return 1;
    }
    if (!(c_acid.mean_p_avail < 0.40f)) {
        std::cerr << "FAIL: Acidic pH 4.6 did not fix/lock out P! mean_p_avail=" << c_acid.mean_p_avail << "\n";
        return 1;
    }

    // 2. Apply Lime (CaCO3) to acidic soil -> raises pH and restores P availability
    soil_acid.applyLime(0.10f, 0.10f, 0.0f, 6.8f, stream.get());
    const auto c_limed = roots_acid.stepCoupled(0.1f, -0.35e6f, soil_acid, stream.get(), 1.0f);
    if (!(c_limed.mean_soil_ph > 5.8f) || !(c_limed.mean_p_avail > c_acid.mean_p_avail * 1.5f)) {
        std::cerr << "FAIL: Lime did not restore pH/P! pH=" << c_limed.mean_soil_ph
                  << " p_avail=" << c_limed.mean_p_avail << "\n";
        return 1;
    }

    // 3. AMF symbiosis boosts P availability under low soil P
    soil_opt.setUniformSoilChemistry(6.5f, 0.25f, 1.0f, stream.get());
    const auto c_amf_on  = roots_opt.stepCoupled(0.1f, -0.35e6f, soil_opt, stream.get(), 1.0f, nullptr, nullptr, 0, true);
    const auto c_amf_off = roots_opt.stepCoupled(0.1f, -0.35e6f, soil_opt, stream.get(), 1.0f, nullptr, nullptr, 0, false);
    if (!(c_amf_on.mean_p_avail > c_amf_off.mean_p_avail * 1.5f)) {
        std::cerr << "FAIL: AMF did not boost low-P uptake! on=" << c_amf_on.mean_p_avail
                  << " off=" << c_amf_off.mean_p_avail << "\n";
        return 1;
    }

    // 4. Paired A/B shoot P & K deficiency: verify both status drop AND downstream physiological impact
    CellularGrassConfig gcfg{};
    gcfg.max_cells = 8192;
    gcfg.num_blades = 6;
    gcfg.dormant_blades = 6;
    gcfg.initial_rows = 10;
    gcfg.cross_sec_cells = 3;

    CellularGrassSim grass_ctrl(gcfg, GrassPhysiologyParams{});
    grass_ctrl.initializeBlades(0.06f, 0.15f, 0.06f, 0.015f, stream.get(), 0.06f, 0.06f, false, 0.15f, 42u);

    CellularGrassSim grass_def(gcfg, GrassPhysiologyParams{});
    grass_def.initializeBlades(0.06f, 0.15f, 0.06f, 0.015f, stream.get(), 0.06f, 0.06f, false, 0.15f, 42u);

    GrassEnvironment env_ctrl{};
    env_ctrl.sunlight_intensity = 1.0f;
    env_ctrl.air_temp_c = 20.0f;
    env_ctrl.vpd_kpa = 2.5f;
    env_ctrl.soil_p_avail = 1.0f;
    env_ctrl.soil_k_avail = 1.0f;

    GrassEnvironment env_def = env_ctrl;
    env_def.soil_p_avail = 0.12f;
    env_def.soil_k_avail = 0.12f;

    // Step for 30 s under high VPD (2.5 kPa) so K-deficiency impairs stomatal drought tolerance & reduces health
    for (int i = 0; i < 60; ++i) {
        grass_ctrl.step(0.5f, env_ctrl, stream.get(), 0.05f);
        grass_def.step(0.5f, env_def, stream.get(), 0.05f);
    }
    const auto ext_ctrl = grass_ctrl.queryExtStats(stream.get());
    const auto ext_def  = grass_def.queryExtStats(stream.get());
    const auto st_ctrl  = grass_ctrl.queryLiveStats(stream.get());
    const auto st_def   = grass_def.queryLiveStats(stream.get());

    if (!(ext_def.mean_p_status < 0.40f) || !(ext_def.mean_k_status < 0.40f) ||
        !(ext_ctrl.mean_p_status > 0.80f) || !(ext_ctrl.mean_k_status > 0.80f)) {
        std::cerr << "FAIL: Shoot P/K status did not separate control vs deficient! ctrl=("
                  << ext_ctrl.mean_p_status << "," << ext_ctrl.mean_k_status << ") def=("
                  << ext_def.mean_p_status << "," << ext_def.mean_k_status << ")\n";
        return 1;
    }
    if (!(st_def.mean_health < st_ctrl.mean_health - 0.002f)) {
        std::cerr << "FAIL: K deficiency under high VPD did not degrade blade health! ctrl_health="
                  << st_ctrl.mean_health << " def_health=" << st_def.mean_health << "\n";
        return 1;
    }

    std::cout << "SoilPhNpkAndAmfSymbiosis PASS: opt_roots=" << c_opt.active_root_nodes
              << " acid_roots=" << c_acid.active_root_nodes
              << " limed_pH=" << c_limed.mean_soil_ph
              << " AMF_boost=" << (c_amf_on.mean_p_avail / c_amf_off.mean_p_avail) << "x"
              << " shoot_P=" << ext_def.mean_p_status << " shoot_K=" << ext_def.mean_k_status
              << " health_ctrl=" << st_ctrl.mean_health
              << " health_def=" << st_def.mean_health << "\n";
    return 0;
}
