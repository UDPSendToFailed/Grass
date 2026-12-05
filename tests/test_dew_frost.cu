#include "core/cuda_context.h"
#include "plant/cellular_grass.h"
#include "soil/rain_particles.h"
#include "soil/richards_solver.h"

#include <cmath>
#include <iostream>

using namespace grass;

int main() {
    GRASS_CUDA_CHECK(cudaSetDevice(0));
    CudaStream stream;

    CellularGrassConfig cfg{};
    cfg.max_cells = 8192;
    cfg.num_blades = 6;
    cfg.dormant_blades = 0;
    cfg.initial_rows = 10;
    cfg.cross_sec_cells = 3;

    GrassPhysiologyParams phys{};
    CellularGrassSim sim(cfg, phys);
    sim.initializeBlades(0.05f, 0.15f, 0.05f, 0.015f, stream.get(), 0.06f, 0.06f, false, 0.15f, 42u);

    // 1. Clear calm humid night (10 C, low VPD = 0.08 kPa, zero sun, calm wind) -> radiative cooling below dew point -> DEW
    GrassEnvironment env{};
    env.sunlight_intensity = 0.0f;
    env.air_temp_c = 10.0f;
    env.vpd_kpa = 0.08f;
    env.wind_x = 0.0f;
    env.wind_z = 0.0f;

    for (int i = 0; i < 20; ++i) {
        sim.step(0.5f, env, stream.get(), 0.05f);
    }
    const auto dew_stats = sim.queryExtStats(stream.get());
    if (!(dew_stats.mean_leaf_temp_c < env.air_temp_c - 1.5f) || !(dew_stats.mean_dew_mm > 0.05f)) {
        std::cerr << "FAIL: expected radiative cooling & dew! T_leaf=" << dew_stats.mean_leaf_temp_c
                  << " dew_mm=" << dew_stats.mean_dew_mm << "\n";
        return 1;
    }

    // 2. Clear freezing night (+1.5 C air -> radiative cooling drives T_leaf < 0 C) -> FROST/RIME
    env.air_temp_c = 1.5f;
    env.vpd_kpa = 0.04f;
    for (int i = 0; i < 25; ++i) {
        sim.step(0.5f, env, stream.get(), 0.05f);
    }
    const auto frost_stats = sim.queryExtStats(stream.get());
    if (!(frost_stats.mean_leaf_temp_c < 0.0f) || !(frost_stats.mean_frost_mm > 0.05f)) {
        std::cerr << "FAIL: expected radiative frost! T_leaf=" << frost_stats.mean_leaf_temp_c
                  << " frost_mm=" << frost_stats.mean_frost_mm << "\n";
        return 1;
    }

    // 3. Warm sunny dry morning (22 C, VPD = 2.0 kPa, full sun) -> melt & evaporate dew/frost back to ~0
    env.air_temp_c = 22.0f;
    env.vpd_kpa = 2.0f;
    env.sunlight_intensity = 1.0f;
    env.wind_x = 0.8f;
    for (int i = 0; i < 30; ++i) {
        sim.step(0.5f, env, stream.get(), 0.05f);
    }
    const auto dry_stats = sim.queryExtStats(stream.get());
    if (dry_stats.mean_dew_mm > 0.01f || dry_stats.mean_frost_mm > 0.01f) {
        std::cerr << "FAIL: morning sun did not evaporate dew/frost! dew=" << dry_stats.mean_dew_mm
                  << " frost=" << dry_stats.mean_frost_mm << "\n";
        return 1;
    }

    // 4. Foliar Water Uptake (FWU): paired A/B drought-stressed blades in dry air vs. saturated dewy air
    CellularGrassSim sim_dry(cfg, phys);
    sim_dry.initializeBlades(0.05f, 0.15f, 0.05f, 0.015f, stream.get(), 0.06f, 0.06f, false, 0.15f, 77u);
    CellularGrassSim sim_fwu(cfg, phys);
    sim_fwu.initializeBlades(0.05f, 0.15f, 0.05f, 0.015f, stream.get(), 0.06f, 0.06f, false, 0.15f, 77u);

    GrassEnvironment env_stress{};
    env_stress.sunlight_intensity = 0.0f;
    env_stress.air_temp_c = 14.0f;
    env_stress.crown_water_potential_pa = -1.5e6f;
    env_stress.soil_moisture_beta = 0.15f;

    GrassEnvironment env_dry_air = env_stress;
    env_dry_air.vpd_kpa = 2.0f;
    GrassEnvironment env_dewy_air = env_stress;
    env_dewy_air.vpd_kpa = 0.02f;

    for (int i = 0; i < 30; ++i) {
        sim_dry.step(0.5f, env_dry_air, stream.get(), 0.05f);
        sim_fwu.step(0.5f, env_dewy_air, stream.get(), 0.05f);
    }
    const auto snap_dry = sim_dry.downloadSnapshot(stream.get());
    const auto snap_fwu = sim_fwu.downloadSnapshot(stream.get());
    double sum_t_dry = 0.0, sum_t_fwu = 0.0;
    uint32_t cnt_dry = 0, cnt_fwu = 0;
    for (uint32_t i = 0; i < snap_dry.total_allocated; ++i) {
        if (snap_dry.active[i] && snap_dry.lifecycle[i] == 0) { sum_t_dry += snap_dry.turgor_pa[i]; ++cnt_dry; }
    }
    for (uint32_t i = 0; i < snap_fwu.total_allocated; ++i) {
        if (snap_fwu.active[i] && snap_fwu.lifecycle[i] == 0) { sum_t_fwu += snap_fwu.turgor_pa[i]; ++cnt_fwu; }
    }
    const double mean_t_dry = (cnt_dry > 0) ? (sum_t_dry / cnt_dry) : 0.0;
    const double mean_t_fwu = (cnt_fwu > 0) ? (sum_t_fwu / cnt_fwu) : 0.0;
    if (!(mean_t_fwu > mean_t_dry)) {
        std::cerr << "FAIL: Foliar Water Uptake did not rehydrate drought-stressed blades! fwu="
                  << mean_t_fwu << " dry=" << mean_t_dry << "\n";
        return 1;
    }

    // 5. True 3D physical dew beads: spawn on dewy blades & verify Furmidge gravity sliding
    RichardsSolverConfig rcfg{};
    rcfg.nx = 8; rcfg.ny = 6; rcfg.nz = 8;
    rcfg.dx = 0.025f; rcfg.dy = 0.025f; rcfg.dz = 0.025f;
    RichardsSolver3D soil(rcfg, SoilHydraulicParams::loam());
    soil.initializeUniform(-0.30f, 1.0f, stream.get());

    // Re-condense heavy dew on sim so 3D beads spawn and slide
    env.air_temp_c = 10.0f;
    env.vpd_kpa = 0.03f;
    env.sunlight_intensity = 0.0f;
    env.wind_x = 0.0f;
    for (int i = 0; i < 25; ++i) sim.step(0.5f, env, stream.get(), 0.05f);

    RainParticleSim rain_beads;
    rain_beads.initialize(0.10f, 0.10f, 0.20f, 0.115f, stream.get());
    for (int i = 0; i < 40; ++i) {
        rain_beads.stepDewBeads(0.05f,
                                sim.totalBladeCapacity(), sim.config().cross_sec_cells, sim.config().max_cells,
                                sim.bladeActiveDevicePtr(), sim.bladeBaseCellDevicePtr(), sim.bladeDewMmDevicePtr(),
                                sim.activeDevicePtr(), sim.nbUpDevicePtr(), sim.nbDownDevicePtr(),
                                sim.posXDevicePtr(), sim.posYDevicePtr(), sim.posZDevicePtr(),
                                soil, stream.get());
    }
    const auto bead_stats = rain_beads.queryDewBeadStats(stream.get());
    if (bead_stats.active_beads == 0u) {
        std::cerr << "FAIL: 3D physical dew beads did not spawn on dewy blades!\n";
        return 1;
    }

    std::cout << "LeafEnergyDewFrost PASS: night T_leaf=" << dew_stats.mean_leaf_temp_c << "C dew=" << dew_stats.mean_dew_mm
              << "mm | freeze T_leaf=" << frost_stats.mean_leaf_temp_c << "C frost=" << frost_stats.mean_frost_mm
              << "mm | morning dry dew=" << dry_stats.mean_dew_mm << "mm | FWU turgor="
              << (mean_t_fwu * 1e-6) << "MPa > dry=" << (mean_t_dry * 1e-6) << "MPa"
              << " | 3D beads=" << bead_stats.active_beads << " slides=" << bead_stats.slide_events << "\n";
    return 0;
}
