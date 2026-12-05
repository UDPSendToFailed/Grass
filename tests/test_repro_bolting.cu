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
    RichardsSolver3D richards(rcfg, SoilHydraulicParams{});
    richards.initializeUniform(-0.30f, 1.0f, stream.get());

    RootSystemConfig root_cfg{};
    root_cfg.max_nodes = 4096;
    RootSystemSim roots(root_cfg, RootPhysiologyParams{});
    roots.initializeMultipleCrowns({0.10f}, {0.145f}, {0.10f}, 4u, stream.get(), {0});

    CellularGrassConfig cfg{};
    cfg.max_cells = 131072;
    cfg.num_blades = 30;
    cfg.dormant_blades = 300;
    cfg.initial_rows = 12;
    cfg.cross_sec_cells = 3;
    cfg.initial_cell_len_m = 6.5e-3f; // Mature spring blades (~7.8 cm)

    GrassPhysiologyParams phys{};

    GrassEnvironment env_long{};
    env_long.sunlight_intensity = 1.0f;
    env_long.air_temp_c = 19.0f;
    env_long.vpd_kpa = 1.0f;
    env_long.day_length_hours = 15.0f; // Long day (> 13 h)
    env_long.enable_reproduction = true;
    env_long.wind_x = 1.2f;
    env_long.wind_z = 0.4f;
    env_long.terrain_width_m = 0.20f;
    env_long.terrain_length_m = 0.20f;

    // 1. Negative Control A: Unvernalized + long day -> must NOT bolt or shed seeds
    CellularGrassSim sim_unvern(cfg, phys);
    sim_unvern.initializeBlades(0.06f, 0.15f, 0.06f, 0.02f, stream.get(), 0.08f, 0.08f, false, 0.15f, 42u);
    for (int step = 0; step < 40; ++step) {
        sim_unvern.step(0.6f, env_long, stream.get(), 0.05f);
    }
    const auto ext_unvern = sim_unvern.queryExtStats(stream.get());
    if (ext_unvern.bolting_or_heading_blades != 0 || ext_unvern.shedding_blades != 0) {
        std::cerr << "FAIL: unvernalized control bolted without winter chilling!\n";
        return 1;
    }

    // 2. Negative Control B: Vernalized + short day (10 h) -> photoperiod gate must block bolting
    CellularGrassSim sim_shortday(cfg, phys);
    sim_shortday.initializeBlades(0.06f, 0.15f, 0.06f, 0.02f, stream.get(), 0.08f, 0.08f, false, 0.15f, 42u);
    sim_shortday.setVernalizationForTest(1.0f, stream.get());
    GrassEnvironment env_short = env_long;
    env_short.day_length_hours = 10.0f;
    for (int step = 0; step < 40; ++step) {
        sim_shortday.step(0.6f, env_short, stream.get(), 0.05f);
    }
    const auto ext_short = sim_shortday.queryExtStats(stream.get());
    if (ext_short.bolting_or_heading_blades != 0 || ext_short.shedding_blades != 0) {
        std::cerr << "FAIL: vernalized short-day control bolted despite short photoperiod!\n";
        return 1;
    }

    // 3. Treatment: Vernalized + long day (15 h) -> bolts, heads, and naturally reseeds
    CellularGrassSim sim(cfg, phys);
    sim.initializeBlades(0.06f, 0.15f, 0.06f, 0.02f, stream.get(), 0.08f, 0.08f, false, 0.15f, 42u);
    sim.setVernalizationForTest(1.0f, stream.get());

    uint32_t total_shed = 0;
    for (int step = 0; step < 60; ++step) {
        sim.step(0.6f, env_long, stream.get(), 0.05f);
        std::vector<float> sx, sz;
        sim.consumeShedSeeds(sx, sz, stream.get());
        for (size_t i = 0; i < sx.size(); ++i) {
            total_shed += sim.sowSeedsAt(sx[i], sz[i], 0.01f, richards, roots, stream.get(), 1u, static_cast<uint32_t>(step * 17 + i));
        }
    }

    const auto ext = sim.queryExtStats(stream.get());
    if (ext.bolting_or_heading_blades == 0 && ext.shedding_blades == 0) {
        std::cerr << "FAIL: vernalized long-day tillers did not bolt/head!\n";
        return 1;
    }
    if (total_shed == 0) {
        std::cerr << "FAIL: shedding spikelets did not naturally reseed onto soil!\n";
        return 1;
    }

    // 4. Verify mowing terminates reproductive stems
    sim.shearAtHeight(0.16f, stream.get(), false);
    const auto ext_after_mow = sim.queryExtStats(stream.get());
    if (ext_after_mow.bolting_or_heading_blades != 0 || ext_after_mow.shedding_blades != 0) {
        std::cerr << "FAIL: mowing did not reset reproductive culms!\n";
        return 1;
    }

    std::cout << "ReproductiveBoltingReseeding PASS: unvern_ctrl=0 shortday_ctrl=0"
              << " bolting/heading=" << ext.bolting_or_heading_blades
              << " shedding=" << ext.shedding_blades
              << " naturally_reseeded=" << total_shed << " (mow reset verified)\n";
    return 0;
}
