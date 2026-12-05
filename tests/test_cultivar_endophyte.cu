#include "core/cuda_context.h"
#include "plant/cellular_grass.h"

#include <cmath>
#include <iostream>
#include <vector>

using namespace grass;

static void runCultivar(LoliumCultivar cultivar,
                        float& out_height_m,
                        float& out_horiz_spread_m,
                        cudaStream_t stream) {
    CellularGrassConfig cfg{};
    cfg.max_cells = 16384;
    cfg.num_blades = 12;
    cfg.dormant_blades = 0;
    cfg.initial_rows = 12;
    cfg.cross_sec_cells = 3;
    cfg.initial_cell_len_m = 2.5e-3f;

    GrassPhysiologyParams phys{};
    float habit_lean = 1.0f;
    applyCultivarPreset(cultivar, cfg, phys, habit_lean);

    CellularGrassSim sim(cfg, phys);
    sim.initializeBlades(0.05f, 0.15f, 0.05f, 0.015f, stream, 0.08f, 0.08f, false, 0.15f, 42u);

    GrassEnvironment env{};
    env.sunlight_intensity = 1.0f;
    env.air_temp_c = 20.0f;
    env.vpd_kpa = 0.9f;
    env.wind_x = 0.0f;
    env.wind_z = 0.0f;
    env.enable_honami_wind = false;
    env.habit_lean_scale = habit_lean;

    // Step 12 simulated hours (24 x 0.5 hr)
    for (int i = 0; i < 24; ++i) {
        sim.step(0.5f, env, stream, 0.05f);
    }

    const auto stats = sim.queryLiveStats(stream);
    out_height_m = stats.mean_blade_height_m;

    const auto snap = sim.downloadSnapshot(stream);
    float sum_spread = 0.0f;
    for (uint32_t b = 0; b < cfg.num_blades; ++b) {
        const uint32_t base_c = b * cfg.initial_rows * cfg.cross_sec_cells + 1;
        const uint32_t tip_c  = b * cfg.initial_rows * cfg.cross_sec_cells + (cfg.initial_rows - 1) * cfg.cross_sec_cells + 1;
        const float dx = snap.px[tip_c] - snap.px[base_c];
        const float dz = snap.pz[tip_c] - snap.pz[base_c];
        sum_spread += std::sqrt(dx * dx + dz * dz);
    }
    out_horiz_spread_m = sum_spread / static_cast<float>(cfg.num_blades);
}

int main() {
    GRASS_CUDA_CHECK(cudaSetDevice(0));
    CudaStream stream;

    // 1. Cultivar & ploidy comparison: Tetraploid 4x (erect, fast) vs Diploid 2x vs Prostrate 2x (spreading, compact)
    float h_dip = 0.0f, sp_dip = 0.0f;
    float h_tet = 0.0f, sp_tet = 0.0f;
    float h_pro = 0.0f, sp_pro = 0.0f;
    runCultivar(LoliumCultivar::DiploidTurf,      h_dip, sp_dip, stream.get());
    runCultivar(LoliumCultivar::TetraploidForage, h_tet, sp_tet, stream.get());
    runCultivar(LoliumCultivar::ProstrateTurf,    h_pro, sp_pro, stream.get());

    if (!(h_tet > h_dip && h_dip > h_pro)) {
        std::cerr << "FAIL: Cultivar height ordering violated! tetra=" << h_tet
                  << " diploid=" << h_dip << " prostrate=" << h_pro << "\n";
        return 1;
    }
    if (!(sp_pro > sp_tet * 1.3f)) {
        std::cerr << "FAIL: Prostrate turf did not lean/spread more than erect tetraploid forage! pro="
                  << sp_pro << " tetra=" << sp_tet << "\n";
        return 1;
    }

    // 2. Paired A/B Epichloe endophyte test:
    //    (a) Small WSC carbon cost in dark maintenance
    //    (b) Improved survival/health under 37.5 C heatwave
    CellularGrassConfig cfg{};
    cfg.max_cells = 16384;
    cfg.num_blades = 24;
    cfg.dormant_blades = 0;
    cfg.initial_rows = 12;
    cfg.cross_sec_cells = 3;
    cfg.initial_cell_len_m = 2.5e-3f;

    CellularGrassSim sim_endo(cfg, GrassPhysiologyParams{});
    sim_endo.initializeBlades(0.05f, 0.15f, 0.05f, 0.015f, stream.get(), 0.08f, 0.08f, false, 0.15f, 99u);

    CellularGrassSim sim_free(cfg, GrassPhysiologyParams{});
    sim_free.initializeBlades(0.05f, 0.15f, 0.05f, 0.015f, stream.get(), 0.08f, 0.08f, false, 0.15f, 99u);

    GrassEnvironment env_dark{};
    env_dark.sunlight_intensity = 0.0f;
    env_dark.air_temp_c = 18.0f;
    env_dark.vpd_kpa = 0.6f;

    GrassEnvironment env_dark_endo = env_dark;
    env_dark_endo.enable_epichloe_endophyte = true;
    GrassEnvironment env_dark_free = env_dark;
    env_dark_free.enable_epichloe_endophyte = false;

    for (int i = 0; i < 20; ++i) {
        sim_endo.step(0.5f, env_dark_endo, stream.get(), 0.05f);
        sim_free.step(0.5f, env_dark_free, stream.get(), 0.05f);
    }
    const auto st_dark_endo = sim_endo.queryLiveStats(stream.get());
    const auto st_dark_free = sim_free.queryLiveStats(stream.get());
    if (!(st_dark_endo.mean_wsc < st_dark_free.mean_wsc)) {
        std::cerr << "FAIL: Epichloe endophyte did not draw carbon/WSC maintenance cost! endo="
                  << st_dark_endo.mean_wsc << " free=" << st_dark_free.mean_wsc << "\n";
        return 1;
    }

    // Now expose both to a 37.5 C heatwave for 18 simulated hours
    GrassEnvironment env_heat_endo = env_dark_endo;
    env_heat_endo.sunlight_intensity = 1.0f;
    env_heat_endo.air_temp_c = 37.5f;
    env_heat_endo.vpd_kpa = 3.0f;

    GrassEnvironment env_heat_free = env_heat_endo;
    env_heat_free.enable_epichloe_endophyte = false;

    for (int i = 0; i < 36; ++i) {
        sim_endo.step(0.5f, env_heat_endo, stream.get(), 0.05f);
        sim_free.step(0.5f, env_heat_free, stream.get(), 0.05f);
    }
    const auto st_heat_endo = sim_endo.queryLiveStats(stream.get());
    const auto st_heat_free = sim_free.queryLiveStats(stream.get());

    if (!(st_heat_endo.mean_health > st_heat_free.mean_health) &&
        !(st_heat_endo.dead_blades < st_heat_free.dead_blades)) {
        std::cerr << "FAIL: Epichloe endophyte did not buffer 37.5 C heatwave stress! endo_h="
                  << st_heat_endo.mean_health << " free_h=" << st_heat_free.mean_health
                  << " endo_dead=" << st_heat_endo.dead_blades << " free_dead=" << st_heat_free.dead_blades << "\n";
        return 1;
    }

    std::cout << "CultivarAndEpichloeEndophyte PASS: h(tet/dip/pro)="
              << (h_tet * 100.0f) << "/" << (h_dip * 100.0f) << "/" << (h_pro * 100.0f) << "cm"
              << " spread(pro/tet)=" << (sp_pro * 100.0f) << "/" << (sp_tet * 100.0f) << "cm"
              << " heat_health(endo/free)=" << st_heat_endo.mean_health << "/" << st_heat_free.mean_health
              << " dead(endo/free)=" << st_heat_endo.dead_blades << "/" << st_heat_free.dead_blades << "\n";
    return 0;
}
