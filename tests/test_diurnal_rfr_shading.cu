#include "plant/cellular_grass.h"

#include <iostream>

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
    bool ok = true;
    grass::CudaStream stream;

    // -----------------------------------------------------------------------
    // 1. Nocturnal Dark Respiration (WSC Drawdown) & Root-Pressure Xylem Refilling
    // -----------------------------------------------------------------------
    grass::CellularGrassConfig gcfg{};
    gcfg.max_cells = 8192;
    gcfg.num_blades = 24;
    gcfg.dormant_blades = 24;
    gcfg.initial_rows = 16;
    gcfg.cross_sec_cells = 5;
    gcfg.initial_cell_len_m = 2.4e-3f;
    gcfg.initial_cell_rad_m = 0.38e-3f;

    grass::GrassPhysiologyParams gphys{};
    gphys.lockhart_extensibility = 2.0e-6f;
    gphys.xylem_conductance = 1.8e-13f;

    grass::CellularGrassSim sim(gcfg, gphys);
    sim.initializeBlades(0.02f, 0.111f, 0.02f, 0.0f, stream.get(), 0.16f, 0.16f, true, 0.15f);

    // Induce daytime drought embolism first
    grass::GrassEnvironment day_drought{};
    day_drought.sunlight_intensity = 1.2f;
    day_drought.vpd_kpa = 4.5f;
    day_drought.air_temp_c = 28.0f;
    day_drought.soil_moisture_beta = 0.15f;
    day_drought.crown_water_potential_pa = -2.2e6f;
    day_drought.enable_mortality = false;
    for (int s = 0; s < 12; ++s) sim.step(0.25f, day_drought, stream.get());

    const auto snap_emb = sim.downloadSnapshot(stream.get());
    float emb_day = 0.0f;
    int emb_cnt = 0;
    for (uint32_t i = 0; i < snap_emb.total_allocated; ++i) {
        if (snap_emb.active[i]) { emb_day += snap_emb.embolism[i]; ++emb_cnt; }
    }
    emb_day /= static_cast<float>(emb_cnt > 0 ? emb_cnt : 1);
    const float wsc_before_night = sim.queryLiveStats(stream.get()).mean_wsc;

    // Nighttime recovery: sunlight = 0, moist nocturnal root pressure (-0.12 MPa)
    grass::GrassEnvironment night_env{};
    night_env.sunlight_intensity = 0.0f;
    night_env.vpd_kpa = 0.2f;
    night_env.air_temp_c = 16.0f;
    night_env.soil_moisture_beta = 0.85f;
    night_env.crown_water_potential_pa = -0.12e6f;
    night_env.enable_mortality = false;
    for (int s = 0; s < 25; ++s) sim.step(0.4f, night_env, stream.get());

    const auto snap_night = sim.downloadSnapshot(stream.get());
    float emb_night = 0.0f;
    emb_cnt = 0;
    for (uint32_t i = 0; i < snap_night.total_allocated; ++i) {
        if (snap_night.active[i]) { emb_night += snap_night.embolism[i]; ++emb_cnt; }
    }
    emb_night /= static_cast<float>(emb_cnt > 0 ? emb_cnt : 1);
    const float wsc_after_night = sim.queryLiveStats(stream.get()).mean_wsc;

    std::cout << "[INFO] Diurnal night: WSC " << wsc_before_night << " -> " << wsc_after_night
              << " | Embolism " << emb_day << " -> " << emb_night << "\n";
    ok &= require(wsc_after_night < wsc_before_night - 0.05f,
                  "Nocturnal dark respiration draws down crown WSC fructan reserves");
    ok &= require(emb_day > 0.25f && emb_night < emb_day * 0.4f,
                  "Nocturnal root pressure dissolves daytime xylem cavitation embolisms");

    // -----------------------------------------------------------------------
    // 2. Per-Blade Local Canopy PAR & R:FR Spatial Shading (3D Scissors Patch)
    // -----------------------------------------------------------------------
    grass::CellularGrassConfig dense_cfg = gcfg;
    dense_cfg.max_cells = 32768;
    dense_cfg.num_blades = 240;
    dense_cfg.dormant_blades = 120;
    grass::CellularGrassSim dense_sim(dense_cfg, gphys);
    dense_sim.initializeBlades(0.01f, 0.111f, 0.01f, 0.0f, stream.get(), 0.18f, 0.18f, true, 0.15f);

    grass::GrassEnvironment day_env{};
    day_env.sunlight_intensity = 1.2f;
    day_env.vpd_kpa = 0.7f;
    day_env.air_temp_c = 22.0f;
    day_env.soil_moisture_beta = 0.90f;
    day_env.crown_water_potential_pa = -0.05e6f;
    day_env.enable_mortality = false;

    dense_sim.step(0.05f, day_env, stream.get());
    const float rfr_left_before  = dense_sim.queryLocalRFRAt(0.04f, 0.10f, stream.get());
    const float rfr_right_before = dense_sim.queryLocalRFRAt(0.16f, 0.10f, stream.get());

    // Snip ONLY a localized patch on the left half (x=0.04, z=0.10, radius=0.035)
    dense_sim.snipSphere(0.04f, 0.120f, 0.10f, 0.035f, stream.get());
    dense_sim.snipSphere(0.04f, 0.135f, 0.10f, 0.035f, stream.get());
    for (int s = 0; s < 10; ++s) dense_sim.step(0.1f, day_env, stream.get());

    const float rfr_left_after  = dense_sim.queryLocalRFRAt(0.04f, 0.10f, stream.get());
    const float rfr_right_after = dense_sim.queryLocalRFRAt(0.16f, 0.10f, stream.get());
    const auto st_patch = dense_sim.queryLiveStats(stream.get());

    std::cout << "[INFO] Local R:FR patch: left " << rfr_left_before << " -> " << rfr_left_after
              << " | right(unclipped) " << rfr_right_before << " -> " << rfr_right_after
              << " | active_blades=" << st_patch.active_blades << "\n";

    ok &= require(rfr_left_after > rfr_right_after + 0.15f && rfr_left_after > 0.42f,
                  "Localized 3D Scissors snip raises local R:FR > 0.42 only in the cut patch");
    ok &= require(st_patch.active_blades > dense_cfg.num_blades,
                  "Local canopy opening activates dormant tillers in the snipped patch");

    return ok ? 0 : 1;
}
