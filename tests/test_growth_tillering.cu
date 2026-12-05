#include "plant/cellular_grass.h"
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
    bool ok = true;
    grass::CudaStream stream;

    // -----------------------------------------------------------------------
    // 1. Lock-Free Ring-Buffer Free-List + 3-Zone Post-Mow Regrowth (+1.5 cm+)
    //    + Canopy R:FR Tillering Activation
    // -----------------------------------------------------------------------
    grass::RichardsSolverConfig rcfg{};
    rcfg.nx = 16; rcfg.ny = 12; rcfg.nz = 16;
    rcfg.dx = 0.20f / 16.0f; rcfg.dy = 0.15f / 12.0f; rcfg.dz = 0.20f / 16.0f;
    grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
    richards.initializeUniform(-0.20f, 1.0f, stream.get());

    grass::CellularGrassConfig gcfg{};
    gcfg.max_cells = 4096; // Deliberately tight pool to prove ring-buffer recycling prevents exhaustion!
    gcfg.num_blades = 24;
    gcfg.dormant_blades = 16; // 16 dormant axillary tiller buds waiting for R:FR > 0.42
    gcfg.initial_rows = 20;
    gcfg.cross_sec_cells = 5; // 24 * 20 * 5 = 2400 initial cells out of 4096
    gcfg.initial_cell_len_m = 2.4e-3f;
    gcfg.initial_cell_rad_m = 0.38e-3f;

    grass::GrassPhysiologyParams gphys{};
    gphys.lockhart_extensibility = 2.0e-6f;
    gphys.xylem_conductance = 1.8e-13f;
    gphys.litter_dpm_decay_rate = 0.55f;
    gphys.litter_rpm_decay_rate = 0.25f;

    grass::CellularGrassSim sim(gcfg, gphys);
    sim.initializeBlades(0.02f, 0.111f, 0.02f, 0.0f, stream.get(),
                         0.16f, 0.16f, true, 0.15f);

    const auto s_init = sim.queryLiveStats(stream.get());
    std::cout << "[INFO] Initial: living=" << s_init.living_cells
              << " blades=" << s_init.active_blades
              << " height=" << (s_init.mean_blade_height_m * 100.0f) << " cm"
              << " R:FR=" << s_init.basal_r_fr << "\n";

    // Mow lawn down to 13.0 cm (leaves ~1.5-2.0 cm stubble above ~11.3 cm soil top)
    sim.shearAtHeight(0.130f, stream.get(), false);

    // Let clippings fall & settle (pause growth during the 1.5s fall via cool temp so we measure pure post-mow baseline!)
    grass::GrassEnvironment env{};
    env.sunlight_intensity = 1.2f;
    env.vpd_kpa = 0.6f;
    env.air_temp_c = 4.0f; // Temporarily cool while clippings settle onto topsoil
    env.soil_moisture_beta = 0.90f;
    env.crown_water_potential_pa = -0.05e6f;
    env.crown_nitrate_supply = 2.0e-9f;

    for (int step = 0; step < 30; ++step) {
        sim.step(0.05f, env, stream.get());
    }
    const auto s_mowed = sim.queryLiveStats(stream.get());
    std::cout << "[INFO] Post-mow: living=" << s_mowed.living_cells
              << " litter=" << s_mowed.litter_cells
              << " height=" << (s_mowed.mean_blade_height_m * 100.0f) << " cm"
              << " R:FR=" << s_mowed.basal_r_fr << "\n";

    ok &= require(s_mowed.litter_cells > 500, "Mowing produced detached/settled litter cells");
    ok &= require(s_mowed.basal_r_fr > 0.42f, "Canopy opening raised basal R:FR above 0.42 tillering threshold");

    // Decompose settled litter -> verify slots recycle into lock-free ring buffer!
    for (int step = 0; step < 40; ++step) {
        sim.stepLitterDecomposition(0.5f, richards, stream.get());
    }
    const auto s_humified = sim.queryLiveStats(stream.get());
    std::cout << "[INFO] Post-humify: litter=" << s_humified.litter_cells
              << " free_list_available=" << s_humified.free_list_available << "\n";
    ok &= require(s_humified.free_list_available > 500,
                  "Humified litter cells pushed into lock-free sm_89 ring-buffer free-list");

    // Now regrow with warm 22 C temperature & time-lapse steps -> verify +1.5 cm+ regrowth & tiller activation!
    env.air_temp_c = 22.0f;
    for (int step = 0; step < 120; ++step) {
        sim.step(0.25f, env, stream.get());
    }
    const auto s_regrown = sim.queryLiveStats(stream.get());
    const float regrowth_m = s_regrown.mean_blade_height_m - s_mowed.mean_blade_height_m;
    std::cout << "[INFO] Post-regrowth: living=" << s_regrown.living_cells
              << " blades=" << s_regrown.active_blades
              << " height=" << (s_regrown.mean_blade_height_m * 100.0f) << " cm"
              << " delta=" << (regrowth_m * 100.0f) << " cm"
              << " free_list_left=" << s_regrown.free_list_available << "\n";

    ok &= require(regrowth_m >= 0.015f,
                  "Lolium 3-zone basal elongation visibly regrew blade height by >= 1.5 cm after mowing");
    if (regrowth_m < 0.015f) {
        const auto snap = sim.downloadSnapshot(stream.get());
        std::cout << "[DIAG] total_allocated=" << snap.total_allocated << "\n";
        for (uint32_t k = 0; k < 20 && k < snap.total_allocated; ++k) {
            std::cout << "  cell[" << k << "] act=" << int(snap.active[k])
                      << " lc=" << int(snap.lifecycle[k])
                      << " tis=" << int(snap.tissue_type[k])
                      << " py=" << snap.py[k]
                      << " len=" << (snap.length_rest[k] * 1000.0f) << "mm"
                      << " P=" << (snap.turgor_pa[k] * 1e-6f) << "MPa"
                      << " psi=" << (snap.water_potential_pa[k] * 1e-6f) << "MPa"
                      << " C=" << snap.carbon_sugar[k] << "\n";
        }
    }
    ok &= require(s_regrown.active_blades > gcfg.num_blades,
                  "Canopy R:FR > 0.42 activated dormant axillary tiller buds");
    ok &= require(s_regrown.free_list_available < s_humified.free_list_available,
                  "Mitosis and tillering popped recycled slots from the lock-free ring-buffer");

    // -----------------------------------------------------------------------
    // 2. Thermal Time Gate: Lolium growth halts completely below T_base = 4.9 C
    // -----------------------------------------------------------------------
    grass::CellularGrassConfig cold_cfg{};
    cold_cfg.max_cells = 1024;
    cold_cfg.num_blades = 4;
    cold_cfg.initial_rows = 8;
    cold_cfg.cross_sec_cells = 5;
    cold_cfg.initial_cell_len_m = 2.0e-3f;
    grass::CellularGrassSim cold_sim(cold_cfg, gphys);
    cold_sim.initializeBlades(0.05f, 0.111f, 0.05f, 0.01f, stream.get());

    grass::GrassEnvironment cold_env = env;
    cold_env.air_temp_c = 3.0f; // Below 4.9 C Lolium base temperature!
    const auto cold_before = cold_sim.downloadSnapshot(stream.get());
    for (int step = 0; step < 30; ++step) {
        cold_sim.step(0.25f, cold_env, stream.get());
    }
    const auto cold_after = cold_sim.downloadSnapshot(stream.get());
    double sum_len_before = 0.0, sum_len_after = 0.0;
    for (uint32_t i = 0; i < cold_before.total_allocated; ++i) {
        sum_len_before += cold_before.length_rest[i];
        sum_len_after  += cold_after.length_rest[i];
    }
    ok &= require(std::fabs(sum_len_after - sum_len_before) < 1e-6 &&
                  cold_after.total_allocated == cold_before.total_allocated,
                  "Lolium thermal time gate halts cell elongation and mitosis below 4.9 C");

    // -----------------------------------------------------------------------
    // 3. High-Speed 92x Growth -> Mow -> Complete Litter Rotting Regression Test
    //    (Proves clippings never freeze at 0% decay even after heavy photosynthesis/elongation)
    // -----------------------------------------------------------------------
    grass::RichardsSolver3D r_fast(rcfg, grass::SoilHydraulicParams::loam());
    r_fast.initializeUniform(-0.20f, 0.5f, stream.get());
    std::vector<float> hum_before;
    r_fast.downloadHumus(hum_before, stream.get());
    double total_hum_before = 0.0;
    for (float h : hum_before) total_hum_before += h;

    grass::CellularGrassSim fast_sim(gcfg, gphys);
    fast_sim.initializeBlades(0.02f, 0.111f, 0.02f, 0.0f, stream.get(), 0.16f, 0.16f, true, 0.15f);
    // Simulate heavy 92x growth before mowing
    for (int step = 0; step < 60; ++step) {
        fast_sim.step(0.24f, env, stream.get());
    }
    fast_sim.shearAtHeight(0.130f, stream.get(), false);
    // Settle clippings and decompose at high time scale
    for (int step = 0; step < 50; ++step) {
        fast_sim.step(0.08f, env, stream.get());
        fast_sim.stepLitterDecomposition(1.2f, r_fast, stream.get());
    }
    const auto s_fast = fast_sim.queryLiveStats(stream.get());
    std::vector<float> hum_after;
    r_fast.downloadHumus(hum_after, stream.get());
    double total_hum_after = 0.0;
    for (float h : hum_after) total_hum_after += h;
    std::cout << "[INFO] 92x Mow+Rot check: remaining_litter=" << s_fast.litter_cells
              << " humus_delta=" << (total_hum_after - total_hum_before) << "\n";
    ok &= require(s_fast.litter_cells == 0 && total_hum_after > total_hum_before,
                  "High-speed 92x clippings rot completely into soil humus without stalling");

    return ok ? 0 : 1;
}
