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
    bool ok = true;
    grass::CudaStream stream;

    grass::CellularGrassConfig gcfg{};
    gcfg.max_cells = 4096;
    gcfg.num_blades = 16;
    gcfg.initial_rows = 16;
    gcfg.cross_sec_cells = 5;
    gcfg.initial_cell_len_m = 2.4e-3f;
    gcfg.initial_cell_rad_m = 0.38e-3f;

    grass::GrassPhysiologyParams gphys{};
    gphys.lockhart_extensibility = 2.0e-6f;
    gphys.xylem_conductance = 1.8e-13f;

    auto makeHealthyEnv = []() {
        grass::GrassEnvironment e{};
        e.sunlight_intensity = 1.2f;
        e.vpd_kpa = 0.8f;
        e.air_temp_c = 22.0f;
        e.soil_moisture_beta = 0.90f;
        e.crown_water_potential_pa = -0.05e6f;
        e.root_o2_frac = 0.20f;
        e.enable_mortality = true;
        return e;
    };

    // -----------------------------------------------------------------------
    // 1. Lethal Drought / Hydraulic Failure Mortality
    // -----------------------------------------------------------------------
    {
        grass::CellularGrassSim sim(gcfg, gphys);
        sim.initializeBlades(0.02f, 0.111f, 0.02f, 0.0f, stream.get(), 0.16f, 0.16f, true, 0.15f);
        auto env = makeHealthyEnv();
        env.crown_water_potential_pa = -3.2e6f; // Lethal drought tension
        env.vpd_kpa = 5.5f;
        env.soil_moisture_beta = 0.05f;
        for (int s = 0; s < 65; ++s) sim.step(0.4f, env, stream.get());
        const auto st = sim.queryLiveStats(stream.get());
        std::cout << "[INFO] Lethal drought: active=" << st.active_blades << " dead=" << st.dead_blades << "\n";
        ok &= require(st.dead_blades == gcfg.num_blades && st.active_blades == 0,
                      "Lethal drought/embolism kills grass crowns and converts blades to litter");
    }

    // -----------------------------------------------------------------------
    // 2. Lethal Heat Stress Mortality (> 35 C, e.g. 42 C)
    // -----------------------------------------------------------------------
    {
        grass::CellularGrassSim sim(gcfg, gphys);
        sim.initializeBlades(0.02f, 0.111f, 0.02f, 0.0f, stream.get(), 0.16f, 0.16f, true, 0.15f);
        auto env = makeHealthyEnv();
        env.air_temp_c = 42.0f;
        for (int s = 0; s < 65; ++s) sim.step(0.4f, env, stream.get());
        const auto st = sim.queryLiveStats(stream.get());
        std::cout << "[INFO] Lethal heat (42 C): active=" << st.active_blades << " dead=" << st.dead_blades << "\n";
        ok &= require(st.dead_blades == gcfg.num_blades && st.active_blades == 0,
                      "Sustained 42 C heat stress kills grass crowns");
    }

    // -----------------------------------------------------------------------
    // 3. Lethal Freezing Winterkill (LT50 < -6 C, e.g. -12 C)
    // -----------------------------------------------------------------------
    {
        grass::CellularGrassSim sim(gcfg, gphys);
        sim.initializeBlades(0.02f, 0.111f, 0.02f, 0.0f, stream.get(), 0.16f, 0.16f, true, 0.15f);
        auto env = makeHealthyEnv();
        env.air_temp_c = -12.0f;
        for (int s = 0; s < 65; ++s) sim.step(0.4f, env, stream.get());
        const auto st = sim.queryLiveStats(stream.get());
        std::cout << "[INFO] Lethal frost (-12 C): active=" << st.active_blades << " dead=" << st.dead_blades << "\n";
        ok &= require(st.dead_blades == gcfg.num_blades && st.active_blades == 0,
                      "Freezing -12 C frost triggers LT50 crown winterkill");
    }

    // -----------------------------------------------------------------------
    // 4. Repeated Scalping WSC Starvation Mortality
    // -----------------------------------------------------------------------
    {
        grass::CellularGrassSim sim(gcfg, gphys);
        sim.initializeBlades(0.02f, 0.111f, 0.02f, 0.0f, stream.get(), 0.16f, 0.16f, true, 0.15f);
        auto env = makeHealthyEnv();
        env.sunlight_intensity = 0.05f; // Low light prevents WSC recovery between scalps
        for (int cut = 0; cut < 5; ++cut) {
            sim.shearAtHeight(0.112f, stream.get(), true);
            sim.step(0.4f, env, stream.get());
        }
        for (int s = 0; s < 110; ++s) sim.step(0.4f, env, stream.get());
        const auto st = sim.queryLiveStats(stream.get());
        std::cout << "[INFO] Repeated scalping WSC starvation: active=" << st.active_blades
                  << " dead=" << st.dead_blades << "\n";
        ok &= require(st.dead_blades == gcfg.num_blades && st.active_blades == 0,
                      "Repeated scalping drains crown WSC fructans and starves blades to death");
    }

    // -----------------------------------------------------------------------
    // 5. Determinate Mature Leaf Length Cap & Natural 3-Leaf Turnover
    // -----------------------------------------------------------------------
    {
        grass::CellularGrassSim sim(gcfg, gphys);
        sim.initializeBlades(0.02f, 0.111f, 0.02f, 0.0f, stream.get(), 0.16f, 0.16f, true, 0.15f);
        auto env = makeHealthyEnv();
        env.air_temp_c = 25.0f;
        for (int s = 0; s < 260; ++s) {
            sim.step(0.4f, env, stream.get());
        }
        const auto st = sim.queryLiveStats(stream.get());
        std::cout << "[INFO] Determinate mature canopy: active=" << st.active_blades
                  << " height=" << (st.mean_blade_height_m * 100.0f) << " cm"
                  << " natural_litter=" << st.litter_cells << "\n";
        ok &= require(st.mean_blade_height_m > 0.04f && st.mean_blade_height_m < 0.145f,
                      "Determinate Lolium blade length cap prevents infinite 20+ cm hair");
        ok &= require(st.litter_cells > 0,
                      "Natural 3-phyllochron leaf turnover sheds senesced blades into litter");
    }

    // -----------------------------------------------------------------------
    // 6. Default Healthy Settings Regression (NEVER drop dead on default settings!)
    //    + Genetic Resilience Produces Staggered Survival Under Moderate Heat (36.5 C)
    // -----------------------------------------------------------------------
    {
        grass::RichardsSolverConfig rcfg{};
        rcfg.nx = 12; rcfg.ny = 12; rcfg.nz = 12;
        rcfg.dx = 0.20f / 12.0f; rcfg.dy = 0.15f / 12.0f; rcfg.dz = 0.20f / 12.0f;
        grass::RichardsSolver3D loam(rcfg, grass::SoilHydraulicParams::loam());
        loam.initializeUniform(-0.50f, 1.0f, stream.get());

        grass::RootSystemConfig root_cfg{};
        root_cfg.max_nodes = 1024;
        root_cfg.initial_roots = 6;
        grass::RootSystemSim roots(root_cfg, grass::RootPhysiologyParams{});
        roots.initializeCrown(0.10f, 0.10f, 0.10f, stream.get());

        grass::CellularGrassSim sim(gcfg, gphys);
        sim.initializeBlades(0.02f, 0.111f, 0.02f, 0.0f, stream.get(), 0.16f, 0.16f, true, 0.15f, 1337u);

        grass::RichardsBoundaryConfig rbc{};
        rbc.air_temp_c = 20.0f;
        rbc.solar_irradiance_w_m2 = 500.0f;

        auto env = makeHealthyEnv();
        env.air_temp_c = 20.0f;
        env.sunlight_intensity = 1.0f;
        env.vpd_kpa = 0.90f;

        float last_o2 = 0.20f;
        for (int s = 0; s < 120; ++s) {
            if ((s % 4) == 0) loam.step(0.5f, rbc, stream.get());
            const auto c = roots.stepCoupled(0.05f, -0.35e6f, loam, stream.get(), 1.0f);
            last_o2 = c.mean_rootzone_o2;
            env.root_o2_frac = last_o2;
            env.crown_water_potential_pa = c.effective_crown_psi_pa;
            sim.step(0.15f, env, stream.get());
        }
        const auto st = sim.queryLiveStats(stream.get());
        std::cout << "[INFO] Default Normal settings (120 steps): O2=" << (last_o2 * 100.0f)
                  << "% active=" << st.active_blades << " dead=" << st.dead_blades
                  << " health=" << st.mean_health << "\n";
        ok &= require(last_o2 >= 0.12f && st.dead_blades == 0 && st.mean_health >= 0.90f,
                      "Default Normal settings keep soil well-aerated (>=12% O2) with zero grass mortality");

        // Now apply moderate heatwave (36.5 C) -> genetic resilience yields staggered partial mortality!
        env.air_temp_c = 36.5f;
        for (int s = 0; s < 65; ++s) sim.step(0.4f, env, stream.get());
        const auto st_mod = sim.queryLiveStats(stream.get());
        std::cout << "[INFO] Moderate heatwave (36.5 C) genetic spread: active=" << st_mod.active_blades
                  << " dead=" << st_mod.dead_blades << "\n";
        ok &= require(st_mod.dead_blades > 0 && st_mod.active_blades > 0,
                      "Per-blade genetic resilience produces staggered survival (weak die first, hardy survive)");
    }

    return ok ? 0 : 1;
}
