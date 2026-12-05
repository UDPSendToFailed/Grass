#include "plant/root_system.h"
#include "soil/richards_solver.h"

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

    grass::RichardsSolverConfig rcfg{};
    rcfg.nx = 12; rcfg.ny = 12; rcfg.nz = 12;
    rcfg.dx = 0.20f / 12.0f; rcfg.dy = 0.15f / 12.0f; rcfg.dz = 0.20f / 12.0f;

    // -----------------------------------------------------------------------
    // 1. Waterlogging (AFP < 0.10) Drives 3D Soil O2 < 0.05 + Root Hypoxia & Necrosis
    // -----------------------------------------------------------------------
    grass::RichardsSolver3D wet_soil(rcfg, grass::SoilHydraulicParams::clay());
    wet_soil.initializeUniform(0.15f, 1.0f, stream.get()); // Saturated clay: AFP ~ 0 (< 0.10)

    grass::RichardsBoundaryConfig wbc{};
    wbc.top_flux_m_s = 1.0e-5f;
    wbc.air_temp_c = 25.0f;

    grass::RootSystemConfig root_cfg{};
    root_cfg.max_nodes = 1024;
    root_cfg.initial_roots = 6;
    grass::RootPhysiologyParams rphys{};
    rphys.growth_rate_m_s = 1.5e-3f;
    grass::RootSystemSim wet_roots(root_cfg, rphys);
    wet_roots.initializeCrown(0.10f, 0.10f, 0.10f, stream.get());

    const auto c_start = wet_roots.stepCoupled(0.1f, -0.35e6f, wet_soil, stream.get(), 1.0f);
    for (int s = 0; s < 35; ++s) {
        wet_soil.step(1.5f, wbc, stream.get());
        wet_roots.stepCoupled(1.0f, -0.35e6f, wet_soil, stream.get(), 1.0f);
    }
    const auto c_end = wet_roots.stepCoupled(0.5f, -0.35e6f, wet_soil, stream.get(), 1.0f);

    std::vector<float> o2_vals;
    wet_soil.downloadO2(o2_vals, stream.get());
    const float deep_o2 = o2_vals[2 * rcfg.nz * rcfg.nx + (rcfg.nz / 2) * rcfg.nx + (rcfg.nx / 2)];
    std::cout << "[INFO] Waterlogged clay: deep_O2=" << deep_o2
              << " root_uptake_start=" << c_start.total_uptake_m3_s
              << " root_uptake_end=" << c_end.total_uptake_m3_s
              << " active_roots=" << c_end.active_root_nodes << "\n";

    ok &= require(deep_o2 < 0.05f, "Waterlogged soil (AFP < 0.10) drops 3D O2 below 5% hypoxia threshold");
    ok &= require(c_end.total_uptake_m3_s < c_start.total_uptake_m3_s * 0.5,
                  "Root hypoxia throttles water uptake under waterlogging");
    ok &= require(c_end.active_root_nodes <= 2,
                  "Sustained anoxia (O2 < 2%) triggers necrotic dieback of flooded root segments");

    // -----------------------------------------------------------------------
    // 2. Shoot-Carbon-Gated Root Growth & Rhizosphere Exudation into Soil BIO
    // -----------------------------------------------------------------------
    grass::RichardsSolver3D loam_soil(rcfg, grass::SoilHydraulicParams::loam());
    loam_soil.initializeUniform(-0.20f, 1.0f, stream.get());
    std::vector<float> bio0;
    loam_soil.downloadBio(bio0, stream.get());
    double sum_bio0 = 0.0;
    for (float b : bio0) sum_bio0 += b;

    grass::RootSystemSim starved_roots(root_cfg, rphys);
    starved_roots.initializeCrown(0.10f, 0.11f, 0.10f, stream.get());
    for (int s = 0; s < 15; ++s) {
        starved_roots.stepCoupled(0.25f, -0.35e6f, loam_soil, stream.get(), /*shoot_carbon_budget=*/0.0f);
    }
    const uint32_t starved_nodes = starved_roots.downloadSnapshot(stream.get()).total_nodes;

    grass::RootSystemSim fed_roots(root_cfg, rphys);
    fed_roots.initializeCrown(0.10f, 0.11f, 0.10f, stream.get());
    for (int s = 0; s < 15; ++s) {
        fed_roots.stepCoupled(0.25f, -0.35e6f, loam_soil, stream.get(), /*shoot_carbon_budget=*/1.0f);
    }
    const uint32_t fed_nodes = fed_roots.downloadSnapshot(stream.get()).total_nodes;

    std::vector<float> bio1;
    loam_soil.downloadBio(bio1, stream.get());
    double sum_bio1 = 0.0;
    for (float b : bio1) sum_bio1 += b;

    std::cout << "[INFO] Shoot C gating: starved_nodes=" << starved_nodes
              << " fed_nodes=" << fed_nodes
              << " bio_gain=" << (sum_bio1 - sum_bio0) << "\n";
    ok &= require(starved_nodes == 7 && fed_nodes > 12,
                  "Shoot carbon starvation halts root tip elongation while fed shoots drive root growth");
    ok &= require(sum_bio1 > sum_bio0,
                  "Living roots exude rhizosphere carbon directly into soil BIO pool");

    return ok ? 0 : 1;
}
