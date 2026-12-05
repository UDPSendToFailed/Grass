#include "plant/cellular_grass.h"
#include "plant/root_system.h"
#include "soil/richards_solver.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("Root-Soil Coupling CTest failed: " + msg);
    }
}

size_t idx3(uint32_t x, uint32_t y, uint32_t z, uint32_t nx, uint32_t nz) {
    return (static_cast<size_t>(y) * nz + z) * nx + x;
}

void verifyCoupledSoilRootWaterBalance(cudaStream_t stream) {
    grass::RichardsSolverConfig rcfg{};
    rcfg.nx = 12; rcfg.ny = 12; rcfg.nz = 12;
    rcfg.dx = 0.01f; rcfg.dy = 0.01f; rcfg.dz = 0.01f;
    rcfg.max_picard_iters = 10;
    rcfg.rbgs_sweeps_per_picard = 16;

    grass::RichardsSolver3D soil(rcfg, grass::SoilHydraulicParams::loam());
    soil.initializeUniform(-0.30f, 1.0f, stream);

    grass::RootSystemConfig root_cfg{};
    root_cfg.max_nodes = 2048;
    root_cfg.initial_roots = 6;
    root_cfg.domain_width_m = 0.12f;
    root_cfg.domain_depth_m = 0.12f;
    root_cfg.domain_length_m = 0.12f;

    grass::RootPhysiologyParams root_phys{};
    root_phys.radial_conductance_m_pa_s = 1.0e-10f; // Amplified for fast measurable drawdown in CTest
    root_phys.growth_rate_m_s = 0.0f;               // Hold geometry fixed for exact mass-balance check

    grass::RootSystemSim roots(root_cfg, root_phys);
    roots.initializeCrown(0.06f, 0.10f, 0.06f, stream);

    const double vol_before = soil.computeTotalWaterVolumeM3(stream);

    grass::RichardsBoundaryConfig bc{};
    bc.top_flux_m_s = 0.0f;
    bc.bottom_type = grass::BottomBoundaryType::NoFlux;

    double cumulative_root_uptake = 0.0;
    constexpr float kDt = 2.0f;
    for (int s = 0; s < 15; ++s) {
        const auto res = roots.stepCoupled(0.0f, -0.50e6f, soil, stream);
        require(res.total_uptake_m3_s > 0.0, "Root system must draw water from wet soil");
        cumulative_root_uptake += res.total_uptake_m3_s * kDt;
        soil.step(kDt, bc, stream);
    }

    const double vol_after = soil.computeTotalWaterVolumeM3(stream);
    const double soil_loss = vol_before - vol_after;
    const double rel_err = std::fabs(soil_loss - cumulative_root_uptake) / cumulative_root_uptake;

    require(soil_loss > 0.0, "Soil did not lose water to root sink");
    require(rel_err < 0.02, "Coupled soil-root water balance mismatch: rel_err=" + std::to_string(rel_err));
    std::cout << "  [OK] Coupled soil-root water mass balance (rel_err=" << (rel_err * 100.0) << "%)\n";
}

void verifyHydrotropismAndBranching(cudaStream_t stream) {
    grass::RichardsSolverConfig rcfg{};
    rcfg.nx = 20; rcfg.ny = 16; rcfg.nz = 20;
    rcfg.dx = 0.01f; rcfg.dy = 0.01f; rcfg.dz = 0.01f;

    grass::RichardsSolver3D soil(rcfg, grass::SoilHydraulicParams::loam());
    soil.initializeUniform(-5.0f, 1.0f, stream);

    // Create a smooth horizontal moisture gradient: dry on left (x=0), wet on right (x=19)
    std::vector<float> h_grad(soil.totalVoxels());
    for (uint32_t y = 0; y < rcfg.ny; ++y) {
        for (uint32_t z = 0; z < rcfg.nz; ++z) {
            for (uint32_t x = 0; x < rcfg.nx; ++x) {
                const float t = static_cast<float>(x) / static_cast<float>(rcfg.nx - 1);
                h_grad[idx3(x, y, z, rcfg.nx, rcfg.nz)] = -15.0f * (1.0f - t) + (-0.05f) * t;
            }
        }
    }
    soil.uploadHead(h_grad, stream);

    grass::RootSystemConfig root_cfg{};
    root_cfg.max_nodes = 4096;
    root_cfg.initial_roots = 6;
    root_cfg.domain_width_m = 0.20f;
    root_cfg.domain_depth_m = 0.16f;
    root_cfg.domain_length_m = 0.20f;

    grass::RootPhysiologyParams root_phys{};
    root_phys.growth_rate_m_s = 1.5e-3f;
    root_phys.hydrotropism_weight = 12.0f;
    root_phys.lateral_branch_prob = 0.25f;

    grass::RootSystemSim roots(root_cfg, root_phys);
    roots.initializeCrown(0.10f, 0.14f, 0.10f, stream);

    for (int s = 0; s < 30; ++s) {
        roots.stepCoupled(0.5f, -0.40e6f, soil, stream);
    }

    const auto snap = roots.downloadSnapshot(stream);
    require(snap.total_nodes > root_cfg.initial_roots + 1,
            "Root tips failed to elongate and spawn new root segments");

    double sum_x = 0.0;
    int tip_count = 0;
    for (uint32_t i = 0; i < snap.total_nodes; ++i) {
        if (!snap.active[i]) continue;
        require(std::isfinite(snap.px[i]) && std::isfinite(snap.py[i]) && std::isfinite(snap.pz[i]),
                "Non-finite root node position");
        require(snap.px[i] >= 0.0f && snap.px[i] <= root_cfg.domain_width_m, "Root escaped X bounds");
        require(snap.py[i] >= 0.0f && snap.py[i] <= root_cfg.domain_depth_m, "Root escaped Y bounds");
        require(snap.pz[i] >= 0.0f && snap.pz[i] <= root_cfg.domain_length_m, "Root escaped Z bounds");
        if (snap.parent_idx[i] >= 0) {
            const int32_t p = snap.parent_idx[i];
            const float dx = snap.px[i] - snap.px[p];
            const float dy = snap.py[i] - snap.py[p];
            const float dz = snap.pz[i] - snap.pz[p];
            const float seg_len = std::sqrt(dx*dx + dy*dy + dz*dz);
            require(seg_len <= 0.008f, "Root segment stretched into spear: len=" + std::to_string(seg_len));
        }
        if (snap.is_tip[i]) {
            sum_x += snap.px[i];
            ++tip_count;
        }
    }
    const float mean_tip_x = static_cast<float>(sum_x / std::max(tip_count, 1));
    require(mean_tip_x > 0.103f,
            "Root hydrotropism failed to steer tips toward wetter right half: mean_tip_x=" + std::to_string(mean_tip_x));
    std::cout << "  [OK] Root hydrotropism & branching (nodes=" << snap.total_nodes
              << ", mean_tip_x=" << mean_tip_x << " m > 0.10 m)\n";
}

void verifyEndToEndSoilRootShootCoupling(cudaStream_t stream) {
    grass::RichardsSolverConfig rcfg{};
    rcfg.nx = 10; rcfg.ny = 10; rcfg.nz = 10;
    rcfg.dx = 0.01f; rcfg.dy = 0.01f; rcfg.dz = 0.01f;

    grass::RichardsSolver3D wet_soil(rcfg, grass::SoilHydraulicParams::loam());
    wet_soil.initializeUniform(-0.10f, 1.0f, stream);

    grass::RichardsSolver3D dry_soil(rcfg, grass::SoilHydraulicParams::loam());
    dry_soil.initializeUniform(-95.0f, 1.0f, stream); // ~ -0.93 MPa drought soil

    grass::RootSystemConfig root_cfg{};
    root_cfg.domain_width_m = 0.10f; root_cfg.domain_depth_m = 0.10f; root_cfg.domain_length_m = 0.10f;
    grass::RootPhysiologyParams rphys{};
    rphys.growth_rate_m_s = 0.0f;

    grass::RootSystemSim wet_roots(root_cfg, rphys);
    grass::RootSystemSim dry_roots(root_cfg, rphys);
    wet_roots.initializeCrown(0.05f, 0.09f, 0.05f, stream);
    dry_roots.initializeCrown(0.05f, 0.09f, 0.05f, stream);

    grass::CellularGrassConfig gcfg{};
    gcfg.max_cells = 1024; gcfg.num_blades = 1; gcfg.initial_rows = 10; gcfg.cross_sec_cells = 5;
    grass::GrassPhysiologyParams gphys{};
    gphys.lockhart_extensibility = 0.0f;

    grass::CellularGrassSim wet_grass(gcfg, gphys);
    grass::CellularGrassSim dry_grass(gcfg, gphys);
    wet_grass.initializeBlades(0.05f, 0.09f, 0.05f, 0.01f, stream);
    dry_grass.initializeBlades(0.05f, 0.09f, 0.05f, 0.01f, stream);

    for (int s = 0; s < 50; ++s) {
        const auto wet_c = wet_roots.stepCoupled(0.0f, -0.4e6f, wet_soil, stream);
        const auto dry_c = dry_roots.stepCoupled(0.0f, -0.4e6f, dry_soil, stream);

        grass::GrassEnvironment wet_env{};
        wet_env.vpd_kpa = 2.0f;
        wet_env.crown_water_potential_pa = wet_c.effective_crown_psi_pa;

        grass::GrassEnvironment dry_env{};
        dry_env.vpd_kpa = 2.0f;
        dry_env.crown_water_potential_pa = dry_c.effective_crown_psi_pa;

        wet_grass.step(0.05f, wet_env, stream);
        dry_grass.step(0.05f, dry_env, stream);
    }

    auto meanTurgor = [](const grass::CellularGrassSim::CellSnapshot& snap) {
        double sum = 0.0;
        int cnt = 0;
        for (uint32_t i = 0; i < snap.total_allocated; ++i) {
            if (snap.active[i]) { sum += snap.turgor_pa[i]; ++cnt; }
        }
        return static_cast<float>(sum / std::max(cnt, 1));
    };

    const float wet_p = meanTurgor(wet_grass.downloadSnapshot(stream));
    const float dry_p = meanTurgor(dry_grass.downloadSnapshot(stream));
    require(wet_p > dry_p + 0.05e6f, "Wet soil must sustain higher shoot turgor than drought soil");
    std::cout << "  [OK] End-to-end Soil->Root->Shoot coupling (wet_turgor="
              << (wet_p * 1e-6f) << " MPa > dry_turgor=" << (dry_p * 1e-6f) << " MPa)\n";

    // Also verify multi-crown root seeding distributes roots across all grass crowns
    std::vector<float> cx = {0.02f, 0.05f, 0.08f};
    std::vector<float> cy = {0.09f, 0.09f, 0.09f};
    std::vector<float> cz = {0.03f, 0.05f, 0.07f};
    wet_roots.initializeMultipleCrowns(cx, cy, cz, 4, stream);
    const auto msnap = wet_roots.downloadSnapshot(stream);
    require(msnap.total_nodes == 15, "Multi-crown seeding must allocate num_crowns * (roots_per_crown + 1) nodes");
    std::cout << "  [OK] Multi-crown root seeding verified (3 crowns -> 15 initial nodes)\n";
}

} // namespace

int main() {
    try {
        grass::selectCudaDeviceByLuid(0, 0);
        grass::CudaStream stream;

        std::cout << "[test_root_soil_coupling] Running Phase 4 coupled root-soil suite...\n";
        verifyCoupledSoilRootWaterBalance(stream.get());
        verifyHydrotropismAndBranching(stream.get());
        verifyEndToEndSoilRootShootCoupling(stream.get());

        std::cout << "[test_root_soil_coupling] PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[test_root_soil_coupling] FAILED: " << e.what() << "\n";
        return 1;
    }
}
