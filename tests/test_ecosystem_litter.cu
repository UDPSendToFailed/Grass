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
        throw std::runtime_error("Phase 6 Ecosystem CTest failed: " + msg);
    }
}

double sumNitrate(const grass::RichardsSolver3D& soil, cudaStream_t stream) {
    std::vector<float> nit;
    soil.downloadNitrate(nit, stream);
    double s = 0.0;
    for (float v : nit) s += static_cast<double>(v);
    return s;
}

void verifyGroundingAndPostMowStability(cudaStream_t stream) {
    grass::CellularGrassConfig cfg{};
    cfg.max_cells = 8192;
    cfg.num_blades = 24;
    cfg.initial_rows = 20;
    cfg.cross_sec_cells = 7;
    cfg.initial_cell_len_m = 2.2e-3f;
    cfg.initial_cell_rad_m = 0.35e-3f;

    grass::CellularGrassSim sim(cfg, grass::GrassPhysiologyParams{});
    sim.initializeBlades(0.02f, 0.11f, 0.02f, 0.0f, stream, 0.16f, 0.16f, /*embed_in_soil=*/true, 0.15f);

    // 1. Verify EVERY blade crown sits strictly embedded below soilTopElevation(x, z) -> ZERO floating gap!
    const auto init = sim.downloadSnapshot(stream);
    const uint32_t cpb = cfg.initial_rows * cfg.cross_sec_cells;
    for (uint32_t b = 0; b < cfg.num_blades; ++b) {
        const uint32_t ci = b * cpb + cfg.cross_sec_cells / 2;
        const float soil_y = grass::soilTopElevation(init.px[ci], init.pz[ci], 0.15f);
        require(init.py[ci] < soil_y - 0.002f, "Grass crown must be embedded inside topsoil (zero gap)");
    }

    // 2. Mow into DetachedFalling litter and step 60 frames -> strict AABB containment (zero porcupine spikes!)
    sim.shearAtHeight(0.132f, stream, /*delete_cut_cells=*/false);

    grass::GrassEnvironment env{};
    env.wind_x = 0.4f;
    env.soil_depth_m = 0.15f;
    for (int s = 0; s < 60; ++s) {
        sim.step(0.04f, env, stream);
    }

    const auto after = sim.downloadSnapshot(stream);
    uint32_t settled = 0;
    for (uint32_t i = 0; i < after.total_allocated; ++i) {
        if (!after.active[i]) continue;
        require(std::isfinite(after.px[i]) && std::isfinite(after.py[i]) && std::isfinite(after.pz[i]),
                "Non-finite cell position after mowing");
        require(after.px[i] >= -0.02f && after.px[i] <= 0.22f &&
                after.pz[i] >= -0.02f && after.pz[i] <= 0.22f &&
                after.py[i] >= 0.09f  && after.py[i] <= 0.25f,
                "Post-mow cell escaped bounding box (spike instability)");
        if (after.lifecycle[i] == static_cast<uint8_t>(grass::CellLifecycleState::SettledLitter)) {
            ++settled;
            const float ground_y = grass::soilTopElevation(after.px[i], after.pz[i], 0.15f);
            require(after.py[i] >= ground_y - 0.001f, "Settled litter fell through soil surface");
        }
    }
    require(settled > 0, "Mowed clippings failed to fall and settle onto topsoil");
    std::cout << "  [OK] Zero-gap grounding & post-mow AABB stability (" << settled << " settled litter cells)\n";
}

void verifyScissorsAndCNDecomposition(cudaStream_t stream) {
    grass::RichardsSolverConfig rcfg{};
    rcfg.nx = 16; rcfg.ny = 12; rcfg.nz = 16;
    rcfg.dx = 0.20f / 16.0f; rcfg.dy = 0.15f / 12.0f; rcfg.dz = 0.20f / 16.0f;

    grass::RichardsSolver3D wet_soil(rcfg, grass::SoilHydraulicParams::loam());
    wet_soil.initializeUniform(-0.20f, 1.0f, stream);

    grass::RichardsSolver3D dry_soil(rcfg, grass::SoilHydraulicParams::loam());
    dry_soil.initializeUniform(-80.0f, 1.0f, stream);

    grass::RichardsSolver3D straw_soil(rcfg, grass::SoilHydraulicParams::loam());
    straw_soil.initializeUniform(-0.20f, 1.0f, stream);

    grass::CellularGrassConfig cfg{};
    cfg.max_cells = 4096; cfg.num_blades = 12; cfg.initial_rows = 16; cfg.cross_sec_cells = 5;
    cfg.initial_cell_len_m = 2.2e-3f;

    grass::GrassPhysiologyParams phys{};
    phys.litter_dpm_decay_rate = 0.40f;
    phys.litter_rpm_decay_rate = 0.08f;

    grass::CellularGrassSim green_wet(cfg, phys);
    grass::CellularGrassSim green_dry(cfg, phys);
    grass::CellularGrassSim high_cn_straw(cfg, phys);

    green_wet.initializeBlades(0.06f, 0.112f, 0.06f, 0.0f, stream, 0.08f, 0.08f, true, 0.15f);
    green_dry.initializeBlades(0.06f, 0.112f, 0.06f, 0.0f, stream, 0.08f, 0.08f, true, 0.15f);
    high_cn_straw.initializeBlades(0.06f, 0.112f, 0.06f, 0.0f, stream, 0.08f, 0.08f, true, 0.15f);

    // Use 3D Scissors snipSphere to sever blades into falling clippings
    green_wet.snipSphere(0.10f, 0.130f, 0.10f, 0.06f, stream);
    green_dry.snipSphere(0.10f, 0.130f, 0.10f, 0.06f, stream);
    high_cn_straw.snipSphere(0.10f, 0.130f, 0.10f, 0.06f, stream);

    grass::GrassEnvironment env{};
    for (int s = 0; s < 50; ++s) {
        green_wet.step(0.04f, env, stream);
        green_dry.step(0.04f, env, stream);
        high_cn_straw.step(0.04f, env, stream);
    }

    // Set green_wet C:N = 15:1 (< 24 -> net mineralization) and high_cn_straw C:N = 40:1 (> 24 -> net immobilization!)
    green_wet.setLitterCNRatioForTest(15.0f, stream);
    green_dry.setLitterCNRatioForTest(15.0f, stream);
    high_cn_straw.setLitterCNRatioForTest(40.0f, stream);

    const double n_wet_before   = sumNitrate(wet_soil, stream);
    const double n_straw_before = sumNitrate(straw_soil, stream);

    for (int s = 0; s < 20; ++s) {
        green_wet.stepLitterDecomposition(0.5f, wet_soil, stream);
        green_dry.stepLitterDecomposition(0.5f, dry_soil, stream);
        high_cn_straw.stepLitterDecomposition(0.5f, straw_soil, stream);
    }

    const double n_wet_after   = sumNitrate(wet_soil, stream);
    const double n_straw_after = sumNitrate(straw_soil, stream);

    require(n_wet_after > n_wet_before,
            "Fresh green clippings (C:N=15:1) must trigger net nitrate mineralization (+N into soil)");
    require(n_straw_after < n_straw_before,
            "High-C dry straw (C:N=40:1) must trigger temporary nitrate immobilization (-N from soil)");

    auto meanDecay = [](const grass::CellularGrassSim::CellSnapshot& sn) {
        double sum = 0.0; int cnt = 0;
        for (uint32_t i = 0; i < sn.total_allocated; ++i) {
            if (sn.lifecycle[i] == static_cast<uint8_t>(grass::CellLifecycleState::SettledLitter) ||
                sn.lifecycle[i] == static_cast<uint8_t>(grass::CellLifecycleState::Humified)) {
                sum += sn.decay_progress[i];
                ++cnt;
            }
        }
        return cnt > 0 ? (sum / cnt) : 0.0;
    };
    const double d_wet = meanDecay(green_wet.downloadSnapshot(stream));
    const double d_dry = meanDecay(green_dry.downloadSnapshot(stream));
    require(d_wet > d_dry * 1.5, "Wet soil must decompose litter significantly faster than dry soil");

    std::cout << "  [OK] 3D Scissors + RothC C:N gate (green +N=" << (n_wet_after - n_wet_before)
              << ", straw -N=" << (n_straw_after - n_straw_before)
              << ", wet_decay=" << d_wet << " > dry_decay=" << d_dry << ")\n";
}

void verifyCavitationSenescenceAndRootNitrate(cudaStream_t stream) {
    // 1. Xylem P50 = -2.0 MPa cavitation embolism & wet root-pressure recovery + senescence wall C retention
    grass::CellularGrassConfig gcfg{};
    gcfg.max_cells = 1024; gcfg.num_blades = 1; gcfg.initial_rows = 12; gcfg.cross_sec_cells = 5;
    grass::CellularGrassSim sim(gcfg, grass::GrassPhysiologyParams{});
    sim.initializeBlades(0.10f, 0.12f, 0.10f, 0.01f, stream);

    const auto snap0 = sim.downloadSnapshot(stream);
    double rpm0 = 0.0;
    for (float c : snap0.rpm_c) rpm0 += c;

    // Extreme drought past P50 = -2.0 MPa
    grass::GrassEnvironment drought_env{};
    drought_env.vpd_kpa = 8.0f;
    drought_env.crown_water_potential_pa = -2.6e6f;
    for (int s = 0; s < 60; ++s) {
        sim.step(0.05f, drought_env, stream);
    }
    const auto snap_drought = sim.downloadSnapshot(stream);
    double sum_emb_drought = 0.0, rpm1 = 0.0;
    for (uint32_t i = 0; i < snap_drought.total_allocated; ++i) {
        sum_emb_drought += snap_drought.embolism[i];
        rpm1 += snap_drought.rpm_c[i];
    }
    const double mean_emb_drought = sum_emb_drought / snap_drought.total_allocated;
    require(mean_emb_drought > 0.05, "Severe drought past P50 must induce xylem cavitation embolism");
    require(rpm1 >= rpm0 * 0.95, "Senescence must keep structural RPM cellulose/lignin wall carbon locked");

    // Rewetting with positive/wet root pressure -> embolism dissolves
    grass::GrassEnvironment wet_env{};
    wet_env.vpd_kpa = 0.1f;
    wet_env.crown_water_potential_pa = -0.02e6f;
    for (int s = 0; s < 80; ++s) {
        sim.step(0.05f, wet_env, stream);
    }
    const auto snap_rewet = sim.downloadSnapshot(stream);
    double sum_emb_rewet = 0.0;
    for (uint32_t i = 0; i < snap_rewet.total_allocated; ++i) sum_emb_rewet += snap_rewet.embolism[i];
    const double mean_emb_rewet = sum_emb_rewet / snap_rewet.total_allocated;
    require(mean_emb_rewet < mean_emb_drought, "Wet root pressure must dissolve xylem cavitation embolism");

    // 2. Root Michaelis-Menten nitrate reabsorption
    grass::RichardsSolverConfig rcfg{};
    rcfg.nx = 10; rcfg.ny = 10; rcfg.nz = 10;
    rcfg.dx = 0.01f; rcfg.dy = 0.01f; rcfg.dz = 0.01f;
    grass::RichardsSolver3D rich_n(rcfg, grass::SoilHydraulicParams::loam());
    rich_n.initializeUniform(-0.2f, 2.0f, stream);
    grass::RichardsSolver3D poor_n(rcfg, grass::SoilHydraulicParams::loam());
    poor_n.initializeUniform(-0.2f, 0.01f, stream);

    grass::RootSystemConfig root_cfg{};
    root_cfg.domain_width_m = 0.10f; root_cfg.domain_depth_m = 0.10f; root_cfg.domain_length_m = 0.10f;
    grass::RootSystemSim r1(root_cfg, grass::RootPhysiologyParams{});
    grass::RootSystemSim r2(root_cfg, grass::RootPhysiologyParams{});
    r1.initializeCrown(0.05f, 0.08f, 0.05f, stream);
    r2.initializeCrown(0.05f, 0.08f, 0.05f, stream);

    const auto c1 = r1.stepCoupled(0.5f, -0.4e6f, rich_n, stream);
    const auto c2 = r2.stepCoupled(0.5f, -0.4e6f, poor_n, stream);
    require(c1.total_nitrate_uptake_s > c2.total_nitrate_uptake_s * 5.0,
            "Roots in N-rich soil must absorb significantly more nitrate than in N-poor soil");

    std::cout << "  [OK] Xylem cavitation (" << mean_emb_drought << " -> " << mean_emb_rewet
              << "), senescence wall C retained, & root N reabsorption verified\n";
}

} // namespace

int main() {
    try {
        grass::selectCudaDeviceByLuid(0, 0);
        grass::CudaStream stream;

        std::cout << "[test_phase6_ecosystem] Running Phase 6 biophysics & litter ecosystem suite...\n";
        verifyGroundingAndPostMowStability(stream.get());
        verifyScissorsAndCNDecomposition(stream.get());
        verifyCavitationSenescenceAndRootNitrate(stream.get());

        std::cout << "[test_phase6_ecosystem] PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[test_phase6_ecosystem] FAILED: " << e.what() << "\n";
        return 1;
    }
}
