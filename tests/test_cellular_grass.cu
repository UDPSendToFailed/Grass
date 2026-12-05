#include "plant/cellular_grass.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("Cellular Grass CTest failed: " + msg);
    }
}

void verifyClosedWaterConservation(cudaStream_t stream) {
    grass::CellularGrassConfig cfg{};
    cfg.max_cells = 1024;
    cfg.num_blades = 1;
    cfg.initial_rows = 10;
    cfg.cross_sec_cells = 5;

    grass::GrassPhysiologyParams phys{};
    // Disable crown flux & transpiration & mitosis to test pure internal cell-to-cell water conservation
    phys.transpiration_coeff = 0.0f;
    phys.lockhart_extensibility = 0.0f;

    grass::CellularGrassSim sim(cfg, phys);
    sim.initializeBlades(0.10f, 0.12f, 0.10f, 0.01f, stream);

    // Closed system: zero transpiration and zero crown boundary flux
    grass::GrassEnvironment env{};
    env.sunlight_intensity = 0.0f;
    env.vpd_kpa = 0.0f;
    env.crown_supply_enabled = false;

    const double w0 = sim.computeTotalCellWaterM3(stream);
    for (int s = 0; s < 30; ++s) {
        sim.step(0.05f, env, stream);
    }
    const double w1 = sim.computeTotalCellWaterM3(stream);
    const double rel_err = std::fabs(w1 - w0) / w0;
    require(rel_err < 1e-4, "Internal cell-to-cell water conservation violated: rel_err=" + std::to_string(rel_err));
    std::cout << "  [OK] Closed cellular water conservation (rel_err=" << (rel_err * 100.0) << "%)\n";
}

void verifyDroughtWiltingAndBulliformCurling(cudaStream_t stream) {
    grass::CellularGrassConfig cfg{};
    cfg.max_cells = 1024;
    cfg.num_blades = 1;
    cfg.initial_rows = 14;
    cfg.cross_sec_cells = 5;

    grass::GrassPhysiologyParams phys{};
    phys.lockhart_extensibility = 0.0f; // Pure mechanics/hydraulics test

    // Run two identical blades: one hydrated, one under severe drought
    grass::CellularGrassSim wet_sim(cfg, phys);
    grass::CellularGrassSim dry_sim(cfg, phys);
    wet_sim.initializeBlades(0.10f, 0.12f, 0.10f, 0.01f, stream);
    dry_sim.initializeBlades(0.10f, 0.12f, 0.10f, 0.01f, stream);

    grass::GrassEnvironment wet_env{};
    wet_env.vpd_kpa = 0.2f;
    wet_env.crown_water_potential_pa = -0.02e6f; // Wet soil
    wet_env.wind_x = 1.5f;

    grass::GrassEnvironment dry_env{};
    dry_env.vpd_kpa = 6.0f; // Hot dry air
    dry_env.crown_water_potential_pa = -2.0e6f; // Severe drought
    dry_env.wind_x = 1.5f;

    for (int s = 0; s < 80; ++s) {
        wet_sim.step(0.05f, wet_env, stream);
        dry_sim.step(0.05f, dry_env, stream);
    }

    const auto wet_snap = wet_sim.downloadSnapshot(stream);
    const auto dry_snap = dry_sim.downloadSnapshot(stream);

    auto measureTipHeightAndWidth = [&](const grass::CellularGrassSim::CellSnapshot& snap,
                                        float& out_mean_turgor, float& out_max_y, float& out_width) {
        double sum_p = 0.0;
        int cnt = 0;
        float max_y = -1e9f;
        for (uint32_t i = 0; i < snap.total_allocated; ++i) {
            if (!snap.active[i]) continue;
            require(std::isfinite(snap.px[i]) && std::isfinite(snap.py[i]) && std::isfinite(snap.pz[i]),
                    "Non-finite cell position");
            require(std::isfinite(snap.turgor_pa[i]), "Non-finite turgor");
            sum_p += snap.turgor_pa[i];
            ++cnt;
            max_y = std::fmax(max_y, snap.py[i]);
        }
        // Measure true Euclidean cross-section span of mid-blade row (row 7: col 0 to col 4)
        const uint32_t mid_row = cfg.initial_rows / 2;
        const uint32_t i_left = mid_row * cfg.cross_sec_cells;
        const uint32_t i_right = i_left + (cfg.cross_sec_cells - 1);
        const float dx = snap.px[i_right] - snap.px[i_left];
        const float dy = snap.py[i_right] - snap.py[i_left];
        const float dz = snap.pz[i_right] - snap.pz[i_left];
        out_mean_turgor = static_cast<float>(sum_p / std::max(cnt, 1));
        out_max_y = max_y;
        out_width = std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    float wet_p = 0.0f, wet_y = 0.0f, wet_w = 0.0f;
    float dry_p = 0.0f, dry_y = 0.0f, dry_w = 0.0f;
    measureTipHeightAndWidth(wet_snap, wet_p, wet_y, wet_w);
    measureTipHeightAndWidth(dry_snap, dry_p, dry_y, dry_w);

    std::cout << "  [OK] Hydrated blade: turgor=" << (wet_p * 1e-6f) << " MPa, tip_y=" << wet_y << " m, width=" << wet_w << " m\n";
    std::cout << "  [OK] Drought blade:  turgor=" << (dry_p * 1e-6f) << " MPa, tip_y=" << dry_y << " m, width=" << dry_w << " m\n";

    require(dry_p < wet_p * 0.7f, "Drought must significantly drop cell turgor pressure");
    require(dry_y < wet_y, "Dehydrated blade must droop lower than hydrated blade");
    require(dry_w < wet_w, "Bulliform motor cells must narrow/curl the blade under drought");

    // Zero-blender continuity check: every upper cell in the hydrated blade must stay tightly bonded to row below
    const float max_allowed_step = cfg.initial_cell_len_m * 1.6f;
    float max_cell_gap = 0.0f;
    for (uint32_t r = 1; r < cfg.initial_rows; ++r) {
        for (uint32_t c = 0; c < cfg.cross_sec_cells; ++c) {
            const uint32_t cur = r * cfg.cross_sec_cells + c;
            const uint32_t dn  = (r - 1) * cfg.cross_sec_cells + c;
            const float dx = wet_snap.px[cur] - wet_snap.px[dn];
            const float dy = wet_snap.py[cur] - wet_snap.py[dn];
            const float dz = wet_snap.pz[cur] - wet_snap.pz[dn];
            const float gap = std::sqrt(dx * dx + dy * dy + dz * dz);
            max_cell_gap = std::fmax(max_cell_gap, gap);
        }
    }
    require(max_cell_gap <= max_allowed_step,
            "Blade cells flew apart (blender instability): max_cell_gap=" + std::to_string(max_cell_gap));
    std::cout << "  [OK] Zero-blender blade continuity (max_cell_gap=" << max_cell_gap
              << " m <= " << max_allowed_step << " m)\n";
}

void verifyMitosisAndMowerRegrowth(cudaStream_t stream) {
    grass::CellularGrassConfig cfg{};
    cfg.max_cells = 4096;
    cfg.num_blades = 1;
    cfg.initial_rows = 10;
    cfg.cross_sec_cells = 5;

    grass::GrassPhysiologyParams phys{};
    // Accelerated growth timescale with matched vascular supply so growing cells stay turgid & upright
    phys.lockhart_extensibility = 1.8e-6f;
    phys.xylem_conductance = 2.0e-13f;
    phys.tissue_conductance = 2.0e-14f;
    phys.photosynthesis_rate = 1.0e-6f;

    grass::CellularGrassSim sim(cfg, phys);
    sim.initializeBlades(0.10f, 0.12f, 0.10f, 0.01f, stream);

    const uint32_t initial_cells = cfg.initial_rows * cfg.cross_sec_cells;

    grass::GrassEnvironment env{};
    env.sunlight_intensity = 1.0f;
    env.vpd_kpa = 0.2f;
    env.crown_water_potential_pa = -0.02e6f;

    // 1. Grow until intercalary meristem divides
    for (int s = 0; s < 60; ++s) {
        sim.step(0.05f, env, stream);
    }
    const auto grown = sim.downloadSnapshot(stream);
    require(grown.total_allocated > initial_cells,
            "Intercalary meristem failed to trigger Lockhart elongation & mitosis");
    std::cout << "  [OK] Intercalary meristem mitosis: cells grew " << initial_cells
              << " -> " << grown.total_allocated << "\n";

    // 2. Mow / shear the upper half of the grown blade (leaves basal meristem intact)
    float max_grown_y = 0.12f;
    for (uint32_t i = 0; i < grown.total_allocated; ++i) {
        if (grown.active[i]) max_grown_y = std::fmax(max_grown_y, grown.py[i]);
    }
    const float cut_y = 0.5f * (0.12f + max_grown_y);
    sim.shearAtHeight(cut_y, stream, /*delete_cut_cells=*/true);
    const auto mowed = sim.downloadSnapshot(stream);
    uint32_t active_after_mow = 0;
    for (uint32_t i = 0; i < mowed.total_allocated; ++i) {
        if (mowed.active[i]) ++active_after_mow;
    }
    require(active_after_mow < grown.total_allocated && active_after_mow >= cfg.cross_sec_cells,
            "Mower must remove upper cells while preserving basal meristem");

    // 3. Continue growing after mowing -> blade must regrow new cells from the surviving basal meristem!
    for (int s = 0; s < 80; ++s) {
        sim.step(0.05f, env, stream);
    }
    const auto regrown = sim.downloadSnapshot(stream);
    uint32_t active_after_regrow = 0;
    for (uint32_t i = 0; i < regrown.total_allocated; ++i) {
        if (regrown.active[i]) ++active_after_regrow;
    }
    require(active_after_regrow > active_after_mow,
            "Grass failed to regrow from intercalary meristem after mowing");
    std::cout << "  [OK] Mower shear & basal regrowth: active cells " << active_after_mow
              << " -> " << active_after_regrow << "\n";
}

} // namespace

int main() {
    try {
        grass::selectCudaDeviceByLuid(0, 0);
        grass::CudaStream stream;

        std::cout << "[test_cellular_grass] Running Phase 3 cellular grass biophysics suite...\n";
        verifyClosedWaterConservation(stream.get());
        verifyDroughtWiltingAndBulliformCurling(stream.get());
        verifyMitosisAndMowerRegrowth(stream.get());

        std::cout << "[test_cellular_grass] PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[test_cellular_grass] FAILED: " << e.what() << "\n";
        return 1;
    }
}
