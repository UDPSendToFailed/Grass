#include "core/cuda_context.h"
#include "plant/cellular_grass.h"

#include <cmath>
#include <iostream>
#include <vector>

using namespace grass;

int main() {
    GRASS_CUDA_CHECK(cudaSetDevice(0));
    CudaStream stream;

    CellularGrassConfig cfg{};
    cfg.max_cells = 16384;
    cfg.num_blades = 9; // 3 multi-leaf tillers x 3 staggered leaves (ranks 0, 1, 2)
    cfg.dormant_blades = 0;
    cfg.initial_rows = 12;
    cfg.cross_sec_cells = 3;
    cfg.initial_cell_len_m = 4.0e-3f;

    GrassPhysiologyParams phys{};
    CellularGrassSim sim(cfg, phys);
    sim.initializeBlades(0.05f, 0.15f, 0.05f, 0.015f, stream.get(), 0.08f, 0.08f, false, 0.15f, 42u);

    GrassEnvironment env{};
    env.sunlight_intensity = 1.0f;
    env.air_temp_c = 20.0f;
    env.vpd_kpa = 1.0f;
    env.wind_x = 2.0f;
    env.wind_z = 0.0f;
    env.enable_honami_wind = false;

    for (int step = 0; step < 30; ++step) {
        sim.step(0.05f, env, stream.get(), 0.05f);
    }

    std::vector<uint8_t> ranks(cfg.num_blades);
    std::vector<float> sheaths(cfg.num_blades);
    GRASS_CUDA_CHECK(cudaMemcpyAsync(ranks.data(), sim.bladeLeafRankDevicePtr(), cfg.num_blades, cudaMemcpyDeviceToHost, stream.get()));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(sheaths.data(), sim.bladeSheathFracDevicePtr(), cfg.num_blades * sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

    // 1. Verify 3-leaf rank assignment (0, 1, 2) and taller sheath on youngest inner leaf (rank 2 > rank 0)
    float sum_r0 = 0.0f, sum_r2 = 0.0f;
    for (uint32_t b = 0; b < cfg.num_blades; ++b) {
        if (ranks[b] != (b % 3u)) {
            std::cerr << "FAIL: unexpected leaf_rank at blade " << b << "\n";
            return 1;
        }
        if (ranks[b] == 0u) sum_r0 += sheaths[b];
        if (ranks[b] == 2u) sum_r2 += sheaths[b];
    }
    if (!(sum_r2 > sum_r0)) {
        std::cerr << "FAIL: youngest inner leaf sheath (" << sum_r2 << ") should exceed oldest outer (" << sum_r0 << ")\n";
        return 1;
    }

    // 2. Verify tubular sheath biomechanics under wind:
    //    Upper lamina (row 11) must deflect > 2.5x more than stiff basal sheath (row 2)
    const auto snap = sim.downloadSnapshot(stream.get());
    float mean_sheath_defl = 0.0f;
    float mean_tip_defl = 0.0f;
    for (uint32_t b = 0; b < cfg.num_blades; ++b) {
        const uint32_t base_c   = b * cfg.initial_rows * cfg.cross_sec_cells + 0 * cfg.cross_sec_cells + 1;
        const uint32_t sheath_c = b * cfg.initial_rows * cfg.cross_sec_cells + 2 * cfg.cross_sec_cells + 1;
        const uint32_t tip_c    = b * cfg.initial_rows * cfg.cross_sec_cells + 11 * cfg.cross_sec_cells + 1;
        mean_sheath_defl += std::fabs(snap.px[sheath_c] - snap.px[base_c]);
        mean_tip_defl    += std::fabs(snap.px[tip_c]    - snap.px[base_c]);
    }
    mean_sheath_defl /= static_cast<float>(cfg.num_blades);
    mean_tip_defl    /= static_cast<float>(cfg.num_blades);
    if (!(mean_tip_defl > 0.002f) || !(mean_tip_defl > mean_sheath_defl * 2.5f)) {
        std::cerr << "FAIL: tubular sheath stiffness not reflected in wind deflection! tip_defl="
                  << mean_tip_defl << " sheath_defl=" << mean_sheath_defl << "\n";
        return 1;
    }

    const auto stats = sim.queryLiveStats(stream.get());
    if (stats.active_blades != cfg.num_blades || !std::isfinite(stats.mean_blade_height_m)) {
        std::cerr << "FAIL: invalid live stats after phytomer stepping\n";
        return 1;
    }

    std::cout << "MultiLeafTillerPhytomers PASS: sheath_r2=" << (sum_r2 / 3.0f)
              << " > sheath_r0=" << (sum_r0 / 3.0f)
              << " tip_defl=" << (mean_tip_defl * 1000.0f) << "mm"
              << " sheath_defl=" << (mean_sheath_defl * 1000.0f) << "mm\n";
    return 0;
}
