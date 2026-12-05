#include "core/cuda_context.h"
#include "plant/cellular_grass.h"

#include <cmath>
#include <iostream>
#include <vector>

using namespace grass;

static float measureTipPhaseDiff(bool enable_honami, cudaStream_t stream) {
    CellularGrassConfig cfg{};
    cfg.max_cells = 16384;
    cfg.num_blades = 2; // Upwind blade at x=0.02 vs downwind blade at x=0.09 (half-wavelength apart for lambda=0.14m)
    cfg.dormant_blades = 0;
    cfg.initial_rows = 12;
    cfg.cross_sec_cells = 3;
    cfg.initial_cell_len_m = 4.0e-3f;

    GrassPhysiologyParams phys{};
    CellularGrassSim sim(cfg, phys);
    sim.initializeBlades(0.02f, 0.15f, 0.10f, 0.07f, stream, 0.0f, 0.0f, false, 0.15f, 42u);

    GrassEnvironment env{};
    env.sunlight_intensity = 1.0f;
    env.air_temp_c = 20.0f;
    env.vpd_kpa = 1.0f;
    env.wind_x = 2.0f;
    env.wind_z = 0.0f;
    env.enable_honami_wind = enable_honami;

    float max_diff = 0.0f;
    for (int step = 0; step < 40; ++step) {
        env.sim_time_s = static_cast<float>(step) * 0.05f;
        sim.step(0.05f, env, stream, 0.05f);

        const auto snap = sim.downloadSnapshot(stream);
        const uint32_t tip0 = 11 * 3 + 1;
        const uint32_t tip1 = 12 * 3 + 11 * 3 + 1;
        const float defl0 = snap.px[tip0] - 0.02f;
        const float defl1 = snap.px[tip1] - 0.09f;
        max_diff = std::fmax(max_diff, std::fabs(defl0 - defl1));
    }
    return max_diff;
}

int main() {
    GRASS_CUDA_CHECK(cudaSetDevice(0));
    CudaStream stream;

    // A/B control: uniform wind (honami=false) vs traveling Kelvin-Helmholtz wave (honami=true)
    const float diff_uniform = measureTipPhaseDiff(false, stream.get());
    const float diff_honami  = measureTipPhaseDiff(true, stream.get());

    if (!(diff_honami > 0.0015f) || !(diff_honami > diff_uniform * 1.5f)) {
        std::cerr << "FAIL: Honami K-H wave did not create spatial phase lag over uniform wind! honami="
                  << (diff_honami * 1000.0f) << "mm uniform=" << (diff_uniform * 1000.0f) << "mm\n";
        return 1;
    }

    std::cout << "HonamiCanopyWindWaves PASS: honami_diff=" << (diff_honami * 1000.0f)
              << "mm > uniform_ctrl=" << (diff_uniform * 1000.0f) << "mm\n";
    return 0;
}
