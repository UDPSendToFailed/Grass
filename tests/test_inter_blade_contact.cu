#include "core/cuda_context.h"
#include "plant/cellular_grass.h"

#include <cmath>
#include <iostream>
#include <limits>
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
    try {
        grass::CudaStream stream;
        bool ok = true;
        std::cout << "=== PHASE 17 CTEST: GPU 3D SPATIAL-HASH INTER-BLADE CAPSULE CONTACT ===\n";

        // 1. Two closely spaced blades pushed together under wind must separate instead of clipping
        {
            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 1024;
            gcfg.num_blades = 2;
            gcfg.dormant_blades = 0;
            gcfg.initial_rows = 16;
            gcfg.cross_sec_cells = 5;
            gcfg.initial_cell_len_m = 2.0e-3f;
            gcfg.initial_cell_rad_m = 0.45e-3f;

            grass::CellularGrassSim sim(gcfg, grass::GrassPhysiologyParams{});
            // 1.0 mm apart along X — closer than 2 * (0.45e-3 * 2.1) = 1.89 mm!
            sim.initializeBlades(0.10f, 0.111f, 0.10f, 0.0010f, stream.get(),
                                   0.0f, 0.0f, false, 0.15f, 1701u);

            grass::GrassEnvironment env{};
            env.sunlight_intensity = 1.0f;
            env.air_temp_c = 20.0f;
            env.crown_water_potential_pa = -0.10e6f;
            env.wind_x = 1.2f;
            env.soil_depth_m = 0.15f;

            for (int k = 0; k < 20; ++k) {
                sim.step(0.02f, env, stream.get(), 0.016f);
            }

            const auto snap = sim.downloadSnapshot(stream.get());
            const uint32_t cpb = gcfg.initial_rows * gcfg.cross_sec_cells;
            const uint32_t mid = gcfg.cross_sec_cells / 2;

            // Check upper-lamina spine separation (row 8..15) and verify zero NaNs + anchored base stability
            float min_upper_dist = std::numeric_limits<float>::max();
            bool any_nan = false;
            for (uint32_t r = 8; r < gcfg.initial_rows; ++r) {
                const uint32_t i0 = 0 * cpb + r * gcfg.cross_sec_cells + mid;
                const uint32_t i1 = 1 * cpb + r * gcfg.cross_sec_cells + mid;
                if (!std::isfinite(snap.px[i0]) || !std::isfinite(snap.px[i1])) {
                    any_nan = true;
                    break;
                }
                const float dx = snap.px[i1] - snap.px[i0];
                const float dy = snap.py[i1] - snap.py[i0];
                const float dz = snap.pz[i1] - snap.pz[i0];
                const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (d < min_upper_dist) min_upper_dist = d;
            }

            // Crown base (row 0) must stay anchored at its 1.0 mm spacing (no explosion at soil surface)
            const uint32_t b0 = 0 * cpb + mid;
            const uint32_t b1 = 1 * cpb + mid;
            const float base_dx = snap.px[b1] - snap.px[b0];
            const float base_dz = snap.pz[b1] - snap.pz[b0];
            const float base_dist = std::sqrt(base_dx * base_dx + base_dz * base_dz);

            std::cout << "[INFO] Base dist=" << (base_dist * 1000.0f)
                      << " mm, min upper-lamina separation=" << (min_upper_dist * 1000.0f) << " mm\n";
            ok &= require(!any_nan, "Inter-blade spatial-hash solver produces zero NaNs");
            ok &= require(base_dist >= 0.0008f && base_dist <= 0.0012f,
                          "Crown exclusion zone keeps closely spaced bases anchored without exploding");
            ok &= require(min_upper_dist >= 0.0014f,
                          "Upper-lamina spine nodes separate >= 1.4 mm instead of clipping through each other");
        }

        // 2. Dense 100-blade patch with mowing litter runs stably with zero NaNs
        {
            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 16384;
            gcfg.num_blades = 100;
            gcfg.dormant_blades = 0;
            gcfg.initial_rows = 12;
            gcfg.cross_sec_cells = 5;
            grass::CellularGrassSim sim(gcfg, grass::GrassPhysiologyParams{});
            sim.initializeBlades(0.05f, 0.111f, 0.05f, 0.0f, stream.get(),
                                   0.05f, 0.05f, true, 0.15f, 1702u);

            sim.shearAtHeight(0.122f, stream.get(), false);

            grass::GrassEnvironment env{};
            env.sunlight_intensity = 1.0f;
            env.air_temp_c = 20.0f;
            env.wind_x = 2.0f;
            env.wind_z = 0.8f;
            env.soil_depth_m = 0.15f;

            for (int k = 0; k < 25; ++k) {
                sim.step(0.05f, env, stream.get(), 0.016f);
            }

            const auto snap = sim.downloadSnapshot(stream.get());
            bool all_finite = true;
            for (uint32_t i = 0; i < snap.total_allocated; ++i) {
                if (snap.active[i] && (!std::isfinite(snap.px[i]) || !std::isfinite(snap.py[i]) || !std::isfinite(snap.pz[i]))) {
                    all_finite = false;
                    break;
                }
            }
            const auto stats = sim.queryLiveStats(stream.get());
            std::cout << "[INFO] Dense 100-blade + litter contact: living_cells=" << stats.living_cells
                      << ", litter_cells=" << stats.litter_cells << "\n";
            ok &= require(all_finite && stats.living_cells > 0 && stats.litter_cells > 0,
                          "Dense canopy + falling litter contact solver remains finite and stable");
        }

        // 3. Touch Grass tool physically deflects blades and elastically springs back with zero plastic crease
        {
            grass::CellularGrassConfig gcfg{};
            gcfg.max_cells = 4096;
            gcfg.num_blades = 9;
            gcfg.dormant_blades = 0;
            gcfg.initial_rows = 14;
            gcfg.cross_sec_cells = 5;
            gcfg.initial_cell_len_m = 2.0e-3f;
            grass::CellularGrassSim sim(gcfg, grass::GrassPhysiologyParams{});
            sim.initializeBlades(0.08f, 0.111f, 0.08f, 0.0f, stream.get(),
                                   0.04f, 0.04f, true, 0.15f, 1703u);

            grass::GrassEnvironment env{};
            env.sunlight_intensity = 1.0f;
            env.air_temp_c = 20.0f;
            env.crown_water_potential_pa = -0.10e6f;
            env.soil_depth_m = 0.15f;

            // Let blades settle upright first
            for (int k = 0; k < 10; ++k) sim.step(0.01f, env, stream.get(), 0.016f);
            const auto before = sim.downloadSnapshot(stream.get());

            // Sweep Touch Grass hand through center (0.10, 0.132, 0.10) along +X
            for (int k = 0; k < 6; ++k) {
                sim.applyTouchGrass(0.10f, 0.132f, 0.10f, 0.035f, 0.006f, 0.0f, stream.get());
                sim.step(0.005f, env, stream.get(), 0.016f);
            }
            const auto during = sim.downloadSnapshot(stream.get());

            // Release hand and let blades elastically spring back
            for (int k = 0; k < 45; ++k) sim.step(0.005f, env, stream.get(), 0.016f);
            const auto after = sim.downloadSnapshot(stream.get());

            const uint32_t cpb = gcfg.initial_rows * gcfg.cross_sec_cells;
            const uint32_t mid = gcfg.cross_sec_cells / 2;
            float max_deflect = 0.0f, max_residual = 0.0f;
            for (uint32_t b = 0; b < gcfg.num_blades; ++b) {
                const uint32_t tip = b * cpb + (gcfg.initial_rows - 1) * gcfg.cross_sec_cells + mid;
                const float d_dur = std::hypot(during.px[tip] - before.px[tip], during.pz[tip] - before.pz[tip]);
                const float d_aft = std::hypot(after.px[tip] - before.px[tip], after.pz[tip] - before.pz[tip]);
                if (d_dur > max_deflect) max_deflect = d_dur;
                if (d_aft > max_residual) max_residual = d_aft;
            }
            const float plastic_bend = sim.queryMeanPlasticBend(stream.get());
            std::cout << "[INFO] Touch Grass deflection=" << (max_deflect * 1000.0f)
                      << " mm, post-release residual=" << (max_residual * 1000.0f)
                      << " mm, plastic_bend=" << plastic_bend << "\n";
            ok &= require(max_deflect >= 0.003f && max_residual < max_deflect * 0.65f && plastic_bend < 1e-4f,
                          "Touch Grass bends blades physically and springs back elastically with zero plastic crease");
        }

        if (!ok) return 1;
        std::cout << "=== PHASE 17 CTEST PASSED ===\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FATAL] " << e.what() << "\n";
        return 1;
    }
}
