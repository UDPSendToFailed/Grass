#include "soil/richards_solver.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("Richards CTest failed: " + msg);
    }
}

size_t idx3(uint32_t x, uint32_t y, uint32_t z, uint32_t nx, uint32_t nz) {
    return (static_cast<size_t>(y) * nz + z) * nx + x;
}

void verifyConstitutiveOracles() {
    const grass::SoilHydraulicParams presets[3] = {
        grass::SoilHydraulicParams::loam(),
        grass::SoilHydraulicParams::sand(),
        grass::SoilHydraulicParams::clay()
    };

    for (const auto& p : presets) {
        float prev_theta = -1.0f;
        float prev_k = -1.0f;
        for (int i = -100; i <= 10; ++i) {
            const float h = static_cast<float>(i) * 0.1f;
            const float theta = grass::RichardsSolver3D::evalThetaHost(h, p);
            const float k = grass::RichardsSolver3D::evalConductivityHost(h, p);
            const float cap = grass::RichardsSolver3D::evalCapacityHost(h, p);

            require(std::isfinite(theta) && std::isfinite(k) && std::isfinite(cap),
                    "Non-finite constitutive output");
            require(theta >= prev_theta - 1e-6f, "theta(h) must be non-decreasing");
            require(k >= prev_k - 1e-12f, "K(h) must be non-decreasing");
            require(cap > 0.0f, "C(h) must be strictly positive");

            prev_theta = theta;
            prev_k = k;
        }

        // Centered finite-difference check of C(h) = d(theta)/dh at h = -1.5 m
        const float h0 = -1.5f;
        const float eps = 1e-3f;
        const float fd = (grass::RichardsSolver3D::evalThetaHost(h0 + eps, p) -
                          grass::RichardsSolver3D::evalThetaHost(h0 - eps, p)) / (2.0f * eps);
        const float analytic = grass::RichardsSolver3D::evalCapacityHost(h0, p);
        const float rel_err = std::fabs(fd - analytic) / std::fmax(analytic, 1e-6f);
        require(rel_err < 1e-2f, "C(h) analytic vs finite-difference mismatch: rel_err=" + std::to_string(rel_err));
    }
    std::cout << "  [OK] van Genuchten-Mualem constitutive oracle (Sand/Loam/Clay)\n";
}

void verifyHydrostaticEquilibrium(cudaStream_t stream) {
    grass::RichardsSolverConfig cfg{};
    cfg.nx = 8;
    cfg.ny = 16;
    cfg.nz = 8;
    cfg.dx = 0.01f;
    cfg.dy = 0.01f;
    cfg.dz = 0.01f;
    cfg.max_picard_iters = 8;
    cfg.rbgs_sweeps_per_picard = 16;

    grass::RichardsSolver3D solver(cfg, grass::SoilHydraulicParams::loam());
    std::vector<float> h_init(solver.totalVoxels());
    for (uint32_t y = 0; y < cfg.ny; ++y) {
        const float h_val = -0.50f - static_cast<float>(y) * cfg.dy; // Total head H = h + y = const
        for (uint32_t z = 0; z < cfg.nz; ++z) {
            for (uint32_t x = 0; x < cfg.nx; ++x) {
                h_init[idx3(x, y, z, cfg.nx, cfg.nz)] = h_val;
            }
        }
    }
    solver.initializeUniform(-0.5f, 1.0f, stream);
    solver.uploadHead(h_init, stream);

    grass::RichardsBoundaryConfig bc{};
    bc.top_flux_m_s = 0.0f;
    bc.bottom_type = grass::BottomBoundaryType::NoFlux;

    for (int s = 0; s < 20; ++s) {
        solver.step(1.0f, bc, stream);
    }

    std::vector<float> h_after;
    solver.downloadHead(h_after, stream);
    float max_drift = 0.0f;
    for (size_t i = 0; i < h_init.size(); ++i) {
        require(std::isfinite(h_after[i]), "Non-finite head in hydrostatic equilibrium");
        max_drift = std::fmax(max_drift, std::fabs(h_after[i] - h_init[i]));
    }
    require(max_drift < 1e-4f, "Hydrostatic equilibrium drifted: max_drift=" + std::to_string(max_drift));
    std::cout << "  [OK] Hydrostatic equilibrium (max_drift=" << max_drift << " m)\n";
}

void verifyRainfallMassConservation(cudaStream_t stream) {
    grass::RichardsSolverConfig cfg{};
    cfg.nx = 8;
    cfg.ny = 24;
    cfg.nz = 8;
    cfg.dx = 0.01f;
    cfg.dy = 0.005f;
    cfg.dz = 0.01f;
    cfg.max_picard_iters = 10;
    cfg.rbgs_sweeps_per_picard = 20;

    grass::RichardsSolver3D solver(cfg, grass::SoilHydraulicParams::loam());
    solver.initializeUniform(-2.0f, 1.0f, stream);

    const double vol_before = solver.computeTotalWaterVolumeM3(stream);

    grass::RichardsBoundaryConfig bc{};
    bc.top_flux_m_s = 1.5e-6f; // Moderate rainfall (5.4 mm/hr)
    bc.bottom_type = grass::BottomBoundaryType::NoFlux;

    constexpr int kSteps = 20;
    constexpr float kDt = 5.0f;
    for (int s = 0; s < kSteps; ++s) {
        solver.step(kDt, bc, stream);
    }

    const double vol_after = solver.computeTotalWaterVolumeM3(stream);
    const double surface_area = static_cast<double>(cfg.nx) * cfg.dx * cfg.nz * cfg.dz;
    const double expected_added = static_cast<double>(bc.top_flux_m_s) * surface_area * (kSteps * kDt);
    const double actual_added = vol_after - vol_before;
    const double rel_err = std::fabs(actual_added - expected_added) / expected_added;

    require(rel_err < 0.01, "Rainfall mass balance violated: rel_err=" + std::to_string(rel_err));

    // Check wetting front gradient: top wetter than bottom
    std::vector<float> theta;
    solver.downloadTheta(theta, stream);
    const float theta_top = theta[idx3(4, cfg.ny - 1, 4, cfg.nx, cfg.nz)];
    const float theta_bot = theta[idx3(4, 0, 4, cfg.nx, cfg.nz)];
    require(theta_top > theta_bot + 1e-4f, "Wetting front did not form at top surface");

    std::cout << "  [OK] Rainfall mass conservation (rel_err=" << (rel_err * 100.0)
              << "%, top_theta=" << theta_top << ", bot_theta=" << theta_bot << ")\n";
}

void verifyDryFrontShockStability(cudaStream_t stream) {
    // Stress test: bone-dry sand hit by heavy rainfall on large macro-steps (must produce 0 NaNs).
    grass::RichardsSolverConfig cfg{};
    cfg.nx = 16;
    cfg.ny = 24;
    cfg.nz = 16;
    cfg.dx = 0.01f;
    cfg.dy = 0.005f;
    cfg.dz = 0.01f;
    cfg.max_picard_iters = 8;
    cfg.rbgs_sweeps_per_picard = 12;

    const auto sand = grass::SoilHydraulicParams::sand();
    grass::RichardsSolver3D solver(cfg, sand);
    solver.initializeUniform(-50.0f, 0.5f, stream);

    grass::RichardsBoundaryConfig bc{};
    bc.top_flux_m_s = 4.0e-5f; // Heavy downpour
    bc.bottom_type = grass::BottomBoundaryType::NoFlux;

    for (int s = 0; s < 15; ++s) {
        solver.step(2.0f, bc, stream);
    }

    std::vector<float> h_out, theta_out, nitrate_out;
    solver.downloadHead(h_out, stream);
    solver.downloadTheta(theta_out, stream);
    solver.downloadNitrate(nitrate_out, stream);

    for (size_t i = 0; i < h_out.size(); ++i) {
        require(std::isfinite(h_out[i]), "NaN/Inf in head during dry-front sand shock");
        require(std::isfinite(theta_out[i]), "NaN/Inf in theta during dry-front sand shock");
        require(std::isfinite(nitrate_out[i]) && nitrate_out[i] >= 0.0f, "Invalid nitrate during dry-front shock");
        require(theta_out[i] >= sand.theta_r - 1e-5f && theta_out[i] <= sand.theta_s + 0.01f,
                "theta out of physical bounds during dry-front shock");
    }
    std::cout << "  [OK] Extreme dry-front sand shock stability (0 NaNs/Infs)\n";
}

void verifyRootSinkMassBalance(cudaStream_t stream) {
    grass::RichardsSolverConfig cfg{};
    cfg.nx = 8;
    cfg.ny = 12;
    cfg.nz = 8;
    cfg.dx = 0.01f;
    cfg.dy = 0.01f;
    cfg.dz = 0.01f;
    cfg.max_picard_iters = 10;
    cfg.rbgs_sweeps_per_picard = 16;

    grass::RichardsSolver3D solver(cfg, grass::SoilHydraulicParams::loam());
    solver.initializeUniform(-0.5f, 1.0f, stream);

    // Place a localized root uptake zone in the center 2x2x2 voxels
    std::vector<float> sink(solver.totalVoxels(), 0.0f);
    constexpr float kSinkRate = 2.0e-4f; // 1/s
    int sink_voxels = 0;
    for (uint32_t y = 5; y <= 6; ++y) {
        for (uint32_t z = 3; z <= 4; ++z) {
            for (uint32_t x = 3; x <= 4; ++x) {
                sink[idx3(x, y, z, cfg.nx, cfg.nz)] = kSinkRate;
                ++sink_voxels;
            }
        }
    }
    solver.uploadRootSink(sink, stream);

    const double vol_before = solver.computeTotalWaterVolumeM3(stream);

    grass::RichardsBoundaryConfig bc{};
    bc.top_flux_m_s = 0.0f;
    bc.bottom_type = grass::BottomBoundaryType::NoFlux;

    constexpr int kSteps = 10;
    constexpr float kDt = 2.0f;
    for (int s = 0; s < kSteps; ++s) {
        solver.step(kDt, bc, stream);
    }

    const double vol_after = solver.computeTotalWaterVolumeM3(stream);
    const double voxel_vol = static_cast<double>(cfg.dx) * cfg.dy * cfg.dz;
    const double expected_removed = static_cast<double>(sink_voxels) * kSinkRate * voxel_vol * (kSteps * kDt);
    const double actual_removed = vol_before - vol_after;
    const double rel_err = std::fabs(actual_removed - expected_removed) / expected_removed;

    require(rel_err < 0.015, "Root sink mass balance error: rel_err=" + std::to_string(rel_err));

    std::vector<float> theta;
    solver.downloadTheta(theta, stream);
    const float theta_root = theta[idx3(3, 5, 3, cfg.nx, cfg.nz)];
    const float theta_far  = theta[idx3(0, 5, 0, cfg.nx, cfg.nz)];
    require(theta_root < theta_far - 1e-4f, "Root uptake did not create local drawdown cone");

    std::cout << "  [OK] Root uptake sink mass balance (rel_err=" << (rel_err * 100.0) << "%)\n";
}

void verifyWaterTableAndFreeDrainage(cudaStream_t stream) {
    grass::RichardsSolverConfig cfg{};
    cfg.nx = 6;
    cfg.ny = 12;
    cfg.nz = 6;
    cfg.dx = 0.01f;
    cfg.dy = 0.01f;
    cfg.dz = 0.01f;

    // 1. Capillary rise from bottom water table
    {
        grass::RichardsSolver3D solver(cfg, grass::SoilHydraulicParams::loam());
        solver.initializeUniform(-2.0f, 1.0f, stream);
        const double vol0 = solver.computeTotalWaterVolumeM3(stream);

        grass::RichardsBoundaryConfig bc{};
        bc.bottom_type = grass::BottomBoundaryType::WaterTable;
        bc.bottom_head_m = 0.0f;
        for (int s = 0; s < 15; ++s) {
            solver.step(5.0f, bc, stream);
        }
        const double vol1 = solver.computeTotalWaterVolumeM3(stream);
        require(vol1 > vol0, "WaterTable boundary failed to wick water upward into dry soil");
    }

    // 2. Gravity free drainage out the bottom
    {
        grass::RichardsSolver3D solver(cfg, grass::SoilHydraulicParams::sand());
        solver.initializeUniform(-0.05f, 1.0f, stream);
        const double vol0 = solver.computeTotalWaterVolumeM3(stream);

        grass::RichardsBoundaryConfig bc{};
        bc.bottom_type = grass::BottomBoundaryType::FreeDrainage;
        for (int s = 0; s < 15; ++s) {
            solver.step(2.0f, bc, stream);
        }
        const double vol1 = solver.computeTotalWaterVolumeM3(stream);
        require(vol1 < vol0, "FreeDrainage boundary failed to drain wet soil");
    }

    std::cout << "  [OK] WaterTable capillary rise & FreeDrainage outflow\n";
}

} // namespace

int main() {
    try {
        grass::selectCudaDeviceByLuid(0, 0);
        grass::CudaStream stream;

        std::cout << "[test_richards_3d] Running Phase 1 3D Richards hydrology suite...\n";
        verifyConstitutiveOracles();
        verifyHydrostaticEquilibrium(stream.get());
        verifyRainfallMassConservation(stream.get());
        verifyDryFrontShockStability(stream.get());
        verifyRootSinkMassBalance(stream.get());
        verifyWaterTableAndFreeDrainage(stream.get());

        std::cout << "[test_richards_3d] PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[test_richards_3d] FAILED: " << e.what() << "\n";
        return 1;
    }
}
