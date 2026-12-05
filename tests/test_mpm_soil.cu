#include "soil/mpm_soil.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("MPM Soil CTest failed: " + msg);
    }
}

struct CollapseMetrics {
    float mean_y = 0.0f;
    float radial_spread = 0.0f;
};

CollapseMetrics runColumnCollapse(const grass::RichardsSolver3D* richards, cudaStream_t stream) {
    grass::MpmSoilConfig cfg{};
    cfg.width_m  = 0.20f;
    cfg.depth_m  = 0.15f;
    cfg.length_m = 0.20f;
    cfg.grid_nx  = 32;
    cfg.grid_ny  = 24;
    cfg.grid_nz  = 32;

    grass::MpmSoilMaterial mat{};
    mat.friction_deg = 22.0f;
    mat.max_cohesion_pa = 2.5e4f;
    mat.damping = 0.5f; // Physical rate (1/s)

    grass::MpmSoilSolver3D mpm(cfg, mat);
    // Drop a tall narrow soil column onto the terrarium floor
    mpm.initializeBox(0.08f, 0.015f, 0.08f, 0.12f, 0.115f, 0.12f, 12, 24, 12, stream);

    constexpr int kSteps = 450;
    constexpr float kDt = 4.0e-4f;
    for (int s = 0; s < kSteps; ++s) {
        mpm.substep(kDt, richards, stream);
    }

    std::vector<float> px, py, pz, vx, vy, vz;
    mpm.downloadPositions(px, py, pz, stream);
    mpm.downloadVelocities(vx, vy, vz, stream);

    double sum_y = 0.0;
    double sum_r = 0.0;
    for (size_t i = 0; i < px.size(); ++i) {
        require(std::isfinite(px[i]) && std::isfinite(py[i]) && std::isfinite(pz[i]),
                "Non-finite particle position in MPM soil");
        require(std::isfinite(vx[i]) && std::isfinite(vy[i]) && std::isfinite(vz[i]),
                "Non-finite particle velocity in MPM soil");
        require(px[i] >= 0.0f && px[i] <= cfg.width_m, "Particle escaped X bounds");
        require(py[i] >= 0.0f && py[i] <= cfg.depth_m, "Particle escaped Y bounds");
        require(pz[i] >= 0.0f && pz[i] <= cfg.length_m, "Particle escaped Z bounds");

        sum_y += py[i];
        const float dx = px[i] - 0.10f;
        const float dz = pz[i] - 0.10f;
        sum_r += std::sqrt(dx * dx + dz * dz);
    }

    // Also verify GPU top-surface heightfield generation
    mpm.updateSurfaceHeightfield(stream);
    std::vector<float> hf;
    mpm.downloadSurfaceHeightfield(hf, stream);
    float max_hf = 0.0f;
    for (float h : hf) {
        require(std::isfinite(h) && h >= 0.0f && h <= cfg.depth_m, "Invalid surface heightfield value");
        max_hf = std::fmax(max_hf, h);
    }
    require(max_hf > 0.02f, "Surface heightfield failed to record soil mound height");

    CollapseMetrics m{};
    m.mean_y = static_cast<float>(sum_y / static_cast<double>(px.size()));
    m.radial_spread = static_cast<float>(sum_r / static_cast<double>(px.size()));
    return m;
}

} // namespace

int main() {
    try {
        grass::selectCudaDeviceByLuid(0, 0);
        grass::CudaStream stream;

        std::cout << "[test_mpm_soil] Running Phase 2 GPU MLS-MPM soil suite...\n";

        // 1. Bone-dry soil column (zero capillary cohesion -> slumps wider)
        grass::RichardsSolverConfig rcfg{};
        rcfg.nx = 16; rcfg.ny = 12; rcfg.nz = 16;
        rcfg.dx = 0.20f / 16.0f; rcfg.dy = 0.15f / 12.0f; rcfg.dz = 0.20f / 16.0f;

        grass::RichardsSolver3D dry_richards(rcfg, grass::SoilHydraulicParams::loam());
        dry_richards.initializeUniform(-80.0f, 1.0f, stream.get()); // Bone dry -> Se ~ 0 -> cohesion ~ 0

        grass::RichardsSolver3D damp_richards(rcfg, grass::SoilHydraulicParams::loam());
        damp_richards.initializeUniform(-0.4f, 1.0f, stream.get()); // Optimal dampness -> peak capillary cohesion

        const CollapseMetrics dry_m  = runColumnCollapse(&dry_richards, stream.get());
        const CollapseMetrics damp_m = runColumnCollapse(&damp_richards, stream.get());

        std::cout << "  [OK] Dry soil collapse:  mean_y=" << dry_m.mean_y
                  << " m, radial_spread=" << dry_m.radial_spread << " m\n";
        std::cout << "  [OK] Damp soil collapse: mean_y=" << damp_m.mean_y
                  << " m, radial_spread=" << damp_m.radial_spread << " m\n";

        require(dry_m.mean_y < 0.06f, "Gravity settling did not lower column center of mass");
        require(damp_m.mean_y > dry_m.mean_y,
                "Damp cohesive soil must hold taller height than bone-dry soil");
        require(damp_m.radial_spread < dry_m.radial_spread,
                "Damp cohesive soil must spread less radially than bone-dry soil");

        std::cout << "[test_mpm_soil] PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[test_mpm_soil] FAILED: " << e.what() << "\n";
        return 1;
    }
}
