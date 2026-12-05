#pragma once

#include "core/cuda_context.h"
#include "soil/richards_solver.h"

#include <cstdint>
#include <vector>

namespace grass {

struct MpmSoilMaterial {
    float density_kg_m3   = 1550.0f; // Typical dry-to-moist loam bulk density
    float youngs_modulus  = 2.5e5f;  // Pa (softened for real-time explicit substeps)
    float poissons_ratio  = 0.25f;
    float friction_deg    = 32.0f;   // Drucker-Prager internal friction angle (degrees)
    float max_cohesion_pa = 6.0e3f;  // Peak capillary bridge cohesion at optimal moisture
    float damping         = 0.02f;   // Mild velocity damping for settling stability
};

struct MpmSoilConfig {
    float width_m  = 0.20f;
    float depth_m  = 0.15f;
    float length_m = 0.20f;

    uint32_t grid_nx = 40;
    uint32_t grid_ny = 32;
    uint32_t grid_nz = 40;
};

// GPU-resident 3D MLS-MPM granular soil continuum (SoA layout).
// Couples to RichardsSolver3D for moisture-dependent capillary cohesion and outputs
// a compact GPU top-surface heightfield for DXR (never dumps raw particles into a BLAS).
class MpmSoilSolver3D {
public:
    MpmSoilSolver3D(const MpmSoilConfig& cfg, const MpmSoilMaterial& mat);

    // Initialize particles inside an axis-aligned box [min_*, max_*] with given per-axis counts.
    void initializeBox(float min_x, float min_y, float min_z,
                       float max_x, float max_y, float max_z,
                       uint32_t nx_p, uint32_t ny_p, uint32_t nz_p,
                       cudaStream_t stream);

    // Advance one MLS-MPM substep (typically dt ~ 1e-4 to 5e-4 s).
    // If richards != nullptr, reads per-voxel theta directly on GPU to modulate capillary cohesion.
    void substep(float dt_seconds, const RichardsSolver3D* richards, cudaStream_t stream);

    // Build compact top-surface heightfield (grid_nx * grid_nz) on GPU for DXR skinning.
    void updateSurfaceHeightfield(cudaStream_t stream);

    // Diagnostics & CTest readback helpers.
    void downloadPositions(std::vector<float>& out_x,
                           std::vector<float>& out_y,
                           std::vector<float>& out_z,
                           cudaStream_t stream) const;
    void downloadVelocities(std::vector<float>& out_vx,
                            std::vector<float>& out_vy,
                            std::vector<float>& out_vz,
                            cudaStream_t stream) const;
    void downloadSurfaceHeightfield(std::vector<float>& out_h, cudaStream_t stream) const;

    // Device pointers for Phase 4 (root anchoring) and Phase 5 (DXR heightfield + cutaway).
    const float* posXDevicePtr() const noexcept { return d_px_.data(); }
    const float* posYDevicePtr() const noexcept { return d_py_.data(); }
    const float* posZDevicePtr() const noexcept { return d_pz_.data(); }
    const float* surfaceHeightDevicePtr() const noexcept { return d_surface_y_.data(); }

    uint32_t particleCount() const noexcept { return num_particles_; }
    const MpmSoilConfig& config() const noexcept { return cfg_; }
    const MpmSoilMaterial& material() const noexcept { return mat_; }

private:
    MpmSoilConfig cfg_;
    MpmSoilMaterial mat_;
    uint32_t num_particles_ = 0;

    // Particle SoA state
    DeviceBuffer<float> d_px_, d_py_, d_pz_;
    DeviceBuffer<float> d_vx_, d_vy_, d_vz_;
    DeviceBuffer<float> d_mass_, d_vol0_;
    DeviceBuffer<float> d_C_[9]; // 3x3 APIC/MLS-MPM affine velocity matrix
    DeviceBuffer<float> d_F_[9]; // 3x3 elastic deformation gradient

    // Background Eulerian grid SoA state
    DeviceBuffer<float> d_grid_m_;
    DeviceBuffer<float> d_grid_mvx_, d_grid_mvy_, d_grid_mvz_;

    // Compact top-surface heightfield (grid_nx * grid_nz) for DXR soil skinning
    DeviceBuffer<float> d_surface_y_;
};

} // namespace grass
