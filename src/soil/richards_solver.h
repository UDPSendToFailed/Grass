#pragma once

#include "core/cuda_context.h"
#include "core/types.h"

#include <cstdint>
#include <vector>

namespace grass {

// Standard van Genuchten-Mualem hydraulic parameters (SI units: meters, seconds).
struct SoilHydraulicParams {
    float theta_r = 0.078f;     // Residual volumetric water content (m^3/m^3)
    float theta_s = 0.430f;     // Saturated volumetric water content (m^3/m^3)
    float alpha   = 3.6f;       // Inverse air-entry suction (1/m)
    float n       = 1.56f;      // Pore-size distribution index (> 1)
    float k_sat   = 2.89e-6f;   // Saturated hydraulic conductivity (m/s) (~1.04 cm/hr loam)
    float s_s     = 1.0e-5f;    // Specific storage in saturated zone (1/m)
    float h_min   = -100.0f;    // Dry suction floor (m, -100 m ~ -1 MPa)
    float h_max   = 0.50f;      // Ponding head cap (m)
    float solute_diffusivity = 1.0e-9f; // Effective nitrate diffusivity in soil water (m^2/s)

    // Phase 7: Soil texture, mechanical impedance & Johansen thermal properties
    float clay_percent       = 20.0f; // USDA clay % (Loam 20%, Sand 5%, Clay 45%)
    float bulk_density_g_cm3 = 1.35f; // Dry bulk density rho_b (g/cm^3)
    float organic_matter_pct = 4.0f;  // Baseline topsoil organic matter (%)
    float k_dry_thermal      = 0.25f; // Dry soil thermal conductivity (W/(m*K))
    float k_sat_thermal      = 1.65f; // Saturated mineral thermal conductivity (W/(m*K))
    int   soil_type_id       = 0;     // 0 = Loam, 1 = Sand, 2 = Clay

    static SoilHydraulicParams loam();
    static SoilHydraulicParams sand();
    static SoilHydraulicParams clay();
};

enum class BottomBoundaryType : uint8_t {
    NoFlux       = 0, // Impermeable terrarium bottom (strict closed mass balance)
    FreeDrainage = 1, // Unit hydraulic gradient gravity drainage (q_bot = -K)
    WaterTable   = 2  // Fixed pressure head h = bottom_head_m at y = 0
};

struct RichardsBoundaryConfig {
    // Top surface flux in m/s: positive = rainfall/infiltration downward into soil,
    // negative = evaporation upward out of soil.
    float top_flux_m_s = 0.0f;
    BottomBoundaryType bottom_type = BottomBoundaryType::NoFlux;
    float bottom_head_m = 0.0f; // Used when bottom_type == WaterTable

    // Phase 7: Soil heat boundary conditions
    float air_temp_c = 20.0f;
    float solar_irradiance_w_m2 = 400.0f;
    float deep_temp_c = 15.0f;
};

struct RichardsSolverConfig {
    uint32_t nx = 64;
    uint32_t ny = 48;
    uint32_t nz = 64;
    float dx = 0.20f / 64.0f;
    float dy = 0.15f / 48.0f;
    float dz = 0.20f / 64.0f;

    int max_picard_iters = 8;
    int rbgs_sweeps_per_picard = 12;
    float max_delta_h_per_iter = 2.0f; // Damping cap for extreme dry-front wetting stability
};

// GPU-resident 3D Mixed-Form Richards Equation Solver (Celia 1990 Modified Picard).
// Runs on a decoupled macro-timestep independent of high-frequency XPBD/MPM substeps.
class RichardsSolver3D {
public:
    RichardsSolver3D(const RichardsSolverConfig& cfg, const SoilHydraulicParams& params);

    // Initialize uniform pressure head h0 (m) and uniform nitrate concentration (mol/m^3).
    void initializeUniform(float initial_head_m, float initial_nitrate, cudaStream_t stream);

    // Initialize from host arrays (size must equal totalVoxels()).
    void uploadHead(const std::vector<float>& host_h, cudaStream_t stream);
    void uploadRootSink(const std::vector<float>& host_sink, cudaStream_t stream);

    // Advance unsaturated hydrology + dissolved nitrate transport by macro-step dt_seconds.
    void step(float dt_seconds, const RichardsBoundaryConfig& bc, cudaStream_t stream);

    // Clear per-voxel root water uptake sink before Phase 4 root kernels accumulate into it.
    void clearRootSink(cudaStream_t stream);

    // Phase 10: Interactive Soil Disturbance (Fredlund-Morgenstern + Wu-Waldron RAR + 2D Ponding)
    void applyDigImpulse(float cx_m, float cz_m, float radius_m, float depth_m, cudaStream_t stream);
    void applyStompImpulse(float cx_m, float cz_m, float radius_m, float force_n, cudaStream_t stream);
    void applyWaterPour(float cx_m, float cz_m, float radius_m, float depth_add_m, cudaStream_t stream);
    void stepSurfaceWaterFlow(float real_dt_seconds, cudaStream_t stream,
                              float air_temp_c = 20.0f, float vpd_kpa = 0.9f); // Fast real-time 2D shallow-water pooling + T/VPD evaporation!
    void stepSurfacePondingAndSlump(float dt_seconds, float rain_mm_hr, cudaStream_t stream);

    // Soil Chemistry (pH, Phosphorus, Potassium) & Amendments (Lime CaCO3 / N-P-K Fertilizer)
    void setUniformSoilChemistry(float ph, float phosphorus, float potassium, cudaStream_t stream);
    void applyLime(float cx_m, float cz_m, float radius_m, float target_ph, cudaStream_t stream);
    void applyNpkFertilizer(float cx_m, float cz_m, float radius_m,
                            float n_add, float p_add, float k_add, cudaStream_t stream);

    // Diagnostics & CTest readback helpers.
    void downloadHead(std::vector<float>& out_h, cudaStream_t stream) const;
    void downloadTheta(std::vector<float>& out_theta, cudaStream_t stream) const;
    void downloadNitrate(std::vector<float>& out_nitrate, cudaStream_t stream) const;
    void downloadTemp(std::vector<float>& out_temp, cudaStream_t stream) const;
    void downloadBio(std::vector<float>& out_bio, cudaStream_t stream) const;
    void downloadHumus(std::vector<float>& out_hum, cudaStream_t stream) const;
    void downloadO2(std::vector<float>& out_o2, cudaStream_t stream) const;
    void downloadSurfaceHeight(std::vector<float>& out_y, cudaStream_t stream) const;
    void downloadPondDepth(std::vector<float>& out_pond, cudaStream_t stream) const;
    void downloadCompaction(std::vector<float>& out_comp, cudaStream_t stream) const;
    double computeTotalWaterVolumeM3(cudaStream_t stream) const;

    // Live soil texture preset switcher (Loam / Sand / Clay).
    void setParams(const SoilHydraulicParams& params) noexcept { params_ = params; }

    // Device pointers for zero-copy coupling with Phase 2 (MPM cohesion), Phase 4 (roots), Phase 5 (DXR), and Phase 7-10.
    float* headDevicePtr() noexcept { return d_h_.data(); }
    const float* headDevicePtr() const noexcept { return d_h_.data(); }
    float* thetaDevicePtr() noexcept { return d_theta_.data(); }
    const float* thetaDevicePtr() const noexcept { return d_theta_.data(); }
    float* rootSinkDevicePtr() noexcept { return d_root_sink_.data(); }
    float* nitrateDevicePtr() noexcept { return d_nitrate_.data(); }
    float* tempDevicePtr() noexcept { return d_temp_c_.data(); }
    const float* tempDevicePtr() const noexcept { return d_temp_c_.data(); }
    float* bioDevicePtr() noexcept { return d_soil_bio_.data(); }
    float* humusDevicePtr() noexcept { return d_soil_hum_.data(); }
    const float* humusDevicePtr() const noexcept { return d_soil_hum_.data(); }
    float* o2DevicePtr() noexcept { return d_o2_frac_.data(); }
    const float* o2DevicePtr() const noexcept { return d_o2_frac_.data(); }
    float* surfaceHeightDevicePtr() noexcept { return d_surface_y_.data(); }
    const float* surfaceHeightDevicePtr() const noexcept { return d_surface_y_.data(); }
    float* compactionDevicePtr() noexcept { return d_compaction_.data(); }
    const float* compactionDevicePtr() const noexcept { return d_compaction_.data(); }
    float* rootRarDevicePtr() noexcept { return d_root_rar_.data(); }
    const float* rootRarDevicePtr() const noexcept { return d_root_rar_.data(); }
    float* pondDepthDevicePtr() noexcept { return d_pond_depth_.data(); }
    const float* pondDepthDevicePtr() const noexcept { return d_pond_depth_.data(); }
    float* phDevicePtr() noexcept { return d_ph_.data(); }
    const float* phDevicePtr() const noexcept { return d_ph_.data(); }
    float* phosphorusDevicePtr() noexcept { return d_phosphorus_.data(); }
    const float* phosphorusDevicePtr() const noexcept { return d_phosphorus_.data(); }
    float* potassiumDevicePtr() noexcept { return d_potassium_.data(); }
    const float* potassiumDevicePtr() const noexcept { return d_potassium_.data(); }

    void downloadPh(std::vector<float>& out_ph, cudaStream_t stream) const;
    void downloadPhosphorus(std::vector<float>& out_p, cudaStream_t stream) const;
    void downloadPotassium(std::vector<float>& out_k, cudaStream_t stream) const;

    const RichardsSolverConfig& config() const noexcept { return cfg_; }
    const SoilHydraulicParams& params() const noexcept { return params_; }
    size_t totalVoxels() const noexcept {
        return static_cast<size_t>(cfg_.nx) * cfg_.ny * cfg_.nz;
    }

    // Host/device pure constitutive math helpers (also used by CPU oracle CTests).
    static float evalThetaHost(float h, const SoilHydraulicParams& p);
    static float evalCapacityHost(float h, const SoilHydraulicParams& p);
    static float evalConductivityHost(float h, const SoilHydraulicParams& p);
    static float evalJohansenThermalConductivityHost(float theta, float humus_kg_m3, const SoilHydraulicParams& p);
    static float evalFredlundShearStrengthKPaHost(float matric_suction_kpa, float normal_stress_kpa,
                                                  float rar_frac, const SoilHydraulicParams& p);

private:
    RichardsSolverConfig cfg_;
    SoilHydraulicParams params_;

    // Strictly SoA GPU buffers (128-byte coalesced along X).
    DeviceBuffer<float> d_h_;
    DeviceBuffer<float> d_theta_;
    DeviceBuffer<float> d_theta_old_;
    DeviceBuffer<float> d_k_;
    DeviceBuffer<float> d_c_;
    DeviceBuffer<float> d_residual_;
    DeviceBuffer<float> d_delta_h_;
    DeviceBuffer<float> d_root_sink_;
    DeviceBuffer<float> d_nitrate_;
    DeviceBuffer<float> d_nitrate_tmp_;
    DeviceBuffer<float> d_temp_c_;
    DeviceBuffer<float> d_temp_c_old_;
    DeviceBuffer<float> d_soil_bio_;
    DeviceBuffer<float> d_soil_hum_;
    DeviceBuffer<float> d_o2_frac_;
    DeviceBuffer<float> d_o2_old_;
    DeviceBuffer<float> d_ph_;         // 3D soil pH [4.0 .. 8.5], optimal Lolium = 6.0..7.0
    DeviceBuffer<float> d_phosphorus_; // 3D orthophosphate P [0 .. 2.0], ultra-low diffusion
    DeviceBuffer<float> d_potassium_;  // 3D exchangeable K+ [0 .. 2.0]

    // Phase 10: 2D (nx * nz) live terrain heightfield, compaction, root area ratio (RAR), and shallow-water ponding
    DeviceBuffer<float> d_surface_y_;
    DeviceBuffer<float> d_surface_y_tmp_;
    DeviceBuffer<float> d_compaction_;
    DeviceBuffer<float> d_root_rar_;
    DeviceBuffer<float> d_pond_depth_;
    DeviceBuffer<float> d_pond_tmp_;
};

} // namespace grass
