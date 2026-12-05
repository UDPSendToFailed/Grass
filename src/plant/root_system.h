#pragma once

#include "core/cuda_context.h"
#include "soil/richards_solver.h"

#include <cstdint>
#include <vector>

namespace grass {

struct RootPhysiologyParams {
    float radial_conductance_m_pa_s = 1.5e-12f; // Root-hair radial hydraulic conductance L_r (m/(Pa*s))
    float nitrate_vmax_mol_m2_s     = 2.0e-5f;  // Michaelis-Menten max nitrate uptake rate
    float nitrate_km_mol_m3         = 0.25f;    // Half-saturation constant Km (mol/m^3)
    float growth_rate_m_s           = 4.5e-5f;  // Apical meristem elongation speed (m/s)
    float segment_split_len_m       = 2.5e-3f;  // Length at which tip spawns a new cell segment (2.5 mm)
    float gravitropism_weight       = 0.35f;    // Downward (-Y) steering strength
    float hydrotropism_weight       = 2.50f;    // Steering strength toward higher soil moisture gradient
    float lateral_branch_prob       = 0.26f;    // Probability of spawning a lateral root on split (higher in topsoil)
    float default_root_psi_pa       = -0.40e6f; // Base xylem suction driven by shoot transpiration (-0.40 MPa)
    float root_exudation_rate       = 1.2e-2f;  // Rhizodeposition rate into soil BIO pool (kg C / (m^2 * s))
    float root_lifespan_s           = 600.0f;   // Fine-root thermal lifespan before turnover into humus
};

struct RootSystemConfig {
    uint32_t max_nodes      = 16384;    // Fixed-capacity GPU pool (locks DXR BLAS topology)
    uint32_t initial_roots  = 5;        // Primary seminal/nodal roots per crown
    float initial_radius_m  = 0.25e-3f; // 0.50 mm diameter Lolium perenne nodal axis (0.3-0.8 mm range)
    float domain_width_m    = 0.20f;
    float domain_depth_m    = 0.15f;
    float domain_length_m   = 0.20f;
};

// GPU-resident 3D cellular root architecture coupled directly to RichardsSolver3D.
class RootSystemSim {
public:
    RootSystemSim(const RootSystemConfig& cfg, const RootPhysiologyParams& phys);

    // Seed primary roots radiating downward from crown position (cx, cy, cz).
    void initializeCrown(float cx, float cy, float cz, cudaStream_t stream);

    // Seed roots directly underneath multiple grass blade crowns across the dirt plot.
    // Optional blade_ids links each root subtree directly to its owning grass blade/tiller (-1 = unlinked).
    void initializeMultipleCrowns(const std::vector<float>& cx,
                                  const std::vector<float>& cy,
                                  const std::vector<float>& cz,
                                  uint32_t roots_per_crown,
                                  cudaStream_t stream,
                                  const std::vector<int32_t>& blade_ids = {});

    // Allocate per-blade root feedback buffers so each grass blade receives water/N/O2 from its own root subtree.
    void setLinkedBladeCapacity(uint32_t num_blades);

    // Update physical plot domain bounds when user resizes Plot Size in UI.
    void setDomainSize(float width_m, float depth_m, float length_m) noexcept {
        cfg_.domain_width_m = width_m;
        cfg_.domain_depth_m = depth_m;
        cfg_.domain_length_m = length_m;
    }

    // Couple with RichardsSolver3D:
    //  1. Samples soil pressure head h(x,y,z) -> computes radial root-hair uptake Q_i.
    //  2. Atomically writes volumetric sink S_root into richards.rootSinkDevicePtr().
    //  3. Advances apical meristem tip elongation with gravitropism + hydrotropism toward wetter soil.
    //  4. Returns effective crown water potential (Pa) and total uptake rate (m^3/s).
    struct CouplingResult {
        float effective_crown_psi_pa = -0.10e6f;
        double total_uptake_m3_s = 0.0;
        double total_nitrate_uptake_s = 0.0; // Total N absorbed from soil per second (delivered to shoot!)
        float mean_rootzone_theta = 0.30f;   // Area-weighted root-zone volumetric water content (for Medlyn beta)
        float mean_rootzone_o2 = 0.20f;      // Area-weighted root-zone O2 fraction [0..0.21]
        float mean_soil_ph = 6.5f;           // Area-weighted root-zone soil pH [4.0..8.5]
        float mean_p_avail = 1.0f;           // Effective root-zone P availability (pH-gated + AMF boosted)
        float mean_k_avail = 1.0f;           // Effective root-zone K availability (pH-gated)
        float mean_amf_colonization = 0.65f; // Arbuscular mycorrhizal fungi (AMF) symbiosis [0..1]
        uint32_t active_root_nodes = 0;      // Live non-necrotic root segment count
    };
    CouplingResult stepCoupled(float dt_seconds,
                               float shoot_transpiration_psi_pa,
                               RichardsSolver3D& richards,
                               cudaStream_t stream,
                               float shoot_carbon_budget = 1.0f,
                               const float* blade_carbon_export = nullptr,
                               const uint8_t* blade_active = nullptr,
                               uint32_t linked_blade_count = 0,
                               bool amf_enabled = true);

    // Host oracle for Phase 7 root mechanical impedance (soil penetration resistance in MPa).
    static float evalPenetrationResistanceMPaHost(float theta_v, float rho_b_g_cm3, float om_pct);

    // Phase 10: Lolium perenne power-law root tensile strength (MPa): 7.92 MPa at d>=0.45 mm, up to 365 MPa at d=0.10 mm
    static float evalRootTensileStrengthMPaHost(float diameter_mm);

    // Phase 10 & 11: Sever exposed roots inside a dug crater, uproot connected roots, and sync with live soil surface (zero floating roots!)
    void severRootsInCylinder(float cx_m, float cz_m, float radius_m, float min_y_m, cudaStream_t stream);
    void uprootRootsInCylinder(float cx_m, float cz_m, float radius_m, cudaStream_t stream);
    void syncWithLiveSoilSurface(const RichardsSolver3D& richards, cudaStream_t stream);

    // Phase 12: Append juvenile primary roots for newly scattered seeds without resetting existing root system
    void spawnSeedlingRootsAt(const std::vector<float>& cx,
                              const std::vector<float>& cy,
                              const std::vector<float>& cz,
                              cudaStream_t stream,
                              const std::vector<int32_t>& blade_ids = {});

    // Phase 16: Spawn adventitious nodal roots when dormant axillary tillers sprout
    void spawnNodalRootsForBlades(const std::vector<float>& cx,
                                   const std::vector<float>& cy,
                                   const std::vector<float>& cz,
                                   const std::vector<int32_t>& blade_ids,
                                   uint32_t roots_per_crown,
                                   cudaStream_t stream);

    struct RootSnapshot {
        std::vector<float> px, py, pz, radius, length, uptake_m3_s;
        std::vector<int32_t> parent_idx;
        std::vector<uint8_t> active, is_tip;
        uint32_t total_nodes = 0;
    };
    RootSnapshot downloadSnapshot(cudaStream_t stream) const;

    // Device pointers for Phase 5 DXR root tube mesh generation & Phase 16 per-blade coupling
    const float* posXDevicePtr() const noexcept { return d_px_.data(); }
    const float* posYDevicePtr() const noexcept { return d_py_.data(); }
    const float* posZDevicePtr() const noexcept { return d_pz_.data(); }
    const float* radiusDevicePtr() const noexcept { return d_radius_.data(); }
    const int32_t* parentDevicePtr() const noexcept { return d_parent_.data(); }
    const uint8_t* activeDevicePtr() const noexcept { return d_active_.data(); }
    const int32_t* crownBladeIdDevicePtr() const noexcept { return d_crown_blade_id_.data(); }
    const float* bladeWaterPsiDevicePtr() const noexcept { return d_blade_water_psi_pa_.data(); }
    const float* bladeNitrateDevicePtr() const noexcept { return d_blade_nitrate_s_.data(); }
    const float* bladeO2DevicePtr() const noexcept { return d_blade_o2_frac_.data(); }
    uint32_t linkedBladeCapacity() const noexcept { return linked_blade_capacity_; }
    const RootSystemConfig& config() const noexcept { return cfg_; }

private:
    RootSystemConfig cfg_;
    RootPhysiologyParams phys_;
    uint32_t linked_blade_capacity_ = 0;
    uint32_t free_ring_cap_ = 0;

    DeviceBuffer<uint32_t> d_node_count_;
    DeviceBuffer<uint32_t> d_free_ring_;
    DeviceBuffer<uint32_t> d_free_head_;
    DeviceBuffer<uint32_t> d_free_tail_;
    DeviceBuffer<uint8_t>  d_active_;
    DeviceBuffer<uint8_t>  d_is_tip_;
    DeviceBuffer<uint8_t>  d_order_;
    DeviceBuffer<int32_t>  d_parent_;
    DeviceBuffer<int32_t>  d_crown_blade_id_; // Owning CellularGrassSim blade_id (-1 if unlinked)

    DeviceBuffer<float> d_px_, d_py_, d_pz_;
    DeviceBuffer<float> d_dirx_, d_diry_, d_dirz_;
    DeviceBuffer<float> d_radius_, d_length_;
    DeviceBuffer<float> d_psi_root_;
    DeviceBuffer<float> d_uptake_m3_s_;
    DeviceBuffer<float> d_root_age_;        // Phase 8: Root chronological/thermal age (s)
    DeviceBuffer<float> d_anoxic_time_;     // Phase 8: Accumulated exposure to O2 < 0.02 (s)
    DeviceBuffer<float> d_starvation_time_; // Phase 16: Accumulated defoliation/carbon-starvation time (s)
    DeviceBuffer<float> d_accum_stats_;     // [0]=uptake, [1]=weighted_psi, [2]=area, [3]=N_uptake, [4]=theta, [5]=o2, [6]=active_cnt

    // Per-blade root feedback buffers (5 floats/blade: weighted_psi, area, n_uptake, o2_area, live_cnt)
    DeviceBuffer<float> d_blade_root_accum_;
    DeviceBuffer<float> d_blade_water_psi_pa_;
    DeviceBuffer<float> d_blade_nitrate_s_;
    DeviceBuffer<float> d_blade_o2_frac_;
};

} // namespace grass
