#pragma once

#include "core/cuda_context.h"
#include "core/types.h"
#include "soil/richards_solver.h"

#include <cstdint>
#include <vector>

namespace grass {

class RootSystemSim;

struct GrassPhysiologyParams {
    // Lockhart-Ortega viscoelastoplastic wall + cylindrical shell anisotropy
    float wall_bulk_modulus_pa   = 6.0e6f;   // Volumetric elastic modulus eps (6 MPa)
    float hoop_modulus_ratio     = 8.0f;     // Transverse cellulose microfibril hoop/axial stiffness ratio
    float lockhart_yield_pa      = 0.30e6f;  // Critical yield threshold Y (0.30 MPa)
    float lockhart_extensibility = 1.2e-7f;  // Irreversible wall extensibility phi (1/(Pa*s))
    float divide_length_m        = 2.6e-3f;  // Meristem cell length triggering mitosis

    // Kedem-Katchalsky membrane flux & two-pipe vascular bundle
    float membrane_sigma         = 0.98f;    // Reflection coefficient sigma (~1.0)
    float xylem_conductance      = 4.0e-14f; // Axial xylem hydraulic conductance (m^3/(Pa*s))
    float xylem_p50_pa           = -2.0e6f;  // Weibull cavitation P50 threshold (-2.0 MPa)
    float xylem_weibull_b        = 4.0f;     // Cavitation curve steepness
    float phloem_conductance     = 1.2e-14f; // Munch pressure-flow r^4/eta sieve conductance
    float tissue_conductance     = 2.0e-15f; // Lateral mesophyll/epidermis conductance
    float bulliform_conductance  = 5.0e-15f; // Fast-responding bulliform motor cells

    // Photosynthesis, transpiration, & RothC C-N litter stoichiometry
    float photosynthesis_rate    = 2.0e-7f;
    float transpiration_coeff    = 3.0e-12f;
    float litter_dpm_decay_rate  = 0.08f;    // Labile DPM decay rate (accelerated for interactive viewing)
    float litter_rpm_decay_rate  = 0.015f;   // Structural RPM cellulose/lignin decay rate
    float cn_mineralize_thresh   = 24.0f;    // C:N < 24 -> net mineralization; C:N > 24 -> immobilization
    float cell_density_kg_m3     = 1050.0f;
};

struct GrassEnvironment {
    float sunlight_intensity       = 1.0f;
    float vpd_kpa                  = 1.2f;
    float wind_x                   = 0.0f;
    float wind_y                   = 0.0f;
    float wind_z                   = 0.0f;
    float crown_water_potential_pa = -0.05e6f;
    float crown_nitrate_supply     = 1.0e-9f; // Nitrate N delivered by roots per crown cell per second
    bool  crown_supply_enabled     = true;
    float soil_depth_m             = 0.15f;

    // Phase 7: Temperature, root-zone moisture beta, and atmospheric CO2
    float air_temp_c               = 20.0f;   // Air/canopy temperature (C); Lolium base temp = 4.9 C
    float soil_moisture_beta       = 0.85f;   // Root-zone moisture availability (theta-theta_w)/(theta_fc-theta_w) in [0..1]
    float ambient_co2_ppm          = 420.0f;  // Atmospheric CO2 concentration (ppm)

    // Phase 8: Root hypoxia, mortality, & determinate 3-leaf turnover
    float root_o2_frac             = 0.20f;   // Root-zone soil O2 volume fraction [0..0.21]; <0.05 causes hypoxia
    bool  enable_mortality         = true;    // Drought, heat (>35 C), frost (LT50), WSC starvation, anoxia

    // Phase 10: Live mutable terrain heightfield for falling litter collision & limp-thread draping
    const float* live_surface_y    = nullptr;
    uint32_t terrain_nx            = 0;
    uint32_t terrain_nz            = 0;
    float terrain_width_m          = 0.20f;
    float terrain_length_m         = 0.20f;

    // Phase 16: Per-blade linked root feedback (water potential, nitrate uptake, root-zone O2)
    const float* blade_root_water_psi_pa = nullptr;
    const float* blade_root_nitrate_s    = nullptr;
    const float* blade_root_o2_frac      = nullptr;
    uint32_t linked_blade_count          = 0;

    // Phase 19-21: Photoperiod/reproduction, rainfall interception, & Honami wind wave time
    float day_length_hours               = 14.0f;
    bool  enable_reproduction            = false;
    float rainfall_mm_hr                 = 0.0f;
    float sim_time_s                     = 0.0f;
    bool  enable_honami_wind             = true;
    float soil_p_avail                   = 1.0f; // Root-zone pH-gated + AMF-boosted phosphorus availability
    float soil_k_avail                   = 1.0f; // Root-zone pH-gated potassium availability
    bool  enable_epichloe_endophyte      = true; // Systemic Epichloe fungal endophyte (drought/heat buffering at small WSC cost)
    float habit_lean_scale               = 1.0f; // Growth habit: ~0.55 erect forage, 1.0 diploid turf, ~1.70 prostrate turf
};

enum class LoliumCultivar : int {
    DiploidTurf      = 0, // 2x: fine blades, dense sod, semi-erect
    TetraploidForage = 1, // 4x: wider darker blades, faster upright growth, higher water/sugar buffering
    ProstrateTurf    = 2  // 2x wear-tolerant: ultra-fine prostrate habit, high low-mow & traffic survival
};

struct CellularGrassConfig {
    uint32_t max_cells       = 16384;
    uint32_t num_blades      = 1;
    uint32_t dormant_blades  = 0;      // Phase 7: Pre-allocated dormant axillary tiller buds
    uint32_t initial_rows    = 12;
    uint32_t cross_sec_cells = 5;
    float initial_cell_len_m = 1.2e-3f;
    float initial_cell_rad_m = 0.45e-3f;
    int xpbd_substeps        = 4;
    LoliumCultivar cultivar  = LoliumCultivar::DiploidTurf;
};

// Apply physically grounded Lolium perenne cultivar/ploidy parameters (Diploid 2x, Tetraploid 4x, Prostrate 2x).
inline void applyCultivarPreset(LoliumCultivar cultivar,
                                CellularGrassConfig& cfg,
                                GrassPhysiologyParams& phys,
                                float& out_habit_lean_scale) {
    cfg.cultivar = cultivar;
    if (cultivar == LoliumCultivar::TetraploidForage) {
        cfg.initial_cell_rad_m     = 0.50e-3f; // Wider, coarser 4x blade (~1.0 mm)
        phys.lockhart_extensibility = 1.15e-6f; // Faster upright forage elongation
        phys.xylem_p50_pa          = -2.35e6f; // Higher cellular water/osmotic buffering
        out_habit_lean_scale       = 0.55f;    // Erect forage canopy
    } else if (cultivar == LoliumCultivar::ProstrateTurf) {
        cfg.initial_cell_rad_m     = 0.31e-3f; // Ultra-fine 2x turf carpet (~0.62 mm)
        phys.lockhart_extensibility = 0.72e-6f; // Compact, low-mow tolerant elongation
        phys.xylem_p50_pa          = -2.15e6f; // Wear-tolerant turf hydraulics
        out_habit_lean_scale       = 1.70f;    // Prostrate spreading habit (survives close scalping)
    } else {
        cfg.initial_cell_rad_m     = 0.36e-3f; // Standard fine 2x diploid turf (~0.72 mm)
        phys.lockhart_extensibility = 0.85e-6f; // Standard spring LER
        phys.xylem_p50_pa          = -2.00e6f; // Standard L. perenne P50
        out_habit_lean_scale       = 1.00f;    // Semi-erect turf
    }
}

// GPU-resident plant-cell-level grass shoot & litter ecosystem engine (100% SoA, fixed-capacity pool).
class CellularGrassSim {
public:
    CellularGrassSim(const CellularGrassConfig& cfg, const GrassPhysiologyParams& phys);

    // Seed initial grass blade(s). If embed_in_soil==true, pins every blade crown 4 mm inside soilTopElevation(x,z).
    void initializeBlades(float origin_x, float origin_y, float origin_z,
                          float blade_spacing_m, cudaStream_t stream,
                          float spread_x_m = 0.0f, float spread_z_m = 0.0f,
                          bool embed_in_soil = false, float soil_depth_m = 0.15f,
                          uint32_t rng_seed = 42u);

    // Advance physiology (Lockhart-Ortega, Kedem-Katchalsky, xylem P50 cavitation, Munch phloem,
    // senescence N remobilization, mitosis) + Gauss-Seidel cantilever mechanics + falling litter physics.
    // Optional mech_dt_seconds separates real-time wind sway/falling from biological time-scale (defaults to dt_seconds).
    void step(float dt_seconds, const GrassEnvironment& env, cudaStream_t stream, float mech_dt_seconds = -1.0f);

    // Advance moisture-driven RothC decomposition on SettledLitter cells, atomically mineralizing
    // (C:N < 24) or immobilizing (C:N > 24) nitrate directly in richards.nitrateDevicePtr().
    void stepLitterDecomposition(float dt_seconds, RichardsSolver3D& richards, cudaStream_t stream);

    // Lawnmower: cleanly severs entire upper blade chains above cut_height_m into DetachedFalling litter.
    // If delete_cut_cells==true, marks severed cells inactive immediately (for legacy unit test compatibility).
    void shearAtHeight(float cut_height_m, cudaStream_t stream, bool delete_cut_cells = false);

    // Interactive 3D Scissors: severs any blade whose cell passes inside sphere (cx, cy, cz, radius_m)
    // into DetachedFalling litter.
    void snipSphere(float cx, float cy, float cz, float radius_m, cudaStream_t stream);

    // Phase 10: Anisotropic Cosserat Trampling (elastic recovery when turgid vs permanent plastic crease when dry)
    void applyStompTrample(float cx_m, float cz_m, float radius_m, float force_n, cudaStream_t stream);

    // Phase 17: Interactive Touch Grass — physically parts & bends blades around the cursor sphere with elastic spring-back
    void applyTouchGrass(float cx_m, float cy_m, float cz_m, float radius_m,
                         float drag_dx_m, float drag_dz_m, cudaStream_t stream);

    // Phase 10: Unified Shoot-Crown-Root Pullout vs. Stem/Root Snap Tug-of-War
    struct PullResult {
        uint32_t uprooted_blades = 0; // F_pullout < F_break (loose loam: entire organism pulled out intact)
        uint32_t snapped_blades  = 0; // F_pullout >= F_break (compacted PR>2MPa: stem snaps, roots stay locked)
    };
    PullResult applyPullUproot(float cx_m, float cz_m, float radius_m, float pull_angle_rad,
                               RichardsSolver3D& richards, RootSystemSim& roots, cudaStream_t stream);

    // Phase 10: Couple crowns to live mutable soil heightfield (dig uprooting, burial smothering, local puddle O2)
    void syncWithLiveSoilSurface(const RichardsSolver3D& richards, RootSystemSim& roots, cudaStream_t stream);

    // Phase 12: Interactive Patch Seed Sower — plants emerging Lolium coleoptiles + juvenile roots on bare/dug dirt
    uint32_t sowSeedsAt(float cx_m, float cz_m, float radius_m,
                        const RichardsSolver3D& richards, RootSystemSim& roots,
                        cudaStream_t stream, uint32_t max_new_seeds = 3, uint32_t rng_seed = 0);

    // Diagnostics for Phase 10 CTests (Cosserat plastic bend & twist readback)
    float queryMeanPlasticBend(cudaStream_t stream) const;
    float queryMeanTwistAbs(cudaStream_t stream) const;

    // Helper for CTests: set all litter cells to a specific C:N ratio (e.g. 15:1 green vs 40:1 dry straw).
    void setLitterCNRatioForTest(float target_cn_ratio, cudaStream_t stream);

    struct CellSnapshot {
        std::vector<float> px, py, pz;
        std::vector<float> turgor_pa, water_potential_pa, water_vol, length_rest;
        std::vector<float> carbon_sugar, nitrogen_n, chlorophyll, embolism, decay_progress;
        std::vector<float> dpm_c, rpm_c;
        std::vector<uint8_t> active, tissue_type, lifecycle;
        uint32_t total_allocated = 0;
    };
    CellSnapshot downloadSnapshot(cudaStream_t stream) const;
    double computeTotalCellWaterM3(cudaStream_t stream) const;

    struct LiveStats {
        uint32_t living_cells = 0;
        uint32_t litter_cells = 0;
        uint32_t active_blades = 0;
        uint32_t dead_blades = 0;
        uint32_t free_list_available = 0;
        float mean_blade_height_m = 0.0f;
        float basal_r_fr = 0.30f;
        float mean_wsc = 1.0f;
        float mean_health = 1.0f;
        float shoot_carbon_export = 1.0f;
    };
    LiveStats queryLiveStats(cudaStream_t stream) const;
    float queryLocalRFRAt(float x_m, float z_m, cudaStream_t stream) const;

    // Phase 7 Host Oracles for CTest verification (exact same equations as CUDA device)
    static float evalFarquharAssimilationHost(float par_umol, float temp_c, float n_norm, float ci_ppm = 290.0f);
    static float evalMedlynConductanceHost(float an_umol, float vpd_kpa, float beta_soil, float embolism, float ca_ppm = 420.0f);

    // Device pointers for Phase 4, 5, 6, 7 zero-copy DXR rendering
    const float* posXDevicePtr() const noexcept { return d_px_.data(); }
    const float* posYDevicePtr() const noexcept { return d_py_.data(); }
    const float* posZDevicePtr() const noexcept { return d_pz_.data(); }
    const uint8_t* activeDevicePtr() const noexcept { return d_active_.data(); }
    const uint8_t* lifecycleDevicePtr() const noexcept { return d_lifecycle_.data(); }
    const uint8_t* tissueTypeDevicePtr() const noexcept { return d_tissue_.data(); }
    const float* turgorDevicePtr() const noexcept { return d_turgor_.data(); }
    const float* chlorophyllDevicePtr() const noexcept { return d_chlorophyll_.data(); }
    const float* nitrogenDevicePtr() const noexcept { return d_nitrogen_.data(); }
    const float* embolismDevicePtr() const noexcept { return d_embolism_.data(); }
    const float* decayProgressDevicePtr() const noexcept { return d_decay_.data(); }
    const int32_t* nbDownDevicePtr() const noexcept { return d_nb_down_.data(); }
    const int32_t* nbUpDevicePtr() const noexcept { return d_nb_up_.data(); }
    const int32_t* nbRightDevicePtr() const noexcept { return d_nb_right_.data(); }
    const int32_t* nbLeftDevicePtr() const noexcept { return d_nb_left_.data(); }
    const uint16_t* bladeIdDevicePtr() const noexcept { return d_blade_id_.data(); }
    const uint8_t* anchoredDevicePtr() const noexcept { return d_anchored_.data(); }
    const float* lenRestDevicePtr() const noexcept { return d_len_rest_.data(); }
    const float* radRestDevicePtr() const noexcept { return d_rad_rest_.data(); }
    const float* bladeYawDevicePtr() const noexcept { return d_blade_yaw_.data(); }
    const float* rowFracDevicePtr() const noexcept { return d_row_frac_.data(); }
    const float* colNormDevicePtr() const noexcept { return d_col_norm_.data(); }

    // Phase 7: Per-blade metadata pointers for continuous shared-vertex curved DXR blade strips
    uint32_t totalBladeCapacity() const noexcept { return cfg_.num_blades + cfg_.dormant_blades; }
    const uint8_t* bladeActiveDevicePtr() const noexcept { return d_blade_active_.data(); }
    const int32_t* bladeBaseCellDevicePtr() const noexcept { return d_blade_base_cell_.data(); }
    const float* bladeOriginXDevicePtr() const noexcept { return d_blade_ox_.data(); }
    const float* bladeOriginYDevicePtr() const noexcept { return d_blade_oy_.data(); }
    const float* bladeOriginZDevicePtr() const noexcept { return d_blade_oz_.data(); }
    const float* bladeMetaYawDevicePtr() const noexcept { return d_blade_meta_yaw_.data(); }
    // Phase 11: Smooth clipped-ribbon registry (replaces pixelated litter chips!)
    static constexpr uint32_t kMaxClippedRibbons = 8192;
    const int32_t* clipHeadCellDevicePtr() const noexcept { return d_clip_head_cell_.data(); }
    uint32_t maxClippedRibbons() const noexcept { return kMaxClippedRibbons; }
    const float* bladeGeneHueDevicePtr() const noexcept { return d_blade_gene_hue_.data(); }
    const float* bladeHealthDevicePtr() const noexcept { return d_blade_health_.data(); }
    const float* bladeCarbonExportDevicePtr() const noexcept { return d_blade_carbon_export_.data(); }
    const float* twistAngleDevicePtr() const noexcept { return d_twist_angle_.data(); }

    // Phase 16: Drain newly activated axillary tiller crowns so RootSystemSim can sprout nodal roots
    void consumeNewlyTilleredCrowns(std::vector<float>& cx,
                                    std::vector<float>& cy,
                                    std::vector<float>& cz,
                                    std::vector<int32_t>& blade_ids,
                                    cudaStream_t stream);

    // Phase 18-20: Device pointers for multi-leaf phytomer, reproductive culms/spikelets, and dew/frost rendering
    const uint8_t* bladeLeafRankDevicePtr() const noexcept { return d_blade_leaf_rank_.data(); }
    const float*   bladeSheathFracDevicePtr() const noexcept { return d_blade_sheath_frac_.data(); }
    const uint8_t* bladeReproStageDevicePtr() const noexcept { return d_blade_repro_stage_.data(); }
    const float*   bladeCulmProgressDevicePtr() const noexcept { return d_blade_culm_progress_.data(); }
    const float*   bladeLeafTempDevicePtr() const noexcept { return d_blade_leaf_temp_c_.data(); }
    const float*   bladeDewMmDevicePtr() const noexcept { return d_blade_dew_mm_.data(); }
    const float*   bladeFrostMmDevicePtr() const noexcept { return d_blade_frost_mm_.data(); }
    const float*   bladePStatusDevicePtr() const noexcept { return d_blade_p_status_.data(); }
    const float*   bladeKStatusDevicePtr() const noexcept { return d_blade_k_status_.data(); }

    // Phase 19: Drain wind/rain-shed mature seeds to sow naturally onto moist soil
    void consumeShedSeeds(std::vector<float>& sx, std::vector<float>& sz, cudaStream_t stream);
    void setVernalizationForTest(float vern_progress, cudaStream_t stream);

    // Phase 18-20: Host diagnostic readbacks for CTests
    struct BiophysicalExtStats {
        float mean_leaf_temp_c = 20.0f;
        float mean_dew_mm = 0.0f;
        float mean_frost_mm = 0.0f;
        float mean_p_status = 1.0f;
        float mean_k_status = 1.0f;
        uint32_t bolting_or_heading_blades = 0;
        uint32_t shedding_blades = 0;
    };
    BiophysicalExtStats queryExtStats(cudaStream_t stream) const;

    const CellularGrassConfig& config() const noexcept { return cfg_; }
    const GrassPhysiologyParams& physiology() const noexcept { return phys_; }

private:
    CellularGrassConfig cfg_;
    GrassPhysiologyParams phys_;
    uint32_t free_ring_cap_ = 131072; // Power-of-two lock-free ring buffer capacity
    float tiller_accum_hr_ = 0.0f;    // Accumulates biological hours so tillering gates cleanly at 1x real-time
    float wind_time_s_     = 0.0f;    // Phase 21: Continuous real-time clock for Honami K-H wind waves

    DeviceBuffer<uint32_t> d_cell_count_;
    DeviceBuffer<uint32_t> d_free_ring_;
    DeviceBuffer<uint32_t> d_free_head_;
    DeviceBuffer<uint32_t> d_free_tail_;

    // Per-blade metadata (active + dormant tiller slots)
    DeviceBuffer<uint8_t>  d_blade_active_;    // 0 = dormant tiller bud, 1 = living, 2 = dead
    DeviceBuffer<int32_t>  d_blade_base_cell_; // [total_blades * cross_sec_cells]
    DeviceBuffer<float>    d_blade_ox_, d_blade_oy_, d_blade_oz_, d_blade_meta_yaw_;
    DeviceBuffer<float>    d_blade_len_scale_;
    DeviceBuffer<float>    d_blade_health_;    // [0..1] crown viability (dies on drought/heat/frost/WSC/anoxia)
    DeviceBuffer<float>    d_blade_wsc_;       // [0..1.5] crown fructan/WSC reserve
    DeviceBuffer<float>    d_blade_gdd_;       // Thermal age (GDD > 4.9 C) for ~3-phyllochron leaf turnover
    DeviceBuffer<float>    d_blade_max_len_;   // Determinate mature blade length cap (m)
    DeviceBuffer<float>    d_blade_cur_len_;   // Current spine length (m)
    DeviceBuffer<float>    d_blade_local_rfr_; // Per-blade local 660/730 nm R:FR ratio
    // Per-blade genetic RNG traits (natural meadow heterogeneity)
    DeviceBuffer<float>    d_blade_gene_vigor_;      // [0.60..1.45] growth rate & mature length multiplier
    DeviceBuffer<float>    d_blade_gene_resilience_; // [0.65..1.45] heat/frost/drought stress tolerance
    DeviceBuffer<float>    d_blade_gene_arch_;       // [0.55..1.55] blade curvature/droop genetics
    DeviceBuffer<float>    d_blade_gene_hue_;        // [0.00..1.00] emerald-to-meadow-lime pigment genetics
    // Phase 10: Cosserat plastic crease bend & local per-column puddle Soil O2
    DeviceBuffer<float>    d_blade_plastic_bx_;
    DeviceBuffer<float>    d_blade_plastic_bz_;
    DeviceBuffer<float>    d_blade_local_o2_;        // < 0 means fallback to global env.root_o2_frac
    DeviceBuffer<float>    d_blade_carbon_export_;   // Phase 16: Per-blade phloem carbon export [0..1.5] to linked roots
    DeviceBuffer<uint32_t> d_new_tiller_count_;      // Phase 16: Newly sprouted tiller count since last drain
    DeviceBuffer<int32_t>  d_new_tiller_ids_;        // Phase 16: Newly sprouted tiller blade IDs
    DeviceBuffer<uint32_t> d_pull_counts_;           // [0]=uprooted, [1]=snapped
    DeviceBuffer<int32_t>  d_clip_head_cell_;        // Phase 11: ring of severed upper-blade head cells (2048 smooth ribbons)
    DeviceBuffer<uint32_t> d_clip_write_head_;
    DeviceBuffer<uint32_t> d_tiller_budget_;
    mutable DeviceBuffer<float> d_stats_buf_;  // [0]=living, [1]=litter, [2]=active_blades, [3]=height_sum, [4]=dead, [5]=wsc_sum, [6]=health_sum, [7]=rfr_sum

    // Phase 8: 3D Canopy Leaf-Area Density & Overhead LAI Grid (32 x 16 x 32)
    static constexpr uint32_t kCanopyNx = 32;
    static constexpr uint32_t kCanopyNy = 16;
    static constexpr uint32_t kCanopyNz = 32;
    DeviceBuffer<float> d_canopy_lad_;
    DeviceBuffer<float> d_canopy_lai_;

    DeviceBuffer<uint8_t>  d_active_;
    DeviceBuffer<uint8_t>  d_lifecycle_;  // CellLifecycleState
    DeviceBuffer<uint8_t>  d_tissue_;
    DeviceBuffer<uint8_t>  d_anchored_;
    DeviceBuffer<uint16_t> d_blade_id_;   // Owning blade index per cell

    DeviceBuffer<float> d_px_, d_py_, d_pz_;
    DeviceBuffer<float> d_px_tmp_, d_py_tmp_, d_pz_tmp_;
    DeviceBuffer<float> d_prev_x_, d_prev_y_, d_prev_z_;
    DeviceBuffer<float> d_vx_, d_vy_, d_vz_;
    DeviceBuffer<float> d_blade_yaw_;
    DeviceBuffer<float> d_twist_angle_;   // Phase 10: Cosserat torsional twist (rad, EI/GJ ~ 4.3)
    DeviceBuffer<float> d_row_frac_;
    DeviceBuffer<float> d_col_norm_;      // [-1 .. +1] across blade width for V-channel keel geometry
    DeviceBuffer<float> d_dist_from_base_;// Longitudinal distance s (m) from basal crown (3-zone Lolium growth)

    DeviceBuffer<float> d_len_rest_;
    DeviceBuffer<float> d_rad_rest_;
    DeviceBuffer<float> d_water_vol_;
    DeviceBuffer<float> d_water_delta_;
    DeviceBuffer<float> d_rest_vol_;
    DeviceBuffer<float> d_solute_mol_;
    DeviceBuffer<float> d_turgor_;
    DeviceBuffer<float> d_psi_;
    DeviceBuffer<float> d_phloem_p_;      // Munch phloem hydrostatic pressure (Pa)
    DeviceBuffer<float> d_embolism_;      // Xylem cavitation embolism fraction [0..1]
    DeviceBuffer<float> d_carbon_;        // Soluble sucrose pool (Munch transported)
    DeviceBuffer<float> d_dpm_c_;         // RothC Decomposable Plant Material carbon (~59%)
    DeviceBuffer<float> d_rpm_c_;         // RothC Resistant Structural wall carbon (~41%)
    DeviceBuffer<float> d_nitrogen_;      // Cellular nitrogen pool (RuBisCO / amino acids)
    DeviceBuffer<float> d_chlorophyll_;   // [0..1] driven by nitrogen & senescence
    DeviceBuffer<float> d_decay_;         // [0..1] litter decomposition stage

    DeviceBuffer<int32_t> d_nb_down_;
    DeviceBuffer<int32_t> d_nb_up_;
    DeviceBuffer<int32_t> d_nb_left_;
    DeviceBuffer<int32_t> d_nb_right_;

    // Phase 17: GPU 3D Spatial-Hash Inter-Blade Capsule Contact Solver
    static constexpr uint32_t kContactHashSize = 131072u; // 2^17 spatial buckets
    static constexpr uint32_t kContactBucketCap = 8u;     // Max spine nodes per 4 mm voxel
    DeviceBuffer<uint32_t> d_contact_counts_;
    DeviceBuffer<int32_t>  d_contact_slots_;
    DeviceBuffer<float>    d_contact_dx_;
    DeviceBuffer<float>    d_contact_dy_;
    DeviceBuffer<float>    d_contact_dz_;

    // Phase 18: Multi-Leaf Tiller Phytomers (basal sheath + 3-leaf concentric emergence)
    DeviceBuffer<int32_t>  d_blade_tiller_id_;
    DeviceBuffer<uint8_t>  d_blade_leaf_rank_;    // 0 = oldest outer, 1 = middle, 2 = youngest inner
    DeviceBuffer<float>    d_blade_sheath_frac_;  // Basal tubular sheath fraction [0.18..0.34]

    // Phase 19: Reproductive Phase (vernalization -> bolting -> heading -> anthesis -> ripening -> shedding)
    DeviceBuffer<float>    d_blade_vernalization_; // [0..1] chilling progress (2..9 C)
    DeviceBuffer<uint8_t>  d_blade_repro_stage_;   // 0=Veg, 1=Bolting, 2=Heading, 3=Anthesis, 4=Ripening, 5=Shedding
    DeviceBuffer<float>    d_blade_culm_progress_; // [0..1] culm/spikelet extension progress
    DeviceBuffer<uint8_t>  d_blade_viable_seeds_;  // Remaining mature seeds on spike
    DeviceBuffer<uint32_t> d_shed_seed_count_;
    DeviceBuffer<float>    d_shed_seed_x_;
    DeviceBuffer<float>    d_shed_seed_z_;

    // Phase 20: Leaf Surface Energy Balance (radiative cooling, dew condensation, frost/rime deposition)
    DeviceBuffer<float>    d_blade_leaf_temp_c_;
    DeviceBuffer<float>    d_blade_dew_mm_;
    DeviceBuffer<float>    d_blade_frost_mm_;

    // Soil Chemistry Coupling: per-blade internal Phosphorus & Potassium nutrition status [0..1.2]
    DeviceBuffer<float>    d_blade_p_status_;
    DeviceBuffer<float>    d_blade_k_status_;
};

} // namespace grass
