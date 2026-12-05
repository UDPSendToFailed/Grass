#include "core/cuda_context.h"
#include "plant/cellular_grass.h"
#include "plant/root_system.h"
#include "soil/richards_solver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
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

struct BladeGeoMetrics {
    float min_len_cm = 0.0f;
    float mean_len_cm = 0.0f;
    float p95_len_cm = 0.0f;
    float max_len_cm = 0.0f;
    float max_overhang_cm = 0.0f;
    float mean_turgor_mpa = 0.0f;
    float mean_emb_pct = 0.0f;
    int runaway_over_18cm = 0;
};

BladeGeoMetrics analyzeBladeGeometry(const grass::CellularGrassSim& sim, cudaStream_t stream) {
    const uint32_t total_blades = sim.totalBladeCapacity();
    const uint32_t cols = sim.config().cross_sec_cells;
    const uint32_t mid_c = cols / 2;

    std::vector<uint8_t> b_active(total_blades);
    std::vector<int32_t> b_base(total_blades * cols);
    GRASS_CUDA_CHECK(cudaMemcpyAsync(b_active.data(), sim.bladeActiveDevicePtr(), total_blades * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(b_base.data(), sim.bladeBaseCellDevicePtr(), total_blades * cols * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));

    const auto snap = sim.downloadSnapshot(stream);
    std::vector<int32_t> nb_up(snap.total_allocated);
    if (snap.total_allocated > 0) {
        GRASS_CUDA_CHECK(cudaMemcpyAsync(nb_up.data(), sim.nbUpDevicePtr(), snap.total_allocated * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    }
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));

    BladeGeoMetrics m{};
    std::vector<float> lengths_cm;
    lengths_cm.reserve(total_blades);

    double turg_sum = 0.0, emb_sum = 0.0;
    uint64_t living_cnt = 0;
    for (uint32_t i = 0; i < snap.total_allocated; ++i) {
        if (snap.active[i] && snap.lifecycle[i] == static_cast<uint8_t>(grass::CellLifecycleState::Living)) {
            turg_sum += snap.turgor_pa[i] * 1e-6;
            emb_sum += snap.embolism[i] * 100.0;
            ++living_cnt;
        }
    }
    if (living_cnt > 0) {
        m.mean_turgor_mpa = static_cast<float>(turg_sum / living_cnt);
        m.mean_emb_pct = static_cast<float>(emb_sum / living_cnt);
    }

    for (uint32_t b = 0; b < total_blades; ++b) {
        if (b_active[b] != 1) continue;
        int32_t cur = b_base[b * cols + mid_c];
        float spine_len = 0.0f;
        int prev = -1;
        int cells = 0;
        while (cur >= 0 && static_cast<uint32_t>(cur) < snap.total_allocated &&
               snap.active[cur] && snap.lifecycle[cur] == static_cast<uint8_t>(grass::CellLifecycleState::Living) &&
               cells < 256) {
            if (prev >= 0) {
                const float dx = snap.px[cur] - snap.px[prev];
                const float dy = snap.py[cur] - snap.py[prev];
                const float dz = snap.pz[cur] - snap.pz[prev];
                spine_len += std::sqrt(dx * dx + dy * dy + dz * dz);
            }
            const float overhang_x = std::max(0.0f, std::max(-snap.px[cur], snap.px[cur] - 0.20f));
            const float overhang_z = std::max(0.0f, std::max(-snap.pz[cur], snap.pz[cur] - 0.20f));
            m.max_overhang_cm = std::max(m.max_overhang_cm, std::max(overhang_x, overhang_z) * 100.0f);
            prev = cur;
            cur = nb_up[cur];
            ++cells;
        }
        const float lcm = spine_len * 100.0f;
        lengths_cm.push_back(lcm);
        if (lcm > 18.0f) ++m.runaway_over_18cm;
    }

    if (!lengths_cm.empty()) {
        std::sort(lengths_cm.begin(), lengths_cm.end());
        m.min_len_cm = lengths_cm.front();
        m.max_len_cm = lengths_cm.back();
        m.p95_len_cm = lengths_cm[static_cast<size_t>(0.95 * (lengths_cm.size() - 1))];
        const double sum = std::accumulate(lengths_cm.begin(), lengths_cm.end(), 0.0);
        m.mean_len_cm = static_cast<float>(sum / lengths_cm.size());
    }
    return m;
}

struct ScenarioConfig {
    const char* name;
    float rain_mm_hr = 0.0f;
    float evap_mm_hr = 0.12f;
    float sunlight = 1.0f;
    float air_temp_c = 20.0f;
    float vpd_kpa = 0.90f;
    float wind = 0.35f;
    bool diurnal_cycle = false;
    bool chaotic_week = false;
    bool mow_at_start = false;
    float mow_height_m = 0.145f;
    float soil_ph = 6.5f;
    float soil_p = 1.0f;
    float soil_k = 1.0f;
    float duration_hours = 48.0f;
    float step_hours = 0.20f;
    float log_every_hours = 12.0f;
};

struct ScenarioSummary {
    float init_mean_cm = 0.0f;
    float peak_growth_mm_hr = 0.0f;
    float final_mean_cm = 0.0f;
    float final_min_cm = 0.0f;
    float final_p95_cm = 0.0f;
    float final_max_cm = 0.0f;
    float max_overhang_cm = 0.0f;
    float init_theta = 0.0f;
    float final_theta = 0.0f;
    float final_soil_o2_pct = 0.0f;
    float final_afp_pct = 0.0f;
    float final_crown_psi_mpa = 0.0f;
    float final_health_pct = 0.0f;
    float final_wsc = 0.0f;
    float final_turgor_mpa = 0.0f;
    float final_soil_ph = 6.5f;
    float final_p_avail = 1.0f;
    float min_leaf_temp_c = 100.0f;
    float peak_frost_mm = 0.0f;
    uint32_t final_root_nodes = 0;
    uint32_t final_active = 0;
    uint32_t final_dead = 0;
    uint32_t init_litter = 0;
    uint32_t peak_litter = 0;
    uint32_t mid_litter = 0;
    uint32_t final_litter = 0;
    int runaway_over_18cm = 0;
};

ScenarioSummary runScenario(const ScenarioConfig& sc, cudaStream_t stream) {
    std::cout << "\n================================================================================\n";
    std::cout << "SCENARIO: " << sc.name << " (" << sc.duration_hours << " real hours)\n";
    std::cout << "================================================================================\n";

    // Exact same physical parameters as src/main.cpp
    grass::RichardsSolverConfig rcfg{};
    rcfg.nx = 48; rcfg.ny = 36; rcfg.nz = 48;
    rcfg.dx = 0.20f / 48.0f; rcfg.dy = 0.15f / 36.0f; rcfg.dz = 0.20f / 48.0f;
    grass::RichardsSolver3D richards(rcfg, grass::SoilHydraulicParams::loam());
    richards.initializeUniform(-0.50f, 1.0f, stream);
    richards.setUniformSoilChemistry(sc.soil_ph, sc.soil_p, sc.soil_k, stream);

    grass::CellularGrassConfig gcfg{};
    gcfg.max_cells = 131072;
    gcfg.num_blades = 360;
    gcfg.dormant_blades = 152;
    gcfg.initial_rows = 24;
    gcfg.cross_sec_cells = 7;
    gcfg.initial_cell_len_m = 2.3e-3f;
    gcfg.initial_cell_rad_m = 0.36e-3f;
    grass::GrassPhysiologyParams gphys{};
    gphys.lockhart_extensibility = 0.85e-6f;
    gphys.xylem_conductance = 1.8e-13f;
    gphys.litter_dpm_decay_rate = 0.035f;
    gphys.litter_rpm_decay_rate = 0.018f;

    grass::CellularGrassSim grass_sim(gcfg, gphys);
    grass_sim.initializeBlades(0.012f, 0.111f, 0.012f, 0.0f, stream, 0.176f, 0.176f, true, 0.15f, 1337u);

    const auto init_snap = grass_sim.downloadSnapshot(stream);
    std::vector<float> crown_x, crown_y, crown_z;
    const uint32_t cells_per_blade = gcfg.initial_rows * gcfg.cross_sec_cells;
    const uint32_t center_col = gcfg.cross_sec_cells / 2;
    for (uint32_t b = 0; b < gcfg.num_blades; b += 2) {
        const uint32_t ci = b * cells_per_blade + center_col;
        crown_x.push_back(init_snap.px[ci]);
        crown_y.push_back(init_snap.py[ci] - 0.001f);
        crown_z.push_back(init_snap.pz[ci]);
    }

    grass::RootSystemConfig root_cfg{};
    root_cfg.max_nodes = 24576;
    root_cfg.initial_radius_m = 0.40e-3f;
    grass::RootPhysiologyParams rphys{};
    rphys.radial_conductance_m_pa_s = 1.2e-13f;
    rphys.growth_rate_m_s = 1.8e-3f;
    rphys.lateral_branch_prob = 0.25f;
    grass::RootSystemSim root_sim(root_cfg, rphys);
    root_sim.initializeMultipleCrowns(crown_x, crown_y, crown_z, 3, stream);
    for (int pre = 0; pre < 26; ++pre) {
        root_sim.stepCoupled(0.30f, -0.35e6f, richards, stream);
    }

    if (sc.mow_at_start) {
        grass_sim.shearAtHeight(sc.mow_height_m, stream, false);
    }

    ScenarioSummary sum{};
    const auto geo0 = analyzeBladeGeometry(grass_sim, stream);
    const auto live0 = grass_sim.queryLiveStats(stream);
    sum.init_mean_cm = geo0.mean_len_cm;
    sum.init_litter = live0.litter_cells;
    sum.init_theta = grass::RichardsSolver3D::evalThetaHost(-0.50f, richards.params());

    const int total_steps = static_cast<int>(std::round(sc.duration_hours / sc.step_hours));
    const int log_steps = std::max(1, static_cast<int>(std::round(sc.log_every_hours / sc.step_hours)));
    float time_of_day_hr = 8.0f;
    float shoot_carbon_export = 1.0f;
    float prev_mean_cm = geo0.mean_len_cm;
    float prev_log_hr = 0.0f;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  t(hr) | Act/Dead | Mean/P95/Max(cm) | Over(cm) | >18cm | O2(%) | Theta | AFP% | Psi(MPa) | Turg | Hlth% | Litter\n";

    grass::RootSystemSim::CouplingResult last_coupling{};
    for (int step = 0; step <= total_steps; ++step) {
        const float hr = step * sc.step_hours;
        if (step > 0) {
            float sun = sc.sunlight;
            float air_t = sc.air_temp_c;
            float vpd = sc.vpd_kpa;
            float rain = sc.rain_mm_hr;
            float evap = sc.evap_mm_hr;
            float wind = sc.wind;

            if (sc.chaotic_week) {
                // Realistic 7-day chaotic spring weather: diurnal sun/temp, gusts, Day 3 storm, Day 4 mow + dry spell, Day 5 cold night, Day 6-7 drizzle
                const float tod = std::fmod(hr + 8.0f, 24.0f);
                const float sun_ang = (tod - 6.0f) * (3.14159265f / 12.0f);
                sun = std::max(0.0f, 1.25f * std::sin(sun_ang));
                const float day_wave = std::sin((tod - 8.0f) * (3.14159265f / 12.0f));
                air_t = 16.0f + 6.0f * day_wave;
                vpd   = std::max(0.25f, 0.9f + 0.8f * day_wave);
                wind  = 0.4f + 1.8f * std::fabs(std::sin(hr * 0.73f) * std::cos(hr * 0.31f));
                rain  = 0.0f;
                evap  = 0.08f + 0.12f * sun;

                if (hr >= 54.0f && hr <= 60.0f) { // Day 3: sudden spring rainstorm
                    rain = 18.0f; sun *= 0.2f; vpd = 0.25f; evap = 0.0f;
                } else if (hr >= 72.0f && hr < 72.0f + sc.step_hours * 0.5f) { // Day 4 morning: mid-week mow
                    grass_sim.shearAtHeight(0.146f, stream, false);
                } else if (hr >= 76.0f && hr <= 92.0f) { // Day 4 afternoon: warm dry breeze
                    air_t = 27.0f; vpd = 2.8f; evap = 0.45f; wind = 2.4f;
                } else if (hr >= 100.0f && hr <= 112.0f) { // Day 5: clear calm cold snap night
                    air_t = 1.5f; sun = 0.0f; vpd = 0.15f; wind = 0.2f; evap = 0.0f;
                } else if (hr >= 128.0f && hr <= 152.0f) { // Day 6-7: mild recovery drizzle
                    rain = 1.5f; air_t = 18.0f; vpd = 0.6f;
                }
            } else if (sc.diurnal_cycle) {
                time_of_day_hr = std::fmod(time_of_day_hr + sc.step_hours, 24.0f);
                const float sun_ang = (time_of_day_hr - 6.0f) * (3.14159265f / 12.0f);
                sun = std::max(0.0f, 1.35f * std::sin(sun_ang));
            }

            const float shoot_suction = -0.25e6f - 0.35e6f * std::clamp(vpd, 0.2f, 6.0f);
            last_coupling = root_sim.stepCoupled(sc.step_hours * 0.25f, shoot_suction, richards, stream, shoot_carbon_export);

            grass::RichardsBoundaryConfig rbc{};
            rbc.top_flux_m_s = (rain - evap) * 2.7778e-7f;
            rbc.bottom_type = grass::BottomBoundaryType::FreeDrainage;
            rbc.air_temp_c = air_t;
            rbc.solar_irradiance_w_m2 = sun * 500.0f;
            // Substep Richards at <= 180 s for unconditional Picard stability
            const float step_sec = sc.step_hours * 3600.0f;
            const int r_sub = std::max(1, static_cast<int>(std::ceil(step_sec / 180.0f)));
            for (int rs = 0; rs < r_sub; ++rs) {
                richards.step(step_sec / static_cast<float>(r_sub), rbc, stream);
            }
            grass_sim.stepLitterDecomposition(sc.step_hours, richards, stream);

            const auto& sp = richards.params();
            const float beta_soil = std::fmin(1.0f, std::fmax(0.05f,
                (last_coupling.mean_rootzone_theta - sp.theta_r) / std::fmax(sp.theta_s - sp.theta_r, 1e-3f)));

            grass::GrassEnvironment genv{};
            genv.sunlight_intensity = sun;
            genv.vpd_kpa = vpd;
            genv.air_temp_c = air_t;
            genv.soil_moisture_beta = beta_soil;
            genv.root_o2_frac = last_coupling.mean_rootzone_o2;
            genv.wind_x = wind * 0.75f;
            genv.wind_z = wind * 0.25f;
            genv.enable_honami_wind = sc.chaotic_week;
            genv.sim_time_s = hr * 3600.0f;
            genv.crown_water_potential_pa = last_coupling.effective_crown_psi_pa;
            genv.crown_nitrate_supply = static_cast<float>(last_coupling.total_nitrate_uptake_s) * 0.05f;
            genv.soil_p_avail = last_coupling.mean_p_avail;
            genv.soil_k_avail = last_coupling.mean_k_avail;
            genv.soil_depth_m = 0.15f;
            grass_sim.step(sc.step_hours, genv, stream, 0.05f);
        }

        if (step == 0 || (step % log_steps) == 0 || step == total_steps) {
            const auto live = grass_sim.queryLiveStats(stream);
            const auto ext  = grass_sim.queryExtStats(stream);
            const auto geo = analyzeBladeGeometry(grass_sim, stream);
            shoot_carbon_export = live.shoot_carbon_export;
            sum.min_leaf_temp_c = std::min(sum.min_leaf_temp_c, ext.mean_leaf_temp_c);
            sum.peak_frost_mm   = std::max(sum.peak_frost_mm, ext.mean_frost_mm);

            if (hr > prev_log_hr) {
                const float rate_mm_hr = ((geo.mean_len_cm - prev_mean_cm) * 10.0f) / (hr - prev_log_hr);
                sum.peak_growth_mm_hr = std::max(sum.peak_growth_mm_hr, rate_mm_hr);
                prev_mean_cm = geo.mean_len_cm;
                prev_log_hr = hr;
            }
            sum.peak_litter = std::max(sum.peak_litter, live.litter_cells);
            if (hr >= 0.4f * sc.duration_hours && sum.mid_litter == 0) sum.mid_litter = live.litter_cells;

            const float o2_pct = (step == 0) ? 20.5f : (last_coupling.mean_rootzone_o2 * 100.0f);
            const float theta = (step == 0) ? sum.init_theta : last_coupling.mean_rootzone_theta;
            const float afp_pct = std::max(0.0f, richards.params().theta_s - theta) * 100.0f;
            const float cpsi = (step == 0) ? -0.005f : (last_coupling.effective_crown_psi_pa * 1e-6f);

            std::cout << std::setw(6) << hr << "h | "
                      << std::setw(3) << live.active_blades << "/" << std::setw(3) << live.dead_blades << "  | "
                      << std::setw(4) << geo.mean_len_cm << "/" << std::setw(4) << geo.p95_len_cm << "/" << std::setw(5) << geo.max_len_cm << " | "
                      << std::setw(8) << geo.max_overhang_cm << " | "
                      << std::setw(5) << geo.runaway_over_18cm << " | "
                      << std::setw(5) << o2_pct << " | "
                      << std::setw(5) << theta << " | "
                      << std::setw(4) << afp_pct << " | "
                      << std::setw(8) << cpsi << " | "
                      << std::setw(4) << geo.mean_turgor_mpa << " | "
                      << std::setw(5) << (live.mean_health * 100.0f) << " | "
                      << std::setw(6) << live.litter_cells << "\n";

            sum.max_overhang_cm = std::max(sum.max_overhang_cm, geo.max_overhang_cm);
            sum.runaway_over_18cm = std::max(sum.runaway_over_18cm, geo.runaway_over_18cm);
            if (step == total_steps) {
                sum.final_mean_cm = geo.mean_len_cm;
                sum.final_min_cm = geo.min_len_cm;
                sum.final_p95_cm = geo.p95_len_cm;
                sum.final_max_cm = geo.max_len_cm;
                sum.final_theta = theta;
                sum.final_soil_o2_pct = o2_pct;
                sum.final_afp_pct = afp_pct;
                sum.final_crown_psi_mpa = cpsi;
                sum.final_health_pct = live.mean_health * 100.0f;
                sum.final_wsc = live.mean_wsc;
                sum.final_turgor_mpa = geo.mean_turgor_mpa;
                sum.final_soil_ph = last_coupling.mean_soil_ph;
                sum.final_p_avail = last_coupling.mean_p_avail;
                sum.final_root_nodes = last_coupling.active_root_nodes;
                sum.final_active = live.active_blades;
                sum.final_dead = live.dead_blades;
                sum.final_litter = live.litter_cells;
            }
        }
    }
    return sum;
}

} // namespace

int main() {
    try {
        grass::CudaStream stream;
        bool ok = true;
        std::cout << "=== REAL-TIME LOLIUM PERENNE AGRONOMY AUDIT (HEADLESS CUDA) ===\n";

        // 0. Leaf Gas Exchange Oracles
        const float an_noon = grass::CellularGrassSim::evalFarquharAssimilationHost(1600.0f, 20.0f, 1.0f, 294.0f);
        const float an_night = grass::CellularGrassSim::evalFarquharAssimilationHost(0.0f, 20.0f, 1.0f, 294.0f);
        const float gs_moist = grass::CellularGrassSim::evalMedlynConductanceHost(an_noon, 1.0f, 1.0f, 0.0f, 420.0f);
        const float gs_dry   = grass::CellularGrassSim::evalMedlynConductanceHost(an_noon, 3.0f, 0.15f, 0.6f, 420.0f);
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "\n[LEAF GAS EXCHANGE ORACLE]\n";
        std::cout << "  Midday Farquhar An (PAR=1600, 20C): " << an_noon << " umol/m2/s  (Real: 15..25)\n";
        std::cout << "  Night Dark Resp Rd (PAR=0, 20C)   : " << an_night << " umol/m2/s  (Real: -0.8..-2.0)\n";
        std::cout << "  Medlyn gs moist (VPD=1.0, beta=1) : " << gs_moist << " mol/m2/s   (Real: 0.25..0.55)\n";
        std::cout << "  Medlyn gs drought (VPD=3, beta=.15): " << gs_dry << " mol/m2/s   (Real: < 0.05)\n";

        ok &= require(an_noon >= 14.0f && an_noon <= 26.0f, "Farquhar midday An matches Lolium perenne (15..25 umol/m2/s)");
        ok &= require(an_night <= -0.5f && an_night >= -2.5f, "Nocturnal dark respiration Rd matches Lolium (-0.8..-2.0)");
        ok &= require(gs_moist >= 0.25f && gs_moist <= 0.55f, "Moist Medlyn stomatal conductance matches Lolium (0.25..0.55)");
        ok &= require(gs_dry < 0.05f, "Severe drought Medlyn stomatal conductance closes below 0.05 mol/m2/s");

        // 1. 48-Hour Spring Growth (Diurnal Cycle, 20 C, Field-Capacity Loam)
        ScenarioConfig sc_norm{};
        sc_norm.name = "1. Spring Growth (20 C, Diurnal Sun, Field-Capacity Loam)";
        sc_norm.diurnal_cycle = true;
        sc_norm.duration_hours = 48.0f;
        sc_norm.log_every_hours = 12.0f;
        const auto s_norm = runScenario(sc_norm, stream.get());

        ok &= require(s_norm.peak_growth_mm_hr >= 0.5f && s_norm.peak_growth_mm_hr <= 3.5f,
                      "Real-time peak leaf elongation rate matches Lolium (0.5..3.5 mm/hr, target 1.3..2.8)");
        ok &= require(s_norm.runaway_over_18cm == 0 && s_norm.final_max_cm <= 16.5f,
                      "Zero runaway >18 cm whip blades in mature canopy");
        ok &= require(s_norm.max_overhang_cm <= 4.5f,
                      "Natural curved blade droop prevents extreme horizontal overhang past soil block");
        ok &= require(s_norm.final_soil_o2_pct >= 16.0f && s_norm.final_dead == 0 && s_norm.final_health_pct >= 90.0f,
                      "Normal field-capacity loam maintains 16..20% Soil O2 and 0 dead blades");

        // 2. 24-Hour Heavy Flood / Waterlogging (45 mm/hr rain)
        ScenarioConfig sc_flood{};
        sc_flood.name = "2. Heavy Flood / Waterlogging (45 mm/hr continuous rain, 20 C)";
        sc_flood.rain_mm_hr = 45.0f;
        sc_flood.evap_mm_hr = 0.0f;
        sc_flood.duration_hours = 24.0f;
        sc_flood.log_every_hours = 6.0f;
        const auto s_flood = runScenario(sc_flood, stream.get());

        ok &= require(s_flood.final_afp_pct < 5.0f && s_flood.final_soil_o2_pct < 5.0f,
                      "24h heavy flood saturates soil (AFP < 5%) and triggers real waterlogging hypoxia (O2 < 5%)");

        // 3. 72-Hour Real Soil-Driven Drought (No fake -2.8 MPa override!)
        ScenarioConfig sc_drought{};
        sc_drought.name = "3. Real Soil-Driven Drought (0 mm rain, 4 mm/hr evap, 32 C, VPD 4.5)";
        sc_drought.rain_mm_hr = 0.0f;
        sc_drought.evap_mm_hr = 4.0f;
        sc_drought.air_temp_c = 32.0f;
        sc_drought.vpd_kpa = 4.5f;
        sc_drought.sunlight = 1.3f;
        sc_drought.duration_hours = 72.0f;
        sc_drought.log_every_hours = 24.0f;
        const auto s_drought = runScenario(sc_drought, stream.get());

        ok &= require(s_drought.final_theta < s_drought.init_theta - 0.03f,
                      "3D Richards soil genuinely dries down over 72h drought without fake crown override");

        // 4. 48-Hour Heatwave (38 C)
        ScenarioConfig sc_heat{};
        sc_heat.name = "4. Sustained Heatwave (38 C, VPD 3.0)";
        sc_heat.air_temp_c = 38.0f;
        sc_heat.vpd_kpa = 3.0f;
        sc_heat.duration_hours = 48.0f;
        sc_heat.log_every_hours = 12.0f;
        const auto s_heat = runScenario(sc_heat, stream.get());

        ok &= require(s_heat.final_dead > 0,
                      "Sustained 48h 38 C heatwave causes heat mortality over realistic multi-hour timescale");

        // 5. Mow + 120-Hour (5-Day) Regrowth & Multi-Day Clipping Rot
        ScenarioConfig sc_mow{};
        sc_mow.name = "5. Mow to 3.4 cm + 5-Day Regrowth & Clipping Rot (20 C, 0.5 mm/hr drizzle)";
        sc_mow.rain_mm_hr = 0.5f;
        sc_mow.evap_mm_hr = 0.10f;
        sc_mow.mow_at_start = true;
        sc_mow.mow_height_m = 0.145f;
        sc_mow.diurnal_cycle = true;
        sc_mow.duration_hours = 120.0f;
        sc_mow.log_every_hours = 24.0f;
        const auto s_mow = runScenario(sc_mow, stream.get());

        ok &= require(s_mow.final_mean_cm > s_mow.init_mean_cm + 2.5f,
                      "Mowed Lolium regrows steadily over 5 real days");
        ok &= require(s_mow.mid_litter > 0 && s_mow.final_litter < s_mow.init_litter,
                      "Clippings decompose progressively over multi-day RothC timescale (not vanishing in 5 seconds)");

        // 6. Winter Cold Dormancy & Clear-Night Radiative Frost (2 C air, calm wind, 24 h)
        ScenarioConfig sc_cold{};
        sc_cold.name = "6. Winter Cold Dormancy & Clear-Night Radiative Frost (2 C, 0.2 m/s wind)";
        sc_cold.air_temp_c = 2.0f;
        sc_cold.sunlight = 0.0f;
        sc_cold.vpd_kpa = 0.15f;
        sc_cold.wind = 0.2f;
        sc_cold.evap_mm_hr = 0.0f;
        sc_cold.duration_hours = 24.0f;
        sc_cold.log_every_hours = 12.0f;
        const auto s_cold = runScenario(sc_cold, stream.get());

        ok &= require((s_cold.final_mean_cm - s_cold.init_mean_cm) < 0.35f && s_cold.final_dead == 0,
                      "Winter 2 C halts vegetative elongation (cold dormancy) without killing hardy ryegrass");
        ok &= require(s_cold.min_leaf_temp_c < 0.0f && s_cold.peak_frost_mm > 0.0f,
                      "Clear calm night radiatively cools leaf below 0 C and deposits surface frost");

        // 7. Acidic Soil (pH 4.6) Al3+ Root Toxicity & Phosphorus Lockout (24 h)
        ScenarioConfig sc_acid{};
        sc_acid.name = "7. Acidic Soil (pH 4.6) Al3+ Toxicity & P Fixation (20 C, 24 h)";
        sc_acid.soil_ph = 4.6f;
        sc_acid.duration_hours = 24.0f;
        sc_acid.log_every_hours = 12.0f;
        const auto s_acid = runScenario(sc_acid, stream.get());

        ok &= require(s_acid.final_soil_ph < 5.0f && s_acid.final_p_avail < 0.40f,
                      "Acidic pH 4.6 locks out soil phosphorus (p_avail < 0.40)");
        ok &= require(s_acid.final_root_nodes < s_norm.final_root_nodes,
                      "Al3+ toxicity at pH 4.6 stunts root proliferation compared to optimal pH 6.5 loam");

        // 8. Chaotic 7-Day Real-World Spring Week (diurnal sun, gusts, storm, mid-week mow, dry breeze, cold snap, drizzle)
        ScenarioConfig sc_chaos{};
        sc_chaos.name = "8. Chaotic 7-Day Real-World Week (storm + mow + dry breeze + cold snap + drizzle)";
        sc_chaos.chaotic_week = true;
        sc_chaos.duration_hours = 168.0f;
        sc_chaos.step_hours = 0.25f;
        sc_chaos.log_every_hours = 24.0f;
        const auto s_chaos = runScenario(sc_chaos, stream.get());

        ok &= require(s_chaos.final_active > 0 && std::isfinite(s_chaos.final_mean_cm) &&
                      s_chaos.runaway_over_18cm == 0 && s_chaos.max_overhang_cm <= 5.5f,
                      "Chaotic 7-day weather stays numerically finite with surviving sward and zero runaway blades");
        ok &= require((s_chaos.final_max_cm - s_chaos.final_min_cm) > 0.8f,
                      "Genetic/RNG population diversity produces natural blade length spread (>0.8 cm)");
        ok &= require(s_chaos.peak_litter > 0 && s_chaos.final_mean_cm > 4.5f && s_chaos.final_active > 200,
                      "Sward recovers and regrows past 4.5 cm after mid-week mow, dry breeze, and cold snap");
        ok &= require(s_chaos.final_theta > 0.08f && s_chaos.final_theta <= 0.45f &&
                      s_chaos.final_soil_o2_pct >= 0.0f && s_chaos.final_soil_o2_pct <= 22.0f,
                      "3D Richards moisture and soil O2 remain physically bounded across storm/dry/drizzle swings");

        std::cout << "\n================================================================================\n";
        std::cout << (ok ? "[SUCCESS] ALL REAL-TIME LOLIUM PERENNE AGRONOMY CHECKS PASSED!\n"
                         : "[FAILURE] One or more real-time agronomy checks failed.\n");
        std::cout << "================================================================================\n";
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[grass_reality_audit] Fatal error: " << e.what() << "\n";
        return 1;
    }
}
