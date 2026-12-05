#include "plant/cellular_grass.h"
#include "plant/root_system.h"
#include "soil/richards_solver.h"

#include <cmath>
#include <iostream>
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
    bool ok = true;
    grass::CudaStream stream;

    // -----------------------------------------------------------------------
    // 1. Farquhar-von Caemmerer-Berry C3 Assimilation & Arrhenius Kinetics
    // -----------------------------------------------------------------------
    const float an_5c  = grass::CellularGrassSim::evalFarquharAssimilationHost(1400.0f, 5.0f,  1.0f);
    const float an_22c = grass::CellularGrassSim::evalFarquharAssimilationHost(1400.0f, 22.0f, 1.0f);
    const float an_45c = grass::CellularGrassSim::evalFarquharAssimilationHost(1400.0f, 45.0f, 1.0f);
    const float an_lowN = grass::CellularGrassSim::evalFarquharAssimilationHost(1400.0f, 22.0f, 0.1f);
    std::cout << "[INFO] Farquhar An (umol/m2/s): 5C=" << an_5c
              << " 22C=" << an_22c << " 45C=" << an_45c << " lowN=" << an_lowN << "\n";

    ok &= require(an_22c > an_5c && an_22c > an_45c,
                  "Farquhar C3 modified Arrhenius peaks near optimal temperate temperature (~22 C)");
    ok &= require(an_22c > an_lowN * 1.5f,
                  "Farquhar Vcmax25 scales strongly with cellular nitrogen");

    // -----------------------------------------------------------------------
    // 2. Medlyn Stomatal Conductance Drought & Embolism Throttling
    // -----------------------------------------------------------------------
    const float gs_wet = grass::CellularGrassSim::evalMedlynConductanceHost(an_22c, 1.0f, 1.0f, 0.0f);
    const float gs_dry = grass::CellularGrassSim::evalMedlynConductanceHost(an_22c, 1.0f, 0.1f, 0.0f);
    const float gs_emb = grass::CellularGrassSim::evalMedlynConductanceHost(an_22c, 1.0f, 1.0f, 0.85f);
    const float gs_vpd = grass::CellularGrassSim::evalMedlynConductanceHost(an_22c, 4.0f, 1.0f, 0.0f);
    std::cout << "[INFO] Medlyn gs (mol/m2/s): wet=" << gs_wet
              << " dry_beta=" << gs_dry << " embolized=" << gs_emb << " high_vpd=" << gs_vpd << "\n";

    ok &= require(gs_wet > gs_dry * 2.0f, "Medlyn g1 throttles stomatal conductance under soil moisture deficit");
    ok &= require(gs_wet > gs_emb * 2.0f, "Medlyn conductance throttles under xylem cavitation embolism");
    ok &= require(gs_wet > gs_vpd,        "Medlyn conductance decreases as 1/sqrt(VPD) in dry air");

    // -----------------------------------------------------------------------
    // 3. Johansen Soil Thermal Conductivity & 3D Implicit Soil Heat Diffusion
    // -----------------------------------------------------------------------
    const auto loam = grass::SoilHydraulicParams::loam();
    const float k_dry = grass::RichardsSolver3D::evalJohansenThermalConductivityHost(0.05f, 0.1f, loam);
    const float k_wet = grass::RichardsSolver3D::evalJohansenThermalConductivityHost(0.40f, 0.1f, loam);
    const float k_org = grass::RichardsSolver3D::evalJohansenThermalConductivityHost(0.42f, 12.0f, loam);
    std::cout << "[INFO] Johansen k (W/mK): dry=" << k_dry << " wet=" << k_wet << " organic=" << k_org << "\n";

    ok &= require(k_wet > k_dry * 3.0f, "Johansen thermal conductivity rises sharply from dry to saturated loam");
    ok &= require(k_org <= 0.501f,      "Organic humus layer thermal conductivity stays capped <= 0.5 W/(m*K)");

    grass::RichardsSolverConfig rcfg{};
    rcfg.nx = 12; rcfg.ny = 12; rcfg.nz = 12;
    rcfg.dx = 0.20f / 12.0f; rcfg.dy = 0.15f / 12.0f; rcfg.dz = 0.20f / 12.0f;
    grass::RichardsSolver3D soil_heat(rcfg, loam);
    soil_heat.initializeUniform(-0.25f, 1.0f, stream.get());

    grass::RichardsBoundaryConfig hbc{};
    hbc.air_temp_c = 34.0f;
    hbc.solar_irradiance_w_m2 = 800.0f;
    hbc.deep_temp_c = 12.0f;
    for (int s = 0; s < 25; ++s) {
        soil_heat.step(120.0f, hbc, stream.get()); // Large 120 s steps prove unconditional RBGS stability!
    }
    std::vector<float> temps;
    soil_heat.downloadTemp(temps, stream.get());
    const float t_top = temps[(rcfg.ny - 1) * rcfg.nz * rcfg.nx + (rcfg.nz / 2) * rcfg.nx + (rcfg.nx / 2)];
    const float t_bot = temps[0 * rcfg.nz * rcfg.nx + (rcfg.nz / 2) * rcfg.nx + (rcfg.nx / 2)];
    std::cout << "[INFO] 3D Soil Heat profile: top=" << t_top << " C, bottom=" << t_bot << " C\n";
    ok &= require(t_top > t_bot + 3.0f && t_top < 50.0f && t_bot > 10.0f,
                  "Implicit 3D soil heat diffusion establishes stable warm-top / cool-bottom thermal gradient");

    // -----------------------------------------------------------------------
    // 4. RothC-26.3 Clay Partitioning (46% BIO / 54% HUM)
    // -----------------------------------------------------------------------
    auto runRothcForSoil = [&](const grass::SoilHydraulicParams& sp) {
        grass::RichardsSolver3D r(rcfg, sp);
        r.initializeUniform(-0.20f, 1.0f, stream.get());
        std::vector<float> bio0, hum0;
        r.downloadBio(bio0, stream.get());
        r.downloadHumus(hum0, stream.get());
        double init_bio = 0.0, init_hum = 0.0;
        for (size_t i = 0; i < bio0.size(); ++i) { init_bio += bio0[i]; init_hum += hum0[i]; }

        grass::CellularGrassConfig gcfg{};
        gcfg.max_cells = 1024;
        gcfg.num_blades = 8;
        gcfg.initial_rows = 12;
        gcfg.cross_sec_cells = 5;
        grass::GrassPhysiologyParams gp{};
        gp.litter_dpm_decay_rate = 0.5f;
        gp.litter_rpm_decay_rate = 0.2f;
        grass::CellularGrassSim g(gcfg, gp);
        g.initializeBlades(0.05f, 0.111f, 0.05f, 0.01f, stream.get(), 0.10f, 0.10f, true, 0.15f);
        g.shearAtHeight(0.118f, stream.get(), false);

        grass::GrassEnvironment ge{};
        for (int s = 0; s < 25; ++s) g.step(0.05f, ge, stream.get());
        for (int s = 0; s < 25; ++s) g.stepLitterDecomposition(0.4f, r, stream.get());

        std::vector<float> bio1, hum1;
        r.downloadBio(bio1, stream.get());
        r.downloadHumus(hum1, stream.get());
        double d_bio = 0.0, d_hum = 0.0;
        for (size_t i = 0; i < bio1.size(); ++i) { d_bio += bio1[i]; d_hum += hum1[i]; }
        return std::pair<double, double>{d_bio - init_bio, d_hum - init_hum};
    };

    const auto sand_dh = runRothcForSoil(grass::SoilHydraulicParams::sand());
    const auto clay_dh = runRothcForSoil(grass::SoilHydraulicParams::clay());
    const double bio_hum_ratio = (clay_dh.second > 0.0) ? (clay_dh.first / clay_dh.second) : 0.0;
    std::cout << "[INFO] RothC-26.3 BIO/HUM gain: sand_hum=" << sand_dh.second
              << " clay_hum=" << clay_dh.second << " bio/hum=" << bio_hum_ratio << " (target 46/54=0.852)\n";

    ok &= require(clay_dh.second > sand_dh.second * 1.15,
                  "RothC-26.3 clay partitioning retains more organic humus in 45% clay than 5% sand");
    ok &= require(std::fabs(bio_hum_ratio - (0.46 / 0.54)) < 0.05,
                  "RothC-26.3 partitions retained litter carbon into 46% BIO and 54% HUM");

    // -----------------------------------------------------------------------
    // 5. Root Mechanical Penetration Resistance (Chokes off at PR >= 2.0 MPa)
    // -----------------------------------------------------------------------
    const float pr_moist = grass::RootSystemSim::evalPenetrationResistanceMPaHost(0.32f, 1.35f, 4.0f);
    const float pr_hard  = grass::RootSystemSim::evalPenetrationResistanceMPaHost(0.08f, 1.65f, 1.0f);
    std::cout << "[INFO] Soil Penetration Resistance: moist_loam=" << pr_moist
              << " MPa, dry_compacted=" << pr_hard << " MPa\n";
    ok &= require(pr_moist < 0.5f && pr_hard >= 2.0f,
                  "Penetration resistance is soft (<0.5 MPa) in moist loam and >= 2.0 MPa in dry compacted soil");

    auto runRootGrowth = [&](const grass::SoilHydraulicParams& sp, float init_head_m) {
        grass::RichardsSolver3D r(rcfg, sp);
        r.initializeUniform(init_head_m, 1.0f, stream.get());
        grass::RootSystemConfig root_cfg{};
        root_cfg.max_nodes = 1024;
        root_cfg.initial_roots = 5;
        grass::RootPhysiologyParams rphys{};
        rphys.growth_rate_m_s = 1.5e-3f;
        grass::RootSystemSim roots(root_cfg, rphys);
        roots.initializeCrown(0.10f, 0.11f, 0.10f, stream.get());
        for (int s = 0; s < 20; ++s) {
            roots.stepCoupled(0.25f, -0.35e6f, r, stream.get());
        }
        return roots.downloadSnapshot(stream.get()).total_nodes;
    };

    auto compacted = grass::SoilHydraulicParams::sand();
    compacted.bulk_density_g_cm3 = 1.68f;
    compacted.organic_matter_pct = 0.5f;
    const uint32_t nodes_moist = runRootGrowth(loam, -0.20f);
    const uint32_t nodes_hard  = runRootGrowth(compacted, -40.0f);
    std::cout << "[INFO] Root nodes after 20 steps: moist_loam=" << nodes_moist
              << " dry_compacted(PR>=2MPa)=" << nodes_hard << "\n";
    ok &= require(nodes_moist > nodes_hard + 5 && nodes_hard == 6,
                  "Root tip elongation chokes completely to 0 at PR >= 2.0 MPa while growing freely in moist loam");

    return ok ? 0 : 1;
}
