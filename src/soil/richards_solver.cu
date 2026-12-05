#include "soil/richards_solver.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace grass {

// ---------------------------------------------------------------------------
// Soil Presets (Carsel & Parrish 1988 USDA van Genuchten-Mualem parameters)
// ---------------------------------------------------------------------------
SoilHydraulicParams SoilHydraulicParams::loam() {
    SoilHydraulicParams p{};
    p.theta_r = 0.078f;
    p.theta_s = 0.430f;
    p.alpha   = 3.6f;
    p.n       = 1.56f;
    p.k_sat   = 2.89e-6f; // 1.04 cm/hr
    p.clay_percent       = 20.0f;
    p.bulk_density_g_cm3 = 1.35f;
    p.organic_matter_pct = 4.0f;
    p.k_dry_thermal      = 0.25f;
    p.k_sat_thermal      = 1.65f;
    p.soil_type_id       = 0;
    return p;
}

SoilHydraulicParams SoilHydraulicParams::sand() {
    SoilHydraulicParams p{};
    p.theta_r = 0.045f;
    p.theta_s = 0.430f;
    p.alpha   = 14.5f;
    p.n       = 2.68f;
    p.k_sat   = 8.25e-5f; // 29.7 cm/hr
    p.clay_percent       = 5.0f;
    p.bulk_density_g_cm3 = 1.50f;
    p.organic_matter_pct = 1.5f;
    p.k_dry_thermal      = 0.30f;
    p.k_sat_thermal      = 2.20f;
    p.soil_type_id       = 1;
    return p;
}

SoilHydraulicParams SoilHydraulicParams::clay() {
    SoilHydraulicParams p{};
    p.theta_r = 0.068f;
    p.theta_s = 0.380f;
    p.alpha   = 0.8f;
    p.n       = 1.09f;
    p.k_sat   = 5.56e-7f; // 0.20 cm/hr
    p.clay_percent       = 45.0f;
    p.bulk_density_g_cm3 = 1.25f;
    p.organic_matter_pct = 3.5f;
    p.k_dry_thermal      = 0.20f;
    p.k_sat_thermal      = 1.35f;
    p.soil_type_id       = 2;
    return p;
}

// ---------------------------------------------------------------------------
// Shared Host/Device van Genuchten-Mualem Constitutive Relations
// ---------------------------------------------------------------------------
namespace {

__host__ __device__ __forceinline__ size_t voxelIndex(
    uint32_t x, uint32_t y, uint32_t z, uint32_t nx, uint32_t nz) {
    return (static_cast<size_t>(y) * nz + z) * nx + x;
}

__host__ __device__ __forceinline__ void evalVanGenuchten(
    float h,
    const SoilHydraulicParams& p,
    float& out_theta,
    float& out_cap,
    float& out_k) {

    const float h_clamped = fminf(fmaxf(h, p.h_min), p.h_max);
    if (h_clamped >= 0.0f) {
        out_theta = p.theta_s + p.s_s * h_clamped;
        out_cap   = p.s_s;
        out_k     = p.k_sat;
        return;
    }

    const float m = 1.0f - (1.0f / p.n);
    const float ah = p.alpha * (-h_clamped);
    const float ah_n_minus_1 = powf(ah, p.n - 1.0f);
    const float ah_n = ah_n_minus_1 * ah;
    const float denom = 1.0f + ah_n;
    const float se = powf(denom, -m);
    const float se_clamped = fminf(fmaxf(se, 1.0e-7f), 1.0f);

    const float dtheta = p.theta_s - p.theta_r;
    out_theta = p.theta_r + dtheta * se_clamped;

    // Specific moisture capacity C(h) = d(theta)/d(h) >= s_s for numerical positivity
    const float cap = dtheta * p.alpha * m * p.n * ah_n_minus_1 * powf(denom, -m - 1.0f);
    out_cap = fmaxf(cap, p.s_s);

    // Mualem relative hydraulic conductivity
    const float se_inv_m = powf(se_clamped, 1.0f / m);
    const float inner = fmaxf(0.0f, 1.0f - se_inv_m);
    const float term = 1.0f - powf(inner, m);
    const float kr = sqrtf(se_clamped) * term * term;
    out_k = fmaxf(p.k_sat * kr, p.k_sat * 1.0e-10f);
}

// Johansen (1975) soil thermal conductivity (W/(m*K)):
// k = (k_sat - k_dry) * K_e(S_r) + k_dry, with K_e = log10(S_r) + 1.0 for fine soils (S_r > 0.1).
// Organic humus-rich layers are capped at <= 0.5 W/(m*K) even at saturation.
__host__ __device__ __forceinline__ float evalJohansenThermalConductivity(
    float theta, float humus_kg_m3, const SoilHydraulicParams& p) {
    const float sr = fminf(fmaxf(theta / fmaxf(p.theta_s, 1.0e-3f), 0.0f), 1.0f);
    float ke = 0.0f;
    if (sr > 0.1f) {
        ke = fminf(1.0f, fmaxf(0.0f, log10f(sr) + 1.0f));
    } else {
        // Smooth linear ramp to 0 below S_r = 0.1
        ke = 0.0f;
    }
    const float k_mineral = (p.k_sat_thermal - p.k_dry_thermal) * ke + p.k_dry_thermal;
    // Organic humus insulation: as humus_kg_m3 rises toward 10+ kg/m^3 (peat/humus layer),
    // blend thermal conductivity toward organic cap <= 0.5 W/(m*K).
    const float org_blend = fminf(1.0f, fmaxf(0.0f, (humus_kg_m3 - 1.0f) * 0.15f));
    const float k_organic = fminf(0.50f, 0.06f + 0.44f * sr);
    return k_mineral * (1.0f - org_blend) + k_organic * org_blend;
}

// ---------------------------------------------------------------------------
// CUDA Kernels (sm_89, __launch_bounds__(256), coalesced along X)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
initUniformKernel(float* __restrict__ h_arr,
                  float* __restrict__ theta_arr,
                  float* __restrict__ k_arr,
                  float* __restrict__ c_arr,
                  float* __restrict__ nitrate_arr,
                  float* __restrict__ temp_arr,
                  float* __restrict__ bio_arr,
                  float* __restrict__ hum_arr,
                  float* __restrict__ o2_arr,
                  float h0,
                  float c0,
                  float temp0,
                  SoilHydraulicParams params,
                  size_t total) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    float theta = 0.0f, cap = 0.0f, k = 0.0f;
    evalVanGenuchten(h0, params, theta, cap, k);
    h_arr[idx] = h0;
    theta_arr[idx] = theta;
    k_arr[idx] = k;
    c_arr[idx] = cap;
    nitrate_arr[idx] = c0;
    temp_arr[idx] = temp0;
    bio_arr[idx] = 0.02f; // Baseline microbial biomass C
    hum_arr[idx] = 0.10f; // Baseline humified organic C
    o2_arr[idx]  = 0.20f; // Well-aerated initial soil O2 (20%)
}

__global__ void __launch_bounds__(256)
updateConstitutiveKernel(const float* __restrict__ h_arr,
                         float* __restrict__ theta_arr,
                         float* __restrict__ cap_arr,
                         float* __restrict__ k_arr,
                         SoilHydraulicParams params,
                         size_t total) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    float theta = 0.0f, cap = 0.0f, k = 0.0f;
    evalVanGenuchten(h_arr[idx], params, theta, cap, k);
    theta_arr[idx] = theta;
    cap_arr[idx] = cap;
    k_arr[idx] = k;
}

// Phase 10: Fredlund & Morgenstern extended Mohr-Coulomb unsaturated shear strength (kPa)
// coupled with Wu-Waldron Lolium perenne Root Area Ratio (RAR) turf reinforcement.
// tau = c' + sigma_net * tan(phi') + c_suction(psi_m) + c_root(RAR)
__host__ __device__ __forceinline__ float evalFredlundShearStrengthKPa(
    float matric_suction_kpa, float normal_stress_kpa, float rar_frac, const SoilHydraulicParams& p) {
    const float c_eff = (p.soil_type_id == 1) ? 0.5f : ((p.soil_type_id == 2) ? 5.0f : 2.2f);
    const float tan_phi = (p.soil_type_id == 1) ? 0.65f : ((p.soil_type_id == 2) ? 0.45f : 0.577f);
    const float psi = fmaxf(0.0f, matric_suction_kpa);

    // Suction hardening: 0 at saturation (mud slumps), peaks across 40..600 kPa (damp clumps), plateaus/crumbles >600 kPa
    float c_suction = 0.0f;
    if (psi > 0.0f) {
        const float rise = psi * 0.32f / (1.0f + psi / 140.0f); // Smooth tan(phi^b) rise toward 40..600 kPa peak
        const float brittle_drop = (psi > 600.0f) ? fmaxf(0.45f, 1.0f - (psi - 600.0f) / 1800.0f) : 1.0f;
        c_suction = rise * brittle_drop;
    }

    // Wu-Waldron root reinforcement: 0.06% Lolium RAR (0.0006) boosts bare soil strength ~+154%
    const float rar_clamped = fminf(fmaxf(rar_frac, 0.0f), 0.05f);
    const float c_root = 1.2f * 7920.0f * rar_clamped; // 1.2 * T_r(7.92 MPa) * RAR

    return c_eff + fmaxf(0.0f, normal_stress_kpa) * tan_phi + c_suction + c_root;
}

__global__ void __launch_bounds__(256)
initSurface2DKernel(float* __restrict__ surface_y,
                    float* __restrict__ compaction,
                    float* __restrict__ root_rar,
                    float* __restrict__ pond_depth,
                    uint32_t nx, uint32_t nz,
                    float dx, float dz, float depth_m) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * nz) return;
    const uint32_t ix = idx % nx;
    const uint32_t iz = idx / nx;
    const float x = (static_cast<float>(ix) + 0.5f) * dx;
    const float z = (static_cast<float>(iz) + 0.5f) * dz;
    surface_y[idx] = soilTopElevation(x, z, depth_m);
    compaction[idx] = 0.0f;
    root_rar[idx] = 0.0f;
    pond_depth[idx] = 0.0f;
}

__global__ void __launch_bounds__(256)
applyDigImpulseKernel(float* __restrict__ surface_y,
                      float* __restrict__ compaction,
                      const float* __restrict__ h_arr,
                      const float* __restrict__ root_rar,
                      uint32_t nx, uint32_t ny, uint32_t nz,
                      float dx, float dz,
                      float cx, float cz, float radius, float depth_m,
                      SoilHydraulicParams params) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * nz) return;
    const uint32_t ix = idx % nx;
    const uint32_t iz = idx / nx;
    const float x = (static_cast<float>(ix) + 0.5f) * dx;
    const float z = (static_cast<float>(iz) + 0.5f) * dz;
    const float r = sqrtf((x - cx) * (x - cx) + (z - cz) * (z - cz));
    if (r >= radius * 1.85f) return;

    const size_t top_vidx = voxelIndex(ix, ny - 1, iz, nx, nz);
    const float psi_kpa = fmaxf(0.0f, -h_arr[top_vidx] * 9.81f);
    const float tau_kpa = evalFredlundShearStrengthKPa(psi_kpa, 2.0f + compaction[idx] * 12.0f, root_rar[idx], params);
    const float resist = fminf(2.2f, fmaxf(0.65f, tau_kpa / 12.0f));

    if (r < radius) {
        // Smooth rounded Gaussian/cubic scoop (natural garden dirt basin, no jagged vertical cliffs!)
        const float u = 1.0f - (r / radius) * (r / radius);
        const float cut = (depth_m / resist) * u * u * u;
        surface_y[idx] = fmaxf(0.035f, surface_y[idx] - cut);
        compaction[idx] = fmaxf(0.0f, compaction[idx] - 0.15f * u);
    } else {
        const float t = (r - radius) / (0.85f * radius);
        const float rim_w = sinf(t * 3.14159265f);
        const float pile = (depth_m / resist) * 0.28f * rim_w * rim_w;
        surface_y[idx] = fminf(0.142f, surface_y[idx] + pile);
    }
}

__global__ void __launch_bounds__(256)
applyStompImpulseKernel(float* __restrict__ surface_y,
                        float* __restrict__ compaction,
                        uint32_t nx, uint32_t nz,
                        float dx, float dz, float depth_m,
                        float cx, float cz, float radius, float force_n) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * nz) return;
    const uint32_t ix = idx % nx;
    const uint32_t iz = idx / nx;
    const float x = (static_cast<float>(ix) + 0.5f) * dx;
    const float z = (static_cast<float>(iz) + 0.5f) * dz;
    const float r = sqrtf((x - cx) * (x - cx) + (z - cz) * (z - cz));
    if (r >= radius) return;

    const float w = 1.0f - (r / radius) * (r / radius);
    const float stress_scale = fminf(2.0f, fmaxf(0.2f, force_n / 400.0f));
    // Non-digging Trample / Compact: cap shallow footprint depression to <= 6 mm below original ground,
    // and never drag an already-dug deeper crater back upward!
    const float cur_y = surface_y[idx];
    const float min_footprint_y = fminf(cur_y, soilTopElevation(x, z, depth_m) - 0.006f);
    surface_y[idx] = fmaxf(min_footprint_y, cur_y - 0.0025f * stress_scale * w);
    compaction[idx] = fminf(0.55f, compaction[idx] + 0.35f * stress_scale * w); // Raises rho_b up to ~1.90 g/cm^3 -> PR > 2 MPa
}

__global__ void __launch_bounds__(256)
applyWaterPourKernel(float* __restrict__ pond_depth,
                     uint32_t nx, uint32_t nz,
                     float dx, float dz,
                     float cx, float cz, float radius, float depth_add_m) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * nz) return;
    const uint32_t ix = idx % nx;
    const uint32_t iz = idx / nx;
    const float x = (static_cast<float>(ix) + 0.5f) * dx;
    const float z = (static_cast<float>(iz) + 0.5f) * dz;
    const float r = sqrtf((x - cx) * (x - cx) + (z - cz) * (z - cz));
    if (r >= radius) return;

    const float w = 1.0f - (r / radius) * (r / radius);
    pond_depth[idx] = fminf(0.045f, pond_depth[idx] + depth_add_m * w);
}

// Fast real-time 2D shallow-water diffusion-wave runoff kernel (independent of biological time-scale!)
__global__ void __launch_bounds__(256)
stepSurfaceWaterFlowKernel(const float* __restrict__ surface_y,
                           const float* __restrict__ pond_in,
                           float* __restrict__ pond_out,
                           uint32_t nx, uint32_t nz,
                           float flow_rate,
                           float evap_loss_m) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * nz) return;
    const uint32_t ix = idx % nx;
    const uint32_t iz = idx / nx;

    const float yc = surface_y[idx];
    const float pc = pond_in[idx];
    const float Hc = yc + pc;
    float d_pond = 0.0f;

    auto flowNb = [&](uint32_t nidx) {
        const float pn = pond_in[nidx];
        const float Hn = surface_y[nidx] + pn;
        const float dH = Hn - Hc;
        if (dH > 0.0f && pn > 1e-5f) {
            d_pond += fminf(pn * 0.245f, dH * flow_rate);
        } else if (dH < 0.0f && pc > 1e-5f) {
            d_pond -= fminf(pc * 0.245f, (-dH) * flow_rate);
        }
    };
    if (ix > 0)      flowNb(idx - 1);
    if (ix + 1 < nx) flowNb(idx + 1);
    if (iz > 0)      flowNb(idx - nx);
    if (iz + 1 < nz) flowNb(idx + nx);

    pond_out[idx] = fminf(0.05f, fmaxf(0.0f, pc + d_pond - evap_loss_m));
}

// 2D Diffusion-Wave surface water pooling along grad(surface_y + pond_depth) + moisture-dependent mud slump!
__global__ void __launch_bounds__(256)
stepSurfacePondingAndSlumpKernel(const float* __restrict__ surface_y,
                                 float* __restrict__ surface_y_out,
                                 const float* __restrict__ pond_in,
                                 float* __restrict__ pond_out,
                                 const float* __restrict__ h_arr,
                                 const float* __restrict__ k_arr,
                                 const float* __restrict__ root_rar,
                                 uint32_t nx, uint32_t ny, uint32_t nz,
                                 float dt_sec, float rain_m_s, float max_y_m,
                                 SoilHydraulicParams params) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * nz) return;
    const uint32_t ix = idx % nx;
    const uint32_t iz = idx / nx;
    const size_t top_vidx = voxelIndex(ix, ny - 1, iz, nx, nz);

    const float yc = surface_y[idx];
    float pc = pond_in[idx];

    // Excess rainfall above saturated conductivity K_sat ponds on the surface
    const float excess_rain = fmaxf(0.0f, rain_m_s - params.k_sat);
    pc += excess_rain * dt_sec;

    // 4-neighbor downhill shallow-water flow along total free-surface head H = y + pond
    const float Hc = yc + pc;
    float d_pond = 0.0f;
    const float flow_rate = fminf(0.22f, 0.18f * fminf(dt_sec, 1.0f));
    auto flowNb = [&](uint32_t nidx) {
        const float pn = pond_in[nidx];
        const float Hn = surface_y[nidx] + pn;
        const float dH = Hn - Hc;
        if (dH > 0.0f && pn > 1e-5f) {
            d_pond += fminf(pn * 0.24f, dH * flow_rate);
        } else if (dH < 0.0f && pc > 1e-5f) {
            d_pond -= fminf(pc * 0.24f, (-dH) * flow_rate);
        }
    };
    if (ix > 0)      flowNb(idx - 1);
    if (ix + 1 < nx) flowNb(idx + 1);
    if (iz > 0)      flowNb(idx - nx);
    if (iz + 1 < nz) flowNb(idx + nx);

    // Deduct vertical infiltration into unsaturated topsoil
    const float infil = (pc > 1e-5f) ? fminf(pc, k_arr[top_vidx] * dt_sec * 1.5f) : 0.0f;
    pond_out[idx] = fminf(0.05f, fmaxf(0.0f, pc + d_pond - infil));

    // Moisture-dependent angle-of-repose slumping (saturated mud slumps fast; damp rooted sod holds steep walls!)
    const float psi_kpa = fmaxf(0.0f, -h_arr[top_vidx] * 9.81f);
    const float tau_kpa = evalFredlundShearStrengthKPa(psi_kpa, 1.0f, root_rar[idx], params);
    const float max_slope_m = fminf(0.012f, 0.0012f + 0.00035f * tau_kpa);
    float d_slump = 0.0f;
    auto slumpNb = [&](uint32_t nidx) {
        const float dy = surface_y[nidx] - yc;
        if (fabsf(dy) > max_slope_m) {
            const float excess = (dy > 0.0f) ? (dy - max_slope_m) : (dy + max_slope_m);
            d_slump += excess * 0.08f * fminf(dt_sec * 0.05f, 0.25f);
        }
    };
    if (ix > 0)      slumpNb(idx - 1);
    if (ix + 1 < nx) slumpNb(idx + 1);
    if (iz > 0)      slumpNb(idx - nx);
    if (iz + 1 < nz) slumpNb(idx + nx);
    surface_y_out[idx] = fminf(max_y_m, fmaxf(0.025f, yc + d_slump));
}

__global__ void __launch_bounds__(256)
computeResidualKernel(const float* __restrict__ h_arr,
                      const float* __restrict__ theta_arr,
                      const float* __restrict__ theta_old_arr,
                      const float* __restrict__ k_arr,
                      const float* __restrict__ root_sink_arr,
                      const float* __restrict__ pond_depth,
                      float* __restrict__ residual_arr,
                      float* __restrict__ delta_h_arr,
                      uint32_t nx, uint32_t ny, uint32_t nz,
                      float inv_dx2, float inv_dy2, float inv_dz2,
                      float inv_dy, float inv_dt,
                      float k_sat,
                      RichardsBoundaryConfig bc) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;

    const size_t idx = voxelIndex(x, y, z, nx, nz);
    const float hc = h_arr[idx];
    const float kc = k_arr[idx];

    float div_flux = 0.0f;

    // X faces (impermeable terrarium side walls at x=0 and x=nx-1)
    if (x > 0) {
        const size_t nidx = idx - 1;
        const float kf = 0.5f * (kc + k_arr[nidx]);
        div_flux += kf * (h_arr[nidx] - hc) * inv_dx2;
    }
    if (x + 1 < nx) {
        const size_t nidx = idx + 1;
        const float kf = 0.5f * (kc + k_arr[nidx]);
        div_flux += kf * (h_arr[nidx] - hc) * inv_dx2;
    }

    // Z faces (impermeable terrarium side walls at z=0 and z=nz-1)
    if (z > 0) {
        const size_t nidx = idx - nx;
        const float kf = 0.5f * (kc + k_arr[nidx]);
        div_flux += kf * (h_arr[nidx] - hc) * inv_dz2;
    }
    if (z + 1 < nz) {
        const size_t nidx = idx + nx;
        const float kf = 0.5f * (kc + k_arr[nidx]);
        div_flux += kf * (h_arr[nidx] - hc) * inv_dz2;
    }

    // Y faces (y=0 bottom, y=ny-1 top surface; gravity acts in -y direction)
    const size_t stride_y = static_cast<size_t>(nx) * nz;
    if (y > 0) {
        const size_t nidx = idx - stride_y;
        const float kf = 0.5f * (kc + k_arr[nidx]);
        // Upward total head H = h + y -> flux into cell from below = kf * ((h_down - hc)/dy - 1) / dy
        div_flux += kf * (h_arr[nidx] - hc) * inv_dy2 - kf * inv_dy;
    } else {
        // Bottom boundary at y = 0
        if (bc.bottom_type == BottomBoundaryType::FreeDrainage) {
            div_flux -= kc * inv_dy; // Unit-gradient gravity outflow
        } else if (bc.bottom_type == BottomBoundaryType::WaterTable) {
            // Fixed head at bottom boundary face (distance dy/2 -> 2*inv_dy2)
            div_flux += kc * (bc.bottom_head_m - hc) * (2.0f * inv_dy2) - kc * inv_dy;
        }
        // NoFlux: zero flux across y=0 face
    }

    if (y + 1 < ny) {
        const size_t nidx = idx + stride_y;
        const float kf = 0.5f * (kc + k_arr[nidx]);
        // Flux into cell from above = kf * ((h_up - hc)/dy + 1) / dy
        div_flux += kf * (h_arr[nidx] - hc) * inv_dy2 + kf * inv_dy;
    } else {
        // Top surface boundary at y = ny - 1: localized ponding puddle head uses Green-Ampt saturated interface conductivity!
        const float pw = pond_depth ? pond_depth[static_cast<size_t>(z) * nx + x] : 0.0f;
        if (pw > 1.0e-4f) {
            const float k_pond = 0.5f * (kc + k_sat);
            div_flux += k_pond * (pw - hc) * (2.0f * inv_dy2) + k_pond * inv_dy;
        } else {
            div_flux += bc.top_flux_m_s * inv_dy;
        }
    }

    // Celia (1990) mixed-form mass conservation residual
    residual_arr[idx] = (theta_old_arr[idx] - theta_arr[idx]) * inv_dt + div_flux - root_sink_arr[idx];
    delta_h_arr[idx] = 0.0f;
}

__global__ void __launch_bounds__(256)
rbgsSweepKernel(const float* __restrict__ cap_arr,
                const float* __restrict__ k_arr,
                const float* __restrict__ residual_arr,
                const float* __restrict__ pond_depth,
                float* __restrict__ delta_h_arr,
                uint32_t nx, uint32_t ny, uint32_t nz,
                float inv_dx2, float inv_dy2, float inv_dz2,
                float inv_dt,
                float k_sat,
                RichardsBoundaryConfig bc,
                uint32_t color) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;
    if (((x + y + z) & 1u) != color) return;

    const size_t idx = voxelIndex(x, y, z, nx, nz);
    const float kc = k_arr[idx];
    const size_t stride_y = static_cast<size_t>(nx) * nz;

    float diag = cap_arr[idx] * inv_dt;
    float rhs = residual_arr[idx];

    if (x > 0) {
        const size_t nidx = idx - 1;
        const float t = 0.5f * (kc + k_arr[nidx]) * inv_dx2;
        diag += t;
        rhs += t * delta_h_arr[nidx];
    }
    if (x + 1 < nx) {
        const size_t nidx = idx + 1;
        const float t = 0.5f * (kc + k_arr[nidx]) * inv_dx2;
        diag += t;
        rhs += t * delta_h_arr[nidx];
    }
    if (z > 0) {
        const size_t nidx = idx - nx;
        const float t = 0.5f * (kc + k_arr[nidx]) * inv_dz2;
        diag += t;
        rhs += t * delta_h_arr[nidx];
    }
    if (z + 1 < nz) {
        const size_t nidx = idx + nx;
        const float t = 0.5f * (kc + k_arr[nidx]) * inv_dz2;
        diag += t;
        rhs += t * delta_h_arr[nidx];
    }
    if (y > 0) {
        const size_t nidx = idx - stride_y;
        const float t = 0.5f * (kc + k_arr[nidx]) * inv_dy2;
        diag += t;
        rhs += t * delta_h_arr[nidx];
    } else if (bc.bottom_type == BottomBoundaryType::WaterTable) {
        diag += kc * (2.0f * inv_dy2);
    }
    if (y + 1 < ny) {
        const size_t nidx = idx + stride_y;
        const float t = 0.5f * (kc + k_arr[nidx]) * inv_dy2;
        diag += t;
        rhs += t * delta_h_arr[nidx];
    } else if (pond_depth && pond_depth[static_cast<size_t>(z) * nx + x] > 1.0e-4f) {
        const float k_pond = 0.5f * (kc + k_sat);
        diag += k_pond * (2.0f * inv_dy2);
    }

    delta_h_arr[idx] = rhs / fmaxf(diag, 1.0e-20f);
}

__global__ void __launch_bounds__(256)
applyDeltaHKernel(float* __restrict__ h_arr,
                  const float* __restrict__ delta_h_arr,
                  float max_dh,
                  SoilHydraulicParams params,
                  size_t total) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const float dh = fminf(fmaxf(delta_h_arr[idx], -max_dh), max_dh);
    const float h_new = h_arr[idx] + dh;
    h_arr[idx] = fminf(fmaxf(h_new, params.h_min), params.h_max);
}

__global__ void __launch_bounds__(256)
advectDiffuseNitrateKernel(const float* __restrict__ nitrate_in,
                           float* __restrict__ nitrate_out,
                           const float* __restrict__ h_arr,
                           const float* __restrict__ k_arr,
                           const float* __restrict__ theta_arr,
                           uint32_t nx, uint32_t ny, uint32_t nz,
                           float inv_dx, float inv_dy, float inv_dz,
                           float dt, float diff_coeff) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;

    const size_t idx = voxelIndex(x, y, z, nx, nz);
    const size_t stride_y = static_cast<size_t>(nx) * nz;
    const float cc = nitrate_in[idx];
    const float hc = h_arr[idx];
    const float kc = k_arr[idx];
    const float tc = fmaxf(theta_arr[idx], 1.0e-3f);

    float net_flux = 0.0f;

    auto faceFlux = [&](size_t nidx, float inv_dl, float grav_sign) {
        const float kf = 0.5f * (kc + k_arr[nidx]);
        // Darcy flux q > 0 means water flows INTO current voxel from neighbor
        const float q = kf * ((h_arr[nidx] - hc) * inv_dl + grav_sign);
        const float cn = nitrate_in[nidx];
        const float adv = (q >= 0.0f) ? (q * cn) : (q * cc);
        const float diff = diff_coeff * 0.5f * (tc + theta_arr[nidx]) * (cn - cc) * inv_dl;
        return (adv + diff) * inv_dl;
    };

    if (x > 0)      net_flux += faceFlux(idx - 1, inv_dx, 0.0f);
    if (x + 1 < nx) net_flux += faceFlux(idx + 1, inv_dx, 0.0f);
    if (z > 0)      net_flux += faceFlux(idx - nx, inv_dz, 0.0f);
    if (z + 1 < nz) net_flux += faceFlux(idx + nx, inv_dz, 0.0f);
    if (y > 0)      net_flux += faceFlux(idx - stride_y, inv_dy, -1.0f);
    if (y + 1 < ny) net_flux += faceFlux(idx + stride_y, inv_dy, +1.0f);

    const float c_new = cc + (dt / tc) * net_flux;
    nitrate_out[idx] = fmaxf(0.0f, c_new);
}

// Implicit Red-Black Gauss-Seidel 3D Soil Heat Equation with Johansen thermal conductivity.
__global__ void __launch_bounds__(256)
rbgsHeatSweepKernel(float* __restrict__ temp_arr,
                    const float* __restrict__ temp_old_arr,
                    const float* __restrict__ theta_arr,
                    const float* __restrict__ hum_arr,
                    uint32_t nx, uint32_t ny, uint32_t nz,
                    float inv_dx2, float inv_dy2, float inv_dz2,
                    float inv_dy, float inv_dt,
                    SoilHydraulicParams params,
                    RichardsBoundaryConfig bc,
                    uint32_t color) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;
    if (((x + y + z) & 1u) != color) return;

    const size_t idx = voxelIndex(x, y, z, nx, nz);
    const size_t stride_y = static_cast<size_t>(nx) * nz;

    const float tc = theta_arr[idx];
    const float hc = hum_arr[idx];
    const float kc = evalJohansenThermalConductivity(tc, hc, params);
    // Volumetric heat capacity C_v (J/(m^3*K)): mineral + water
    const float cv = 1.92e6f * (1.0f - params.theta_s) + 4.18e6f * fmaxf(tc, 0.0f);

    float diag = cv * inv_dt;
    float rhs  = cv * inv_dt * temp_old_arr[idx];

    auto addNeighbor = [&](size_t nidx, float inv_dl2) {
        const float kn = evalJohansenThermalConductivity(theta_arr[nidx], hum_arr[nidx], params);
        const float kf = 0.5f * (kc + kn);
        const float coeff = kf * inv_dl2;
        diag += coeff;
        rhs  += coeff * temp_arr[nidx];
    };

    if (x > 0)      addNeighbor(idx - 1, inv_dx2);
    if (x + 1 < nx) addNeighbor(idx + 1, inv_dx2);
    if (z > 0)      addNeighbor(idx - nx, inv_dz2);
    if (z + 1 < nz) addNeighbor(idx + nx, inv_dz2);
    if (y > 0) {
        addNeighbor(idx - stride_y, inv_dy2);
    } else {
        // Bottom deep-soil thermal relaxation
        const float h_bot = 8.0f * inv_dy;
        diag += h_bot;
        rhs  += h_bot * bc.deep_temp_c;
    }
    if (y + 1 < ny) {
        addNeighbor(idx + stride_y, inv_dy2);
    } else {
        // Top surface convective + solar heating BC
        const float h_top = 18.0f * inv_dy;
        const float t_surf_eq = bc.air_temp_c + 0.008f * fmaxf(bc.solar_irradiance_w_m2, 0.0f);
        diag += h_top;
        rhs  += h_top * t_surf_eq;
    }

    temp_arr[idx] = fminf(fmaxf(rhs / fmaxf(diag, 1.0f), -10.0f), 60.0f);
}

// RothC-26.3 soil BIO and HUM pool slow turnover & clay partitioning.
__global__ void __launch_bounds__(256)
stepRothcSoilPoolsKernel(float* __restrict__ bio_arr,
                         float* __restrict__ hum_arr,
                         const float* __restrict__ temp_arr,
                         const float* __restrict__ theta_arr,
                         SoilHydraulicParams params,
                         float dt_seconds,
                         size_t total) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const float T = temp_arr[idx];
    // RothC-26.3 temperature modifier a(T) = 47.9 / (1 + exp(106 / (T + 18.3)))
    const float a_T = (T > -18.0f) ? (47.9f / (1.0f + expf(106.0f / (T + 18.3f)))) : 0.0f;

    // RothC-26.3 moisture modifier b in [0.2, 1.0] from moisture deficit vs TSMD_max
    const float clay = params.clay_percent;
    const float tsmd_max = 20.0f + 1.3f * clay - 0.01f * clay * clay; // positive magnitude (mm)
    const float sr = fminf(fmaxf((theta_arr[idx] - params.theta_r) / fmaxf(params.theta_s - params.theta_r, 1e-3f), 0.0f), 1.0f);
    const float deficit_mm = (1.0f - sr) * tsmd_max;
    const float b_M = (deficit_mm <= 0.444f * tsmd_max)
        ? 1.0f
        : fmaxf(0.2f, 0.2f + 0.8f * (tsmd_max - deficit_mm) / fmaxf(0.556f * tsmd_max, 1.0f));

    // Clay ratio x = 1.67 * (1.85 + 1.60 * exp(-0.0786 * %clay))
    const float x_clay = 1.67f * (1.85f + 1.60f * expf(-0.0786f * clay));
    const float frac_retained = 1.0f / (x_clay + 1.0f);

    const float dt_yr = dt_seconds / (365.25f * 86400.0f);
    const float rate_scale = a_T * b_M * dt_yr;

    const float bio = bio_arr[idx];
    const float hum = hum_arr[idx];
    const float d_bio = bio * (1.0f - expf(-0.66f * rate_scale));
    const float d_hum = hum * (1.0f - expf(-0.02f * rate_scale));
    const float total_decayed = d_bio + d_hum;

    bio_arr[idx] = fmaxf(0.0f, bio - d_bio + total_decayed * frac_retained * 0.46f);
    hum_arr[idx] = fmaxf(0.0f, hum - d_hum + total_decayed * frac_retained * 0.54f);
}

// Phase 8: Air-Filled Porosity (AFP = theta_s - theta) effective O2 diffusivity (m^2/s).
// Field-capacity soils (AFP >= 0.05) stay well-aerated (15-20% O2); waterlogged soils (AFP < 0.04)
// lose continuous air pores so diffusivity plunges toward dissolved diffusion, causing root hypoxia.
__device__ __forceinline__ float evalSoilO2Diffusivity(float theta, const SoilHydraulicParams& p) {
    const float afp = fmaxf(0.0f, p.theta_s - theta);
    if (afp >= 0.05f) {
        return 1.8e-3f * (afp / 0.10f);
    }
    const float frac = afp / 0.05f;
    const float d_thresh = 1.8e-3f * 0.5f;
    return 2.0e-9f + (d_thresh - 2.0e-9f) * (frac * frac * frac * frac);
}

// Implicit Red-Black Gauss-Seidel 3D Soil O2 Diffusion + Q10 Microbial/Root Respiration Sink.
__global__ void __launch_bounds__(256)
rbgsO2SweepKernel(float* __restrict__ o2_arr,
                  const float* __restrict__ o2_old_arr,
                  const float* __restrict__ theta_arr,
                  const float* __restrict__ temp_arr,
                  const float* __restrict__ bio_arr,
                  const float* __restrict__ pond_depth,
                  uint32_t nx, uint32_t ny, uint32_t nz,
                  float inv_dx2, float inv_dy2, float inv_dz2,
                  float inv_dt,
                  SoilHydraulicParams params,
                  uint32_t color) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;
    if (((x + y + z) & 1u) != color) return;

    const size_t idx = voxelIndex(x, y, z, nx, nz);
    const size_t stride_y = static_cast<size_t>(nx) * nz;

    const float dc = evalSoilO2Diffusivity(theta_arr[idx], params);
    const float T = temp_arr[idx];
    const float q10 = powf(2.0f, (T - 20.0f) * 0.1f);
    const float bio_scale = 1.0f + 1.5f * fminf(fmaxf(bio_arr[idx], 0.0f), 2.0f);
    // Respiration rate (fraction/s) linearized with Michaelis-Menten saturation
    const float o2_cur = fmaxf(0.0f, o2_arr[idx]);
    const float r_max = 0.006f * q10 * bio_scale;
    const float resp_coeff = r_max / (0.015f + o2_cur);

    float diag = inv_dt + resp_coeff;
    float rhs  = inv_dt * o2_old_arr[idx];

    auto addNb = [&](size_t nidx, float inv_dl2) {
        const float dn = evalSoilO2Diffusivity(theta_arr[nidx], params);
        const float df = 2.0f * dc * dn / fmaxf(dc + dn, 1.0e-12f); // Harmonic mean blocks diffusion through saturated clay/water!
        const float t = df * inv_dl2;
        diag += t;
        rhs  += t * o2_arr[nidx];
    };

    if (x > 0)      addNb(idx - 1, inv_dx2);
    if (x + 1 < nx) addNb(idx + 1, inv_dx2);
    if (z > 0)      addNb(idx - nx, inv_dz2);
    if (z + 1 < nz) addNb(idx + nx, inv_dz2);
    if (y > 0)      addNb(idx - stride_y, inv_dy2);
    if (y + 1 < ny) {
        addNb(idx + stride_y, inv_dy2);
    } else {
        // Atmospheric O2 boundary at soil surface (0.21 volume fraction); standing water puddle blocks O2 gas entry!
        const float pw = pond_depth ? pond_depth[static_cast<size_t>(z) * nx + x] : 0.0f;
        const float d_surf = (pw > 3.0e-4f) ? 2.0e-9f : dc;
        const float t_top = d_surf * (2.0f * inv_dy2);
        diag += t_top;
        rhs  += t_top * 0.21f;
    }

    o2_arr[idx] = fminf(fmaxf(rhs / fmaxf(diag, 1.0e-9f), 0.0f), 0.21f);
}

__global__ void __launch_bounds__(256)
setUniformChemistryKernel(float* __restrict__ ph_arr,
                          float* __restrict__ p_arr,
                          float* __restrict__ k_arr,
                          float ph_val, float p_val, float k_val,
                          size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ph_arr[i] = fminf(fmaxf(ph_val, 4.0f), 8.5f);
    p_arr[i]  = fminf(fmaxf(p_val,  0.0f), 2.5f);
    k_arr[i]  = fminf(fmaxf(k_val,  0.0f), 2.5f);
}

__global__ void __launch_bounds__(256)
applyLimeKernel(float* __restrict__ ph_arr,
                uint32_t nx, uint32_t ny, uint32_t nz,
                float dx, float dz,
                float cx, float cz, float r2,
                float target_ph, float buffer_rate) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;
    const float wx = (static_cast<float>(x) + 0.5f) * dx;
    const float wz = (static_cast<float>(z) + 0.5f) * dz;
    const float d2 = (wx - cx) * (wx - cx) + (wz - cz) * (wz - cz);
    if (r2 > 0.0f && d2 > r2) return;
    const float falloff = (r2 > 0.0f) ? (1.0f - d2 / r2) : 1.0f;
    const float clamped_target = fminf(fmaxf(target_ph, 4.0f), 8.5f);
    const size_t idx = voxelIndex(x, y, z, nx, nz);
    const float cur = ph_arr[idx];
    if (cur < clamped_target) {
        ph_arr[idx] = fminf(clamped_target, cur + (clamped_target - cur) * buffer_rate * falloff);
    }
}

__global__ void __launch_bounds__(256)
applyNpkKernel(float* __restrict__ n_arr,
               float* __restrict__ p_arr,
               float* __restrict__ k_arr,
               uint32_t nx, uint32_t ny, uint32_t nz,
               float dx, float dz,
               float cx, float cz, float r2,
               float n_add, float p_add, float k_add) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;
    const float wx = (static_cast<float>(x) + 0.5f) * dx;
    const float wz = (static_cast<float>(z) + 0.5f) * dz;
    const float d2 = (wx - cx) * (wx - cx) + (wz - cz) * (wz - cz);
    if (r2 > 0.0f && d2 > r2) return;
    const float falloff = (r2 > 0.0f) ? (1.0f - d2 / r2) : 1.0f;
    const size_t idx = voxelIndex(x, y, z, nx, nz);
    n_arr[idx] = fminf(2.5f, n_arr[idx] + n_add * falloff);
    p_arr[idx] = fminf(2.5f, p_arr[idx] + p_add * falloff);
    k_arr[idx] = fminf(2.5f, k_arr[idx] + k_add * falloff);
}

} // namespace

// ---------------------------------------------------------------------------
// Host Class Implementation
// ---------------------------------------------------------------------------
RichardsSolver3D::RichardsSolver3D(const RichardsSolverConfig& cfg,
                                   const SoilHydraulicParams& params)
    : cfg_(cfg), params_(params) {
    if (cfg_.nx == 0 || cfg_.ny == 0 || cfg_.nz == 0) {
        throw std::invalid_argument("RichardsSolver3D: grid dimensions must be > 0");
    }
    if (cfg_.dx <= 0.0f || cfg_.dy <= 0.0f || cfg_.dz <= 0.0f) {
        throw std::invalid_argument("RichardsSolver3D: voxel spacing must be > 0");
    }
    if (params_.n <= 1.0f || params_.theta_s <= params_.theta_r) {
        throw std::invalid_argument("RichardsSolver3D: invalid van Genuchten parameters");
    }

    const size_t n = totalVoxels();
    d_h_.allocate(n);
    d_theta_.allocate(n);
    d_theta_old_.allocate(n);
    d_k_.allocate(n);
    d_c_.allocate(n);
    d_residual_.allocate(n);
    d_delta_h_.allocate(n);
    d_root_sink_.allocate(n);
    d_nitrate_.allocate(n);
    d_nitrate_tmp_.allocate(n);
    d_temp_c_.allocate(n);
    d_temp_c_old_.allocate(n);
    d_soil_bio_.allocate(n);
    d_soil_hum_.allocate(n);
    d_o2_frac_.allocate(n);
    d_o2_old_.allocate(n);
    d_ph_.allocate(n);
    d_phosphorus_.allocate(n);
    d_potassium_.allocate(n);

    const size_t n2d = static_cast<size_t>(cfg_.nx) * cfg_.nz;
    d_surface_y_.allocate(n2d);
    d_surface_y_tmp_.allocate(n2d);
    d_compaction_.allocate(n2d);
    d_root_rar_.allocate(n2d);
    d_pond_depth_.allocate(n2d);
    d_pond_tmp_.allocate(n2d);
}

void RichardsSolver3D::initializeUniform(float initial_head_m, float initial_nitrate, cudaStream_t stream) {
    const size_t n = totalVoxels();
    constexpr uint32_t kThreads = 256;
    const uint32_t blocks = static_cast<uint32_t>((n + kThreads - 1) / kThreads);

    initUniformKernel<<<blocks, kThreads, 0, stream>>>(
        d_h_.data(), d_theta_.data(), d_k_.data(), d_c_.data(), d_nitrate_.data(),
        d_temp_c_.data(), d_soil_bio_.data(), d_soil_hum_.data(), d_o2_frac_.data(),
        initial_head_m, initial_nitrate, 18.0f, params_, n);
    GRASS_CUDA_CHECK(cudaGetLastError());

    const uint32_t n2d = cfg_.nx * cfg_.nz;
    const uint32_t blocks2d = (n2d + kThreads - 1) / kThreads;
    initSurface2DKernel<<<blocks2d, kThreads, 0, stream>>>(
        d_surface_y_.data(), d_compaction_.data(), d_root_rar_.data(), d_pond_depth_.data(),
        cfg_.nx, cfg_.nz, cfg_.dx, cfg_.dz, cfg_.dy * static_cast<float>(cfg_.ny));
    GRASS_CUDA_CHECK(cudaGetLastError());

    d_root_sink_.zeroAsync(stream);
    d_delta_h_.zeroAsync(stream);
    setUniformSoilChemistry(6.5f, 1.0f, 1.0f, stream);
}

void RichardsSolver3D::setUniformSoilChemistry(float ph, float phosphorus, float potassium, cudaStream_t stream) {
    const size_t n = totalVoxels();
    constexpr uint32_t kThreads = 256;
    const uint32_t blocks = static_cast<uint32_t>((n + kThreads - 1) / kThreads);
    setUniformChemistryKernel<<<blocks, kThreads, 0, stream>>>(
        d_ph_.data(), d_phosphorus_.data(), d_potassium_.data(), ph, phosphorus, potassium, n);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void RichardsSolver3D::applyLime(float cx_m, float cz_m, float radius_m, float target_ph, cudaStream_t stream) {
    const dim3 blk(8, 4, 8);
    const dim3 grd((cfg_.nx + blk.x - 1) / blk.x, (cfg_.ny + blk.y - 1) / blk.y, (cfg_.nz + blk.z - 1) / blk.z);
    // Clay CEC buffers lime response (sand responds faster than heavy clay)
    const float buffer_rate = fminf(0.95f, fmaxf(0.45f, 0.90f - 0.008f * params_.clay_percent));
    const float r2 = (radius_m > 0.0f) ? (radius_m * radius_m) : 0.0f;
    applyLimeKernel<<<grd, blk, 0, stream>>>(
        d_ph_.data(), cfg_.nx, cfg_.ny, cfg_.nz, cfg_.dx, cfg_.dz, cx_m, cz_m, r2, target_ph, buffer_rate);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void RichardsSolver3D::applyNpkFertilizer(float cx_m, float cz_m, float radius_m,
                                          float n_add, float p_add, float k_add, cudaStream_t stream) {
    const dim3 blk(8, 4, 8);
    const dim3 grd((cfg_.nx + blk.x - 1) / blk.x, (cfg_.ny + blk.y - 1) / blk.y, (cfg_.nz + blk.z - 1) / blk.z);
    const float r2 = (radius_m > 0.0f) ? (radius_m * radius_m) : 0.0f;
    applyNpkKernel<<<grd, blk, 0, stream>>>(
        d_nitrate_.data(), d_phosphorus_.data(), d_potassium_.data(),
        cfg_.nx, cfg_.ny, cfg_.nz, cfg_.dx, cfg_.dz, cx_m, cz_m, r2, n_add, p_add, k_add);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void RichardsSolver3D::downloadPh(std::vector<float>& out_ph, cudaStream_t stream) const {
    out_ph.resize(totalVoxels());
    d_ph_.downloadAsync(out_ph.data(), totalVoxels(), stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void RichardsSolver3D::downloadPhosphorus(std::vector<float>& out_p, cudaStream_t stream) const {
    out_p.resize(totalVoxels());
    d_phosphorus_.downloadAsync(out_p.data(), totalVoxels(), stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void RichardsSolver3D::downloadPotassium(std::vector<float>& out_k, cudaStream_t stream) const {
    out_k.resize(totalVoxels());
    d_potassium_.downloadAsync(out_k.data(), totalVoxels(), stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void RichardsSolver3D::uploadHead(const std::vector<float>& host_h, cudaStream_t stream) {
    if (host_h.size() != totalVoxels()) {
        throw std::invalid_argument("RichardsSolver3D::uploadHead: size mismatch");
    }
    d_h_.uploadAsync(host_h.data(), host_h.size(), stream);

    const size_t n = totalVoxels();
    constexpr uint32_t kThreads = 256;
    const uint32_t blocks = static_cast<uint32_t>((n + kThreads - 1) / kThreads);
    updateConstitutiveKernel<<<blocks, kThreads, 0, stream>>>(
        d_h_.data(), d_theta_.data(), d_c_.data(), d_k_.data(), params_, n);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void RichardsSolver3D::uploadRootSink(const std::vector<float>& host_sink, cudaStream_t stream) {
    if (host_sink.size() != totalVoxels()) {
        throw std::invalid_argument("RichardsSolver3D::uploadRootSink: size mismatch");
    }
    d_root_sink_.uploadAsync(host_sink.data(), host_sink.size(), stream);
}

void RichardsSolver3D::clearRootSink(cudaStream_t stream) {
    d_root_sink_.zeroAsync(stream);
}

void RichardsSolver3D::step(float dt_seconds, const RichardsBoundaryConfig& bc, cudaStream_t stream) {
    if (dt_seconds <= 0.0f) {
        return;
    }

    const size_t n = totalVoxels();
    constexpr uint32_t kThreads1D = 256;
    const uint32_t blocks1D = static_cast<uint32_t>((n + kThreads1D - 1) / kThreads1D);

    const dim3 block3D(8, 8, 4); // 256 threads/block, X fastest-varying for coalescing
    const dim3 grid3D(
        (cfg_.nx + block3D.x - 1) / block3D.x,
        (cfg_.ny + block3D.y - 1) / block3D.y,
        (cfg_.nz + block3D.z - 1) / block3D.z);

    const float inv_dx = 1.0f / cfg_.dx;
    const float inv_dy = 1.0f / cfg_.dy;
    const float inv_dz = 1.0f / cfg_.dz;
    const float inv_dx2 = inv_dx * inv_dx;
    const float inv_dy2 = inv_dy * inv_dy;
    const float inv_dz2 = inv_dz * inv_dz;
    const float inv_dt = 1.0f / dt_seconds;

    // 1. Snapshot theta^n at start of macro-step
    updateConstitutiveKernel<<<blocks1D, kThreads1D, 0, stream>>>(
        d_h_.data(), d_theta_old_.data(), d_c_.data(), d_k_.data(), params_, n);
    GRASS_CUDA_CHECK(cudaGetLastError());

    // Copy theta_old -> theta for Picard iter 0
    GRASS_CUDA_CHECK(cudaMemcpyAsync(
        d_theta_.data(), d_theta_old_.data(), n * sizeof(float), cudaMemcpyDeviceToDevice, stream));

    // 2. Celia (1990) Modified Picard implicit iterations
    for (int iter = 0; iter < cfg_.max_picard_iters; ++iter) {
        if (iter > 0) {
            updateConstitutiveKernel<<<blocks1D, kThreads1D, 0, stream>>>(
                d_h_.data(), d_theta_.data(), d_c_.data(), d_k_.data(), params_, n);
            GRASS_CUDA_CHECK(cudaGetLastError());
        }

        computeResidualKernel<<<grid3D, block3D, 0, stream>>>(
            d_h_.data(), d_theta_.data(), d_theta_old_.data(),
            d_k_.data(), d_root_sink_.data(), d_pond_depth_.data(),
            d_residual_.data(), d_delta_h_.data(),
            cfg_.nx, cfg_.ny, cfg_.nz,
            inv_dx2, inv_dy2, inv_dz2, inv_dy, inv_dt, params_.k_sat, bc);
        GRASS_CUDA_CHECK(cudaGetLastError());

        for (int sweep = 0; sweep < cfg_.rbgs_sweeps_per_picard; ++sweep) {
            rbgsSweepKernel<<<grid3D, block3D, 0, stream>>>(
                d_c_.data(), d_k_.data(), d_residual_.data(), d_pond_depth_.data(), d_delta_h_.data(),
                cfg_.nx, cfg_.ny, cfg_.nz,
                inv_dx2, inv_dy2, inv_dz2, inv_dt, params_.k_sat, bc, 0u);
            rbgsSweepKernel<<<grid3D, block3D, 0, stream>>>(
                d_c_.data(), d_k_.data(), d_residual_.data(), d_pond_depth_.data(), d_delta_h_.data(),
                cfg_.nx, cfg_.ny, cfg_.nz,
                inv_dx2, inv_dy2, inv_dz2, inv_dt, params_.k_sat, bc, 1u);
        }
        GRASS_CUDA_CHECK(cudaGetLastError());

        applyDeltaHKernel<<<blocks1D, kThreads1D, 0, stream>>>(
            d_h_.data(), d_delta_h_.data(), cfg_.max_delta_h_per_iter, params_, n);
        GRASS_CUDA_CHECK(cudaGetLastError());
    }

    // 3. Final constitutive update so theta and K match converged h^{n+1}
    updateConstitutiveKernel<<<blocks1D, kThreads1D, 0, stream>>>(
        d_h_.data(), d_theta_.data(), d_c_.data(), d_k_.data(), params_, n);
    GRASS_CUDA_CHECK(cudaGetLastError());

    // 4. Conservative dissolved nitrate advection-diffusion
    advectDiffuseNitrateKernel<<<grid3D, block3D, 0, stream>>>(
        d_nitrate_.data(), d_nitrate_tmp_.data(),
        d_h_.data(), d_k_.data(), d_theta_.data(),
        cfg_.nx, cfg_.ny, cfg_.nz,
        inv_dx, inv_dy, inv_dz, dt_seconds, params_.solute_diffusivity);
    GRASS_CUDA_CHECK(cudaGetLastError());

    std::swap(d_nitrate_, d_nitrate_tmp_);

    // 5. Phase 7: Implicit 3D Soil Heat Equation with Johansen thermal conductivity
    GRASS_CUDA_CHECK(cudaMemcpyAsync(
        d_temp_c_old_.data(), d_temp_c_.data(), n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    for (int sweep = 0; sweep < 6; ++sweep) {
        rbgsHeatSweepKernel<<<grid3D, block3D, 0, stream>>>(
            d_temp_c_.data(), d_temp_c_old_.data(),
            d_theta_.data(), d_soil_hum_.data(),
            cfg_.nx, cfg_.ny, cfg_.nz,
            inv_dx2, inv_dy2, inv_dz2, inv_dy, inv_dt,
            params_, bc, 0u);
        rbgsHeatSweepKernel<<<grid3D, block3D, 0, stream>>>(
            d_temp_c_.data(), d_temp_c_old_.data(),
            d_theta_.data(), d_soil_hum_.data(),
            cfg_.nx, cfg_.ny, cfg_.nz,
            inv_dx2, inv_dy2, inv_dz2, inv_dy, inv_dt,
            params_, bc, 1u);
    }
    GRASS_CUDA_CHECK(cudaGetLastError());

    // 6. Phase 7: RothC-26.3 BIO & HUM organic carbon pool turnover
    stepRothcSoilPoolsKernel<<<blocks1D, kThreads1D, 0, stream>>>(
        d_soil_bio_.data(), d_soil_hum_.data(),
        d_temp_c_.data(), d_theta_.data(),
        params_, dt_seconds, n);
    GRASS_CUDA_CHECK(cudaGetLastError());

    // 7. Phase 8: Implicit 3D Soil O2 Diffusion & Waterlogging Hypoxia
    GRASS_CUDA_CHECK(cudaMemcpyAsync(
        d_o2_old_.data(), d_o2_frac_.data(), n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    for (int sweep = 0; sweep < 6; ++sweep) {
        rbgsO2SweepKernel<<<grid3D, block3D, 0, stream>>>(
            d_o2_frac_.data(), d_o2_old_.data(),
            d_theta_.data(), d_temp_c_.data(), d_soil_bio_.data(), d_pond_depth_.data(),
            cfg_.nx, cfg_.ny, cfg_.nz,
            inv_dx2, inv_dy2, inv_dz2, inv_dt,
            params_, 0u);
        rbgsO2SweepKernel<<<grid3D, block3D, 0, stream>>>(
            d_o2_frac_.data(), d_o2_old_.data(),
            d_theta_.data(), d_temp_c_.data(), d_soil_bio_.data(), d_pond_depth_.data(),
            cfg_.nx, cfg_.ny, cfg_.nz,
            inv_dx2, inv_dy2, inv_dz2, inv_dt,
            params_, 1u);
    }
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void RichardsSolver3D::downloadHead(std::vector<float>& out_h, cudaStream_t stream) const {
    out_h.resize(totalVoxels());
    d_h_.downloadAsync(out_h.data(), out_h.size(), stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void RichardsSolver3D::downloadTheta(std::vector<float>& out_theta, cudaStream_t stream) const {
    out_theta.resize(totalVoxels());
    d_theta_.downloadAsync(out_theta.data(), out_theta.size(), stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void RichardsSolver3D::downloadNitrate(std::vector<float>& out_nitrate, cudaStream_t stream) const {
    out_nitrate.resize(totalVoxels());
    d_nitrate_.downloadAsync(out_nitrate.data(), out_nitrate.size(), stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void RichardsSolver3D::downloadTemp(std::vector<float>& out_temp, cudaStream_t stream) const {
    out_temp.resize(totalVoxels());
    d_temp_c_.downloadAsync(out_temp.data(), out_temp.size(), stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void RichardsSolver3D::downloadBio(std::vector<float>& out_bio, cudaStream_t stream) const {
    out_bio.resize(totalVoxels());
    d_soil_bio_.downloadAsync(out_bio.data(), out_bio.size(), stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void RichardsSolver3D::downloadHumus(std::vector<float>& out_hum, cudaStream_t stream) const {
    out_hum.resize(totalVoxels());
    d_soil_hum_.downloadAsync(out_hum.data(), out_hum.size(), stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void RichardsSolver3D::downloadO2(std::vector<float>& out_o2, cudaStream_t stream) const {
    out_o2.resize(totalVoxels());
    d_o2_frac_.downloadAsync(out_o2.data(), out_o2.size(), stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

double RichardsSolver3D::computeTotalWaterVolumeM3(cudaStream_t stream) const {
    std::vector<float> theta;
    downloadTheta(theta, stream);
    const double voxel_vol = static_cast<double>(cfg_.dx) * cfg_.dy * cfg_.dz;
    double sum = 0.0;
    for (float t : theta) {
        sum += static_cast<double>(t);
    }
    return sum * voxel_vol;
}

float RichardsSolver3D::evalThetaHost(float h, const SoilHydraulicParams& p) {
    float t = 0.0f, c = 0.0f, k = 0.0f;
    evalVanGenuchten(h, p, t, c, k);
    return t;
}

float RichardsSolver3D::evalCapacityHost(float h, const SoilHydraulicParams& p) {
    float t = 0.0f, c = 0.0f, k = 0.0f;
    evalVanGenuchten(h, p, t, c, k);
    return c;
}

float RichardsSolver3D::evalConductivityHost(float h, const SoilHydraulicParams& p) {
    float t = 0.0f, c = 0.0f, k = 0.0f;
    evalVanGenuchten(h, p, t, c, k);
    return k;
}

void RichardsSolver3D::applyDigImpulse(float cx_m, float cz_m, float radius_m, float depth_m, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    const uint32_t n2d = cfg_.nx * cfg_.nz;
    applyDigImpulseKernel<<<(n2d + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        d_surface_y_.data(), d_compaction_.data(), d_h_.data(), d_root_rar_.data(),
        cfg_.nx, cfg_.ny, cfg_.nz, cfg_.dx, cfg_.dz, cx_m, cz_m, radius_m, depth_m, params_);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void RichardsSolver3D::applyStompImpulse(float cx_m, float cz_m, float radius_m, float force_n, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    const uint32_t n2d = cfg_.nx * cfg_.nz;
    const float depth_m = cfg_.dy * static_cast<float>(cfg_.ny);
    applyStompImpulseKernel<<<(n2d + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        d_surface_y_.data(), d_compaction_.data(),
        cfg_.nx, cfg_.nz, cfg_.dx, cfg_.dz, depth_m, cx_m, cz_m, radius_m, force_n);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void RichardsSolver3D::applyWaterPour(float cx_m, float cz_m, float radius_m, float depth_add_m, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    const uint32_t n2d = cfg_.nx * cfg_.nz;
    applyWaterPourKernel<<<(n2d + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        d_pond_depth_.data(), cfg_.nx, cfg_.nz, cfg_.dx, cfg_.dz, cx_m, cz_m, radius_m, depth_add_m);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void RichardsSolver3D::stepSurfaceWaterFlow(float real_dt_seconds, cudaStream_t stream,
                                            float air_temp_c, float vpd_kpa) {
    if (real_dt_seconds <= 0.0f) return;
    constexpr uint32_t kThreads = 256;
    const uint32_t n2d = cfg_.nx * cfg_.nz;
    const uint32_t blocks = (n2d + kThreads - 1) / kThreads;
    // 24 fast CFL-stable shallow-water passes per frame -> poured water rushes into craters immediately!
    const float flow_rate = fminf(0.24f, fmaxf(0.08f, real_dt_seconds * 14.0f));
    // Dalton / Penman aerodynamic surface evaporation driven by air temperature & VPD (humidity deficit)
    const float temp_factor = fmaxf(0.05f, 1.0f + 0.045f * (air_temp_c - 15.0f));
    const float evap_m_s = fmaxf(0.0f, vpd_kpa) * temp_factor * 4.5e-5f;
    const float evap_per_pass = (evap_m_s * real_dt_seconds) / 24.0f;
    for (int p = 0; p < 24; ++p) {
        stepSurfaceWaterFlowKernel<<<blocks, kThreads, 0, stream>>>(
            d_surface_y_.data(), d_pond_depth_.data(), d_pond_tmp_.data(),
            cfg_.nx, cfg_.nz, flow_rate, evap_per_pass);
        std::swap(d_pond_depth_, d_pond_tmp_);
    }
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void RichardsSolver3D::stepSurfacePondingAndSlump(float dt_seconds, float rain_mm_hr, cudaStream_t stream) {
    if (dt_seconds <= 0.0f) return;
    constexpr uint32_t kThreads = 256;
    const uint32_t n2d = cfg_.nx * cfg_.nz;
    const float rain_m_s = fmaxf(0.0f, rain_mm_hr) * 2.7778e-7f;
    // 4 fast 2D diffusion-wave sub-passes per step for smooth downhill pooling into holes/trenches
    const float sub_dt = dt_seconds * 0.25f;
    const float max_y_m = cfg_.dy * static_cast<float>(cfg_.ny) * 0.96f;
    for (int p = 0; p < 4; ++p) {
        stepSurfacePondingAndSlumpKernel<<<(n2d + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            d_surface_y_.data(), d_surface_y_tmp_.data(),
            d_pond_depth_.data(), d_pond_tmp_.data(),
            d_h_.data(), d_k_.data(), d_root_rar_.data(),
            cfg_.nx, cfg_.ny, cfg_.nz, sub_dt, rain_m_s, max_y_m, params_);
        std::swap(d_surface_y_, d_surface_y_tmp_);
        std::swap(d_pond_depth_, d_pond_tmp_);
    }
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void RichardsSolver3D::downloadSurfaceHeight(std::vector<float>& out_y, cudaStream_t stream) const {
    out_y.resize(static_cast<size_t>(cfg_.nx) * cfg_.nz);
    d_surface_y_.downloadAsync(out_y.data(), out_y.size(), stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void RichardsSolver3D::downloadPondDepth(std::vector<float>& out_pond, cudaStream_t stream) const {
    out_pond.resize(static_cast<size_t>(cfg_.nx) * cfg_.nz);
    d_pond_depth_.downloadAsync(out_pond.data(), out_pond.size(), stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void RichardsSolver3D::downloadCompaction(std::vector<float>& out_comp, cudaStream_t stream) const {
    out_comp.resize(static_cast<size_t>(cfg_.nx) * cfg_.nz);
    d_compaction_.downloadAsync(out_comp.data(), out_comp.size(), stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

float RichardsSolver3D::evalJohansenThermalConductivityHost(float theta, float humus_kg_m3, const SoilHydraulicParams& p) {
    return evalJohansenThermalConductivity(theta, humus_kg_m3, p);
}

float RichardsSolver3D::evalFredlundShearStrengthKPaHost(float matric_suction_kpa, float normal_stress_kpa,
                                                         float rar_frac, const SoilHydraulicParams& p) {
    return evalFredlundShearStrengthKPa(matric_suction_kpa, normal_stress_kpa, rar_frac, p);
}

} // namespace grass
