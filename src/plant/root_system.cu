#include "plant/root_system.h"

#include <cmath>
#include <stdexcept>

namespace grass {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kRhoG = 998.2f * 9.80665f; // Pa per meter of water head (~9789 Pa/m)

__device__ __forceinline__ size_t rIdx(int x, int y, int z, uint32_t nx, uint32_t nz) {
    return (static_cast<size_t>(y) * nz + z) * nx + x;
}

__device__ __forceinline__ float hash01(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return static_cast<float>(x & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

__device__ __forceinline__ void pushRootFreeSlot(
    uint32_t slot, uint32_t* __restrict__ free_tail, uint32_t* __restrict__ free_ring, uint32_t ring_mask) {
    if (!free_tail || !free_ring) return;
    const uint32_t pos = atomicAdd(free_tail, 1u);
    free_ring[pos & ring_mask] = slot;
}

__device__ __forceinline__ bool popOrAllocRootSlot(
    uint32_t* __restrict__ free_head, uint32_t cached_free_tail,
    const uint32_t* __restrict__ free_ring, uint32_t ring_mask,
    uint32_t* __restrict__ node_count, uint32_t max_nodes, uint32_t& out_slot) {
    if (free_head && free_ring) {
        uint32_t h = *free_head;
        while (static_cast<int32_t>(cached_free_tail - h) > 0) {
            const uint32_t prev = atomicCAS(free_head, h, h + 1u);
            if (prev == h) {
                out_slot = free_ring[h & ring_mask];
                return (out_slot < max_nodes);
            }
            h = prev;
        }
    }
    const uint32_t idx = atomicAdd(node_count, 1u);
    if (idx < max_nodes) {
        out_slot = idx;
        return true;
    }
    atomicMin(node_count, max_nodes);
    return false;
}

// Phase 7: Soil penetration resistance PR (MPa) from bulk density rho_b (g/cm^3),
// volumetric water content theta_v, and organic matter % (Busscher/Bengough impedance).
// Root elongation throttles linearly to 0 at PR >= 2.0 MPa.
__host__ __device__ __forceinline__ float evalPenetrationResistanceMPa(
    float theta_v, float rho_b_g_cm3, float om_pct) {
    const float rho = fmaxf(rho_b_g_cm3, 0.5f);
    const float theta_g = fmaxf(theta_v / rho, 0.025f);
    const float om_softening = fmaxf(0.4f, 1.0f - 0.04f * fmaxf(om_pct, 0.0f));
    return 0.01f * powf(rho, 4.2f) * powf(theta_g, -1.35f) * om_softening;
}

__global__ void __launch_bounds__(256)
initCrownRootsKernel(uint32_t* __restrict__ node_count,
                     uint8_t* __restrict__ active,
                     uint8_t* __restrict__ is_tip,
                     uint8_t* __restrict__ order,
                     int32_t* __restrict__ parent,
                     int32_t* __restrict__ crown_blade_id,
                     float* __restrict__ px, float* __restrict__ py, float* __restrict__ pz,
                     float* __restrict__ dirx, float* __restrict__ diry, float* __restrict__ dirz,
                     float* __restrict__ radius, float* __restrict__ length,
                     float* __restrict__ psi_root, float* __restrict__ uptake,
                     uint32_t initial_roots,
                     float cx, float cy, float cz,
                     float init_rad, float init_len, float default_psi) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > initial_roots) return; // Node 0 is crown collar; nodes 1..initial_roots are primary tips

    crown_blade_id[i] = -1;
    if (i == 0) {
        *node_count = initial_roots + 1;
        active[0] = 1;
        is_tip[0] = 0;
        order[0] = 0;
        parent[0] = -1;
        px[0] = cx; py[0] = cy; pz[0] = cz;
        dirx[0] = 0.0f; diry[0] = -1.0f; dirz[0] = 0.0f;
        radius[0] = init_rad * 1.4f;
        length[0] = init_len;
        psi_root[0] = default_psi;
        uptake[0] = 0.0f;
        return;
    }

    const float angle = (2.0f * kPi * static_cast<float>(i - 1)) / static_cast<float>(initial_roots);
    float dx = 0.45f * cosf(angle);
    float dy = -0.89f;
    float dz = 0.45f * sinf(angle);
    const float inv_n = rsqrtf(dx * dx + dy * dy + dz * dz);
    dx *= inv_n; dy *= inv_n; dz *= inv_n;

    active[i] = 1;
    is_tip[i] = 1;
    order[i] = 0;
    parent[i] = 0;
    px[i] = cx + dx * init_len;
    py[i] = cy + dy * init_len;
    pz[i] = cz + dz * init_len;
    dirx[i] = dx; diry[i] = dy; dirz[i] = dz;
    radius[i] = init_rad;
    length[i] = init_len;
    psi_root[i] = default_psi;
    uptake[i] = 0.0f;
}

__global__ void __launch_bounds__(256)
initMultiCrownRootsKernel(uint32_t* __restrict__ node_count,
                          uint8_t* __restrict__ active,
                          uint8_t* __restrict__ is_tip,
                          uint8_t* __restrict__ order,
                          int32_t* __restrict__ parent,
                          int32_t* __restrict__ crown_blade_id,
                          float* __restrict__ px, float* __restrict__ py, float* __restrict__ pz,
                          float* __restrict__ dirx, float* __restrict__ diry, float* __restrict__ dirz,
                          float* __restrict__ radius, float* __restrict__ length,
                          float* __restrict__ psi_root, float* __restrict__ uptake,
                          const float* __restrict__ crown_x,
                          const float* __restrict__ crown_y,
                          const float* __restrict__ crown_z,
                          const int32_t* __restrict__ blade_ids,
                          uint32_t num_crowns,
                          uint32_t roots_per_crown,
                          float init_rad, float init_len, float default_psi) {
    const uint32_t stride = roots_per_crown + 1;
    const uint32_t total = num_crowns * stride;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    if (idx == 0) {
        *node_count = total;
    }

    const uint32_t crown = idx / stride;
    const uint32_t local = idx % stride;
    const float cx = crown_x[crown];
    const float cy = crown_y[crown];
    const float cz = crown_z[crown];
    crown_blade_id[idx] = blade_ids ? blade_ids[crown] : -1;

    if (local == 0) {
        active[idx] = 1;
        is_tip[idx] = 0;
        order[idx] = 0;
        parent[idx] = -1;
        px[idx] = cx; py[idx] = cy; pz[idx] = cz;
        dirx[idx] = 0.0f; diry[idx] = -1.0f; dirz[idx] = 0.0f;
        radius[idx] = init_rad * 1.3f;
        length[idx] = init_len;
        psi_root[idx] = default_psi;
        uptake[idx] = 0.0f;
        return;
    }

    const float jitter = hash01(idx * 747796405u + 31u) * 0.9f;
    const float angle = (2.0f * kPi * static_cast<float>(local - 1)) / static_cast<float>(roots_per_crown) + jitter;
    const float spread = 0.35f + 0.35f * hash01(idx * 2891336453u + 13u);
    float dx = spread * cosf(angle);
    float dy = -0.85f;
    float dz = spread * sinf(angle);
    const float inv_n = rsqrtf(dx * dx + dy * dy + dz * dz);
    dx *= inv_n; dy *= inv_n; dz *= inv_n;

    active[idx] = 1;
    is_tip[idx] = 1;
    order[idx] = 0;
    parent[idx] = static_cast<int32_t>(crown * stride);
    px[idx] = cx + dx * init_len;
    py[idx] = cy + dy * init_len;
    pz[idx] = cz + dz * init_len;
    dirx[idx] = dx; diry[idx] = dy; dirz[idx] = dz;
    radius[idx] = init_rad;
    length[idx] = init_len;
    psi_root[idx] = default_psi;
    uptake[idx] = 0.0f;
}

// Phase 10: Lolium perenne root tensile strength T_r(d) in MPa (7.92 MPa at d>=0.45 mm -> 365 MPa at 0.10 mm fine roots)
__host__ __device__ __forceinline__ float evalRootTensileStrengthMPa(float diameter_mm) {
    const float d = fmaxf(diameter_mm, 0.08f);
    if (d >= 0.45f) return 7.92f;
    return fminf(365.0f, 7.92f * powf(0.45f / d, 2.54f));
}

__global__ void __launch_bounds__(256)
severOrUprootRootsKernel(const uint32_t* __restrict__ node_count,
                         uint8_t* __restrict__ active,
                         uint8_t* __restrict__ is_tip,
                         uint32_t* __restrict__ free_tail,
                         uint32_t* __restrict__ free_ring,
                         uint32_t ring_mask,
                         const float* __restrict__ px,
                         const float* __restrict__ py,
                         const float* __restrict__ pz,
                         float cx, float cz, float radius_sq, float min_y,
                         bool uproot_all_depths) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *node_count;
    if (i >= n || !active[i]) return;
    const float dx = px[i] - cx;
    const float dz = pz[i] - cz;
    if (dx * dx + dz * dz <= radius_sq) {
        if (uproot_all_depths || py[i] >= min_y) {
            active[i] = 0;
            is_tip[i] = 0;
            pushRootFreeSlot(i, free_tail, free_ring, ring_mask);
        }
    }
}

__global__ void __launch_bounds__(256)
syncRootsWithLiveSurfaceKernel(const uint32_t* __restrict__ node_count,
                               uint8_t* __restrict__ active,
                               uint8_t* __restrict__ is_tip,
                               uint32_t* __restrict__ free_tail,
                               uint32_t* __restrict__ free_ring,
                               uint32_t ring_mask,
                               const float* __restrict__ px,
                               const float* __restrict__ py,
                               const float* __restrict__ pz,
                               const float* __restrict__ surface_y,
                               uint32_t r_nx, uint32_t r_nz,
                               float r_inv_dx, float r_inv_dz) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *node_count;
    if (i >= n || !active[i]) return;

    const int rx = min(max(static_cast<int>(px[i] * r_inv_dx), 0), static_cast<int>(r_nx) - 1);
    const int rz = min(max(static_cast<int>(pz[i] * r_inv_dz), 0), static_cast<int>(r_nz) - 1);
    const float sy = surface_y[static_cast<size_t>(rz) * r_nx + rx];
    // Any root exposed above excavated soil surface is immediately detached with its uprooted crown (zero floating roots!)
    if (py[i] > sy - 0.0012f) {
        active[i] = 0;
        is_tip[i] = 0;
        pushRootFreeSlot(i, free_tail, free_ring, ring_mask);
    }
}

__device__ __forceinline__ float evalAlToxicity(float ph) {
    const float t = fminf(fmaxf((5.5f - ph) / 1.0f, 0.0f), 1.0f);
    return t * t; // Trivalent Al3+ solubilization below pH 5.5
}

__device__ __forceinline__ float evalPhAvailabilityN(float ph) {
    if (ph < 6.0f) return fmaxf(0.30f, 1.0f - (6.0f - ph) * 0.42f);
    if (ph > 7.2f) return fmaxf(0.55f, 1.0f - (ph - 7.2f) * 0.30f);
    return 1.0f;
}

__device__ __forceinline__ float evalPhAvailabilityP(float ph) {
    // Narrow peak at pH 6.5; sharp Al3+/Fe3+ fixation below 5.5 and Ca2+ precipitation above 7.5
    if (ph < 6.5f) return fmaxf(0.12f, 1.0f - (6.5f - ph) * 0.48f);
    return fmaxf(0.18f, 1.0f - (ph - 6.5f) * 0.42f);
}

__device__ __forceinline__ float evalPhAvailabilityK(float ph) {
    if (ph < 5.8f) return fmaxf(0.35f, 1.0f - (5.8f - ph) * 0.45f);
    return 1.0f;
}

__global__ void __launch_bounds__(256)
rootSoilUptakeKernel(const uint32_t* __restrict__ node_count,
                     const uint8_t* __restrict__ active,
                     const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
                     const float* __restrict__ radius, const float* __restrict__ length,
                     float* __restrict__ psi_root,
                     float* __restrict__ uptake_m3_s,
                     float* __restrict__ root_age,
                     float* __restrict__ anoxic_time,
                     float* __restrict__ starvation_time,
                     uint8_t* __restrict__ active_rw,
                     uint8_t* __restrict__ is_tip,
                     uint32_t* __restrict__ free_tail,
                     uint32_t* __restrict__ free_ring,
                     uint32_t ring_mask,
                     const uint8_t* __restrict__ order,
                     const int32_t* __restrict__ parent,
                     const int32_t* __restrict__ crown_blade_id,
                     const float* __restrict__ blade_carbon_export,
                     const uint8_t* __restrict__ blade_active,
                     uint32_t linked_blade_count,
                     float* __restrict__ blade_root_accum,
                     const float* __restrict__ soil_h,
                     const float* __restrict__ soil_theta,
                     const float* __restrict__ soil_o2,
                     const float* __restrict__ soil_ph,
                     float* __restrict__ soil_p,
                     float* __restrict__ soil_k,
                     bool amf_enabled,
                     float* __restrict__ soil_root_sink,
                     float* __restrict__ soil_nitrate,
                     float* __restrict__ soil_bio,
                     float* __restrict__ soil_hum,
                     float* __restrict__ soil_root_rar,
                     float* __restrict__ accum_stats,
                     uint32_t r_nx, uint32_t r_ny, uint32_t r_nz,
                     float r_inv_dx, float r_inv_dy, float r_inv_dz,
                     float voxel_vol_m3,
                     float col_area_m2,
                     float dt_n,
                     float shoot_psi_pa,
                     float shoot_carbon_budget,
                     RootPhysiologyParams phys) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *node_count;
    if (i >= n || !active_rw[i]) return;

    const int rx = min(max(static_cast<int>(px[i] * r_inv_dx), 0), static_cast<int>(r_nx) - 1);
    const int ry = min(max(static_cast<int>(py[i] * r_inv_dy), 0), static_cast<int>(r_ny) - 1);
    const int rz = min(max(static_cast<int>(pz[i] * r_inv_dz), 0), static_cast<int>(r_nz) - 1);
    const size_t vidx = rIdx(rx, ry, rz, r_nx, r_nz);

    const int32_t bid = crown_blade_id ? crown_blade_id[i] : -1;
    const bool has_blade = (bid >= 0 && static_cast<uint32_t>(bid) < linked_blade_count);
    const bool blade_alive = (!has_blade || !blade_active) ? true : (blade_active[bid] == 1);
    const float local_c = (has_blade && blade_carbon_export)
        ? (blade_alive ? blade_carbon_export[bid] : 0.0f)
        : shoot_carbon_budget;

    const float o2 = soil_o2 ? soil_o2[vidx] : 0.20f;
    // Phase 8: Root hypoxia throttling below 5% soil O2
    const float hypoxia_factor = fminf(1.0f, fmaxf(0.05f, o2 / 0.05f));

    if (dt_n > 0.0f) {
        root_age[i] += dt_n;
        if (o2 < 0.02f) {
            anoxic_time[i] += dt_n;
        } else {
            anoxic_time[i] = fmaxf(0.0f, anoxic_time[i] - 0.5f * dt_n);
        }

        // Phase 16: Defoliation / blade death carbon-starvation dieback
        if (!blade_alive || local_c < 0.15f) {
            starvation_time[i] += dt_n * (blade_alive ? 1.0f : 1.5f);
        } else {
            starvation_time[i] = fmaxf(0.0f, starvation_time[i] - 0.5f * dt_n);
        }

        // Anoxic root necrosis, defoliation dieback (fine roots shed first), or fine-root lifespan turnover
        const bool starved_dead = (parent[i] >= 0) &&
            ((order[i] >= 1 && starvation_time[i] >= 12.0f) ||
             (order[i] == 0 && starvation_time[i] >= (blade_alive ? 28.0f : 16.0f)));
        const bool necrotic = (parent[i] >= 0) &&
            ((anoxic_time[i] >= 8.0f) || starved_dead ||
             (!is_tip[i] && order[i] >= 1 && root_age[i] >= phys.root_lifespan_s));
        if (necrotic) {
            active_rw[i] = 0;
            is_tip[i] = 0;
            uptake_m3_s[i] = 0.0f;
            pushRootFreeSlot(i, free_tail, free_ring, ring_mask);
            if (soil_bio && soil_hum) {
                const float root_vol = kPi * radius[i] * radius[i] * length[i];
                const float root_c_kg = root_vol * 220.0f;
                const float conc_c = root_c_kg / fmaxf(voxel_vol_m3, 1e-12f);
                atomicAdd(&soil_bio[vidx], conc_c * 0.46f);
                atomicAdd(&soil_hum[vidx], conc_c * 0.54f);
            }
            return;
        }
    }

    const float h_soil = soil_h[vidx];
    const float psi_soil_pa = h_soil * kRhoG;
    const float psi_r = shoot_psi_pa;
    psi_root[i] = psi_r;

    const float area_m2 = 2.0f * kPi * radius[i] * length[i];
    const float q_m3_s = phys.radial_conductance_m_pa_s * hypoxia_factor * area_m2 * fmaxf(0.0f, psi_soil_pa - psi_r);
    uptake_m3_s[i] = q_m3_s;

    if (q_m3_s > 0.0f) {
        const float sink_rate = q_m3_s / fmaxf(voxel_vol_m3, 1e-12f);
        atomicAdd(&soil_root_sink[vidx], sink_rate);
    }

    const float local_ph = soil_ph ? soil_ph[vidx] : 6.5f;
    const float f_n_ph = evalPhAvailabilityN(local_ph);
    const float f_p_ph = evalPhAvailabilityP(local_ph);
    const float f_k_ph = evalPhAvailabilityK(local_ph);

    // Michaelis-Menten active root nitrate uptake (throttled by root O2 hypoxia & soil pH!)
    const float raw_n = soil_nitrate[vidx];
    const float conc = (isfinite(raw_n) && raw_n > 0.0f) ? raw_n : 0.0f;
    float n_uptake_s = 0.0f;
    if (conc > 1e-6f && dt_n > 0.0f) {
        n_uptake_s = phys.nitrate_vmax_mol_m2_s * hypoxia_factor * f_n_ph * area_m2 * (conc / (phys.nitrate_km_mol_m3 + conc));
        if (!isfinite(n_uptake_s)) n_uptake_s = 0.0f;
        const float dconc = fminf((n_uptake_s * dt_n) / fmaxf(voxel_vol_m3, 1e-12f), conc * 0.1f);
        if (dconc > 0.0f) atomicAdd(&soil_nitrate[vidx], -dconc);
    }

    // Orthophosphate P uptake + Arbuscular Mycorrhizal Fungi (AMF) extraradical hyphal foraging
    const float local_p = (soil_p && isfinite(soil_p[vidx])) ? fmaxf(0.0f, soil_p[vidx]) : 1.0f;
    const float local_k = (soil_k && isfinite(soil_k[vidx])) ? fmaxf(0.0f, soil_k[vidx]) : 1.0f;
    const float amf_o2 = fminf(1.0f, fmaxf(0.0f, (o2 - 0.04f) / 0.12f));
    const float amf_ph = fmaxf(0.15f, 1.0f - fabsf(local_ph - 6.5f) * 0.42f);
    // Plants actively recruit AMF under low-to-moderate P, downregulate under excessive P
    const float amf_demand = fminf(1.0f, fmaxf(0.25f, 1.20f - 0.45f * local_p));
    const float amf_col = amf_enabled ? (amf_o2 * amf_ph * amf_demand) : 0.0f;

    float eff_p = local_p;
    if (soil_p && amf_col > 0.05f) {
        // Extraradical hyphae explore neighboring soil pores past the local P depletion zone
        const int xm = max(rx - 1, 0), xp = min(rx + 1, static_cast<int>(r_nx) - 1);
        const int ym = max(ry - 1, 0), yp = min(ry + 1, static_cast<int>(r_ny) - 1);
        const int zm = max(rz - 1, 0), zp = min(rz + 1, static_cast<int>(r_nz) - 1);
        const float nb_p = (soil_p[rIdx(xm, ry, rz, r_nx, r_nz)] + soil_p[rIdx(xp, ry, rz, r_nx, r_nz)] +
                            soil_p[rIdx(rx, ym, rz, r_nx, r_nz)] + soil_p[rIdx(rx, yp, rz, r_nx, r_nz)] +
                            soil_p[rIdx(rx, ry, zm, r_nx, r_nz)] + soil_p[rIdx(rx, ry, zp, r_nx, r_nz)]) * (1.0f / 6.0f);
        eff_p = fmaxf(local_p, nb_p) * (1.0f + 1.4f * amf_col);
    }
    const float p_avail = fminf(1.5f, eff_p * f_p_ph * hypoxia_factor);
    const float k_avail = fminf(1.5f, local_k * f_k_ph * hypoxia_factor);
    if (soil_p && local_p > 1e-4f && dt_n > 0.0f) {
        atomicAdd(&soil_p[vidx], -fminf(local_p * 0.02f, 2.0e-5f * dt_n));
    }
    if (soil_k && local_k > 1e-4f && dt_n > 0.0f) {
        atomicAdd(&soil_k[vidx], -fminf(local_k * 0.015f, 1.5e-5f * dt_n));
    }

    // Phase 8: Rhizodeposition (root exudation of shoot-derived carbon into rhizosphere soil_bio)
    if (dt_n > 0.0f && local_c > 0.05f && soil_bio) {
        const float exud_c = phys.root_exudation_rate * fminf(local_c, 1.5f) * area_m2 * dt_n;
        atomicAdd(&soil_bio[vidx], exud_c / fmaxf(voxel_vol_m3, 1e-12f));
    }

    // Phase 10: Accumulate Wu-Waldron Root Area Ratio (RAR) per column for cohesive turf mat shear strength!
    if (soil_root_rar && col_area_m2 > 1e-10f) {
        const float cross_area = kPi * radius[i] * radius[i];
        atomicAdd(&soil_root_rar[static_cast<size_t>(rz) * r_nx + rx], cross_area / col_area_m2);
    }

    if (has_blade && blade_root_accum) {
        const size_t b_off = static_cast<size_t>(bid) * 5u;
        atomicAdd(&blade_root_accum[b_off + 0u], psi_soil_pa * area_m2);
        atomicAdd(&blade_root_accum[b_off + 1u], area_m2);
        atomicAdd(&blade_root_accum[b_off + 2u], n_uptake_s);
        atomicAdd(&blade_root_accum[b_off + 3u], o2 * area_m2);
        atomicAdd(&blade_root_accum[b_off + 4u], 1.0f);
    }

    atomicAdd(&accum_stats[0], q_m3_s);
    atomicAdd(&accum_stats[1], psi_soil_pa * area_m2);
    atomicAdd(&accum_stats[2], area_m2);
    atomicAdd(&accum_stats[3], n_uptake_s);
    atomicAdd(&accum_stats[4], soil_theta[vidx] * area_m2);
    atomicAdd(&accum_stats[5], o2 * area_m2);
    atomicAdd(&accum_stats[6], 1.0f);
    atomicAdd(&accum_stats[7], local_ph * area_m2);
    atomicAdd(&accum_stats[8], p_avail * area_m2);
    atomicAdd(&accum_stats[9], k_avail * area_m2);
    atomicAdd(&accum_stats[10], amf_col * area_m2);
}

__global__ void __launch_bounds__(256)
finalizeBladeRootFeedbackKernel(const float* __restrict__ blade_root_accum,
                                float* __restrict__ blade_water_psi_pa,
                                float* __restrict__ blade_nitrate_s,
                                float* __restrict__ blade_o2_frac,
                                uint32_t linked_blade_count,
                                float fallback_psi_pa,
                                float fallback_nitrate_s,
                                float fallback_o2_frac) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= linked_blade_count) return;
    const size_t off = static_cast<size_t>(b) * 5u;
    const float area = blade_root_accum[off + 1u];
    const float cnt  = blade_root_accum[off + 4u];
    if (cnt >= 0.5f && area > 1e-12f) {
        const float psi_soil = blade_root_accum[off + 0u] / area;
        // Real root-area hydraulic conductance limit: a tiny stub cannot sustain full shoot transpiration!
        const float area_ratio = fminf(1.0f, area / 1.5e-5f);
        blade_water_psi_pa[b] = psi_soil - (1.0f - area_ratio) * 0.65e6f;
        blade_nitrate_s[b]    = blade_root_accum[off + 2u];
        blade_o2_frac[b]      = blade_root_accum[off + 3u] / area;
    } else {
        // Zero live roots -> lethal hydraulic drought failure (a rootless blade cannot stay alive!)
        blade_water_psi_pa[b] = -2.5e6f;
        blade_nitrate_s[b]    = 0.0f;
        blade_o2_frac[b]      = fallback_o2_frac;
    }
}

__global__ void __launch_bounds__(256)
rootTipGrowthKernel(uint32_t* __restrict__ node_count,
                    uint32_t max_nodes,
                    uint32_t current_n,
                    uint32_t* __restrict__ free_head,
                    uint32_t cached_free_tail,
                    const uint32_t* __restrict__ free_ring,
                    uint32_t ring_mask,
                    uint8_t* __restrict__ active,
                    uint8_t* __restrict__ is_tip,
                    uint8_t* __restrict__ order,
                    int32_t* __restrict__ parent,
                    int32_t* __restrict__ crown_blade_id,
                    float* __restrict__ px, float* __restrict__ py, float* __restrict__ pz,
                    float* __restrict__ dirx, float* __restrict__ diry, float* __restrict__ dirz,
                    float* __restrict__ radius, float* __restrict__ length,
                    float* __restrict__ psi_root, float* __restrict__ uptake,
                    float* __restrict__ root_age, float* __restrict__ anoxic_time,
                    float* __restrict__ starvation_time,
                    const float* __restrict__ blade_carbon_export,
                    const uint8_t* __restrict__ blade_active,
                    uint32_t linked_blade_count,
                    const float* __restrict__ soil_theta,
                    const float* __restrict__ soil_humus,
                    const float* __restrict__ soil_o2,
                    const float* __restrict__ soil_ph,
                    const float* __restrict__ soil_compaction,
                    uint32_t r_nx, uint32_t r_ny, uint32_t r_nz,
                    float r_inv_dx, float r_inv_dy, float r_inv_dz,
                    float domain_w, float domain_d, float domain_l,
                    float dt,
                    float soil_rho_b,
                    float soil_om_pct,
                    float shoot_carbon_budget,
                    RootPhysiologyParams phys) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= current_n || !active[i] || !is_tip[i]) return;

    const float x = px[i], y = py[i], z = pz[i];
    const int rx = min(max(static_cast<int>(x * r_inv_dx), 0), static_cast<int>(r_nx) - 1);
    const int ry = min(max(static_cast<int>(y * r_inv_dy), 0), static_cast<int>(r_ny) - 1);
    const int rz = min(max(static_cast<int>(z * r_inv_dz), 0), static_cast<int>(r_nz) - 1);

    // Sample local 3D moisture gradient grad(theta) for hydrotropism (roots steer toward water!)
    const int xm = max(rx - 1, 0), xp = min(rx + 1, static_cast<int>(r_nx) - 1);
    const int ym = max(ry - 1, 0), yp = min(ry + 1, static_cast<int>(r_ny) - 1);
    const int zm = max(rz - 1, 0), zp = min(rz + 1, static_cast<int>(r_nz) - 1);

    const float gx = soil_theta[rIdx(xp, ry, rz, r_nx, r_nz)] - soil_theta[rIdx(xm, ry, rz, r_nx, r_nz)];
    const float gy = soil_theta[rIdx(rx, yp, rz, r_nx, r_nz)] - soil_theta[rIdx(rx, ym, rz, r_nx, r_nz)];
    const float gz = soil_theta[rIdx(rx, ry, zp, r_nx, r_nz)] - soil_theta[rIdx(rx, ry, zm, r_nx, r_nz)];

    // Blend current heading + order-dependent gravitropism (main axes plunge, laterals spread plagiotropically)
    // + hydrotropism (+grad(theta)) + organic soil-pore tortuosity
    const float grav_scale = (order[i] == 0) ? 0.85f : ((order[i] == 1) ? 0.14f : 0.04f);
    const float jx = (hash01(i * 747796405u + 11u) - 0.5f) * 0.14f;
    const float jy = (hash01(i * 2891336453u + 17u) - 0.5f) * 0.08f;
    const float jz = (hash01(i * 1013904223u + 23u) - 0.5f) * 0.14f;
    float dx = dirx[i] + phys.hydrotropism_weight * gx + jx;
    float dy = diry[i] - phys.gravitropism_weight * 0.08f * grav_scale + phys.hydrotropism_weight * gy + jy;
    float dz = dirz[i] + phys.hydrotropism_weight * gz + jz;
    // Prevent lateral roots from growing up out of the soil surface
    if (y > domain_d * 0.76f && dy > -0.05f) dy = -0.05f;
    const float inv_norm = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-12f);
    dx *= inv_norm; dy *= inv_norm; dz *= inv_norm;

    dirx[i] = dx; diry[i] = dy; dirz[i] = dz;

    // Stop elongating only at the bottom floor; deflect along terrarium side walls like real roots in a pot
    const float margin = 0.002f;
    if (y <= margin + 0.002f) {
        is_tip[i] = 0;
        return;
    }
    if ((x <= margin && dx < 0.0f) || (x >= domain_w - margin && dx > 0.0f)) {
        dx = -dx * 0.25f;
        dy = fminf(dy, -0.65f);
    }
    if ((z <= margin && dz < 0.0f) || (z >= domain_l - margin && dz > 0.0f)) {
        dz = -dz * 0.25f;
        dy = fminf(dy, -0.65f);
    }

    // Phase 7 & 10: Soil mechanical penetration resistance PR (MPa) including stomped compaction -> 0 at PR >= 2.0 MPa
    const size_t cidx = rIdx(rx, ry, rz, r_nx, r_nz);
    const float local_theta = soil_theta[cidx];
    const float local_om = soil_om_pct + (soil_humus ? soil_humus[cidx] * 2.0f : 0.0f);
    const float local_rho_b = soil_rho_b + (soil_compaction ? soil_compaction[static_cast<size_t>(rz) * r_nx + rx] : 0.0f);
    const float pr_mpa = evalPenetrationResistanceMPa(local_theta, local_rho_b, local_om);
    const float mech_factor = fmaxf(0.0f, 1.0f - pr_mpa * 0.5f); // 0 at PR >= 2.0 MPa

    // Phase 8 & 16: Root hypoxia (O2 < 5%) + per-blade shoot-to-root phloem carbon allocation gate
    const int32_t bid = crown_blade_id ? crown_blade_id[i] : -1;
    const bool has_blade = (bid >= 0 && static_cast<uint32_t>(bid) < linked_blade_count);
    const bool blade_alive = (!has_blade || !blade_active) ? true : (blade_active[bid] == 1);
    const float local_c = (has_blade && blade_carbon_export)
        ? (blade_alive ? blade_carbon_export[bid] : 0.0f)
        : shoot_carbon_budget;

    const float local_o2 = soil_o2 ? soil_o2[cidx] : 0.20f;
    const float o2_growth = fminf(1.0f, fmaxf(0.0f, (local_o2 - 0.015f) / 0.035f));
    // Aluminum (Al3+) toxicity below pH 5.5 rigidifies root apex pectin and stunts elongation!
    const float local_ph = soil_ph ? soil_ph[cidx] : 6.5f;
    const float al_factor = 1.0f - 0.92f * evalAlToxicity(local_ph);
    // Severe defoliation (< 0.25) halts root elongation (Lolium perenne 24-48h post-mowing root halt)
    const float c_gate = (local_c < 0.25f) ? 0.0f : fminf(1.5f, local_c);
    const float total_growth_scale = mech_factor * o2_growth * al_factor * c_gate;
    if (total_growth_scale <= 1.0e-4f) {
        return; // Soil too hard, anoxic, or shoot carbon-starved; resumes if conditions improve!
    }

    // Per-organism DNA vigor & natural root plasticity (0.75x..1.35x) from owning blade_id
    const float dna_vigor = (bid >= 0) ? (0.75f + 0.60f * hash01(static_cast<uint32_t>(bid) * 2654435761u + 7u)) : 1.0f;
    const float raw_dl = fminf(phys.growth_rate_m_s * total_growth_scale * dna_vigor * dt, 0.0005f);
    const float remain = fmaxf(0.0f, phys.segment_split_len_m - length[i]);
    const float dl = fminf(raw_dl, remain);
    const float new_len = length[i] + dl;

    const float nx_pos = fminf(fmaxf(x + dx * dl, margin), domain_w - margin);
    const float ny_pos = fminf(fmaxf(y + dy * dl, margin), domain_d - margin);
    const float nz_pos = fminf(fmaxf(z + dz * dl, margin), domain_l - margin);

    px[i] = nx_pos;
    py[i] = ny_pos;
    pz[i] = nz_pos;
    length[i] = new_len;

    // When segment reaches split threshold, spawn new apical meristem child ahead
    if (new_len >= phys.segment_split_len_m - 1e-6f) {
        is_tip[i] = 0; // Always stop parent tip here so it can never keep stretching!
        uint32_t child = 0;
        if (popOrAllocRootSlot(free_head, cached_free_tail, free_ring, ring_mask, node_count, max_nodes, child)) {
            active[child] = 1;
            is_tip[child] = 1;
            order[child] = order[i];
            parent[child] = static_cast<int32_t>(i);
            if (crown_blade_id) crown_blade_id[child] = bid;
            px[child] = nx_pos;
            py[child] = ny_pos;
            pz[child] = nz_pos;
            dirx[child] = dx;
            diry[child] = dy;
            dirz[child] = dz;
            radius[child] = fmaxf(radius[i] * 0.97f, 0.045e-3f);
            length[child] = 0.2f * phys.segment_split_len_m;
            psi_root[child] = psi_root[i];
            uptake[child] = 0.0f;
            root_age[child] = 0.0f;
            anoxic_time[child] = 0.0f;
            if (starvation_time) starvation_time[child] = 0.0f;

            // Lolium perenne fibrous branching up to 3rd-order fine laterals; denser in upper 10-12 cm topsoil
            // Throttle fine lateral branching as GPU pool nears capacity (accounting for recycled free slots!)
            const uint32_t free_avail = (free_head && static_cast<int32_t>(cached_free_tail - *free_head) > 0)
                ? static_cast<uint32_t>(cached_free_tail - *free_head) : 0u;
            const uint32_t used_est = (*node_count > free_avail) ? (*node_count - free_avail) : 0u;
            const float pool_fill = static_cast<float>(used_est) / static_cast<float>(max_nodes);
            const float pool_branch_gate = (pool_fill < 0.70f) ? 1.0f : fmaxf(0.0f, (0.92f - pool_fill) / 0.22f);
            const float depth_from_top = fmaxf(0.0f, domain_d * 0.78f - ny_pos);
            const float depth_branch_scale = (depth_from_top < 0.10f) ? 1.35f : 0.40f;
            const float order_branch_scale = (order[i] == 0) ? 1.0f : ((order[i] == 1) ? 0.55f : 0.28f);
            const float eff_branch_prob = fminf(0.55f, phys.lateral_branch_prob * depth_branch_scale * order_branch_scale * pool_branch_gate * dna_vigor);
            if (order[i] < 3 && hash01(child * 2654435761u) < eff_branch_prob) {
                uint32_t lat = 0;
                if (popOrAllocRootSlot(free_head, cached_free_tail, free_ring, ring_mask, node_count, max_nodes, lat)) {
                    const float ang = hash01(lat * 1013904223u) * 2.0f * kPi;
                    float ldx = cosf(ang) * 0.96f;
                    float ldy = -0.10f - 0.18f * hash01(lat * 747796405u);
                    float ldz = sinf(ang) * 0.96f;
                    const float linv = rsqrtf(ldx * ldx + ldy * ldy + ldz * ldz);
                    ldx *= linv; ldy *= linv; ldz *= linv;

                    const uint8_t lat_ord = static_cast<uint8_t>(order[i] + 1);
                    const float taper = (lat_ord == 1) ? 0.48f : ((lat_ord == 2) ? 0.60f : 0.70f);
                    const float min_r = (lat_ord == 1) ? 0.085e-3f : ((lat_ord == 2) ? 0.055e-3f : 0.042e-3f);

                    active[lat] = 1;
                    is_tip[lat] = 1;
                    order[lat] = lat_ord;
                    parent[lat] = static_cast<int32_t>(i);
                    if (crown_blade_id) crown_blade_id[lat] = bid;
                    px[lat] = nx_pos;
                    py[lat] = ny_pos;
                    pz[lat] = nz_pos;
                    dirx[lat] = ldx;
                    diry[lat] = ldy;
                    dirz[lat] = ldz;
                    radius[lat] = fmaxf(radius[i] * taper, min_r);
                    length[lat] = 0.2f * phys.segment_split_len_m;
                    psi_root[lat] = psi_root[i];
                    uptake[lat] = 0.0f;
                    root_age[lat] = 0.0f;
                    anoxic_time[lat] = 0.0f;
                    if (starvation_time) starvation_time[lat] = 0.0f;
                }
            }
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Host Implementation
// ---------------------------------------------------------------------------
RootSystemSim::RootSystemSim(const RootSystemConfig& cfg, const RootPhysiologyParams& phys)
    : cfg_(cfg), phys_(phys) {
    if (cfg_.max_nodes < cfg_.initial_roots + 2) {
        throw std::invalid_argument("RootSystemSim: max_nodes too small");
    }
    const size_t cap = cfg_.max_nodes;
    uint32_t rcap = 1024u;
    while (rcap < cfg_.max_nodes) rcap <<= 1u;
    free_ring_cap_ = rcap;

    d_node_count_.allocate(1);
    d_free_ring_.allocate(free_ring_cap_);
    d_free_head_.allocate(1);
    d_free_tail_.allocate(1);
    d_active_.allocate(cap);
    d_is_tip_.allocate(cap);
    d_order_.allocate(cap);
    d_parent_.allocate(cap);
    d_crown_blade_id_.allocate(cap);
    d_px_.allocate(cap); d_py_.allocate(cap); d_pz_.allocate(cap);
    d_dirx_.allocate(cap); d_diry_.allocate(cap); d_dirz_.allocate(cap);
    d_radius_.allocate(cap);
    d_length_.allocate(cap);
    d_psi_root_.allocate(cap);
    d_uptake_m3_s_.allocate(cap);
    d_root_age_.allocate(cap);
    d_anoxic_time_.allocate(cap);
    d_starvation_time_.allocate(cap);
    d_accum_stats_.allocate(11);
}

void RootSystemSim::setLinkedBladeCapacity(uint32_t num_blades) {
    if (num_blades == 0 || num_blades == linked_blade_capacity_) return;
    linked_blade_capacity_ = num_blades;
    d_blade_root_accum_.allocate(static_cast<size_t>(num_blades) * 5u);
    d_blade_water_psi_pa_.allocate(num_blades);
    d_blade_nitrate_s_.allocate(num_blades);
    d_blade_o2_frac_.allocate(num_blades);
}

void RootSystemSim::initializeCrown(float cx, float cy, float cz, cudaStream_t stream) {
    d_free_head_.zeroAsync(stream);
    d_free_tail_.zeroAsync(stream);
    d_active_.zeroAsync(stream);
    d_is_tip_.zeroAsync(stream);
    d_root_age_.zeroAsync(stream);
    d_anoxic_time_.zeroAsync(stream);
    d_starvation_time_.zeroAsync(stream);

    constexpr uint32_t kThreads = 256;
    const uint32_t blocks = (cfg_.initial_roots + 1 + kThreads - 1) / kThreads;
    initCrownRootsKernel<<<blocks, kThreads, 0, stream>>>(
        d_node_count_.data(), d_active_.data(), d_is_tip_.data(), d_order_.data(), d_parent_.data(),
        d_crown_blade_id_.data(),
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_dirx_.data(), d_diry_.data(), d_dirz_.data(),
        d_radius_.data(), d_length_.data(), d_psi_root_.data(), d_uptake_m3_s_.data(),
        cfg_.initial_roots, cx, cy, cz, cfg_.initial_radius_m,
        0.5f * phys_.segment_split_len_m, phys_.default_root_psi_pa);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void RootSystemSim::initializeMultipleCrowns(const std::vector<float>& cx,
                                             const std::vector<float>& cy,
                                             const std::vector<float>& cz,
                                             uint32_t roots_per_crown,
                                             cudaStream_t stream,
                                             const std::vector<int32_t>& blade_ids) {
    const uint32_t num_crowns = static_cast<uint32_t>(cx.size());
    if (num_crowns == 0 || cy.size() != num_crowns || cz.size() != num_crowns || roots_per_crown == 0) {
        throw std::invalid_argument("RootSystemSim::initializeMultipleCrowns: invalid crown arrays");
    }
    if (!blade_ids.empty() && blade_ids.size() != num_crowns) {
        throw std::invalid_argument("RootSystemSim::initializeMultipleCrowns: blade_ids size mismatch");
    }
    const uint32_t total = num_crowns * (roots_per_crown + 1);
    if (total > cfg_.max_nodes) {
        throw std::invalid_argument("RootSystemSim::initializeMultipleCrowns: exceeds max_nodes");
    }

    d_free_head_.zeroAsync(stream);
    d_free_tail_.zeroAsync(stream);
    d_active_.zeroAsync(stream);
    d_is_tip_.zeroAsync(stream);
    d_root_age_.zeroAsync(stream);
    d_anoxic_time_.zeroAsync(stream);
    d_starvation_time_.zeroAsync(stream);

    DeviceBuffer<float> d_cx(num_crowns), d_cy(num_crowns), d_cz(num_crowns);
    d_cx.uploadAsync(cx.data(), num_crowns, stream);
    d_cy.uploadAsync(cy.data(), num_crowns, stream);
    d_cz.uploadAsync(cz.data(), num_crowns, stream);

    DeviceBuffer<int32_t> d_bids;
    if (!blade_ids.empty()) {
        d_bids.allocate(num_crowns);
        d_bids.uploadAsync(blade_ids.data(), num_crowns, stream);
    }

    constexpr uint32_t kThreads = 256;
    const uint32_t blocks = (total + kThreads - 1) / kThreads;
    initMultiCrownRootsKernel<<<blocks, kThreads, 0, stream>>>(
        d_node_count_.data(), d_active_.data(), d_is_tip_.data(), d_order_.data(), d_parent_.data(),
        d_crown_blade_id_.data(),
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_dirx_.data(), d_diry_.data(), d_dirz_.data(),
        d_radius_.data(), d_length_.data(), d_psi_root_.data(), d_uptake_m3_s_.data(),
        d_cx.data(), d_cy.data(), d_cz.data(),
        blade_ids.empty() ? nullptr : d_bids.data(),
        num_crowns, roots_per_crown, cfg_.initial_radius_m,
        0.5f * phys_.segment_split_len_m, phys_.default_root_psi_pa);
    GRASS_CUDA_CHECK(cudaGetLastError());
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

RootSystemSim::CouplingResult RootSystemSim::stepCoupled(float dt_seconds,
                                                         float shoot_transpiration_psi_pa,
                                                         RichardsSolver3D& richards,
                                                         cudaStream_t stream,
                                                         float shoot_carbon_budget,
                                                         const float* blade_carbon_export,
                                                         const uint8_t* blade_active,
                                                         uint32_t linked_blade_count,
                                                         bool amf_enabled) {
    richards.clearRootSink(stream);
    GRASS_CUDA_CHECK(cudaMemsetAsync(
        richards.rootRarDevicePtr(), 0,
        static_cast<size_t>(richards.config().nx) * richards.config().nz * sizeof(float), stream));
    d_accum_stats_.zeroAsync(stream);
    const uint32_t eff_linked = (linked_blade_count > 0 && linked_blade_count <= linked_blade_capacity_)
        ? linked_blade_count : 0u;
    if (eff_linked > 0) {
        d_blade_root_accum_.zeroAsync(stream);
    }

    const auto& rcfg = richards.config();
    const float voxel_vol = rcfg.dx * rcfg.dy * rcfg.dz;
    const float col_area = rcfg.dx * rcfg.dz;

    constexpr uint32_t kThreads = 256;
    const uint32_t max_blocks = (cfg_.max_nodes + kThreads - 1) / kThreads;
    const uint32_t ring_mask = free_ring_cap_ - 1u;

    rootSoilUptakeKernel<<<max_blocks, kThreads, 0, stream>>>(
        d_node_count_.data(), d_active_.data(),
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_radius_.data(), d_length_.data(),
        d_psi_root_.data(), d_uptake_m3_s_.data(),
        d_root_age_.data(), d_anoxic_time_.data(), d_starvation_time_.data(),
        d_active_.data(), d_is_tip_.data(),
        d_free_tail_.data(), d_free_ring_.data(), ring_mask,
        d_order_.data(), d_parent_.data(),
        d_crown_blade_id_.data(), blade_carbon_export, blade_active, eff_linked,
        eff_linked > 0 ? d_blade_root_accum_.data() : nullptr,
        richards.headDevicePtr(), richards.thetaDevicePtr(), richards.o2DevicePtr(),
        richards.phDevicePtr(), richards.phosphorusDevicePtr(), richards.potassiumDevicePtr(),
        amf_enabled,
        richards.rootSinkDevicePtr(), richards.nitrateDevicePtr(),
        richards.bioDevicePtr(), richards.humusDevicePtr(), richards.rootRarDevicePtr(),
        d_accum_stats_.data(),
        rcfg.nx, rcfg.ny, rcfg.nz,
        1.0f / rcfg.dx, 1.0f / rcfg.dy, 1.0f / rcfg.dz,
        voxel_vol, col_area, dt_seconds, shoot_transpiration_psi_pa, shoot_carbon_budget, phys_);
    GRASS_CUDA_CHECK(cudaGetLastError());

    uint32_t current_n = 0;
    uint32_t cached_tail = 0;
    d_node_count_.downloadAsync(&current_n, 1, stream);
    d_free_tail_.downloadAsync(&cached_tail, 1, stream);
    float stats[11] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    d_accum_stats_.downloadAsync(stats, 11, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));

    current_n = (current_n < cfg_.max_nodes) ? current_n : cfg_.max_nodes;

    if (eff_linked > 0) {
        const float mean_psi = (stats[2] > 1e-12f) ? (stats[1] / stats[2]) : phys_.default_root_psi_pa;
        const float mean_o2  = (stats[2] > 1e-12f) ? (stats[5] / stats[2]) : 0.20f;
        const uint32_t b_blocks = (eff_linked + kThreads - 1) / kThreads;
        finalizeBladeRootFeedbackKernel<<<b_blocks, kThreads, 0, stream>>>(
            d_blade_root_accum_.data(),
            d_blade_water_psi_pa_.data(),
            d_blade_nitrate_s_.data(),
            d_blade_o2_frac_.data(),
            eff_linked,
            mean_psi,
            0.0f,
            mean_o2);
        GRASS_CUDA_CHECK(cudaGetLastError());
    }

    if (dt_seconds > 0.0f && current_n > 0) {
        const auto& sp = richards.params();
        const uint32_t growth_blocks = (current_n + kThreads - 1) / kThreads;
        rootTipGrowthKernel<<<growth_blocks, kThreads, 0, stream>>>(
            d_node_count_.data(), cfg_.max_nodes, current_n,
            d_free_head_.data(), cached_tail, d_free_ring_.data(), ring_mask,
            d_active_.data(), d_is_tip_.data(), d_order_.data(), d_parent_.data(),
            d_crown_blade_id_.data(),
            d_px_.data(), d_py_.data(), d_pz_.data(),
            d_dirx_.data(), d_diry_.data(), d_dirz_.data(),
            d_radius_.data(), d_length_.data(), d_psi_root_.data(), d_uptake_m3_s_.data(),
            d_root_age_.data(), d_anoxic_time_.data(), d_starvation_time_.data(),
            blade_carbon_export, blade_active, eff_linked,
            richards.thetaDevicePtr(), richards.humusDevicePtr(), richards.o2DevicePtr(),
            richards.phDevicePtr(), richards.compactionDevicePtr(),
            rcfg.nx, rcfg.ny, rcfg.nz,
            1.0f / rcfg.dx, 1.0f / rcfg.dy, 1.0f / rcfg.dz,
            cfg_.domain_width_m, cfg_.domain_depth_m, cfg_.domain_length_m,
            dt_seconds, sp.bulk_density_g_cm3, sp.organic_matter_pct, shoot_carbon_budget, phys_);
        GRASS_CUDA_CHECK(cudaGetLastError());
    }

    CouplingResult res{};
    res.total_uptake_m3_s = static_cast<double>(stats[0]);
    res.effective_crown_psi_pa = (stats[2] > 1e-12f) ? (stats[1] / stats[2]) : phys_.default_root_psi_pa;
    res.total_nitrate_uptake_s = static_cast<double>(stats[3]);
    res.mean_rootzone_theta = (stats[2] > 1e-12f) ? (stats[4] / stats[2]) : 0.30f;
    res.mean_rootzone_o2 = (stats[2] > 1e-12f) ? (stats[5] / stats[2]) : 0.20f;
    res.mean_soil_ph = (stats[2] > 1e-12f) ? (stats[7] / stats[2]) : 6.5f;
    res.mean_p_avail = (stats[2] > 1e-12f) ? (stats[8] / stats[2]) : 1.0f;
    res.mean_k_avail = (stats[2] > 1e-12f) ? (stats[9] / stats[2]) : 1.0f;
    res.mean_amf_colonization = (stats[2] > 1e-12f) ? (stats[10] / stats[2]) : 0.65f;
    res.active_root_nodes = static_cast<uint32_t>(stats[6] + 0.5f);
    return res;
}

float RootSystemSim::evalPenetrationResistanceMPaHost(float theta_v, float rho_b_g_cm3, float om_pct) {
    return evalPenetrationResistanceMPa(theta_v, rho_b_g_cm3, om_pct);
}

float RootSystemSim::evalRootTensileStrengthMPaHost(float diameter_mm) {
    return evalRootTensileStrengthMPa(diameter_mm);
}

void RootSystemSim::severRootsInCylinder(float cx_m, float cz_m, float radius_m, float min_y_m, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    const uint32_t blocks = (cfg_.max_nodes + kThreads - 1) / kThreads;
    severOrUprootRootsKernel<<<blocks, kThreads, 0, stream>>>(
        d_node_count_.data(), d_active_.data(), d_is_tip_.data(),
        d_free_tail_.data(), d_free_ring_.data(), free_ring_cap_ - 1u,
        d_px_.data(), d_py_.data(), d_pz_.data(),
        cx_m, cz_m, radius_m * radius_m, min_y_m, false);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void RootSystemSim::uprootRootsInCylinder(float cx_m, float cz_m, float radius_m, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    const uint32_t blocks = (cfg_.max_nodes + kThreads - 1) / kThreads;
    severOrUprootRootsKernel<<<blocks, kThreads, 0, stream>>>(
        d_node_count_.data(), d_active_.data(), d_is_tip_.data(),
        d_free_tail_.data(), d_free_ring_.data(), free_ring_cap_ - 1u,
        d_px_.data(), d_py_.data(), d_pz_.data(),
        cx_m, cz_m, radius_m * radius_m, 0.0f, true);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void RootSystemSim::syncWithLiveSoilSurface(const RichardsSolver3D& richards, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    const uint32_t blocks = (cfg_.max_nodes + kThreads - 1) / kThreads;
    const auto& rcfg = richards.config();
    syncRootsWithLiveSurfaceKernel<<<blocks, kThreads, 0, stream>>>(
        d_node_count_.data(), d_active_.data(), d_is_tip_.data(),
        d_free_tail_.data(), d_free_ring_.data(), free_ring_cap_ - 1u,
        d_px_.data(), d_py_.data(), d_pz_.data(),
        richards.surfaceHeightDevicePtr(), rcfg.nx, rcfg.nz, 1.0f / rcfg.dx, 1.0f / rcfg.dz);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void RootSystemSim::spawnSeedlingRootsAt(const std::vector<float>& cx,
                                         const std::vector<float>& cy,
                                         const std::vector<float>& cz,
                                         cudaStream_t stream,
                                         const std::vector<int32_t>& blade_ids) {
    spawnNodalRootsForBlades(cx, cy, cz, blade_ids, 1u, stream);
}

void RootSystemSim::spawnNodalRootsForBlades(const std::vector<float>& cx,
                                             const std::vector<float>& cy,
                                             const std::vector<float>& cz,
                                             const std::vector<int32_t>& blade_ids,
                                             uint32_t roots_per_crown,
                                             cudaStream_t stream) {
    if (cx.empty() || cx.size() != cy.size() || cx.size() != cz.size() || roots_per_crown == 0u) return;
    uint32_t cur_count = 0;
    d_node_count_.downloadAsync(&cur_count, 1, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));

    const uint32_t stride = roots_per_crown + 1u;
    const uint32_t needed = static_cast<uint32_t>(cx.size()) * stride;
    if (cur_count + stride > cfg_.max_nodes) {
        // Pool full: pop recycled dead root slots directly from the lock-free GPU free-list ring buffer
        // so rootTipGrowthKernel can NEVER double-allocate or overwrite newly spawned seedling roots!
        uint32_t f_head = 0, f_tail = 0;
        d_free_head_.downloadAsync(&f_head, 1, stream);
        d_free_tail_.downloadAsync(&f_tail, 1, stream);
        GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));

        const uint32_t avail = static_cast<uint32_t>(f_tail - f_head);
        const uint32_t take = (avail < needed) ? avail : needed;
        if (take < stride) return;

        const uint32_t ring_mask = free_ring_cap_ - 1u;
        std::vector<uint32_t> free_slots(take);
        for (uint32_t j = 0; j < take; ++j) {
            const uint32_t ridx = (f_head + j) & ring_mask;
            GRASS_CUDA_CHECK(cudaMemcpyAsync(&free_slots[j], d_free_ring_.data() + ridx,
                                             sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        }
        GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));

        size_t fidx = 0;
        for (size_t s = 0; s < cx.size() && fidx + stride <= free_slots.size(); ++s) {
            const int32_t bid = (s < blade_ids.size()) ? blade_ids[s] : -1;
            const uint32_t crown_slot = free_slots[fidx++];
            auto writeNode = [&](uint32_t slot, uint8_t tip, int32_t par, float x, float y, float z,
                                 float dx, float dy, float dz, float rad, float len) {
                const uint8_t one_u = 1u, zero_u = 0u;
                const float psi_f = -0.15e6f, zero_f = 0.0f;
                GRASS_CUDA_CHECK(cudaMemcpy(d_active_.data() + slot, &one_u, 1, cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_is_tip_.data() + slot, &tip, 1, cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_order_.data() + slot, &zero_u, 1, cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_parent_.data() + slot, &par, sizeof(int32_t), cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_crown_blade_id_.data() + slot, &bid, sizeof(int32_t), cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_px_.data() + slot, &x, sizeof(float), cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_py_.data() + slot, &y, sizeof(float), cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_pz_.data() + slot, &z, sizeof(float), cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_dirx_.data() + slot, &dx, sizeof(float), cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_diry_.data() + slot, &dy, sizeof(float), cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_dirz_.data() + slot, &dz, sizeof(float), cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_radius_.data() + slot, &rad, sizeof(float), cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_length_.data() + slot, &len, sizeof(float), cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_psi_root_.data() + slot, &psi_f, sizeof(float), cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_uptake_m3_s_.data() + slot, &zero_f, sizeof(float), cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_root_age_.data() + slot, &zero_f, sizeof(float), cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_anoxic_time_.data() + slot, &zero_f, sizeof(float), cudaMemcpyHostToDevice));
                GRASS_CUDA_CHECK(cudaMemcpy(d_starvation_time_.data() + slot, &zero_f, sizeof(float), cudaMemcpyHostToDevice));
            };
            writeNode(crown_slot, 0, -1, cx[s], cy[s] - 0.003f, cz[s], 0.0f, -1.0f, 0.0f,
                      cfg_.initial_radius_m * 1.25f, 0.002f);
            for (uint32_t r = 0; r < roots_per_crown; ++r) {
                const uint32_t tip_slot = free_slots[fidx++];
                const float ang = static_cast<float>(s * 2.3999632 + r * (2.0 * kPi / roots_per_crown));
                const float spread = (roots_per_crown == 1u) ? 0.25f : 0.45f;
                float dx = std::cos(ang) * spread, dy = -0.89f, dz = std::sin(ang) * spread;
                const float inv = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
                dx *= inv; dy *= inv; dz *= inv;
                writeNode(tip_slot, 1, static_cast<int32_t>(crown_slot),
                          cx[s] + dx * 0.00125f, cy[s] - 0.003f + dy * 0.00125f, cz[s] + dz * 0.00125f,
                          dx, dy, dz, cfg_.initial_radius_m, 0.5f * phys_.segment_split_len_m);
            }
        }
        f_head += static_cast<uint32_t>(fidx);
        d_free_head_.uploadAsync(&f_head, 1, stream);
        GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }

    std::vector<uint8_t> h_act, h_tip, h_ord;
    std::vector<int32_t> h_par, h_bid;
    std::vector<float> h_px, h_py, h_pz, h_dx, h_dy, h_dz, h_rad, h_len, h_psi, h_up, h_age, h_anox, h_starv;

    uint32_t next_id = cur_count;
    for (size_t s = 0; s < cx.size(); ++s) {
        if (next_id + stride > cfg_.max_nodes) break;
        const int32_t bid = (s < blade_ids.size()) ? blade_ids[s] : -1;
        const int32_t crown_idx = static_cast<int32_t>(next_id++);
        // Crown anchor node 3 mm below soil surface
        h_act.push_back(1); h_tip.push_back(0); h_ord.push_back(0); h_par.push_back(-1); h_bid.push_back(bid);
        h_px.push_back(cx[s]); h_py.push_back(cy[s] - 0.003f); h_pz.push_back(cz[s]);
        h_dx.push_back(0.0f); h_dy.push_back(-1.0f); h_dz.push_back(0.0f);
        h_rad.push_back(cfg_.initial_radius_m * 1.25f); h_len.push_back(0.002f); h_psi.push_back(-0.15e6f);
        h_up.push_back(0.0f); h_age.push_back(0.0f); h_anox.push_back(0.0f); h_starv.push_back(0.0f);

        for (uint32_t r = 0; r < roots_per_crown; ++r) {
            ++next_id;
            const float ang = static_cast<float>(s * 2.3999632 + r * (2.0 * kPi / roots_per_crown));
            const float spread = (roots_per_crown == 1u) ? 0.25f : 0.45f;
            float dx = std::cos(ang) * spread;
            float dy = -0.89f;
            float dz = std::sin(ang) * spread;
            const float inv = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
            dx *= inv; dy *= inv; dz *= inv;

            h_act.push_back(1); h_tip.push_back(1); h_ord.push_back(0); h_par.push_back(crown_idx); h_bid.push_back(bid);
            h_px.push_back(cx[s] + dx * 0.00125f);
            h_py.push_back(cy[s] - 0.003f + dy * 0.00125f);
            h_pz.push_back(cz[s] + dz * 0.00125f);
            h_dx.push_back(dx); h_dy.push_back(dy); h_dz.push_back(dz);
            h_rad.push_back(cfg_.initial_radius_m); h_len.push_back(0.5f * phys_.segment_split_len_m); h_psi.push_back(-0.15e6f);
            h_up.push_back(0.0f); h_age.push_back(0.0f); h_anox.push_back(0.0f); h_starv.push_back(0.0f);
        }
    }

    const size_t n_add = h_act.size();
    if (n_add == 0) return;

    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_active_.data() + cur_count, h_act.data(), n_add * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_is_tip_.data() + cur_count, h_tip.data(), n_add * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_order_.data() + cur_count, h_ord.data(), n_add * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_parent_.data() + cur_count, h_par.data(), n_add * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_crown_blade_id_.data() + cur_count, h_bid.data(), n_add * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_px_.data() + cur_count, h_px.data(), n_add * sizeof(float), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_py_.data() + cur_count, h_py.data(), n_add * sizeof(float), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_pz_.data() + cur_count, h_pz.data(), n_add * sizeof(float), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_dirx_.data() + cur_count, h_dx.data(), n_add * sizeof(float), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_diry_.data() + cur_count, h_dy.data(), n_add * sizeof(float), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_dirz_.data() + cur_count, h_dz.data(), n_add * sizeof(float), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_radius_.data() + cur_count, h_rad.data(), n_add * sizeof(float), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_length_.data() + cur_count, h_len.data(), n_add * sizeof(float), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_psi_root_.data() + cur_count, h_psi.data(), n_add * sizeof(float), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_uptake_m3_s_.data() + cur_count, h_up.data(), n_add * sizeof(float), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_root_age_.data() + cur_count, h_age.data(), n_add * sizeof(float), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_anoxic_time_.data() + cur_count, h_anox.data(), n_add * sizeof(float), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_starvation_time_.data() + cur_count, h_starv.data(), n_add * sizeof(float), cudaMemcpyHostToDevice, stream));
    d_node_count_.uploadAsync(&next_id, 1, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

RootSystemSim::RootSnapshot RootSystemSim::downloadSnapshot(cudaStream_t stream) const {
    RootSnapshot snap{};
    d_node_count_.downloadAsync(&snap.total_nodes, 1, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));

    const uint32_t n = (snap.total_nodes < cfg_.max_nodes) ? snap.total_nodes : cfg_.max_nodes;
    snap.total_nodes = n;
    snap.px.resize(n); snap.py.resize(n); snap.pz.resize(n);
    snap.radius.resize(n); snap.length.resize(n); snap.uptake_m3_s.resize(n);
    snap.parent_idx.resize(n); snap.active.resize(n); snap.is_tip.resize(n);

    d_px_.downloadAsync(snap.px.data(), n, stream);
    d_py_.downloadAsync(snap.py.data(), n, stream);
    d_pz_.downloadAsync(snap.pz.data(), n, stream);
    d_radius_.downloadAsync(snap.radius.data(), n, stream);
    d_length_.downloadAsync(snap.length.data(), n, stream);
    d_uptake_m3_s_.downloadAsync(snap.uptake_m3_s.data(), n, stream);
    d_parent_.downloadAsync(snap.parent_idx.data(), n, stream);
    d_active_.downloadAsync(snap.active.data(), n, stream);
    d_is_tip_.downloadAsync(snap.is_tip.data(), n, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
    return snap;
}

} // namespace grass
