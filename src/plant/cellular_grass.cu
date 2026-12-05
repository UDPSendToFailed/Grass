#include "plant/cellular_grass.h"
#include "plant/root_system.h"

#include <cmath>
#include <stdexcept>

namespace grass {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kRT = 8.314462618f * 293.15f;
constexpr uint32_t kLadNx = 32;
constexpr uint32_t kLadNy = 16;
constexpr uint32_t kLadNz = 32;

__device__ __forceinline__ float sampleCanopyLai(
    const float* __restrict__ canopy_lai, float x, float y, float z,
    float width_m, float length_m, float soil_depth_m) {
    const float w = fmaxf(width_m, 0.05f);
    const float l = fmaxf(length_m, 0.05f);
    const float y0 = soil_depth_m * 0.72f;
    const int gx = min(max(static_cast<int>((x / w) * (kLadNx - 1)), 0), static_cast<int>(kLadNx) - 1);
    const int gy = min(max(static_cast<int>(((y - y0) / 0.20f) * (kLadNy - 1)), 0), static_cast<int>(kLadNy) - 1);
    const int gz = min(max(static_cast<int>((z / l) * (kLadNz - 1)), 0), static_cast<int>(kLadNz) - 1);
    // 3x3 lateral neighborhood filter prevents single-tuft point-sampling spikes
    float sum = 0.0f, wsum = 0.0f;
    for (int dz = -1; dz <= 1; ++dz) {
        const int zz = min(max(gz + dz, 0), static_cast<int>(kLadNz) - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            const int xx = min(max(gx + dx, 0), static_cast<int>(kLadNx) - 1);
            const float wt = (dx == 0 && dz == 0) ? 2.0f : 1.0f;
            sum += canopy_lai[(static_cast<size_t>(gy) * kLadNz + zz) * kLadNx + xx] * wt;
            wsum += wt;
        }
    }
    return sum / wsum;
}

// Phase 7: Farquhar-von Caemmerer-Berry C3 net assimilation (umol CO2 / (m^2 * s))
// Modified Arrhenius kinetics from T_25 = 298.15 K (Ha = 65330, Hd = 149250, Sv = 486 J/(mol*K)).
__host__ __device__ __forceinline__ float evalFarquharC3(
    float par_umol, float temp_c, float n_norm, float ci_ppm) {
    const float t_k  = fminf(fmaxf(temp_c + 273.15f, 268.15f), 328.15f);
    const float t_25 = 298.15f;
    const float R    = 8.314f;
    constexpr float H_a = 65330.0f;
    constexpr float H_d = 149250.0f;
    constexpr float S_v = 486.0f;

    const float arrh_num = expf((H_a * (t_k - t_25)) / (t_25 * R * t_k)) *
                           (1.0f + expf((t_25 * S_v - H_d) / (t_25 * R)));
    const float arrh_den = 1.0f + expf((t_k * S_v - H_d) / (t_k * R));
    const float f_temp = arrh_num / fmaxf(arrh_den, 1e-6f);

    const float vcmax25 = 85.0f * (0.25f + 0.75f * fminf(fmaxf(n_norm, 0.0f), 1.2f));
    const float vcmax   = vcmax25 * f_temp;
    const float jmax25  = 1.64f * vcmax25;
    const float jmax    = jmax25 * f_temp;
    const float rdark25 = 0.015f * vcmax25;
    const float rdark   = rdark25 * expf((46390.0f * (t_k - t_25)) / (t_25 * R * t_k));

    const float gamma_star = 42.75f * expf((37830.0f * (t_k - t_25)) / (t_25 * R * t_k));
    const float km = 710.0f * expf((59400.0f * (t_k - t_25)) / (t_25 * R * t_k));

    const float ci_eff = fmaxf(ci_ppm, gamma_star);
    const float a_c = vcmax * (ci_eff - gamma_star) / (ci_eff + km);

    const float i_abs = 0.385f * fmaxf(par_umol, 0.0f);
    constexpr float theta_j = 0.70f;
    const float b_q = i_abs + jmax;
    const float disc = fmaxf(0.0f, b_q * b_q - 4.0f * theta_j * i_abs * jmax);
    const float j_rate = (b_q - sqrtf(disc)) / (2.0f * theta_j);
    const float a_j = (0.25f * j_rate) * (ci_eff - gamma_star) / (ci_eff + 2.0f * gamma_star);

    return fminf(a_c, a_j) - rdark;
}

// Phase 7: Medlyn stomatal conductance (mol / (m^2 * s)) for C3 grassland (g1 = 5.25 kPa^0.5),
// linearly throttled by root-zone soil moisture beta and xylem cavitation embolism.
__host__ __device__ __forceinline__ float evalMedlynConductance(
    float an_umol, float vpd_kpa, float beta_soil, float embolism, float ca_ppm) {
    constexpr float g_0 = 0.008f;
    const float beta_clamped = fminf(fmaxf(beta_soil, 0.05f), 1.0f);
    const float emb_scale = fmaxf(0.05f, 1.0f - 0.85f * fminf(fmaxf(embolism, 0.0f), 1.0f));
    const float g_1_eff = 5.25f * beta_clamped * emb_scale;
    const float d_kpa = fmaxf(vpd_kpa, 0.10f);
    const float an_pos = fmaxf(an_umol, 0.0f);
    // Drought & xylem cavitation also reduce effective stomatal aperture factor
    const float drought_gate = (0.15f + 0.85f * beta_clamped) * emb_scale;
    return g_0 + 1.6f * (1.0f + g_1_eff / sqrtf(d_kpa)) * (an_pos / fmaxf(ca_ppm, 100.0f)) * drought_gate;
}

// Lock-free sm_89 power-of-two ring-buffer push (runs in separate pass from pop -> zero spin-wait, ABA-safe).
__device__ __forceinline__ void pushFreeSlot(
    uint32_t* __restrict__ free_tail,
    uint32_t* __restrict__ free_ring,
    uint32_t ring_mask,
    uint32_t cell_idx) {
    const uint32_t slot = atomicAdd(free_tail, 1u);
    free_ring[slot & ring_mask] = cell_idx;
}

// Lock-free pop from ring buffer with bump-allocator fallback (runs in separate pass from push).
__device__ __forceinline__ bool popOrAllocCellSlot(
    uint32_t* __restrict__ free_head,
    uint32_t cached_tail,
    const uint32_t* __restrict__ free_ring,
    uint32_t ring_mask,
    uint32_t* __restrict__ cell_count,
    uint32_t max_cells,
    uint32_t& out_idx) {
    if (*free_head < cached_tail) {
        const uint32_t h = atomicAdd(free_head, 1u);
        if (h < cached_tail) {
            out_idx = free_ring[h & ring_mask];
            return true;
        }
        atomicMin(free_head, cached_tail);
    }
    const uint32_t bump = atomicAdd(cell_count, 1u);
    if (bump < max_cells) {
        out_idx = bump;
        return true;
    }
    atomicMin(cell_count, max_cells);
    return false;
}

__device__ __forceinline__ float bladeHash01(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return static_cast<float>(x & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

__global__ void __launch_bounds__(256)
initBladesKernel(uint32_t* __restrict__ cell_count,
                 uint8_t* __restrict__ active,
                 uint8_t* __restrict__ lifecycle,
                 uint8_t* __restrict__ tissue,
                 uint8_t* __restrict__ anchored,
                 uint16_t* __restrict__ blade_id,
                 float* __restrict__ px, float* __restrict__ py, float* __restrict__ pz,
                 float* __restrict__ prev_x, float* __restrict__ prev_y, float* __restrict__ prev_z,
                 float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
                 float* __restrict__ blade_yaw, float* __restrict__ row_frac, float* __restrict__ col_norm,
                 float* __restrict__ dist_from_base,
                 float* __restrict__ len_rest, float* __restrict__ rad_rest,
                 float* __restrict__ water_vol, float* __restrict__ rest_vol,
                 float* __restrict__ solute_mol, float* __restrict__ turgor, float* __restrict__ psi,
                 float* __restrict__ phloem_p, float* __restrict__ embolism,
                 float* __restrict__ carbon, float* __restrict__ dpm_c, float* __restrict__ rpm_c,
                 float* __restrict__ nitrogen, float* __restrict__ chlorophyll, float* __restrict__ decay,
                 int32_t* __restrict__ nb_down, int32_t* __restrict__ nb_up,
                 int32_t* __restrict__ nb_left, int32_t* __restrict__ nb_right,
                 uint8_t* __restrict__ blade_active,
                 int32_t* __restrict__ blade_base_cell,
                 float* __restrict__ blade_ox, float* __restrict__ blade_oy, float* __restrict__ blade_oz,
                 float* __restrict__ blade_meta_yaw, float* __restrict__ blade_len_scale,
                 float* __restrict__ blade_health, float* __restrict__ blade_wsc,
                 float* __restrict__ blade_gdd, float* __restrict__ blade_max_len,
                 float* __restrict__ blade_cur_len, float* __restrict__ blade_local_rfr,
                 float* __restrict__ blade_gene_vigor, float* __restrict__ blade_gene_resilience,
                 float* __restrict__ blade_gene_arch, float* __restrict__ blade_gene_hue,
                 uint32_t num_blades, uint32_t dormant_blades, uint32_t rows, uint32_t cols,
                 float origin_x, float origin_y, float origin_z,
                 float blade_spacing, float spread_x, float spread_z,
                 bool embed_in_soil, float soil_depth_m,
                 float init_len, float init_rad,
                 uint32_t rng_seed, int cultivar,
                 GrassPhysiologyParams phys) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t cells_per_blade = rows * cols;
    const uint32_t total = num_blades * cells_per_blade;
    if (idx >= total) return;

    if (idx == 0) {
        *cell_count = total;
    }

    const uint32_t blade = idx / cells_per_blade;
    const uint32_t local = idx % cells_per_blade;
    const uint32_t r = local / cols;
    const uint32_t c = local % cols;

    float bx = origin_x + static_cast<float>(blade) * blade_spacing;
    float bz = origin_z;
    float yaw = 0.0f;
    float len_scale = 1.0f;
    const uint32_t bseed = blade ^ (rng_seed * 2654435761u);
    const float g_vigor = 0.60f + 0.85f * bladeHash01(bseed * 1597334677u + 11u);
    const float g_resil = 0.65f + 0.80f * bladeHash01(bseed * 3812015801u + 23u);
    const float g_arch  = 0.55f + 1.00f * bladeHash01(bseed * 2246822519u + 37u);
    const float g_hue   = bladeHash01(bseed * 3266489917u + 59u);

    if (spread_x > 0.0f && spread_z > 0.0f) {
        // Natural Lolium perenne tussock clumping: 3 blades fan out from each shared basal crown sheath!
        const uint32_t tuft_id = blade / 3u;
        const uint32_t member  = blade % 3u;
        const uint32_t tseed   = tuft_id ^ (rng_seed * 2654435761u);
        const float tx = origin_x + bladeHash01(tseed * 747796405u + 17u) * spread_x;
        const float tz = origin_z + bladeHash01(tseed * 2891336453u + 53u) * spread_z;
        const float tuft_yaw = bladeHash01(tseed * 1013904223u + 97u) * 2.0f * kPi;

        const float fan_angle = tuft_yaw + static_cast<float>(member) * (2.0f * kPi / 3.0f)
                              + (bladeHash01(bseed * 1013904223u + 31u) - 0.5f) * 0.75f;
        const float clump_r = (member == 0u) ? 0.0f : (0.0018f + 0.0022f * bladeHash01(bseed * 747796405u + 41u));
        bx = fminf(fmaxf(tx + cosf(fan_angle) * clump_r, origin_x), origin_x + spread_x);
        bz = fminf(fmaxf(tz + sinf(fan_angle) * clump_r, origin_z), origin_z + spread_z);
        yaw = fan_angle;
        const float h4 = bladeHash01(bseed * 1664525u + 131u);
        len_scale = 0.48f + 0.86f * h4; // Natural uneven meadow height distribution!
    }

    // Exact grounding: embed crown 4 mm inside the shared soilTopElevation(bx, bz) so zero gap is possible!
    const float crown_y = embed_in_soil ? (soilTopElevation(bx, bz, soil_depth_m) - 0.004f) : origin_y;

    const float s = (rows > 1) ? (static_cast<float>(r) / static_cast<float>(rows - 1)) : 0.0f;
    const float cn = (cols > 1) ? ((static_cast<float>(c) / static_cast<float>(cols - 1)) * 2.0f - 1.0f) : 0.0f;
    const float cell_len = init_len * len_scale;
    const float taper = 1.0f - 0.82f * powf(s, 1.55f);
    const float cell_rad = init_rad * taper;

    const float lateral_offset = (static_cast<float>(c) - 0.5f * static_cast<float>(cols - 1)) * (2.0f * cell_rad);
    const float cos_y = cosf(yaw);
    const float sin_y = sinf(yaw);

    // Curved V-channel / U-grooved monocot cross-section (central midrib keel recessed, edges angled forward)
    const float v_groove = fabsf(cn) * cell_rad * 1.15f;
    const float arch = (spread_x > 0.0f) ? (0.007f * len_scale * s * s) : 0.0f;

    const float x = bx + lateral_offset * cos_y - (arch + v_groove) * sin_y;
    const float y = crown_y + static_cast<float>(r) * cell_len;
    const float z = bz + lateral_offset * sin_y + (arch + v_groove) * cos_y;

    active[idx] = 1;
    lifecycle[idx] = static_cast<uint8_t>(CellLifecycleState::Living);
    anchored[idx] = (r == 0) ? 1 : 0;
    blade_id[idx] = static_cast<uint16_t>(blade);
    blade_yaw[idx] = yaw;
    row_frac[idx] = s;
    col_norm[idx] = cn;
    dist_from_base[idx] = static_cast<float>(r) * cell_len;

    if (r == 0) {
        blade_base_cell[blade * cols + c] = static_cast<int32_t>(idx);
        if (c == 0) {
            blade_active[blade] = 1;
            blade_ox[blade] = bx;
            blade_oy[blade] = crown_y;
            blade_oz[blade] = bz;
            blade_meta_yaw[blade] = yaw;
            blade_len_scale[blade] = len_scale;
            blade_health[blade] = 0.85f + 0.15f * g_resil / 1.45f;
            blade_wsc[blade] = 0.80f + 0.40f * g_vigor / 1.45f;
            blade_gdd[blade] = bladeHash01(bseed * 1664525u + 99u) * 340.0f;
            const float max_len_mult = (cultivar == 1) ? 1.22f : ((cultivar == 2) ? 0.84f : 1.0f);
            blade_max_len[blade] = (0.055f + 0.048f * g_vigor) * max_len_mult;
            blade_cur_len[blade] = static_cast<float>(rows) * cell_len;
            blade_local_rfr[blade] = 0.35f;
            blade_gene_vigor[blade] = g_vigor;
            blade_gene_resilience[blade] = g_resil;
            blade_gene_arch[blade] = g_arch;
            // Tetraploid 4x: deeper blue-green; Prostrate 2x: tight rich turf green; Diploid 2x: full emerald-meadow spread
            blade_gene_hue[blade] = (cultivar == 1) ? (g_hue * 0.42f)
                                  : ((cultivar == 2) ? (0.12f + g_hue * 0.48f) : g_hue);
        }
    }

    CellTissueType t = CellTissueType::BladeMesophyll;
    const uint32_t mid = cols / 2;
    if (r == 0) {
        t = CellTissueType::IntercalaryMeristem;
    } else if (c == 0 || c + 1 == cols) {
        t = CellTissueType::BladeEpidermis;
    } else if (c == mid) {
        t = CellTissueType::BladeXylem;
    } else if (c == mid - 1 || (cols >= 7 && c == mid + 1)) {
        t = CellTissueType::BladeBulliform;
    } else {
        t = CellTissueType::BladeMesophyll;
    }
    tissue[idx] = static_cast<uint8_t>(t);

    px[idx] = prev_x[idx] = x;
    py[idx] = prev_y[idx] = y;
    pz[idx] = prev_z[idx] = z;
    vx[idx] = vy[idx] = vz[idx] = 0.0f;

    len_rest[idx] = cell_len;
    rad_rest[idx] = cell_rad;

    const float v0 = kPi * init_rad * init_rad * cell_len;
    rest_vol[idx] = v0;

    // Hydrated initial state: P = 0.55 MPa, Pi = 0.65 MPa -> Psi = P - sigma * Pi ~ -0.09 MPa
    const float init_turgor = 0.55e6f;
    const float v_init = v0 * (1.0f + init_turgor / phys.wall_bulk_modulus_pa);
    water_vol[idx] = v_init;
    turgor[idx] = init_turgor;

    const float init_pi = 0.65e6f;
    solute_mol[idx] = (init_pi * v_init) / kRT;
    psi[idx] = init_turgor - phys.membrane_sigma * init_pi;

    // Munch phloem initial pressure (higher in source mesophyll, lower in basal meristem sink)
    phloem_p[idx] = (t == CellTissueType::IntercalaryMeristem) ? 0.45e6f : 1.45e6f;
    embolism[idx] = 0.0f;

    // RothC improved grassland litter stoichiometry: 59% DPM labile C, 41% RPM structural C, C:N ~ 16:1
    const float total_c = 1.6e-7f;
    dpm_c[idx]    = 0.59f * total_c;
    rpm_c[idx]    = 0.41f * total_c;
    nitrogen[idx] = total_c / 16.0f; // Fresh green grass C:N = 16:1
    carbon[idx]   = 1.0e-8f;
    chlorophyll[idx] = (t == CellTissueType::BladeMesophyll) ? 0.95f : 0.72f;
    decay[idx]    = 0.0f;

    const int32_t base = static_cast<int32_t>(blade * cells_per_blade);
    nb_down[idx]  = (r > 0)        ? (base + static_cast<int32_t>((r - 1) * cols + c)) : -1;
    nb_up[idx]    = (r + 1 < rows) ? (base + static_cast<int32_t>((r + 1) * cols + c)) : -1;
    nb_left[idx]  = (c > 0)        ? (base + static_cast<int32_t>(r * cols + (c - 1))) : -1;
    nb_right[idx] = (c + 1 < cols) ? (base + static_cast<int32_t>(r * cols + (c + 1))) : -1;
}

// Pre-initialize dormant axillary tiller bud slots near parent crowns (activated when basal R:FR > 0.42).
__global__ void __launch_bounds__(256)
initDormantTillersKernel(uint8_t* __restrict__ blade_active,
                         int32_t* __restrict__ blade_base_cell,
                         float* __restrict__ blade_ox, float* __restrict__ blade_oy, float* __restrict__ blade_oz,
                         float* __restrict__ blade_meta_yaw, float* __restrict__ blade_len_scale,
                         float* __restrict__ blade_health, float* __restrict__ blade_wsc,
                         float* __restrict__ blade_gdd, float* __restrict__ blade_max_len,
                         float* __restrict__ blade_cur_len, float* __restrict__ blade_local_rfr,
                         float* __restrict__ blade_gene_vigor, float* __restrict__ blade_gene_resilience,
                         float* __restrict__ blade_gene_arch, float* __restrict__ blade_gene_hue,
                         uint32_t num_blades, uint32_t dormant_blades, uint32_t cols,
                         float origin_x, float origin_y, float origin_z,
                         float spread_x, float spread_z,
                         bool embed_in_soil, float soil_depth_m,
                         uint32_t rng_seed) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dormant_blades) return;
    const uint32_t b = num_blades + d;
    const uint32_t parent = d % num_blades;
    const uint32_t bseed = b ^ (rng_seed * 2654435761u);

    const float ang = bladeHash01(bseed * 747796405u + 29u) * 2.0f * kPi;
    const float off = 0.003f + 0.005f * bladeHash01(bseed * 2891336453u + 71u);
    float bx = blade_ox[parent] + cosf(ang) * off;
    float bz = blade_oz[parent] + sinf(ang) * off;
    if (spread_x > 0.0f && spread_z > 0.0f) {
        bx = fminf(fmaxf(bx, origin_x), origin_x + spread_x);
        bz = fminf(fmaxf(bz, origin_z), origin_z + spread_z);
    }
    const float crown_y = embed_in_soil ? (soilTopElevation(bx, bz, soil_depth_m) - 0.004f) : origin_y;

    // Offspring tillers inherit parent genetics with slight somatic variation
    const float g_vigor = fminf(1.45f, fmaxf(0.60f, blade_gene_vigor[parent] + (bladeHash01(bseed * 1597334677u) - 0.5f) * 0.25f));
    const float g_resil = fminf(1.45f, fmaxf(0.65f, blade_gene_resilience[parent] + (bladeHash01(bseed * 3812015801u) - 0.5f) * 0.25f));
    const float g_arch  = fminf(1.55f, fmaxf(0.55f, blade_gene_arch[parent] + (bladeHash01(bseed * 2246822519u) - 0.5f) * 0.30f));
    const float g_hue   = fminf(1.0f,  fmaxf(0.0f,  blade_gene_hue[parent] + (bladeHash01(bseed * 3266489917u) - 0.5f) * 0.18f));

    blade_active[b] = 0;
    blade_ox[b] = bx;
    blade_oy[b] = crown_y;
    blade_oz[b] = bz;
    blade_meta_yaw[b] = bladeHash01(bseed * 1013904223u + 19u) * 2.0f * kPi;
    const float ls = 0.60f + 0.65f * bladeHash01(bseed * 1664525u + 83u);
    blade_len_scale[b] = ls;
    blade_health[b] = 1.0f;
    blade_wsc[b] = 1.0f;
    blade_gdd[b] = 0.0f;
    blade_max_len[b] = 0.055f + 0.048f * g_vigor;
    blade_cur_len[b] = 0.0f;
    blade_local_rfr[b] = 0.35f;
    blade_gene_vigor[b] = g_vigor;
    blade_gene_resilience[b] = g_resil;
    blade_gene_arch[b] = g_arch;
    blade_gene_hue[b] = g_hue;
    for (uint32_t c = 0; c < cols; ++c) {
        blade_base_cell[b * cols + c] = -1;
    }
}

// Phase 8: 3D Canopy Leaf-Area Density & Column-Wise Overhead LAI + Local 660/730 nm R:FR
__global__ void __launch_bounds__(256)
accumulateCanopyLadKernel(const uint32_t* __restrict__ cell_count,
                          const uint8_t* __restrict__ active,
                          const uint8_t* __restrict__ lifecycle,
                          const float* __restrict__ px,
                          const float* __restrict__ py,
                          const float* __restrict__ pz,
                          const float* __restrict__ len_rest,
                          const float* __restrict__ rad_rest,
                          float* __restrict__ canopy_lad,
                          float width_m, float length_m, float soil_depth_m) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (i >= n || !active[i] || lifecycle[i] != static_cast<uint8_t>(CellLifecycleState::Living)) return;

    const float w = fmaxf(width_m, 0.05f);
    const float l = fmaxf(length_m, 0.05f);
    const float y0 = soil_depth_m * 0.72f;
    const int gx = min(max(static_cast<int>((px[i] / w) * (kLadNx - 1)), 0), static_cast<int>(kLadNx) - 1);
    const int gy = min(max(static_cast<int>(((py[i] - y0) / 0.20f) * (kLadNy - 1)), 0), static_cast<int>(kLadNy) - 1);
    const int gz = min(max(static_cast<int>((pz[i] / l) * (kLadNz - 1)), 0), static_cast<int>(kLadNz) - 1);
    const size_t idx = (static_cast<size_t>(gy) * kLadNz + gz) * kLadNx + gx;

    // Erectophile Lolium perenne projected cell leaf area: width (2*rad) * length * cos(60 deg) = len * rad
    const float area = len_rest[i] * rad_rest[i];
    const float col_area = (w / kLadNx) * (l / kLadNz);
    atomicAdd(&canopy_lad[idx], area / col_area);
}

__global__ void __launch_bounds__(256)
integrateCanopyLaiKernel(const float* __restrict__ canopy_lad,
                         float* __restrict__ canopy_lai) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= kLadNx * kLadNz) return;
    const uint32_t gx = col % kLadNx;
    const uint32_t gz = col / kLadNx;

    float accum = 0.0f;
    for (int gy = static_cast<int>(kLadNy) - 1; gy >= 0; --gy) {
        const size_t idx = (static_cast<size_t>(gy) * kLadNz + gz) * kLadNx + gx;
        canopy_lai[idx] = accum;
        accum += canopy_lad[idx];
    }
}

__global__ void __launch_bounds__(256)
updatePhysiologyKernel(const uint32_t* __restrict__ cell_count,
                       const uint8_t* __restrict__ active,
                       const uint8_t* __restrict__ lifecycle,
                       const uint8_t* __restrict__ tissue,
                       const uint8_t* __restrict__ anchored,
                       const uint16_t* __restrict__ blade_id,
                       const float* __restrict__ px,
                       const float* __restrict__ py,
                       const float* __restrict__ pz,
                       const float* __restrict__ canopy_lai,
                       const float* __restrict__ blade_cur_len,
                       const float* __restrict__ blade_max_len,
                       const float* __restrict__ blade_local_rfr,
                       const float* __restrict__ blade_gene_vigor,
                       const float* __restrict__ dist_from_base,
                       float* __restrict__ len_rest,
                       float* __restrict__ rad_rest,
                       float* __restrict__ water_vol,
                       float* __restrict__ rest_vol,
                       float* __restrict__ solute_mol,
                       float* __restrict__ turgor,
                       float* __restrict__ psi,
                       float* __restrict__ phloem_p,
                       float* __restrict__ embolism,
                       float* __restrict__ carbon,
                       float* __restrict__ dpm_c,
                       float* __restrict__ rpm_c,
                       float* __restrict__ nitrogen,
                       float* __restrict__ chlorophyll,
                       const int32_t* __restrict__ nb_down,
                       float dt,
                       GrassPhysiologyParams phys,
                       GrassEnvironment env) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (idx >= n || !active[idx]) return;
    if (lifecycle[idx] != static_cast<uint8_t>(CellLifecycleState::Living)) return;

    const uint32_t bid = static_cast<uint32_t>(blade_id[idx]);
    const bool has_linked_root = (env.blade_root_water_psi_pa != nullptr && bid < env.linked_blade_count);
    const float crown_psi = has_linked_root ? env.blade_root_water_psi_pa[bid] : env.crown_water_potential_pa;
    const float crown_nitrate = (has_linked_root && env.blade_root_nitrate_s != nullptr)
        ? (env.blade_root_nitrate_s[bid] * 0.05f)
        : env.crown_nitrate_supply;
    const float root_o2 = (has_linked_root && env.blade_root_o2_frac != nullptr)
        ? env.blade_root_o2_frac[bid]
        : env.root_o2_frac;

    const float v0 = fmaxf(rest_vol[idx], 1e-18f);
    float v = fmaxf(water_vol[idx], 0.25f * v0);

    // 1. Kedem-Katchalsky osmotic potential Pi and hydrostatic turgor P
    const float p_turgor = fmaxf(0.0f, phys.wall_bulk_modulus_pa * (v - v0) / v0);
    const float pi_osm   = (solute_mol[idx] * kRT) / v; // Positive osmotic pressure
    const float psi_val  = p_turgor - phys.membrane_sigma * pi_osm;

    turgor[idx] = p_turgor;
    psi[idx] = psi_val;

    // 2. Xylem Weibull cavitation vulnerability curve (P50 = -2.0 MPa) + root-pressure refilling
    // Dead xylem water column experiences combined soil tension + transpiration pull
    float emb = embolism[idx];
    const float xylem_psi = env.crown_supply_enabled
        ? fminf(psi_val, crown_psi - 0.10e6f * env.vpd_kpa)
        : psi_val;
    if (env.sunlight_intensity <= 0.05f && crown_psi > -0.25e6f) {
        // Nocturnal root pressure actively dissolves daytime xylem embolisms in moist soil
        emb = fmaxf(0.0f, emb - 0.45f * dt);
    } else if (xylem_psi < -0.5e6f) {
        const float ratio = fmaxf(0.0f, -xylem_psi / fmaxf(-phys.xylem_p50_pa, 1e5f));
        const float plc_target = 1.0f - expf(-0.693147f * powf(ratio, phys.xylem_weibull_b));
        if (plc_target > emb) {
            emb += (plc_target - emb) * fminf(1.5f * dt, 0.8f);
        }
    } else if (emb > 0.0f && crown_psi > -0.10e6f) {
        emb = fmaxf(0.0f, emb - 0.15f * dt);
    }
    embolism[idx] = fminf(fmaxf(emb, 0.0f), 0.98f);

    // 3. Local 3D Canopy Light Interception -> Farquhar-von Caemmerer-Berry C3 & Medlyn Stomata
    const float n_norm = fminf(fmaxf(nitrogen[idx] / 1.0e-8f, 0.0f), 1.2f);
    const float overhead_lai = canopy_lai ? sampleCanopyLai(canopy_lai, px[idx], py[idx], pz[idx],
                                                          env.terrain_width_m, env.terrain_length_m, env.soil_depth_m) : 0.0f;
    // Lolium perenne erectophile Beer-Lambert extinction k ~ 0.48
    const float local_sunlight = fmaxf(0.0f, env.sunlight_intensity) * expf(-0.48f * overhead_lai);
    const float par_umol = local_sunlight * 1600.0f;
    const float ci_ppm = 0.70f * env.ambient_co2_ppm;
    const float an_umol = evalFarquharC3(par_umol, env.air_temp_c, n_norm, ci_ppm);
    const float gs_mol = evalMedlynConductance(an_umol, env.vpd_kpa, env.soil_moisture_beta, embolism[idx], env.ambient_co2_ppm);
    const float turgor_gate = fminf(fmaxf(p_turgor / 0.40e6f, 0.05f), 1.0f);
    const float g_stomata = fminf(fmaxf(gs_mol / 0.40f, 0.05f), 1.25f) * turgor_gate;
    const CellTissueType t = static_cast<CellTissueType>(tissue[idx]);

    // 4. Photosynthesis (mesophyll, driven by Farquhar An) + nocturnal dark respiration + crown N delivery
    if (t == CellTissueType::BladeMesophyll) {
        if (an_umol > 0.0f && local_sunlight > 0.01f) {
            const float an_norm = an_umol / 18.0f;
            const float dC = phys.photosynthesis_rate * an_norm * chlorophyll[idx] * g_stomata * dt;
            carbon[idx] = fminf(carbon[idx] + dC, 4.0e-8f);
            dpm_c[idx]  = fminf(dpm_c[idx] + dC * 0.15f, 1.15e-7f);
        } else if (an_umol < 0.0f) {
            // Nocturnal / deep-shade dark respiration draws down soluble carbohydrate
            const float resp = phys.photosynthesis_rate * (fabsf(an_umol) / 18.0f) * dt;
            carbon[idx] = fmaxf(0.0f, carbon[idx] - resp);
        }
        const float target_pp = fminf(2.2e6f, 0.8e6f + carbon[idx] * 6.0e13f);
        phloem_p[idx] += (target_pp - phloem_p[idx]) * fminf(2.0f * dt, 0.5f);
    } else if (t == CellTissueType::IntercalaryMeristem && anchored[idx]) {
        if (local_sunlight > 0.01f) {
            carbon[idx] = fminf(carbon[idx] + 0.30f * phys.photosynthesis_rate * dt, 2.5e-8f);
        } else {
            carbon[idx] = fmaxf(0.0f, carbon[idx] - 0.05f * phys.photosynthesis_rate * dt);
        }
        phloem_p[idx] += (0.40e6f - phloem_p[idx]) * fminf(2.0f * dt, 0.5f);
        if (env.crown_supply_enabled) {
            const float o2_n = fminf(1.0f, fmaxf(0.05f, root_o2 / 0.05f));
            nitrogen[idx] = fminf(nitrogen[idx] + crown_nitrate * o2_n * dt, 2.0e-8f);
        }
    } else if (dist_from_base[idx] <= 0.035f && env.sunlight_intensity > 0.01f) {
        carbon[idx] = fminf(carbon[idx] + 0.18f * phys.photosynthesis_rate * env.sunlight_intensity * dt, 2.0e-8f);
    }

    // 5. Transpiration loss
    if (!anchored[idx] && env.vpd_kpa > 0.0f) {
        const float transp_scale = (t == CellTissueType::BladeBulliform) ? 1.5f : 1.0f;
        const float loss = phys.transpiration_coeff * transp_scale * env.vpd_kpa * g_stomata * dt;
        v = fmaxf(0.30f * v0, v - loss);
    }

    // 5b. Foliar Water Uptake (FWU): under near-saturated humidity (VPD < 0.10 kPa) or liquid dew film,
    // water diffuses inward across the hydrated cuticle along the negative leaf water potential gradient!
    if (!anchored[idx] && env.vpd_kpa < 0.10f && psi_val < -0.05e6f) {
        const float hum_drive = fminf(1.0f, (0.10f - fmaxf(env.vpd_kpa, 0.0f)) / 0.10f);
        const float fwu_gain = fminf(0.03f * v0, 1.8e-9f * hum_drive * (-psi_val) * v0 * dt);
        v = fminf(1.25f * v0, v + fwu_gain);
    }

    // 6. Crown Kedem-Katchalsky hydraulic supply (modulated by xylem embolism, unconditionally CFL-stable!)
    if (anchored[idx] && env.crown_supply_enabled) {
        const float k_eff = phys.xylem_conductance * (1.0f - embolism[idx]);
        const float dpsi = crown_psi - psi_val;
        const float q_crown = k_eff * dpsi * dt;
        // Never overshoot equilibrium water potential in a single explicit step (eliminates checkerboard oscillation!)
        const float max_eq = 0.45f * fabsf(dpsi) * v0 / fmaxf(phys.wall_bulk_modulus_pa, 1e5f);
        const float max_step = fminf(0.08f * v0, max_eq);
        v = fmaxf(0.30f * v0, v + fminf(fmaxf(q_crown, -max_step), max_step));
    }

    // 7. Vacuolar osmoregulation
    if (carbon[idx] > 1.0e-10f) {
        const float target_solute = (0.65e6f * rest_vol[idx]) / kRT;
        solute_mol[idx] += (target_solute - solute_mol[idx]) * fminf(1.5f * dt, 0.5f);
    }

    // 8. Nitrogen-driven chlorophyll synthesis + Senescence remobilization (80% N reclaimed, 70% wall C retained!)
    if (p_turgor < 0.08e6f && !anchored[idx]) {
        // Severe prolonged drought stress -> senescence remobilizes soluble N & DPM C down phloem to crown,
        // while keeping structural RPM cellulose/lignin wall carbon locked in place!
        const int32_t dn = nb_down[idx];
        const float min_n = 0.20f * (1.0e-8f); // Retain ~20% structural N (export up to 80%)
        if (nitrogen[idx] > min_n && dn >= 0 && static_cast<uint32_t>(dn) < n) {
            const float export_n = (nitrogen[idx] - min_n) * fminf(0.35f * dt, 0.25f);
            nitrogen[idx] -= export_n;
            atomicAdd(&nitrogen[dn], export_n);
        }
        // Export soluble DPM sugar while locking >= 70% structural wall carbon (rpm_c untouched!)
        const float min_dpm = 0.30f * 9.4e-8f;
        if (dpm_c[idx] > min_dpm && dn >= 0 && static_cast<uint32_t>(dn) < n) {
            const float export_c = (dpm_c[idx] - min_dpm) * fminf(0.25f * dt, 0.20f);
            dpm_c[idx] -= export_c;
            atomicAdd(&carbon[dn], export_c * 0.1f);
        }
        chlorophyll[idx] = fmaxf(0.15f, chlorophyll[idx] - 0.25f * dt);
    } else {
        const float target_chl = 0.30f + 0.68f * fminf(n_norm, 1.0f);
        chlorophyll[idx] += (target_chl - chlorophyll[idx]) * fminf(0.5f * dt, 0.25f);
    }

    // 9. Phase 7: Lolium perenne 3-Zone Basal Growth Profile + Thermal Time Gate (T_base = 4.9 C)
    //    Zone 1 (Division Zone, s < 5 mm, IntercalaryMeristem): elongates up to divide_length_m then divides.
    //    Zone 2 (Elongation-Only Zone, s <= 35 mm): non-dividing cells expand rapidly via Lockhart-Ortega
    //            up to mature length (peak relative elemental elongation rate near s = 15 mm) -> fast post-mow regrowth!
    //    Zone 3 (Mature Zone, s > 35 mm): structural expansion ceases.
    float temp_growth = 0.0f;
    if (env.air_temp_c > 4.9f && env.air_temp_c < 40.0f) {
        const float rise = fminf(1.5f, (env.air_temp_c - 4.9f) / 15.1f);
        const float heat_penalty = (env.air_temp_c > 30.0f) ? fmaxf(0.1f, 1.0f - (env.air_temp_c - 30.0f) / 10.0f) : 1.0f;
        temp_growth = rise * heat_penalty;
    }

    const float s_base = dist_from_base[idx];
    const bool in_div_zone   = (t == CellTissueType::IntercalaryMeristem);
    const bool in_elong_zone = (!in_div_zone && s_base <= 0.035f);

    // Phase 8: Determinate mature leaf length cap (with Shade Avoidance Syndrome elongation at low R:FR)
    const float sas_scale = (blade_local_rfr[bid] < 0.45f) ? 1.12f : 1.0f;
    const bool under_mature_cap = (blade_cur_len[bid] < blade_max_len[bid] * sas_scale);

    if ((in_div_zone || in_elong_zone) &&
        under_mature_cap &&
        temp_growth > 0.0f &&
        p_turgor > phys.lockhart_yield_pa &&
        carbon[idx] > 1.0e-10f) {
        const float n_growth_factor = 0.35f + 0.65f * fminf(n_norm, 1.0f);
        float zone_scale = 1.0f;
        float max_cell_len = phys.divide_length_m * 1.15f;
        if (in_elong_zone) {
            // Peak relative elemental elongation rate near s = 15 mm (Lolium elongation-only zone)
            const float ds = (s_base - 0.015f) / 0.012f;
            zone_scale = 1.25f + 1.50f * expf(-ds * ds);
            max_cell_len = phys.divide_length_m * 2.25f;
        }

        const float plastic_rate = phys.lockhart_extensibility * (p_turgor - phys.lockhart_yield_pa) *
                                   n_growth_factor * temp_growth * zone_scale * blade_gene_vigor[bid];
        const float axial_frac = phys.hoop_modulus_ratio / (phys.hoop_modulus_ratio + 2.0f);
        const float l0 = len_rest[idx];
        const float dl = plastic_rate * axial_frac * l0 * dt;
        const float l_new = fminf(l0 + dl, max_cell_len);
        len_rest[idx] = l_new;
        // Scale resting volume proportionally to axial extension AND couple osmotic water uptake
        // for hydrated cells (Lockhart-Ortega coupled wall+water growth maintains turgor P > Y!)
        const float grow_ratio = l_new / fmaxf(l0, 1e-6f);
        rest_vol[idx] = v0 * grow_ratio;
        if (env.crown_supply_enabled && crown_psi > -0.30e6f) {
            v *= grow_ratio;
        }
        // Cap structural wall RPM carbon to realistic cell-wall mass so 92x growth never bloats C:N past 24:1
        rpm_c[idx] = fminf(rpm_c[idx] + dl * 2.5e-6f, 0.85e-7f);
        carbon[idx] = fmaxf(0.0f, carbon[idx] - dl * 0.15e-6f);
    }

    water_vol[idx] = v;
}

__device__ __forceinline__ float pairConductance(CellTissueType a, CellTissueType b, const GrassPhysiologyParams& phys) {
    if ((a == CellTissueType::BladeXylem || a == CellTissueType::IntercalaryMeristem) &&
        (b == CellTissueType::BladeXylem || b == CellTissueType::IntercalaryMeristem)) {
        return phys.xylem_conductance;
    }
    if (a == CellTissueType::BladeBulliform || b == CellTissueType::BladeBulliform) {
        return phys.bulliform_conductance;
    }
    return phys.tissue_conductance;
}

__global__ void __launch_bounds__(256)
accumulateTransportKernel(const uint32_t* __restrict__ cell_count,
                          const uint8_t* __restrict__ active,
                          const uint8_t* __restrict__ lifecycle,
                          const uint8_t* __restrict__ tissue,
                          const uint16_t* __restrict__ blade_id,
                          const float* __restrict__ psi,
                          const float* __restrict__ phloem_p,
                          const float* __restrict__ embolism,
                          const float* __restrict__ rest_vol,
                          float* __restrict__ water_delta,
                          float* __restrict__ carbon,
                          float* __restrict__ nitrogen,
                          const int32_t* __restrict__ nb_up,
                          const int32_t* __restrict__ nb_right,
                          float dt,
                          GrassPhysiologyParams phys) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (i >= n || !active[i] || lifecycle[i] != static_cast<uint8_t>(CellLifecycleState::Living)) return;

    const int32_t nbs[2] = {nb_up[i], nb_right[i]};
    const uint16_t bid_i = blade_id[i];
    const CellTissueType ti = static_cast<CellTissueType>(tissue[i]);
    const float psi_i = psi[i];
    const float v0_i = rest_vol[i];

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int32_t j = nbs[k];
        if (j < 0 || static_cast<uint32_t>(j) >= n || !active[j]) continue;
        if (lifecycle[j] != static_cast<uint8_t>(CellLifecycleState::Living)) continue;
        if (blade_id[j] != bid_i) continue;

        // Xylem/symplastic Kedem-Katchalsky flux modulated by cavitation embolism (CFL-stable!)
        const float emb_block = 1.0f - fmaxf(embolism[i], embolism[j]);
        const float lp = pairConductance(ti, static_cast<CellTissueType>(tissue[j]), phys) * emb_block;
        const float dpsi = psi[j] - psi_i;
        float dv = lp * dpsi * dt;
        const float v0_min = fminf(v0_i, rest_vol[j]);
        const float max_dv_cfl = 0.22f * fabsf(dpsi) * v0_min / fmaxf(phys.wall_bulk_modulus_pa, 1e5f);
        const float max_dv = fminf(0.08f * v0_min, max_dv_cfl);
        dv = fminf(fmaxf(dv, -max_dv), max_dv);

        atomicAdd(&water_delta[i], +dv);
        atomicAdd(&water_delta[j], -dv);

        // Munch Phloem pressure-flow (Q ~ dP_phloem) driving sucrose from high-P mesophyll to low-P meristem
        const float dp_phloem = phloem_p[j] - phloem_p[i];
        float dc_munch = phys.phloem_conductance * dp_phloem * 1.0e-2f * dt;
        const float dc_diff = 0.08f * (carbon[j] - carbon[i]) * fminf(dt, 0.5f);
        float dc = dc_munch + dc_diff;
        const float max_dc = 0.25f * fmaxf(carbon[i], carbon[j]);
        dc = fminf(fmaxf(dc, -max_dc), max_dc);
        atomicAdd(&carbon[i], +dc);
        atomicAdd(&carbon[j], -dc);

        // Upward xylem/symplastic nitrogen transport from crown to shoot
        const float dn_flux = 0.15f * (nitrogen[j] - nitrogen[i]) * fminf(dt, 0.5f);
        atomicAdd(&nitrogen[i], +dn_flux);
        atomicAdd(&nitrogen[j], -dn_flux);
    }
}

__global__ void __launch_bounds__(256)
applyWaterDeltaKernel(const uint32_t* __restrict__ cell_count,
                      const uint8_t* __restrict__ active,
                      const uint8_t* __restrict__ lifecycle,
                      const float* __restrict__ rest_vol,
                      float* __restrict__ water_vol,
                      float* __restrict__ water_delta) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (i >= n || !active[i]) return;
    if (lifecycle[i] == static_cast<uint8_t>(CellLifecycleState::Living)) {
        const float v0 = rest_vol[i];
        water_vol[i] = fmaxf(0.25f * v0, water_vol[i] + water_delta[i]);
    }
    water_delta[i] = 0.0f;
}

// Phase 21: Honami Canopy Wind Waves — Kelvin-Helmholtz coherent eddies & downward momentum sweeps
__device__ __forceinline__ void evalHonamiWind(
    float x, float z, float s_height_frac,
    float base_wx, float base_wz, float wind_time_s, bool enable_honami,
    float& out_wx, float& out_wy, float& out_wz) {
    const float u_mag = sqrtf(base_wx * base_wx + base_wz * base_wz);
    if (u_mag < 1e-5f) {
        out_wx = 0.0f; out_wy = 0.0f; out_wz = 0.0f;
        return;
    }
    if (!enable_honami) {
        out_wx = base_wx; out_wy = 0.0f; out_wz = base_wz;
        return;
    }
    // Exponential canopy shear profile: stagnant near soil, full velocity at canopy top
    const float shear = 0.25f + 0.75f * s_height_frac * s_height_frac;
    const float dir_x = base_wx / u_mag;
    const float dir_z = base_wz / u_mag;
    const float perp_x = -dir_z;
    const float perp_z =  dir_x;

    // Streamwise & spanwise coordinates
    const float stream_coord = x * dir_x + z * dir_z;
    const float span_coord   = x * perp_x + z * perp_z;

    // Kelvin-Helmholtz convection speed Uc ~ 0.65 * U_wind, primary wavelength ~ 0.14 m (~6h)
    const float uc = 0.65f * fmaxf(u_mag, 0.35f);
    constexpr float kPrimary = 2.0f * kPi / 0.14f;
    constexpr float kSub     = 2.0f * kPi / 0.23f;
    constexpr float kSpan    = 2.0f * kPi / 0.18f;

    const float phase1 = kPrimary * (stream_coord - uc * wind_time_s) + 0.55f * sinf(kSpan * span_coord + 0.7f * wind_time_s);
    const float phase2 = kSub * (stream_coord - 0.85f * uc * wind_time_s) - 0.45f * cosf(kSpan * 1.3f * span_coord - 0.5f * wind_time_s);

    // Coherent sweep envelope: positive crests are high-momentum downward gusts
    const float wave = 0.62f * sinf(phase1) + 0.38f * sinf(phase2);
    const float gust_factor = fmaxf(0.15f, 1.0f + 0.68f * wave);
    const float lateral_eddy = 0.22f * u_mag * cosf(phase1 * 0.8f + kSpan * span_coord);

    out_wx = (base_wx * gust_factor + perp_x * lateral_eddy) * shear;
    out_wz = (base_wz * gust_factor + perp_z * lateral_eddy) * shear;
    // Downward momentum sweep during wave crests
    out_wy = -0.30f * u_mag * fmaxf(0.0f, wave) * shear;
}

__global__ void __launch_bounds__(256)
solveBladeChainsKernel(const uint32_t* __restrict__ cell_count,
                       uint32_t max_cells,
                       const uint8_t* __restrict__ active,
                       const uint8_t* __restrict__ lifecycle,
                       const uint8_t* __restrict__ anchored,
                       const uint16_t* __restrict__ blade_id,
                       const float* __restrict__ col_norm,
                       const float* __restrict__ blade_gene_arch,
                       const float* __restrict__ blade_plastic_bx,
                       const float* __restrict__ blade_plastic_bz,
                       const uint8_t* __restrict__ blade_leaf_rank,
                       const float* __restrict__ blade_sheath_frac,
                       const uint8_t* __restrict__ blade_repro_stage,
                       const float* __restrict__ blade_dew_mm,
                       const float* __restrict__ blade_frost_mm,
                       float* __restrict__ blade_cur_len,
                       float* __restrict__ px, float* __restrict__ py, float* __restrict__ pz,
                       float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
                       const float* __restrict__ blade_yaw,
                       float* __restrict__ twist_angle,
                       float* __restrict__ row_frac,
                       float* __restrict__ dist_from_base,
                       const float* __restrict__ len_rest,
                       const float* __restrict__ turgor,
                       const int32_t* __restrict__ nb_up,
                       float dt,
                       float wind_time_s,
                       GrassEnvironment env) {
    const uint32_t base_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (base_idx >= n || !active[base_idx] || !anchored[base_idx]) return;

    // Keep every anchored crown cell physically embedded 3.5 mm inside the live deformed soil surface
    // so trampling/compaction/slumping never decouples the grass shaft from the soil!
    if (env.live_surface_y && env.terrain_nx > 1 && env.terrain_nz > 1) {
        const float W = (env.terrain_width_m > 1e-4f) ? env.terrain_width_m : 0.20f;
        const float L = (env.terrain_length_m > 1e-4f) ? env.terrain_length_m : 0.20f;
        const float fx = fminf(fmaxf((px[base_idx] / W) * static_cast<float>(env.terrain_nx - 1), 0.0f), static_cast<float>(env.terrain_nx - 1));
        const float fz = fminf(fmaxf((pz[base_idx] / L) * static_cast<float>(env.terrain_nz - 1), 0.0f), static_cast<float>(env.terrain_nz - 1));
        const uint32_t x0 = min(static_cast<uint32_t>(fx), env.terrain_nx - 1u);
        const uint32_t z0 = min(static_cast<uint32_t>(fz), env.terrain_nz - 1u);
        const uint32_t x1 = min(x0 + 1u, env.terrain_nx - 1u);
        const uint32_t z1 = min(z0 + 1u, env.terrain_nz - 1u);
        const float tx = fx - static_cast<float>(x0);
        const float tz = fz - static_cast<float>(z0);
        const float sy = (env.live_surface_y[z0 * env.terrain_nx + x0] * (1.0f - tx) + env.live_surface_y[z0 * env.terrain_nx + x1] * tx) * (1.0f - tz)
                       + (env.live_surface_y[z1 * env.terrain_nx + x0] * (1.0f - tx) + env.live_surface_y[z1 * env.terrain_nx + x1] * tx) * tz;
        py[base_idx] = sy - 0.0035f;
    }

    const float yaw = blade_yaw[base_idx];
    const float arch_nx = -sinf(yaw);
    const float arch_nz =  cosf(yaw);

    dist_from_base[base_idx] = 0.0f;
    row_frac[base_idx] = 0.0f;
    float accum_s = 0.0f;

    int32_t prev = static_cast<int32_t>(base_idx);
    int32_t cur = nb_up[base_idx];
    int safety = 0;

    const uint16_t base_bid = blade_id[base_idx];
    while (cur >= 0 && static_cast<uint32_t>(cur) < n && static_cast<uint32_t>(cur) < max_cells &&
           active[cur] && blade_id[cur] == base_bid &&
           lifecycle[cur] == static_cast<uint8_t>(CellLifecycleState::Living) &&
           safety < 128) {
        const float p0x = px[prev], p0y = py[prev], p0z = pz[prev];
        const float old_x = px[cur], old_y = py[cur], old_z = pz[cur];

        const float turgor_norm = fminf(fmaxf(turgor[cur] / 0.50e6f, 0.05f), 1.2f);
        const float rest_d = 0.5f * (len_rest[cur] + len_rest[prev]) * (1.0f + 0.03f * turgor_norm);
        accum_s += rest_d;
        dist_from_base[cur] = accum_s;
        const float blade_ref_len = fmaxf(blade_cur_len[blade_id[base_idx]], 0.055f);
        const float s = fminf(1.0f, accum_s / blade_ref_len);
        row_frac[cur] = s;

        // Phase 18: Per-blade tubular leaf sheath fraction & 3-leaf rank insertion angle
        // Phase 19: Bolting/heading reproductive culms have stiff hollow stem (EI ~ 4x)
        // Phase 20: Dew/frost surface mass adds gentle downward gravity droop
        // Phase 21: Honami K-H coherent eddy wind waves & downward sweeps
        const uint16_t bid = blade_id[base_idx];
        const float sheath_f = blade_sheath_frac ? blade_sheath_frac[bid] : 0.22f;
        const uint8_t lrank = blade_leaf_rank ? blade_leaf_rank[bid] : 1u;
        const uint8_t rstage = blade_repro_stage ? blade_repro_stage[bid] : 0u;
        const float dew_load = (blade_dew_mm ? blade_dew_mm[bid] : 0.0f) + (blade_frost_mm ? blade_frost_mm[bid] * 1.4f : 0.0f);

        const float culm_stiff = (rstage >= 1u) ? 0.28f : 1.0f;
        const float sheath_stiff = (s <= sheath_f) ? 0.10f : culm_stiff;
        const float s_lamina = fmaxf(0.0f, (s - sheath_f * 0.85f) / fmaxf(0.15f, 1.0f - sheath_f * 0.85f));
        const float rank_arch_mult = (lrank == 2u) ? 0.58f : ((lrank == 1u) ? 1.00f : 1.38f);
        const float arch_gene = blade_gene_arch[bid] * rank_arch_mult * env.habit_lean_scale * ((rstage >= 1u) ? 0.35f : 1.0f);
        const float e_lignin = 1.0f - 0.60f * s_lamina;
        const float bend_flex = sheath_stiff * (0.12f + 0.55f * s_lamina * s_lamina) / fmaxf(0.20f, (0.25f + 0.85f * turgor_norm) * e_lignin);
        const float natural_arch = 0.36f * arch_gene * s_lamina;
        const float tip_droop = (0.48f * arch_gene + 0.45f * fminf(dew_load, 0.5f)) * s_lamina * s_lamina;
        const float wind_scale = 0.14f * bend_flex;

        float lwx = 0.0f, lwy = 0.0f, lwz = 0.0f;
        evalHonamiWind(p0x, p0z, s, env.wind_x, env.wind_z, wind_time_s, env.enable_honami_wind, lwx, lwy, lwz);

        const float pbx = blade_plastic_bx ? blade_plastic_bx[bid] : 0.0f;
        const float pbz = blade_plastic_bz ? blade_plastic_bz[bid] : 0.0f;
        const float plastic_mag = sqrtf(pbx * pbx + pbz * pbz);

        // Torsional Cosserat twist (EI/GJ ~ 4.3 -> open strip twists readily under cross-wind or trample torque)
        const float cross_wind = (-sinf(yaw) * lwx + cosf(yaw) * lwz);
        const float target_twist = fminf(1.25f, fmaxf(-1.25f, (cross_wind * 0.45f + plastic_mag * 0.65f) * s_lamina * 4.3f * 0.22f));
        if (twist_angle) {
            twist_angle[cur] += (target_twist - twist_angle[cur]) * fminf(1.0f, 3.5f * dt);
        }

        float tx = arch_nx * natural_arch + lwx * wind_scale + pbx * s_lamina;
        float ty = fmaxf(-0.25f, 1.0f - 0.65f * s_lamina * (1.15f - turgor_norm) - tip_droop + lwy * wind_scale - 0.72f * fminf(plastic_mag, 1.25f) * s_lamina);
        float tz = arch_nz * natural_arch + lwz * wind_scale + pbz * s_lamina;

        if (turgor_norm < 0.35f) {
            const float wilt = (0.35f - turgor_norm) / 0.35f;
            ty -= 1.15f * wilt * s;
            tx += arch_nx * 0.45f * wilt * s;
            tz += arch_nz * 0.45f * wilt * s;
        }

        const float inv_t = rsqrtf(tx * tx + ty * ty + tz * tz + 1e-12f);
        tx *= inv_t; ty *= inv_t; tz *= inv_t;

        const float target_x = p0x + tx * rest_d;
        const float target_y = p0y + ty * rest_d;
        const float target_z = p0z + tz * rest_d;

        const float blend = fminf(1.0f, (4.5f + 8.0f * turgor_norm) * dt);
        float nx = old_x + (target_x - old_x) * blend;
        float ny = old_y + (target_y - old_y) * blend;
        float nz = old_z + (target_z - old_z) * blend;

        float dx = nx - p0x, dy = ny - p0y, dz = nz - p0z;
        const float inv_dist = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-12f);
        nx = p0x + dx * inv_dist * rest_d;
        ny = p0y + dy * inv_dist * rest_d;
        nz = p0z + dz * inv_dist * rest_d;

        px[cur] = nx; py[cur] = ny; pz[cur] = nz;
        vx[cur] = (nx - old_x) / fmaxf(dt, 1e-4f);
        vy[cur] = (ny - old_y) / fmaxf(dt, 1e-4f);
        vz[cur] = (nz - old_z) / fmaxf(dt, 1e-4f);

        prev = cur;
        cur = nb_up[cur];
        ++safety;
    }

    if (fabsf(col_norm[base_idx]) < 0.05f) {
        blade_cur_len[blade_id[base_idx]] = accum_s;
    }
}

__global__ void __launch_bounds__(256)
solveLateralCrossSectionKernel(const uint32_t* __restrict__ cell_count,
                               const uint8_t* __restrict__ active,
                               const uint8_t* __restrict__ lifecycle,
                               const uint8_t* __restrict__ tissue,
                               const uint8_t* __restrict__ anchored,
                               const uint16_t* __restrict__ blade_id,
                               const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
                               float* __restrict__ out_x, float* __restrict__ out_y, float* __restrict__ out_z,
                               const float* __restrict__ blade_yaw,
                               const float* __restrict__ rad_rest,
                               const float* __restrict__ turgor,
                               const int32_t* __restrict__ nb_left,
                               const int32_t* __restrict__ nb_right) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (i >= n) return;

    const float xi0 = px[i], yi0 = py[i], zi0 = pz[i];
    if (!active[i] || anchored[i] || lifecycle[i] != static_cast<uint8_t>(CellLifecycleState::Living)) {
        out_x[i] = xi0; out_y[i] = yi0; out_z[i] = zi0;
        return;
    }

    const float yaw = blade_yaw[i];
    const float wx = cosf(yaw), wz = sinf(yaw);
    const float nx = -wz, nz = wx;
    const float turgor_norm = fminf(fmaxf(turgor[i] / 0.50e6f, 0.05f), 1.2f);

    float cx = 0.0f, cy = 0.0f, cz = 0.0f, wsum = 0.0f;

    const uint16_t bid_i = blade_id[i];
    const int32_t lf = nb_left[i];
    if (lf >= 0 && static_cast<uint32_t>(lf) < n && active[lf] &&
        blade_id[lf] == bid_i &&
        lifecycle[lf] == static_cast<uint8_t>(CellLifecycleState::Living)) {
        float shrink = 1.0f;
        if (static_cast<CellTissueType>(tissue[i]) == CellTissueType::BladeBulliform ||
            static_cast<CellTissueType>(tissue[lf]) == CellTissueType::BladeBulliform) {
            shrink = 0.55f + 0.45f * fminf(turgor_norm, 1.0f);
        }
        const float rest_lat = (rad_rest[i] + rad_rest[lf]) * shrink;
        const float curl = (1.0f - shrink) * rest_lat * 0.7f;
        cx += (px[lf] + wx * rest_lat + nx * curl) - xi0;
        cy += py[lf] - yi0;
        cz += (pz[lf] + wz * rest_lat + nz * curl) - zi0;
        wsum += 1.0f;
    }

    const int32_t rt = nb_right[i];
    if (rt >= 0 && static_cast<uint32_t>(rt) < n && active[rt] &&
        blade_id[rt] == bid_i &&
        lifecycle[rt] == static_cast<uint8_t>(CellLifecycleState::Living)) {
        float shrink = 1.0f;
        if (static_cast<CellTissueType>(tissue[i]) == CellTissueType::BladeBulliform ||
            static_cast<CellTissueType>(tissue[rt]) == CellTissueType::BladeBulliform) {
            shrink = 0.55f + 0.45f * fminf(turgor_norm, 1.0f);
        }
        const float rest_lat = (rad_rest[i] + rad_rest[rt]) * shrink;
        const float curl = (1.0f - shrink) * rest_lat * 0.7f;
        cx += (px[rt] - wx * rest_lat + nx * curl) - xi0;
        cy += py[rt] - yi0;
        cz += (pz[rt] - wz * rest_lat + nz * curl) - zi0;
        wsum += 1.0f;
    }

    if (wsum > 0.0f) {
        const float s = 0.45f / wsum;
        out_x[i] = xi0 + cx * s;
        out_y[i] = yi0 + cy * s;
        out_z[i] = zi0 + cz * s;
    } else {
        out_x[i] = xi0; out_y[i] = yi0; out_z[i] = zi0;
    }
}

// ---------------------------------------------------------------------------
// Phase 17: GPU 3D Spatial-Hash Inter-Blade Capsule Contact Solver
// ---------------------------------------------------------------------------
constexpr float kContactVoxelSizeM = 0.004f; // 4 mm spatial hash voxel

__device__ __forceinline__ uint32_t contactVoxelHash(int ix, int iy, int iz, uint32_t mask) {
    const uint32_t h = (static_cast<uint32_t>(ix) * 73856093u) ^
                       (static_cast<uint32_t>(iy) * 19349663u) ^
                       (static_cast<uint32_t>(iz) * 83492791u);
    return h & mask;
}

__device__ __forceinline__ bool isBladeContactSpineCell(
    uint8_t act, uint8_t lc, uint8_t anch, float col_norm_val, float row_frac_val) {
    if (!act || anch) return false;
    if (lc == static_cast<uint8_t>(CellLifecycleState::Living)) {
        return (fabsf(col_norm_val) < 0.05f) && (row_frac_val > 0.14f);
    }
    return false; // Only living standing blades populate the contact hash (prevents dense dead-litter mats from vibrating!)
}

// Exact closest points between 3D segments P1-Q1 and P2-Q2 (Ericson, Real-Time Collision Detection).
__device__ __forceinline__ void closestPtSegmentSegment(
    float p1x, float p1y, float p1z, float q1x, float q1y, float q1z,
    float p2x, float p2y, float p2z, float q2x, float q2y, float q2z,
    float& c1x, float& c1y, float& c1z, float& c2x, float& c2y, float& c2z) {
    const float d1x = q1x - p1x, d1y = q1y - p1y, d1z = q1z - p1z;
    const float d2x = q2x - p2x, d2y = q2y - p2y, d2z = q2z - p2z;
    const float rx = p1x - p2x, ry = p1y - p2y, rz = p1z - p2z;
    const float a = d1x * d1x + d1y * d1y + d1z * d1z;
    const float e = d2x * d2x + d2y * d2y + d2z * d2z;
    const float f = d2x * rx + d2y * ry + d2z * rz;

    float s = 0.0f, t = 0.0f;
    if (a <= 1e-12f && e <= 1e-12f) {
        s = t = 0.0f;
    } else if (a <= 1e-12f) {
        s = 0.0f;
        t = fminf(fmaxf(f / e, 0.0f), 1.0f);
    } else {
        const float c = d1x * rx + d1y * ry + d1z * rz;
        if (e <= 1e-12f) {
            t = 0.0f;
            s = fminf(fmaxf(-c / a, 0.0f), 1.0f);
        } else {
            const float b = d1x * d2x + d1y * d2y + d1z * d2z;
            const float denom = a * e - b * b;
            s = (denom > 1e-12f) ? fminf(fmaxf((b * f - c * e) / denom, 0.0f), 1.0f) : 0.0f;
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = fminf(fmaxf(-c / a, 0.0f), 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = fminf(fmaxf((b - c) / a, 0.0f), 1.0f);
            }
        }
    }
    c1x = p1x + d1x * s; c1y = p1y + d1y * s; c1z = p1z + d1z * s;
    c2x = p2x + d2x * t; c2y = p2y + d2y * t; c2z = p2z + d2z * t;
}

__global__ void __launch_bounds__(256)
hashBladeSpineCellsKernel(const uint32_t* __restrict__ cell_count,
                          const uint8_t* __restrict__ active,
                          const uint8_t* __restrict__ lifecycle,
                          const uint8_t* __restrict__ anchored,
                          const float* __restrict__ col_norm,
                          const float* __restrict__ row_frac,
                          const float* __restrict__ px,
                          const float* __restrict__ py,
                          const float* __restrict__ pz,
                          uint32_t* __restrict__ contact_counts,
                          int32_t* __restrict__ contact_slots,
                          uint32_t hash_mask,
                          uint32_t bucket_cap) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (i >= n) return;
    if (!isBladeContactSpineCell(active[i], lifecycle[i], anchored[i], col_norm[i], row_frac[i])) return;

    const int ix = static_cast<int>(floorf(px[i] / kContactVoxelSizeM));
    const int iy = static_cast<int>(floorf(py[i] / kContactVoxelSizeM));
    const int iz = static_cast<int>(floorf(pz[i] / kContactVoxelSizeM));
    const uint32_t b = contactVoxelHash(ix, iy, iz, hash_mask);
    const uint32_t slot = atomicAdd(&contact_counts[b], 1u);
    if (slot < bucket_cap) {
        contact_slots[static_cast<size_t>(b) * bucket_cap + slot] = static_cast<int32_t>(i);
    }
}

__global__ void __launch_bounds__(256)
resolveBladeContactKernel(const uint32_t* __restrict__ cell_count,
                          const uint8_t* __restrict__ active,
                          const uint8_t* __restrict__ lifecycle,
                          const uint8_t* __restrict__ anchored,
                          const uint16_t* __restrict__ blade_id,
                          const float* __restrict__ col_norm,
                          const float* __restrict__ row_frac,
                          const float* __restrict__ rad_rest,
                          const int32_t* __restrict__ nb_up,
                          const float* __restrict__ px,
                          const float* __restrict__ py,
                          const float* __restrict__ pz,
                          const uint32_t* __restrict__ contact_counts,
                          const int32_t* __restrict__ contact_slots,
                          uint32_t hash_mask,
                          uint32_t bucket_cap,
                          float* __restrict__ out_dx,
                          float* __restrict__ out_dy,
                          float* __restrict__ out_dz) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (i >= n) return;
    const uint8_t lc_i = lifecycle[i];
    const bool is_living_spine = isBladeContactSpineCell(active[i], lc_i, anchored[i], col_norm[i], row_frac[i]);
    const bool is_falling_litter = (active[i] && !anchored[i] && lc_i == static_cast<uint8_t>(CellLifecycleState::DetachedFalling));
    if (!is_living_spine && !is_falling_litter) {
        out_dx[i] = 0.0f; out_dy[i] = 0.0f; out_dz[i] = 0.0f;
        return;
    }

    const float p1x = px[i], p1y = py[i], p1z = pz[i];
    const int32_t up1 = nb_up[i];
    const bool has_up1 = (up1 >= 0 && static_cast<uint32_t>(up1) < n && active[up1] && blade_id[up1] == blade_id[i]);
    const float q1x = has_up1 ? px[up1] : p1x;
    const float q1y = has_up1 ? py[up1] : p1y;
    const float q1z = has_up1 ? pz[up1] : p1z;

    const int ix0 = static_cast<int>(floorf(p1x / kContactVoxelSizeM));
    const int iy0 = static_cast<int>(floorf(p1y / kContactVoxelSizeM));
    const int iz0 = static_cast<int>(floorf(p1z / kContactVoxelSizeM));

    const uint16_t bid_i = blade_id[i];
    const float r_i = fmaxf(rad_rest[i], 0.36e-3f) * 2.1f;

    float push_x = 0.0f, push_y = 0.0f, push_z = 0.0f;
    int hit_cnt = 0;

    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const uint32_t b = contactVoxelHash(ix0 + dx, iy0 + dy, iz0 + dz, hash_mask);
                const uint32_t cnt = min(contact_counts[b], bucket_cap);
                for (uint32_t s = 0; s < cnt; ++s) {
                    const int32_t j_signed = contact_slots[static_cast<size_t>(b) * bucket_cap + s];
                    if (j_signed < 0) continue;
                    const uint32_t j = static_cast<uint32_t>(j_signed);
                    if (j >= n || blade_id[j] == bid_i) continue;

                    const float p2x = px[j], p2y = py[j], p2z = pz[j];
                    const int32_t up2 = nb_up[j];
                    const bool has_up2 = (up2 >= 0 && static_cast<uint32_t>(up2) < n && active[up2] && blade_id[up2] == blade_id[j]);
                    const float q2x = has_up2 ? px[up2] : p2x;
                    const float q2y = has_up2 ? py[up2] : p2y;
                    const float q2z = has_up2 ? pz[up2] : p2z;

                    float c1x, c1y, c1z, c2x, c2y, c2z;
                    closestPtSegmentSegment(p1x, p1y, p1z, q1x, q1y, q1z,
                                            p2x, p2y, p2z, q2x, q2y, q2z,
                                            c1x, c1y, c1z, c2x, c2y, c2z);
                    float nx = c1x - c2x, ny = c1y - c2y, nz = c1z - c2z;
                    const float d2 = nx * nx + ny * ny + nz * nz;
                    const float min_sep = r_i + fmaxf(rad_rest[j], 0.36e-3f) * 2.1f;
                    if (d2 < min_sep * min_sep) {
                        const float dist = sqrtf(fmaxf(d2, 1e-12f));
                        if (dist > 1e-6f) {
                            const float inv_d = 1.0f / dist;
                            nx *= inv_d; ny *= inv_d; nz *= inv_d;
                        } else {
                            // Deterministic fallback normal when two segments are nearly coincident
                            nx = (i < j) ? 1.0f : -1.0f;
                            ny = 0.0f;
                            nz = 0.0f;
                        }
                        const float pen = 0.5f * (min_sep - dist);
                        push_x += nx * pen;
                        push_y += ny * pen;
                        push_z += nz * pen;
                        ++hit_cnt;
                    }
                }
            }
        }
    }

    if (hit_cnt > 0) {
        const float inv_h = 1.0f / static_cast<float>(hit_cnt);
        push_x *= inv_h; push_y *= inv_h; push_z *= inv_h;
        const float mag = sqrtf(push_x * push_x + push_y * push_y + push_z * push_z);
        if (mag > 0.0012f) {
            const float sc = 0.0012f / mag;
            push_x *= sc; push_y *= sc; push_z *= sc;
        }
    }
    out_dx[i] = push_x;
    out_dy[i] = push_y;
    out_dz[i] = push_z;
}

__global__ void __launch_bounds__(256)
applyBladeContactAndReprojectKernel(const uint32_t* __restrict__ cell_count,
                                    uint32_t max_cells,
                                    const uint8_t* __restrict__ active,
                                    const uint8_t* __restrict__ lifecycle,
                                    const uint8_t* __restrict__ anchored,
                                    const uint16_t* __restrict__ blade_id,
                                    const float* __restrict__ col_norm,
                                    const float* __restrict__ len_rest,
                                    const float* __restrict__ turgor,
                                    const int32_t* __restrict__ nb_up,
                                    const float* __restrict__ in_dx,
                                    const float* __restrict__ in_dy,
                                    const float* __restrict__ in_dz,
                                    float* __restrict__ px,
                                    float* __restrict__ py,
                                    float* __restrict__ pz) {
    const uint32_t base_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (base_idx >= n || !active[base_idx] || !anchored[base_idx]) return;
    if (fabsf(col_norm[base_idx]) >= 0.05f) return;

    const uint16_t bid = blade_id[base_idx];
    int32_t prev = static_cast<int32_t>(base_idx);
    int32_t cur = nb_up[base_idx];
    int safety = 0;

    while (cur >= 0 && static_cast<uint32_t>(cur) < n && static_cast<uint32_t>(cur) < max_cells &&
           active[cur] && blade_id[cur] == bid &&
           (lifecycle[cur] == static_cast<uint8_t>(CellLifecycleState::Living) ||
            lifecycle[cur] == static_cast<uint8_t>(CellLifecycleState::SettledLitter)) &&
           safety < 128) {
        const float cx = px[cur] + in_dx[cur];
        const float cy = py[cur] + in_dy[cur];
        const float cz = pz[cur] + in_dz[cur];
        const float p0x = px[prev], p0y = py[prev], p0z = pz[prev];
        const float turgor_norm = fminf(fmaxf(turgor[cur] / 0.50e6f, 0.05f), 1.2f);
        const float rest_d = 0.5f * (len_rest[cur] + len_rest[prev]) * (1.0f + 0.03f * turgor_norm);

        const float dx = cx - p0x, dy = cy - p0y, dz = cz - p0z;
        const float inv_d = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-12f);
        px[cur] = p0x + dx * inv_d * rest_d;
        py[cur] = p0y + dy * inv_d * rest_d;
        pz[cur] = p0z + dz * inv_d * rest_d;

        prev = cur;
        cur = nb_up[cur];
        ++safety;
    }
}

__global__ void __launch_bounds__(256)
applyLitterContactKernel(const uint32_t* __restrict__ cell_count,
                         const uint8_t* __restrict__ active,
                         const uint8_t* __restrict__ lifecycle,
                         const uint8_t* __restrict__ anchored,
                         const float* __restrict__ in_dx,
                         const float* __restrict__ in_dy,
                         const float* __restrict__ in_dz,
                         float* __restrict__ px,
                         float* __restrict__ py,
                         float* __restrict__ pz) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (i >= n || !active[i] || anchored[i]) return;
    const uint8_t lc = lifecycle[i];
    if (lc == static_cast<uint8_t>(CellLifecycleState::DetachedFalling)) {
        px[i] += in_dx[i];
        py[i] += in_dy[i];
        pz[i] += in_dz[i];
    }
}

__global__ void __launch_bounds__(256)
applyTouchGrassKernel(const uint32_t* __restrict__ cell_count,
                      const uint8_t* __restrict__ active,
                      const uint8_t* __restrict__ lifecycle,
                      const uint8_t* __restrict__ anchored,
                      const float* __restrict__ row_frac,
                      float* __restrict__ px,
                      float* __restrict__ py,
                      float* __restrict__ pz,
                      float* __restrict__ vx,
                      float* __restrict__ vy,
                      float* __restrict__ vz,
                      float cx, float cy, float cz, float radius_m,
                      float drag_dx, float drag_dz) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (i >= n || !active[i] || anchored[i]) return;
    if (lifecycle[i] != static_cast<uint8_t>(CellLifecycleState::Living)) return;
    const float rf = row_frac[i];
    if (rf <= 0.08f) return;

    const float dx = px[i] - cx;
    const float dy = py[i] - cy;
    const float dz = pz[i] - cz;
    const float r_eff = fmaxf(radius_m, 0.008f);
    const float d2 = dx * dx + dy * dy * 0.5f + dz * dz;
    if (d2 >= r_eff * r_eff) return;

    const float dist = sqrtf(fmaxf(d2, 1e-10f));
    const float falloff = (1.0f - dist / r_eff) * fminf(1.0f, rf * 1.4f);
    float nx = dx / dist;
    float nz = dz / dist;
    if (dist < 1e-4f) {
        nx = 1.0f; nz = 0.0f;
    }

    // Radial parting + directional hand-sweep deflection (purely elastic, zero soil/plastic damage)
    const float radial_push = (r_eff - dist) * 0.65f * falloff;
    const float push_x = nx * radial_push + drag_dx * 0.85f * falloff;
    const float push_z = nz * radial_push + drag_dz * 0.85f * falloff;
    const float push_y = -0.35f * radial_push;

    px[i] += push_x;
    py[i] += push_y;
    pz[i] += push_z;
    vx[i] += push_x * 12.0f;
    vy[i] += push_y * 12.0f;
    vz[i] += push_z * 12.0f;
}

__device__ __forceinline__ float sampleTerrain2D(
    const float* __restrict__ surface_y, float x, float z,
    uint32_t nx, uint32_t nz, float width_m, float length_m, float soil_depth_m) {
    if (!surface_y || nx < 2 || nz < 2) {
        return soilTopElevation(x, z, soil_depth_m);
    }
    const float fx = fminf(fmaxf((x / width_m) * static_cast<float>(nx - 1), 0.0f), static_cast<float>(nx - 1));
    const float fz = fminf(fmaxf((z / length_m) * static_cast<float>(nz - 1), 0.0f), static_cast<float>(nz - 1));
    const int x0 = min(static_cast<int>(fx), static_cast<int>(nx) - 1);
    const int z0 = min(static_cast<int>(fz), static_cast<int>(nz) - 1);
    const int x1 = min(x0 + 1, static_cast<int>(nx) - 1);
    const int z1 = min(z0 + 1, static_cast<int>(nz) - 1);
    const float tx = fx - static_cast<float>(x0);
    const float tz = fz - static_cast<float>(z0);
    const float v00 = surface_y[static_cast<size_t>(z0) * nx + x0];
    const float v10 = surface_y[static_cast<size_t>(z0) * nx + x1];
    const float v01 = surface_y[static_cast<size_t>(z1) * nx + x0];
    const float v11 = surface_y[static_cast<size_t>(z1) * nx + x1];
    return (v00 * (1.0f - tx) + v10 * tx) * (1.0f - tz) + (v01 * (1.0f - tx) + v11 * tx) * tz;
}

// True 3D solid-soil-block non-penetration (treats the soil cube [0,W] x [0,surface_y] x [0,L] as a solid body!)
__device__ __forceinline__ void collideSolidSoilBlock(
    float& x, float& y, float& z,
    const float* __restrict__ surface_y,
    uint32_t nx, uint32_t nz, float W, float L, float soil_depth_m,
    float pad_m) {
    if (x >= -pad_m && x <= W + pad_m && z >= -pad_m && z <= L + pad_m) {
        const float cx = fminf(fmaxf(x, 0.0f), W);
        const float cz = fminf(fmaxf(z, 0.0f), L);
        const float sy = sampleTerrain2D(surface_y, cx, cz, nx, nz, W, L, soil_depth_m);
        if (y < sy + pad_m) {
            const float d_top = (sy + pad_m) - y;
            const float dL = x + pad_m;
            const float dR = (W + pad_m) - x;
            const float dB = z + pad_m;
            const float dF = (L + pad_m) - z;
            const float d_side = fminf(fminf(dL, dR), fminf(dB, dF));
            // Push out through the nearest physical face (top surface vs. outer vertical wall)
            if (d_top <= d_side || (x > 0.008f && x < W - 0.008f && z > 0.008f && z < L - 0.008f)) {
                y = sy + pad_m;
            } else {
                if (d_side == dL)      x = -pad_m;
                else if (d_side == dR) x = W + pad_m;
                else if (d_side == dB) z = -pad_m;
                else                   z = L + pad_m;
            }
        }
    }
    if (y < 0.0012f) y = 0.0012f; // Table plinth floor
}

// Detached/uprooted grass blades fall under realistic gravity, wake up if soil is dug beneath them,
// and collide against the solid 3D soil block!
__global__ void __launch_bounds__(256)
stepFallingLitterKernel(const uint32_t* __restrict__ cell_count,
                        const uint8_t* __restrict__ active,
                        uint8_t* __restrict__ lifecycle,
                        float* __restrict__ px, float* __restrict__ py, float* __restrict__ pz,
                        float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
                        float* __restrict__ turgor,
                        float dt,
                        GrassEnvironment env) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (i >= n || !active[i]) return;
    const uint8_t lc = lifecycle[i];
    if (lc != static_cast<uint8_t>(CellLifecycleState::DetachedFalling) &&
        lc != static_cast<uint8_t>(CellLifecycleState::SettledLitter)) return;

    const float W = fmaxf(env.terrain_width_m, 0.05f);
    const float L = fmaxf(env.terrain_length_m, 0.05f);
    const bool on_block = (px[i] >= 0.0f && px[i] <= W && pz[i] >= 0.0f && pz[i] <= L);
    const float ground_y = on_block
        ? (sampleTerrain2D(env.live_surface_y, px[i], pz[i],
                           env.terrain_nx, env.terrain_nz, W, L, env.soil_depth_m) + 0.0015f)
        : 0.0012f;

    // Wake up already-settled litter ONLY if on top of the soil block and an actual crater (>8 mm) is dug underneath it!
    if (lc == static_cast<uint8_t>(CellLifecycleState::SettledLitter)) {
        if (on_block && py[i] > ground_y + 0.008f) {
            lifecycle[i] = static_cast<uint8_t>(CellLifecycleState::DetachedFalling);
        } else {
            if (on_block) py[i] = ground_y;
            return;
        }
    }

    // Detached blades lose turgor rapidly -> zero bending stiffness
    turgor[i] = fmaxf(0.0f, turgor[i] - 0.35e6f * dt);

    const float drag = expf(-2.5f * dt);
    float nvx = (vx[i] + env.wind_x * 0.4f * dt) * drag;
    float nvy = (vy[i] - 9.81f * dt) * drag;
    float nvz = (vz[i] + env.wind_z * 0.4f * dt) * drag;

    float nx = fminf(fmaxf(px[i] + nvx * dt, -0.02f), W + 0.02f);
    float nz = fminf(fmaxf(pz[i] + nvz * dt, -0.02f), L + 0.02f);
    float ny = py[i] + nvy * dt;

    const float pre_y = ny;
    collideSolidSoilBlock(nx, ny, nz, env.live_surface_y, env.terrain_nx, env.terrain_nz, W, L, env.soil_depth_m, 0.00035f);
    if (ny > pre_y + 1e-6f) {
        nvx *= 0.25f;
        nvy = 0.0f;
        nvz *= 0.25f;
        lifecycle[i] = static_cast<uint8_t>(CellLifecycleState::SettledLitter);
    }

    px[i] = nx; py[i] = ny; pz[i] = nz;
    vx[i] = nvx; vy[i] = nvy; vz[i] = nvz;
}

// Limp-thread XPBD chain relaxation for fallen/uprooted blades: zero bending rigidity,
// folds sideways & drapes smoothly over crater rims and soil mounds, with PBD velocity projection!
__global__ void __launch_bounds__(256)
solveLitterThreadKernel(const uint32_t* __restrict__ cell_count,
                        const uint8_t* __restrict__ active,
                        uint8_t* __restrict__ lifecycle,
                        const int32_t* __restrict__ nb_down,
                        const float* __restrict__ len_rest,
                        const float* __restrict__ blade_yaw,
                        float* __restrict__ px, float* __restrict__ py, float* __restrict__ pz,
                        float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
                        float dt,
                        GrassEnvironment env) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (i >= n || !active[i]) return;
    const uint8_t lc = lifecycle[i];
    if (lc != static_cast<uint8_t>(CellLifecycleState::DetachedFalling) &&
        lc != static_cast<uint8_t>(CellLifecycleState::SettledLitter)) return;

    const int32_t dn = nb_down[i];
    if (dn < 0 || static_cast<uint32_t>(dn) >= n || !active[dn]) return;
    const uint8_t dlc = lifecycle[dn];
    if (dlc != static_cast<uint8_t>(CellLifecycleState::DetachedFalling) &&
        dlc != static_cast<uint8_t>(CellLifecycleState::SettledLitter)) return;

    float x = px[i], y = py[i], z = pz[i];
    const float x0 = px[dn], y0 = py[dn], z0 = pz[dn];

    const float W = fmaxf(env.terrain_width_m, 0.05f);
    const float L = fmaxf(env.terrain_length_m, 0.05f);
    const bool on_block = (x >= 0.0f && x <= W && z >= 0.0f && z <= L);
    const float ground_y = on_block
        ? (sampleTerrain2D(env.live_surface_y, x, z,
                           env.terrain_nx, env.terrain_nz, W, L, env.soil_depth_m) + 0.0008f)
        : 0.001f;

    const float rest = fmaxf(len_rest[i], 0.0008f);
    const bool top_settled = (lc == static_cast<uint8_t>(CellLifecycleState::SettledLitter) &&
                              on_block && y <= ground_y + 0.008f);
    const bool overhang_settled = (!on_block && (y <= 0.003f || y <= y0 - 0.15f * rest));
    if (top_settled || overhang_settled) {
        return;
    }

    // Only apply gravity collapse while actively falling through air OR overhanging above parent!
    if (lc == static_cast<uint8_t>(CellLifecycleState::DetachedFalling) || (!on_block && y > y0 - 0.15f * rest)) {
        y -= 0.45f * dt;
    }

    float dx = x - x0;
    float dy = y - y0;
    float dz = z - z0;
    const float d2 = dx * dx + dy * dy + dz * dz;
    const float d = sqrtf(d2);

    if (d < 1e-5f || (fabsf(dx) + fabsf(dz) < 1e-4f && dy > 0.0f)) {
        const float yaw = blade_yaw[i];
        dx += cosf(yaw) * rest * 0.45f;
        dz += sinf(yaw) * rest * 0.45f;
    }

    const float inv_d = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-12f);
    const float tx = x0 + dx * inv_d * rest;
    const float ty = y0 + dy * inv_d * rest;
    const float tz = z0 + dz * inv_d * rest;

    // Heavily damped relaxation eliminates parallel Jacobi worm-wiggling
    const float alpha = (lc == static_cast<uint8_t>(CellLifecycleState::DetachedFalling)) ? 0.22f : 0.10f;
    x += (tx - x) * alpha;
    y += (ty - y) * alpha;
    z += (tz - z) * alpha;

    // Solid 3D soil-block collision with 2.8 mm exterior clearance so overhanging edges drape cleanly outside the wall
    collideSolidSoilBlock(x, y, z, env.live_surface_y, env.terrain_nx, env.terrain_nz, W, L, env.soil_depth_m, 0.00035f);

    const float fx = fminf(fmaxf(x, -0.02f), W + 0.02f);
    const float fy = y;
    const float fz = fminf(fmaxf(z, -0.02f), L + 0.02f);
    const float move_dist = sqrtf((fx - px[i]) * (fx - px[i]) + (fy - py[i]) * (fy - py[i]) + (fz - pz[i]) * (fz - pz[i]));

    px[i] = fx;
    py[i] = fy;
    pz[i] = fz;

    // Physical PBD velocity projection: eliminate phantom gravity velocity accumulated against taut chain tension
    vx[i] *= 0.45f;
    vy[i] = (fy < y0) ? fmaxf(vy[i] * 0.25f, 0.0f) : (vy[i] * 0.45f);
    vz[i] *= 0.45f;

    // Static equilibrium: overhanging cell hanging taut below its parent with negligible motion settles cleanly
    if (!on_block && fy <= y0 - 0.10f * rest && move_dist < 0.0008f) {
        vx[i] = 0.0f; vy[i] = 0.0f; vz[i] = 0.0f;
        lifecycle[i] = static_cast<uint8_t>(CellLifecycleState::SettledLitter);
    }
}

// Phase 7: RothC-26.3 microbial decomposition with a(T), b(TSMD), clay BIO/HUM partitioning,
// C:N 24:1 mineralization/immobilization gate, and lock-free ring-buffer push on humification!
__global__ void __launch_bounds__(256)
stepLitterDecompositionKernel(const uint32_t* __restrict__ cell_count,
                              uint32_t* __restrict__ free_tail,
                              uint32_t* __restrict__ free_ring,
                              uint32_t ring_mask,
                              uint8_t* __restrict__ active,
                              uint8_t* __restrict__ lifecycle,
                              uint8_t* __restrict__ anchored,
                              int32_t* __restrict__ nb_down,
                              int32_t* __restrict__ nb_up,
                              int32_t* __restrict__ nb_left,
                              int32_t* __restrict__ nb_right,
                              const float* __restrict__ px,
                              const float* __restrict__ py,
                              const float* __restrict__ pz,
                              float* __restrict__ dpm_c,
                              float* __restrict__ rpm_c,
                              float* __restrict__ nitrogen,
                              float* __restrict__ decay,
                              float* __restrict__ chlorophyll,
                              const float* __restrict__ soil_theta,
                              const float* __restrict__ soil_temp_c,
                              float* __restrict__ soil_nitrate,
                              float* __restrict__ soil_bio,
                              float* __restrict__ soil_hum,
                              uint32_t r_nx, uint32_t r_ny, uint32_t r_nz,
                              float r_inv_dx, float r_inv_dy, float r_inv_dz,
                              float voxel_vol_m3,
                              float theta_r, float theta_s, float clay_percent,
                              float dt,
                              GrassPhysiologyParams phys) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (i >= n || !active[i]) return;
    if (lifecycle[i] != static_cast<uint8_t>(CellLifecycleState::SettledLitter)) return;

    const int rx = min(max(static_cast<int>(px[i] * r_inv_dx), 0), static_cast<int>(r_nx) - 1);
    const int ry = static_cast<int>(r_ny) - 1; // Topsoil microbial horizon
    const int rz = min(max(static_cast<int>(pz[i] * r_inv_dz), 0), static_cast<int>(r_nz) - 1);
    const size_t vidx = (static_cast<size_t>(ry) * r_nz + rz) * r_nx + rx;

    const float theta = soil_theta[vidx];
    const float T = soil_temp_c ? soil_temp_c[vidx] : 20.0f;

    // RothC-26.3 temperature modifier a(T) normalized to 1.0 at T = 20 C (a(20) ~ 2.75)
    const float a_T_raw = (T > -18.0f) ? (47.9f / (1.0f + expf(106.0f / (T + 18.3f)))) : 0.0f;
    const float a_T = a_T_raw / 2.75f;

    // RothC-26.3 moisture modifier b in [0.2, 1.0] governed by TSMD_max(clay%)
    const float tsmd_max = 20.0f + 1.3f * clay_percent - 0.01f * clay_percent * clay_percent;
    const float se = fminf(fmaxf((theta - theta_r) / fmaxf(theta_s - theta_r, 1e-4f), 0.0f), 1.0f);
    const float deficit = (1.0f - se) * tsmd_max;
    const float b_M = (deficit <= 0.444f * tsmd_max)
        ? 1.0f
        : fmaxf(0.2f, 0.2f + 0.8f * (tsmd_max - deficit) / fmaxf(0.556f * tsmd_max, 1.0f));
    const float f_env = a_T * b_M;

    const float c_dpm = dpm_c[i];
    const float c_rpm = rpm_c[i];
    const float n_org = nitrogen[i];
    const float total_c = c_dpm + c_rpm;
    if (total_c <= 1e-11f) {
        decay[i] = 1.0f;
        lifecycle[i] = static_cast<uint8_t>(CellLifecycleState::Humified);
        active[i] = 0;
        nb_down[i] = -1; nb_up[i] = -1; nb_left[i] = -1; nb_right[i] = -1;
        pushFreeSlot(free_tail, free_ring, ring_mask, i);
        return;
    }

    const float d_dpm = c_dpm * (1.0f - expf(-phys.litter_dpm_decay_rate * f_env * dt));
    const float d_rpm = c_rpm * (1.0f - expf(-phys.litter_rpm_decay_rate * f_env * dt));
    const float d_c_total = d_dpm + d_rpm;

    // Stoichiometric C:N gate (C:N < 24 -> Net Mineralization; C:N > 24 -> Net Immobilization)
    const float n_released = n_org * (d_c_total / total_c);
    const float n_microbe_demand = d_c_total / phys.cn_mineralize_thresh;
    const float net_n_to_soil = n_released - n_microbe_demand;

    float actual_c_decayed = 0.0f;
    if (net_n_to_soil >= 0.0f) {
        dpm_c[i]    = fmaxf(0.0f, c_dpm - d_dpm);
        rpm_c[i]    = fmaxf(0.0f, c_rpm - d_rpm);
        nitrogen[i] = fmaxf(0.0f, n_org - n_released);
        actual_c_decayed = d_c_total;
        atomicAdd(&soil_nitrate[vidx], net_n_to_soil / fmaxf(voxel_vol_m3, 1e-12f));
    } else {
        const float needed_conc = (-net_n_to_soil) / fmaxf(voxel_vol_m3, 1e-12f);
        const float avail_conc = fmaxf(0.0f, soil_nitrate[vidx]);
        const float taken_conc = fminf(needed_conc, avail_conc * 0.25f);
        // Basal fungal saprotroph respiration floor (18%) prevents high-C straw from freezing at 0% decay
        // when topsoil inorganic nitrate is temporarily depleted; carbon still burns down until C:N < 24!
        const float frac = (needed_conc > 1e-12f) ? fmaxf(0.18f, taken_conc / needed_conc) : 1.0f;
        dpm_c[i]    = fmaxf(0.0f, c_dpm - d_dpm * frac);
        rpm_c[i]    = fmaxf(0.0f, c_rpm - d_rpm * frac);
        actual_c_decayed = d_c_total * frac;
        nitrogen[i] = n_org + taken_conc * voxel_vol_m3;
        atomicAdd(&soil_nitrate[vidx], -taken_conc);
    }

    // RothC-26.3 clay partitioning: x = 1.67 * (1.85 + 1.60 * exp(-0.0786 * %clay))
    // x/(x+1) -> CO2 respired; 1/(x+1) -> 46% BIO + 54% HUM written into soil pools!
    if (actual_c_decayed > 0.0f && soil_bio && soil_hum) {
        const float x_clay = 1.67f * (1.85f + 1.60f * expf(-0.0786f * clay_percent));
        const float frac_retained = 1.0f / (x_clay + 1.0f);
        const float c_retained_conc = (actual_c_decayed * frac_retained) / fmaxf(voxel_vol_m3, 1e-12f);
        atomicAdd(&soil_bio[vidx], c_retained_conc * 0.46f);
        atomicAdd(&soil_hum[vidx], c_retained_conc * 0.54f);
    }

    const float rem_frac = (dpm_c[i] + rpm_c[i]) / 1.8e-7f;
    decay[i] = fminf(1.0f, fmaxf(decay[i], 1.0f - rem_frac));
    chlorophyll[i] = fmaxf(0.0f, chlorophyll[i] - 0.16f * f_env * dt);
    if (decay[i] >= 0.94f || (dpm_c[i] + rpm_c[i]) <= 1.0e-8f) {
        decay[i] = 1.0f;
        lifecycle[i] = static_cast<uint8_t>(CellLifecycleState::Humified);
        active[i] = 0;
        nb_down[i] = -1; nb_up[i] = -1; nb_left[i] = -1; nb_right[i] = -1;
        pushFreeSlot(free_tail, free_ring, ring_mask, i);
    }
}

__global__ void __launch_bounds__(256)
meristemMitosisKernel(uint32_t* __restrict__ cell_count,
                      uint32_t max_cells,
                      uint32_t* __restrict__ free_head,
                      uint32_t cached_free_tail,
                      const uint32_t* __restrict__ free_ring,
                      uint32_t ring_mask,
                      uint8_t* __restrict__ active,
                      uint8_t* __restrict__ lifecycle,
                      uint8_t* __restrict__ tissue,
                      uint8_t* __restrict__ anchored,
                      uint16_t* __restrict__ blade_id,
                      const float* __restrict__ blade_cur_len,
                      const float* __restrict__ blade_max_len,
                      const float* __restrict__ blade_local_rfr,
                      float* __restrict__ px, float* __restrict__ py, float* __restrict__ pz,
                      float* __restrict__ prev_x, float* __restrict__ prev_y, float* __restrict__ prev_z,
                      float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
                      float* __restrict__ blade_yaw, float* __restrict__ row_frac, float* __restrict__ col_norm,
                      float* __restrict__ dist_from_base,
                      float* __restrict__ len_rest, float* __restrict__ rad_rest,
                      float* __restrict__ water_vol, float* __restrict__ rest_vol,
                      float* __restrict__ solute_mol, float* __restrict__ turgor, float* __restrict__ psi,
                      float* __restrict__ phloem_p, float* __restrict__ embolism,
                      float* __restrict__ carbon, float* __restrict__ dpm_c, float* __restrict__ rpm_c,
                      float* __restrict__ nitrogen, float* __restrict__ chlorophyll, float* __restrict__ decay,
                      int32_t* __restrict__ nb_down, int32_t* __restrict__ nb_up,
                      int32_t* __restrict__ nb_left, int32_t* __restrict__ nb_right,
                      uint32_t scan_limit,
                      GrassPhysiologyParams phys) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= scan_limit || !active[i]) return;
    if (lifecycle[i] != static_cast<uint8_t>(CellLifecycleState::Living)) return;
    if (static_cast<CellTissueType>(tissue[i]) != CellTissueType::IntercalaryMeristem) return;
    if (len_rest[i] < phys.divide_length_m || carbon[i] < 1.5e-9f) return;
    const uint16_t bid = blade_id[i];
    const float sas_scale = (blade_local_rfr[bid] < 0.45f) ? 1.12f : 1.0f;
    if (blade_cur_len[bid] >= blade_max_len[bid] * sas_scale) return;

    uint32_t child = 0;
    if (!popOrAllocCellSlot(free_head, cached_free_tail, free_ring, ring_mask, cell_count, max_cells, child)) {
        return;
    }

    const float half_len = 0.5f * len_rest[i];
    const float half_v0  = 0.5f * rest_vol[i];
    const float half_w   = 0.5f * water_vol[i];
    const float half_s   = 0.5f * solute_mol[i];
    const float half_c   = 0.5f * carbon[i];
    const float half_n   = 0.5f * nitrogen[i];

    len_rest[i]   = half_len;
    rest_vol[i]   = half_v0;
    water_vol[i]  = half_w;
    solute_mol[i] = half_s;
    carbon[i]     = half_c;
    nitrogen[i]   = half_n;

    active[child]      = 1;
    lifecycle[child]   = static_cast<uint8_t>(CellLifecycleState::Living);
    anchored[child]    = 0;
    blade_id[child]    = bid;
    // Preserve monocot longitudinal tissue file (keeps central xylem pipe continuous through regrowth!)
    const float cn_i = col_norm[i];
    if (fabsf(cn_i) < 0.05f) {
        tissue[child] = static_cast<uint8_t>(CellTissueType::BladeXylem);
    } else if (fabsf(cn_i) > 0.90f) {
        tissue[child] = static_cast<uint8_t>(CellTissueType::BladeEpidermis);
    } else {
        tissue[child] = static_cast<uint8_t>(CellTissueType::BladeMesophyll);
    }
    px[child]          = prev_x[child] = px[i];
    py[child]          = prev_y[child] = py[i] + half_len;
    pz[child]          = prev_z[child] = pz[i];
    vx[child]          = vx[i];
    vy[child]          = vy[i];
    vz[child]          = vz[i];
    blade_yaw[child]   = blade_yaw[i];
    row_frac[child]    = 0.05f;
    col_norm[child]    = col_norm[i];
    dist_from_base[child] = half_len;
    len_rest[child]    = half_len;
    rad_rest[child]    = rad_rest[i];
    rest_vol[child]    = half_v0;
    water_vol[child]   = half_w;
    solute_mol[child]  = half_s;
    turgor[child]      = turgor[i];
    psi[child]         = psi[i];
    phloem_p[child]    = 1.2e6f;
    embolism[child]    = embolism[i];
    carbon[child]      = half_c;
    dpm_c[child]       = 0.59f * 1.6e-7f;
    rpm_c[child]       = 0.41f * 1.6e-7f;
    nitrogen[child]    = half_n;
    chlorophyll[child] = chlorophyll[i];
    decay[child]       = 0.0f;

    const int32_t old_up = nb_up[i];
    nb_down[child]  = static_cast<int32_t>(i);
    nb_up[child]    = old_up;
    nb_left[child]  = -1;
    nb_right[child] = -1;
    nb_up[i]        = static_cast<int32_t>(child);
    if (old_up >= 0 && static_cast<uint32_t>(old_up) < max_cells) {
        nb_down[old_up] = static_cast<int32_t>(child);
    }
}

// Phase 8: Local 660/730 nm R:FR Canopy Shading + Crown WSC Fructan + 4-Mode Mortality + 3-Leaf Turnover
__global__ void __launch_bounds__(256)
stepBladeMortalityAndTurnoverKernel(uint32_t total_blades,
                                      uint32_t cols,
                                      uint32_t max_cells,
                                      uint8_t* __restrict__ blade_active,
                                      const int32_t* __restrict__ blade_base_cell,
                                      const float* __restrict__ blade_ox,
                                      const float* __restrict__ blade_oy,
                                      const float* __restrict__ blade_oz,
                                      float* __restrict__ blade_health,
                                      float* __restrict__ blade_wsc,
                                      float* __restrict__ blade_gdd,
                                      float* __restrict__ blade_local_rfr,
                                      const float* __restrict__ blade_local_o2,
                                      float* __restrict__ blade_carbon_export,
                                      float* __restrict__ blade_plastic_bx,
                                      float* __restrict__ blade_plastic_bz,
                                      const float* __restrict__ blade_gene_resilience,
                                      const float* __restrict__ canopy_lai,
                                      const uint8_t* __restrict__ active,
                                      uint8_t* __restrict__ lifecycle,
                                      float* __restrict__ turgor,
                                      const float* __restrict__ embolism,
                                      const float* __restrict__ nitrogen,
                                      float* __restrict__ dpm_c,
                                      float* __restrict__ chlorophyll,
                                      int32_t* __restrict__ nb_down,
                                      int32_t* __restrict__ nb_up,
                                      int32_t* __restrict__ nb_left,
                                      int32_t* __restrict__ nb_right,
                                      int32_t* __restrict__ clip_head_cell,
                                      uint32_t* __restrict__ clip_write_head,
                                      uint32_t clip_ring_mask,
                                      float dt,
                                      GrassEnvironment env) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blades) return;

    // Sample local 660/730 nm Red:Far-Red ratio at every blade/dormant bud position!
    const float local_lai = canopy_lai ? sampleCanopyLai(canopy_lai, blade_ox[b], blade_oy[b] + 0.006f, blade_oz[b],
                                                       env.terrain_width_m, env.terrain_length_m, env.soil_depth_m) : 0.0f;
    blade_local_rfr[b] = 1.15f * expf(-0.48f * local_lai);

    // Standing-dead (2) or uprooted (4) blades transition to fully humified (3) once their base cell humifies
    if (blade_active[b] == 2 || blade_active[b] == 4) {
        if (blade_carbon_export) blade_carbon_export[b] = 0.0f;
        const int32_t mb = blade_base_cell[b * cols + (cols / 2)];
        if (mb < 0 || static_cast<uint32_t>(mb) >= max_cells || !active[mb]) {
            blade_active[b] = 3;
        }
        return;
    }
    if (blade_active[b] != 1) {
        if (blade_carbon_export) blade_carbon_export[b] = 0.0f;
        return;
    }

    const uint32_t mid_c = cols / 2;
    const int32_t mid_base = blade_base_cell[b * cols + mid_c];
    float mean_emb = 0.0f;
    float mean_turg = 0.50e6f;
    int cell_cnt = 0;
    if (mid_base >= 0 && static_cast<uint32_t>(mid_base) < max_cells) {
        int32_t cur = mid_base;
        float tsum = 0.0f;
        while (cur >= 0 && static_cast<uint32_t>(cur) < max_cells &&
               active[cur] && lifecycle[cur] == static_cast<uint8_t>(CellLifecycleState::Living) && cell_cnt < 64) {
            mean_emb += embolism[cur];
            tsum += turgor[cur];
            ++cell_cnt;
            cur = nb_up[cur];
        }
        if (cell_cnt > 0) mean_turg = tsum / static_cast<float>(cell_cnt);
    }
    if (cell_cnt > 0) mean_emb /= static_cast<float>(cell_cnt);

    // Phase 10: Elastic turgor recovery of trampled blades (turgid blades spring back over hours; dry creased blades stay bent!)
    if (blade_plastic_bx && blade_plastic_bz) {
        const float turg_norm = fminf(fmaxf(mean_turg / 0.45e6f, 0.0f), 1.2f);
        if (turg_norm > 0.45f) {
            const float rec = expf(-0.22f * turg_norm * dt);
            blade_plastic_bx[b] *= rec;
            blade_plastic_bz[b] *= rec;
        }
    }

    // 1. Crown Water-Soluble Carbohydrate (WSC / Fructan) Balance
    //    Daytime photosynthesis replenishes WSC; nocturnal dark respiration & post-mow regrowth draw it down
    float wsc = blade_wsc[b];
    const float q10_resp = powf(2.0f, (env.air_temp_c - 20.0f) * 0.1f);
    if (env.sunlight_intensity > 0.15f && env.air_temp_c > 4.9f && env.air_temp_c < 36.0f && cell_cnt > 4) {
        const float leaf_factor = fminf(1.0f, static_cast<float>(cell_cnt) / 14.0f);
        wsc += 0.06f * env.sunlight_intensity * env.soil_moisture_beta * leaf_factor * dt;
    } else {
        // Dark respiration / severe defoliation draws down fructan reserves (~8-10 day reserve in total darkness)
        wsc -= 0.0045f * q10_resp * dt;
    }
    if (cell_cnt > 0 && cell_cnt <= 8 && env.air_temp_c > 4.9f) {
        // Regrowing stubble actively mobilizes sheath fructans
        wsc -= 0.010f * dt;
    }
    if (env.enable_epichloe_endophyte && env.air_temp_c > 4.9f) {
        // Systemic Epichloe fungal endophyte draws a small continuous carbon/WSC maintenance cost
        wsc -= 0.0025f * dt;
    }
    wsc = fminf(fmaxf(wsc, 0.0f), 1.5f);
    blade_wsc[b] = wsc;

    // 2. Four Biophysical Mortality Pathways modulated by per-blade genetic resilience + Epichloe endophyte!
    float health = blade_health[b];
    const float eff_crown_psi = (env.blade_root_water_psi_pa && b < env.linked_blade_count)
        ? env.blade_root_water_psi_pa[b] : env.crown_water_potential_pa;
    const float resil = fmaxf(0.5f, blade_gene_resilience[b]);
    const float endo_heat_bonus = env.enable_epichloe_endophyte ? 2.2f : 0.0f;
    const float endo_drought_bonus_pa = env.enable_epichloe_endophyte ? 0.35e6f : 0.0f;
    if (env.enable_mortality) {
        float stress = 0.0f;
        // (a) Hydraulic drought failure (severe xylem embolism or lethal crown water potential)
        if (mean_emb > (0.80f + 0.08f * resil) || eff_crown_psi < (-2.2e6f - 0.5e6f * resil - endo_drought_bonus_pa)) {
            stress += 0.14f / resil;
        }
        // (b) Heat stress PSII & membrane electrolyte leakage (genetic threshold ~33.5..38 C, +2.2 C with Epichloe)
        const float heat_thresh = 35.0f + (resil - 1.0f) * 5.0f + endo_heat_bonus;
        if (env.air_temp_c > heat_thresh) {
            stress += (0.045f / resil) * (env.air_temp_c - heat_thresh);
        }
        // (c) Freezing LT50 winterkill (genetic threshold ~-4..-9 C)
        const float frost_thresh = -6.0f - (resil - 1.0f) * 5.0f;
        if (env.air_temp_c < frost_thresh) {
            stress += (0.055f / resil) * (frost_thresh - env.air_temp_c);
        }
        // (d) Crown WSC fructan starvation (repeated scalping / prolonged darkness)
        if (wsc <= 0.02f) {
            stress += 0.18f / resil;
        }
        // (e) Sustained root waterlogging anoxia (per-blade local puddle O2 if synced, else linked root O2 or global O2)
        float eff_o2 = env.root_o2_frac;
        if (env.blade_root_o2_frac && b < env.linked_blade_count) {
            eff_o2 = env.blade_root_o2_frac[b];
        }
        if (blade_local_o2 && blade_local_o2[b] >= 0.0f) {
            eff_o2 = fminf(eff_o2, blade_local_o2[b]);
        }
        if (eff_o2 < 0.025f) {
            stress += (0.07f / resil) * (0.025f - eff_o2) / 0.025f;
        }

        if (stress > 0.0f) {
            health = fmaxf(0.0f, health - stress * dt);
        } else if (env.air_temp_c > 4.9f && wsc > 0.20f) {
            health = fminf(1.0f, health + 0.04f * dt);
        }
        blade_health[b] = health;

        if (health <= 0.0f) {
            blade_active[b] = 2; // Standing-dead / shriveling blade (stays rooted, discolors, shrivels, rots in place!)
            if (blade_carbon_export) blade_carbon_export[b] = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) {
                int32_t cur = blade_base_cell[b * cols + c];
                int safety = 0;
                while (cur >= 0 && static_cast<uint32_t>(cur) < max_cells && safety < 128) {
                    const int32_t next = nb_up[cur];
                    if (active[cur] && lifecycle[cur] == static_cast<uint8_t>(CellLifecycleState::Living)) {
                        lifecycle[cur] = static_cast<uint8_t>(CellLifecycleState::SettledLitter);
                        turgor[cur] = 0.0f;
                        chlorophyll[cur] = 0.14f;
                        dpm_c[cur] *= 0.65f; // Remobilization left dead high-C straw
                        nb_left[cur] = -1;
                        nb_right[cur] = -1; // Keep longitudinal nb_up/nb_down intact for smooth shriveled ribbon!
                    }
                    cur = next;
                    ++safety;
                }
            }
            return;
        }
    }

    // 3. Determinate 3-Leaf-Per-Tiller Thermal Lifespan Turnover (~350 GDD above 4.9 C; 24 hr = 1 day)
    if (env.air_temp_c > 4.9f && cell_cnt >= 14) {
        const float gdd = blade_gdd[b] + (env.air_temp_c - 4.9f) * (dt / 24.0f);
        blade_gdd[b] = gdd;
        if (gdd >= 350.0f) {
            blade_gdd[b] = 0.0f;
            // Naturally senesce & shed upper lamina (> row 4, above sheath/collar) while retaining basal meristem
            for (uint32_t c = 0; c < cols; ++c) {
                int32_t cur = blade_base_cell[b * cols + c];
                int row = 0;
                while (cur >= 0 && static_cast<uint32_t>(cur) < max_cells && row < 128) {
                    const int32_t next = nb_up[cur];
                    if (row == 4) {
                        nb_up[cur] = -1;
                    } else if (row > 4 && active[cur] &&
                               lifecycle[cur] == static_cast<uint8_t>(CellLifecycleState::Living)) {
                        lifecycle[cur] = static_cast<uint8_t>(CellLifecycleState::DetachedFalling);
                        chlorophyll[cur] = 0.12f;
                        if (row == 5) {
                            nb_down[cur] = -1;
                            if (c == mid_c && clip_head_cell && clip_write_head) {
                                const uint32_t slot = atomicAdd(clip_write_head, 1u) & clip_ring_mask;
                                clip_head_cell[slot] = cur;
                            }
                        }
                        nb_left[cur] = -1;
                        nb_right[cur] = -1;
                    }
                    cur = next;
                    ++row;
                }
            }
        }
    }

    // Phase 16: Per-blade phloem carbon export to its linked root subtree.
    // Emerging tillers with healthy WSC reserves (>= 0.25) still export base fructan carbon to establish nodal roots;
    // severe defoliation / shading / WSC depletion drops export < 0.25, halting root elongation!
    if (blade_carbon_export) {
        const float leaf_frac = fminf(1.0f, static_cast<float>(cell_cnt) / 10.0f);
        const float light_fac = (env.sunlight_intensity > 0.10f) ? fminf(1.2f, 0.35f + 0.65f * env.sunlight_intensity) : 0.20f;
        const float wsc_establish = (wsc > 0.25f && health > 0.50f && cell_cnt >= 3) ? 0.35f : 0.0f;
        blade_carbon_export[b] = fminf(1.5f, fmaxf(leaf_frac * health * fminf(1.2f, wsc * 1.1f) * light_fac, wsc_establish));
    }
}

// Phase 7 & 8: Local Canopy R:FR Tillering Trigger — activates dormant axillary tiller buds
// wherever local R:FR > 0.42 (e.g. inside a 3D Scissors snipped patch or after mowing!).
__global__ void __launch_bounds__(256)
activateTillersKernel(uint32_t* __restrict__ cell_count,
                      uint32_t max_cells,
                      uint32_t* __restrict__ free_head,
                      uint32_t cached_free_tail,
                      const uint32_t* __restrict__ free_ring,
                      uint32_t ring_mask,
                      uint32_t* __restrict__ tiller_budget,
                      uint32_t* __restrict__ new_tiller_count,
                      int32_t* __restrict__ new_tiller_ids,
                      uint32_t max_new_tiller_ids,
                      uint8_t* __restrict__ blade_active,
                      int32_t* __restrict__ blade_base_cell,
                      const float* __restrict__ blade_ox,
                      const float* __restrict__ blade_oy,
                      const float* __restrict__ blade_oz,
                      const float* __restrict__ blade_meta_yaw,
                      const float* __restrict__ blade_len_scale,
                      const float* __restrict__ blade_local_rfr,
                      const float* __restrict__ blade_wsc,
                      const float* __restrict__ blade_health,
                      uint32_t num_primary_blades,
                      uint8_t* __restrict__ active,
                      uint8_t* __restrict__ lifecycle,
                      uint8_t* __restrict__ tissue,
                      uint8_t* __restrict__ anchored,
                      uint16_t* __restrict__ blade_id,
                      float* __restrict__ px, float* __restrict__ py, float* __restrict__ pz,
                      float* __restrict__ prev_x, float* __restrict__ prev_y, float* __restrict__ prev_z,
                      float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
                      float* __restrict__ blade_yaw, float* __restrict__ row_frac, float* __restrict__ col_norm,
                      float* __restrict__ dist_from_base,
                      float* __restrict__ len_rest, float* __restrict__ rad_rest,
                      float* __restrict__ water_vol, float* __restrict__ rest_vol,
                      float* __restrict__ solute_mol, float* __restrict__ turgor, float* __restrict__ psi,
                      float* __restrict__ phloem_p, float* __restrict__ embolism,
                      float* __restrict__ carbon, float* __restrict__ dpm_c, float* __restrict__ rpm_c,
                      float* __restrict__ nitrogen, float* __restrict__ chlorophyll, float* __restrict__ decay,
                      int32_t* __restrict__ nb_down, int32_t* __restrict__ nb_up,
                      int32_t* __restrict__ nb_left, int32_t* __restrict__ nb_right,
                      uint32_t total_blades, uint32_t cols,
                      float init_len, float init_rad,
                      GrassPhysiologyParams phys) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blades || blade_active[b] != 0) return;

    // Require local canopy opening (R:FR > 0.42) AND healthy parent crown WSC reserve!
    if (blade_local_rfr[b] <= 0.42f) return;
    if (b >= num_primary_blades && num_primary_blades > 0) {
        const uint32_t parent = (b - num_primary_blades) % num_primary_blades;
        if (blade_active[parent] != 1 || blade_health[parent] < 0.35f || blade_wsc[parent] < 0.20f) {
            return;
        }
    }

    // Claim 1 unit of per-step tiller activation budget
    const uint32_t ticket = atomicSub(tiller_budget, 1u);
    if (ticket == 0u || ticket > 1024u) {
        atomicAdd(tiller_budget, 1u);
        return;
    }

    constexpr uint32_t kInitTillerRows = 4;
    // Allocate 4 rows x cols cells for this newly sprouted tiller
    int32_t grid_ids[4 * 7]; // cols <= 7
    const uint32_t safe_cols = min(cols, 7u);
    bool alloc_ok = true;
    uint32_t allocated = 0;
    for (uint32_t r = 0; r < kInitTillerRows && alloc_ok; ++r) {
        for (uint32_t c = 0; c < safe_cols; ++c) {
            uint32_t slot = 0;
            if (!popOrAllocCellSlot(free_head, cached_free_tail, free_ring, ring_mask, cell_count, max_cells, slot)) {
                alloc_ok = false;
                break;
            }
            grid_ids[r * safe_cols + c] = static_cast<int32_t>(slot);
            ++allocated;
        }
    }
    if (!alloc_ok) {
        return;
    }

    const float bx = blade_ox[b];
    const float crown_y = blade_oy[b];
    const float bz = blade_oz[b];
    const float yaw = blade_meta_yaw[b];
    const float cell_len = init_len * blade_len_scale[b] * 0.85f;
    const float cos_y = cosf(yaw), sin_y = sinf(yaw);
    const uint32_t mid = safe_cols / 2;

    for (uint32_t r = 0; r < kInitTillerRows; ++r) {
        const float s = static_cast<float>(r) / 16.0f;
        const float cell_rad = init_rad * (1.0f - 0.25f * s);
        for (uint32_t c = 0; c < safe_cols; ++c) {
            const uint32_t idx = static_cast<uint32_t>(grid_ids[r * safe_cols + c]);
            const float cn = (safe_cols > 1) ? ((static_cast<float>(c) / static_cast<float>(safe_cols - 1)) * 2.0f - 1.0f) : 0.0f;
            const float lat = (static_cast<float>(c) - 0.5f * static_cast<float>(safe_cols - 1)) * (2.0f * cell_rad);
            const float x = bx + lat * cos_y;
            const float y = crown_y + static_cast<float>(r) * cell_len;
            const float z = bz + lat * sin_y;

            active[idx] = 1;
            lifecycle[idx] = static_cast<uint8_t>(CellLifecycleState::Living);
            anchored[idx] = (r == 0) ? 1 : 0;
            blade_id[idx] = static_cast<uint16_t>(b);
            CellTissueType t = CellTissueType::BladeMesophyll;
            if (r == 0) t = CellTissueType::IntercalaryMeristem;
            else if (c == 0 || c + 1 == safe_cols) t = CellTissueType::BladeEpidermis;
            else if (c == mid) t = CellTissueType::BladeXylem;
            tissue[idx] = static_cast<uint8_t>(t);

            px[idx] = prev_x[idx] = x;
            py[idx] = prev_y[idx] = y;
            pz[idx] = prev_z[idx] = z;
            vx[idx] = vy[idx] = vz[idx] = 0.0f;
            blade_yaw[idx] = yaw;
            row_frac[idx] = s;
            col_norm[idx] = cn;
            dist_from_base[idx] = static_cast<float>(r) * cell_len;
            len_rest[idx] = cell_len;
            rad_rest[idx] = cell_rad;

            const float v0 = kPi * init_rad * init_rad * cell_len;
            rest_vol[idx] = v0;
            const float init_turgor = 0.55e6f;
            const float v_init = v0 * (1.0f + init_turgor / phys.wall_bulk_modulus_pa);
            water_vol[idx] = v_init;
            turgor[idx] = init_turgor;
            const float init_pi = 0.65e6f;
            solute_mol[idx] = (init_pi * v_init) / kRT;
            psi[idx] = init_turgor - phys.membrane_sigma * init_pi;
            phloem_p[idx] = (r == 0) ? 0.45e6f : 1.35e6f;
            embolism[idx] = 0.0f;
            const float total_c = 1.6e-7f;
            dpm_c[idx] = 0.59f * total_c;
            rpm_c[idx] = 0.41f * total_c;
            nitrogen[idx] = total_c / 16.0f;
            carbon[idx] = 1.2e-8f;
            chlorophyll[idx] = 0.90f;
            decay[idx] = 0.0f;

            nb_down[idx]  = (r > 0) ? grid_ids[(r - 1) * safe_cols + c] : -1;
            nb_up[idx]    = (r + 1 < kInitTillerRows) ? grid_ids[(r + 1) * safe_cols + c] : -1;
            nb_left[idx]  = (c > 0) ? grid_ids[r * safe_cols + (c - 1)] : -1;
            nb_right[idx] = (c + 1 < safe_cols) ? grid_ids[r * safe_cols + (c + 1)] : -1;

            if (r == 0) {
                blade_base_cell[b * cols + c] = static_cast<int32_t>(idx);
            }
        }
    }
    blade_active[b] = 1;
    if (new_tiller_count && new_tiller_ids) {
        const uint32_t slot = atomicAdd(new_tiller_count, 1u);
        if (slot < max_new_tiller_ids) {
            new_tiller_ids[slot] = static_cast<int32_t>(b);
        }
    }
}

__global__ void __launch_bounds__(256)
computeLiveStatsCellsKernel(const uint32_t* __restrict__ cell_count,
                            const uint8_t* __restrict__ active,
                            const uint8_t* __restrict__ lifecycle,
                            float* __restrict__ stats_out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (i >= n || !active[i]) return;
    const uint8_t lc = lifecycle[i];
    if (lc == static_cast<uint8_t>(CellLifecycleState::Living)) {
        atomicAdd(&stats_out[0], 1.0f);
    } else if (lc == static_cast<uint8_t>(CellLifecycleState::DetachedFalling) ||
               lc == static_cast<uint8_t>(CellLifecycleState::SettledLitter)) {
        atomicAdd(&stats_out[1], 1.0f);
    }
}

__global__ void __launch_bounds__(256)
computeLiveStatsBladesKernel(uint32_t total_blades,
                             uint32_t cols,
                             uint32_t max_cells,
                             const uint8_t* __restrict__ blade_active,
                             const int32_t* __restrict__ blade_base_cell,
                             const float* __restrict__ blade_oy,
                             const float* __restrict__ blade_wsc,
                             const float* __restrict__ blade_health,
                             const float* __restrict__ blade_local_rfr,
                             const uint8_t* __restrict__ active,
                             const uint8_t* __restrict__ lifecycle,
                             const float* __restrict__ py,
                             const int32_t* __restrict__ nb_up,
                             float* __restrict__ stats_out) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blades) return;
    if (blade_active[b] >= 2) {
        atomicAdd(&stats_out[4], 1.0f);
        return;
    }
    if (blade_active[b] != 1) return;

    atomicAdd(&stats_out[2], 1.0f);
    atomicAdd(&stats_out[5], blade_wsc[b]);
    atomicAdd(&stats_out[6], blade_health[b]);
    atomicAdd(&stats_out[7], blade_local_rfr[b]);
    const int32_t base = blade_base_cell[b * cols + (cols / 2)];
    if (base < 0 || static_cast<uint32_t>(base) >= max_cells) return;

    float max_y = blade_oy[b];
    int32_t cur = base;
    int safety = 0;
    while (cur >= 0 && static_cast<uint32_t>(cur) < max_cells &&
           active[cur] && lifecycle[cur] == static_cast<uint8_t>(CellLifecycleState::Living) && safety < 128) {
        max_y = fmaxf(max_y, py[cur]);
        cur = nb_up[cur];
        ++safety;
    }
    atomicAdd(&stats_out[3], fmaxf(0.0f, max_y - blade_oy[b]));
}

// Clean whole-chain severing: walks bottom-up from each anchored crown cell; once a cell crosses
// cut_height_m (or falls inside scissors sphere), severs it AND every cell above it cleanly!
__global__ void __launch_bounds__(256)
severBladeChainsKernel(const uint32_t* __restrict__ cell_count,
                       uint32_t max_cells,
                       uint32_t* __restrict__ free_tail,
                       uint32_t* __restrict__ free_ring,
                       uint32_t ring_mask,
                       uint8_t* __restrict__ active,
                       uint8_t* __restrict__ lifecycle,
                       const uint8_t* __restrict__ anchored,
                       const uint16_t* __restrict__ blade_id,
                       const float* __restrict__ col_norm,
                       float* __restrict__ blade_wsc,
                       const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
                       float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
                       int32_t* __restrict__ nb_down,
                       int32_t* __restrict__ nb_up,
                       int32_t* __restrict__ nb_left,
                       int32_t* __restrict__ nb_right,
                       int32_t* __restrict__ clip_head_cell,
                       uint32_t* __restrict__ clip_write_head,
                       uint32_t clip_ring_mask,
                       bool use_sphere,
                       float cut_height_m,
                       float sx, float sy, float sz, float srad2,
                       bool delete_cut_cells) {
    const uint32_t base_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (base_idx >= n || !active[base_idx] || !anchored[base_idx]) return;

    int32_t prev = static_cast<int32_t>(base_idx);
    int32_t cur = nb_up[base_idx];
    bool severed = false;
    bool first_cut = false;
    int safety = 0;

    const uint16_t base_bid = blade_id[base_idx];
    while (cur >= 0 && static_cast<uint32_t>(cur) < n && static_cast<uint32_t>(cur) < max_cells &&
           active[cur] && blade_id[cur] == base_bid &&
           lifecycle[cur] == static_cast<uint8_t>(CellLifecycleState::Living) &&
           safety < 128) {
        const int32_t next = nb_up[cur];

        if (!severed) {
            bool hit = false;
            if (use_sphere) {
                const float dx = px[cur] - sx;
                const float dy = py[cur] - sy;
                const float dz = pz[cur] - sz;
                hit = (dx * dx + dy * dy + dz * dz) <= srad2;
            } else {
                hit = (py[cur] > cut_height_m);
            }
            if (hit) {
                severed = true;
                first_cut = true;
                nb_up[prev] = -1;
                if (fabsf(col_norm[base_idx]) < 0.05f) {
                    const uint16_t bid = blade_id[base_idx];
                    // Defoliation draws down crown WSC reserve (repeated scalping starves the crown!)
                    blade_wsc[bid] = fmaxf(0.0f, blade_wsc[bid] - 0.34f);
                }
            }
        }

        if (severed) {
            // Sever lateral links and cut boundary, but preserve longitudinal nb_down chain so detached blades drape like limp thread!
            if (first_cut || delete_cut_cells) {
                nb_down[cur] = -1;
                if (first_cut && !delete_cut_cells && next >= 0 && fabsf(col_norm[base_idx]) < 0.05f &&
                    clip_head_cell && clip_write_head) {
                    // Find a genuinely free or humified slot — NEVER overwrite an active unrotted fallen clipping!
                    const uint32_t start = atomicAdd(clip_write_head, 1u) & clip_ring_mask;
                    const uint32_t cap = clip_ring_mask + 1u;
                    const uint32_t max_probe = min(cap, 256u);
                    for (uint32_t p = 0; p < max_probe; ++p) {
                        const uint32_t slot = (start + p) & clip_ring_mask;
                        const int32_t old = clip_head_cell[slot];
                        const bool slot_free = (old < 0) ||
                                               (static_cast<uint32_t>(old) >= max_cells) ||
                                               (!active[old]) ||
                                               (lifecycle[old] == static_cast<uint8_t>(CellLifecycleState::Humified));
                        if (slot_free) {
                            if (atomicCAS(&clip_head_cell[slot], old, cur) == old) {
                                break;
                            }
                        }
                    }
                }
                first_cut = false;
            }
            nb_left[cur] = -1;
            nb_right[cur] = -1;
            if (delete_cut_cells) {
                nb_up[cur] = -1;
                active[cur] = 0;
                lifecycle[cur] = static_cast<uint8_t>(CellLifecycleState::Humified);
                pushFreeSlot(free_tail, free_ring, ring_mask, static_cast<uint32_t>(cur));
            } else {
                lifecycle[cur] = static_cast<uint8_t>(CellLifecycleState::DetachedFalling);
                // Coherent whole-blade tip-over impulse (same direction for all cells in this severed blade!)
                const float tip_angle = bladeHash01(static_cast<uint32_t>(base_bid) * 747796405u + 17u) * 6.2831853f;
                vx[cur] = cosf(tip_angle) * 0.045f;
                vy[cur] = 0.008f;
                vz[cur] = sinf(tip_angle) * 0.045f;
            }
        } else {
            prev = cur;
        }

        cur = next;
        ++safety;
    }
}

// Phase 10: Anisotropic Cosserat Trampling Kernel (turgid elastic bend vs dry permanent plastic crease)
__global__ void __launch_bounds__(256)
applyStompTrampleKernel(uint32_t total_blades, uint32_t cols, uint32_t max_cells,
                        const uint8_t* __restrict__ blade_active,
                        const int32_t* __restrict__ blade_base_cell,
                        const float* __restrict__ blade_ox, const float* __restrict__ blade_oz,
                        float* __restrict__ blade_plastic_bx, float* __restrict__ blade_plastic_bz,
                        const uint8_t* __restrict__ active, const uint8_t* __restrict__ lifecycle,
                        const float* __restrict__ turgor, float* __restrict__ twist_angle,
                        const int32_t* __restrict__ nb_up,
                        float cx, float cz, float radius, float force_n) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blades || blade_active[b] != 1) return;

    const float dx = blade_ox[b] - cx;
    const float dz = blade_oz[b] - cz;
    const float r = sqrtf(dx * dx + dz * dz);
    if (r >= radius) return;

    const uint32_t mid_c = cols / 2;
    const int32_t mid_base = blade_base_cell[b * cols + mid_c];
    float mean_turg = 0.45e6f;
    int cnt = 0;
    if (mid_base >= 0 && static_cast<uint32_t>(mid_base) < max_cells) {
        int32_t cur = mid_base;
        float tsum = 0.0f;
        while (cur >= 0 && static_cast<uint32_t>(cur) < max_cells &&
               active[cur] && lifecycle[cur] == static_cast<uint8_t>(CellLifecycleState::Living) && cnt < 64) {
            tsum += turgor[cur];
            ++cnt;
            cur = nb_up[cur];
        }
        if (cnt > 0) mean_turg = tsum / static_cast<float>(cnt);
    }

    const float inv_r = (r > 1e-4f) ? (1.0f / r) : 0.0f;
    const float dir_x = (r > 1e-4f) ? (dx * inv_r) : 1.0f;
    const float dir_z = (r > 1e-4f) ? (dz * inv_r) : 0.0f;
    const float w = 1.0f - (r / radius) * (r / radius);
    const float load = fminf(1.8f, fmaxf(0.25f, force_n / 400.0f)) * w;

    // Turgid blades resist creasing (strain < 3.0% yield); dry/wilted blades exceed 3.0% yield and crease permanently!
    const float turg_norm = fminf(fmaxf(mean_turg / 0.45e6f, 0.0f), 1.2f);
    const float crease_mult = (turg_norm < 0.35f) ? 1.45f : 0.55f;
    const float add_b = load * crease_mult;
    blade_plastic_bx[b] = fminf(1.4f, fmaxf(-1.4f, blade_plastic_bx[b] + dir_x * add_b));
    blade_plastic_bz[b] = fminf(1.4f, fmaxf(-1.4f, blade_plastic_bz[b] + dir_z * add_b));

    // Apply glancing torsional twist (EI / GJ ~ 4.3 -> easy open-strip twist!)
    if (mid_base >= 0 && static_cast<uint32_t>(mid_base) < max_cells && twist_angle) {
        int32_t cur = mid_base;
        int k = 0;
        while (cur >= 0 && static_cast<uint32_t>(cur) < max_cells &&
               active[cur] && lifecycle[cur] == static_cast<uint8_t>(CellLifecycleState::Living) && k < 64) {
            const float s = static_cast<float>(k) / fmaxf(static_cast<float>(cnt), 1.0f);
            twist_angle[cur] = fminf(1.35f, fmaxf(-1.35f, twist_angle[cur] + load * s * 0.95f));
            cur = nb_up[cur];
            ++k;
        }
    }
}

// Phase 10: Unified Shoot-Crown-Root Pullout vs. Stem/Root Snap Tug-of-War Kernel
__global__ void __launch_bounds__(256)
applyPullUprootKernel(uint32_t total_blades, uint32_t cols, uint32_t max_cells,
                      uint8_t* __restrict__ blade_active,
                      const int32_t* __restrict__ blade_base_cell,
                      const float* __restrict__ blade_ox, const float* __restrict__ blade_oz,
                      uint8_t* __restrict__ active, uint8_t* __restrict__ lifecycle,
                      float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
                      int32_t* __restrict__ nb_down, int32_t* __restrict__ nb_up,
                      int32_t* __restrict__ nb_left, int32_t* __restrict__ nb_right,
                      const float* __restrict__ soil_h,
                      const float* __restrict__ soil_compaction,
                      const float* __restrict__ soil_root_rar,
                      uint32_t r_nx, uint32_t r_ny, uint32_t r_nz,
                      float r_inv_dx, float r_inv_dz,
                      float cx, float cz, float radius_sq, float pull_angle_rad,
                      SoilHydraulicParams sp,
                      uint32_t* __restrict__ pull_counts) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blades || blade_active[b] != 1) return;

    const float dx = blade_ox[b] - cx;
    const float dz = blade_oz[b] - cz;
    if (dx * dx + dz * dz > radius_sq) return;

    const int rx = min(max(static_cast<int>(blade_ox[b] * r_inv_dx), 0), static_cast<int>(r_nx) - 1);
    const int rz = min(max(static_cast<int>(blade_oz[b] * r_inv_dz), 0), static_cast<int>(r_nz) - 1);
    const size_t col_idx = static_cast<size_t>(rz) * r_nx + rx;
    const size_t top_vidx = (static_cast<size_t>(r_ny - 1) * r_nz + rz) * r_nx + rx;

    const float psi_kpa = fmaxf(0.0f, -soil_h[top_vidx] * 9.81f);
    const float comp = soil_compaction ? soil_compaction[col_idx] : 0.0f;
    const float rar  = soil_root_rar ? soil_root_rar[col_idx] : 0.0f;

    // Compute pullout friction F_pullout vs Lolium structural root tensile breaking load F_break
    // Loose moist loam: comp ~ 0 -> F_pullout < F_break (entire crown + roots pull out intact!)
    // Stomped compacted soil (comp >= 0.25 -> PR > 2.0 MPa): confining pressure locks roots -> F_pullout >= F_break (stem snaps!)
    const float angle_mult = 1.0f + 0.85f * fabsf(sinf(pull_angle_rad));
    const float confine_mult = 1.0f + 5.5f * comp + 25.0f * rar;
    const float tau_eff_kpa = (2.2f + psi_kpa * 0.15f / (1.0f + psi_kpa / 140.0f)) * confine_mult * angle_mult;
    const float root_surf_area_m2 = 2.8e-4f; // ~3 seminal + lateral roots per tiller
    const float f_pullout_n = tau_eff_kpa * 1000.0f * root_surf_area_m2;
    const float f_break_n   = 7.92e6f * (3.0f * 0.7854f * 0.00045f * 0.00045f); // 3 structural roots @ 7.92 MPa (~3.78 N)

    const bool uproot_intact = (f_pullout_n < f_break_n);
    if (uproot_intact) {
        blade_active[b] = 2; // Whole crown uprooted!
        atomicAdd(&pull_counts[0], 1u);
    } else {
        atomicAdd(&pull_counts[1], 1u); // Stem snapped above collar; crown & roots remain locked in compacted soil!
    }

    const int snap_start_row = uproot_intact ? 0 : 4;
    for (uint32_t c = 0; c < cols; ++c) {
        int32_t cur = blade_base_cell[b * cols + c];
        int row = 0;
        while (cur >= 0 && static_cast<uint32_t>(cur) < max_cells && row < 64) {
            const int32_t next = nb_up[cur];
            if (!uproot_intact && row == snap_start_row - 1) {
                nb_up[cur] = -1;
            } else if (row >= snap_start_row && active[cur] &&
                       lifecycle[cur] == static_cast<uint8_t>(CellLifecycleState::Living)) {
                lifecycle[cur] = static_cast<uint8_t>(CellLifecycleState::DetachedFalling);
                // Cohesive tuft tumble velocity + keep internal nb_down chain intact so uprooted blades drape like limp thread!
                vx[cur] = (dx > 0.0f ? 0.04f : -0.04f);
                vy[cur] = uproot_intact ? 0.12f : 0.06f;
                vz[cur] = (dz > 0.0f ? 0.04f : -0.04f);
                if (row == snap_start_row) nb_down[cur] = -1;
                nb_left[cur] = -1;
                nb_right[cur] = -1;
            }
            cur = next;
            ++row;
        }
    }
    (void)sp;
}

// Phase 10: Sync crowns to live mutable soil heightfield (dig uprooting, burial smothering, local puddle Soil O2)
__global__ void __launch_bounds__(256)
syncWithLiveSoilSurfaceKernel(uint32_t total_blades, uint32_t cols, uint32_t max_cells,
                              uint8_t* __restrict__ blade_active,
                              const int32_t* __restrict__ blade_base_cell,
                              const float* __restrict__ blade_ox,
                              const float* __restrict__ blade_oy,
                              const float* __restrict__ blade_oz,
                              float* __restrict__ blade_local_o2,
                              float* __restrict__ blade_local_rfr,
                              uint8_t* __restrict__ active,
                              uint8_t* __restrict__ lifecycle,
                              uint8_t* __restrict__ anchored,
                              int32_t* __restrict__ nb_down,
                              int32_t* __restrict__ nb_up,
                              int32_t* __restrict__ nb_left,
                              int32_t* __restrict__ nb_right,
                              const float* __restrict__ surface_y,
                              const float* __restrict__ soil_o2,
                              uint32_t r_nx, uint32_t r_ny, uint32_t r_nz,
                              float r_inv_dx, float r_inv_dz) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blades || blade_active[b] != 1) return;

    const int rx = min(max(static_cast<int>(blade_ox[b] * r_inv_dx), 0), static_cast<int>(r_nx) - 1);
    const int rz = min(max(static_cast<int>(blade_oz[b] * r_inv_dz), 0), static_cast<int>(r_nz) - 1);
    const size_t col_idx = static_cast<size_t>(rz) * r_nx + rx;

    // Sample local column Soil O2 at both crown horizon (top) and root zone so standing puddles drown flooded crowns!
    const size_t o2_top_idx  = (static_cast<size_t>(r_ny - 1u) * r_nz + rz) * r_nx + rx;
    const int ry_root = max(0, static_cast<int>((r_ny * 3u) / 4u));
    const size_t o2_root_idx = (static_cast<size_t>(ry_root) * r_nz + rz) * r_nx + rx;
    blade_local_o2[b] = fminf(soil_o2[o2_top_idx], soil_o2[o2_root_idx]);

    const float sy = surface_y[col_idx];
    const float crown_y = blade_oy[b];
    // Dig excavation > 8 mm below crown -> crown exposed & uprooted as an intact draping ribbon (blade_active == 4)!
    if (sy < crown_y - 0.008f) {
        blade_active[b] = 4;
        for (uint32_t c = 0; c < cols; ++c) {
            int32_t cur = blade_base_cell[b * cols + c];
            int safety = 0;
            while (cur >= 0 && static_cast<uint32_t>(cur) < max_cells && safety < 128) {
                const int32_t next = nb_up[cur];
                if (active[cur] && lifecycle[cur] == static_cast<uint8_t>(CellLifecycleState::Living)) {
                    anchored[cur] = 0;
                    lifecycle[cur] = static_cast<uint8_t>(CellLifecycleState::DetachedFalling);
                    nb_left[cur] = -1; nb_right[cur] = -1; // Keep nb_up/nb_down intact so uprooted blade drapes into crater!
                }
                cur = next;
                ++safety;
            }
        }
    } else if (sy > crown_y + 0.015f) {
        // Buried under piled dirt rim -> smothered in darkness
        blade_local_rfr[b] = 0.02f;
    }
}

__global__ void __launch_bounds__(256)
setLitterCNKernel(const uint32_t* __restrict__ cell_count,
                  const uint8_t* __restrict__ active,
                  const uint8_t* __restrict__ lifecycle,
                  const float* __restrict__ dpm_c,
                  const float* __restrict__ rpm_c,
                  float* __restrict__ nitrogen,
                  float target_cn) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = *cell_count;
    if (i >= n || !active[i]) return;
    if (lifecycle[i] == static_cast<uint8_t>(CellLifecycleState::SettledLitter) ||
        lifecycle[i] == static_cast<uint8_t>(CellLifecycleState::DetachedFalling)) {
        nitrogen[i] = (dpm_c[i] + rpm_c[i]) / fmaxf(target_cn, 1.0f);
    }
}

// Phase 18: Initialize multi-leaf tiller phytomer metadata (tiller_id, 3-leaf rank, basal sheath fraction)
__global__ void __launch_bounds__(256)
initPhytomerMetaKernel(uint32_t total_blades,
                       int32_t* __restrict__ blade_tiller_id,
                       uint8_t* __restrict__ blade_leaf_rank,
                       float* __restrict__ blade_sheath_frac,
                       float* __restrict__ blade_vernalization,
                       uint8_t* __restrict__ blade_repro_stage,
                       float* __restrict__ blade_culm_progress,
                       uint8_t* __restrict__ blade_viable_seeds,
                       float* __restrict__ blade_leaf_temp_c,
                       float* __restrict__ blade_dew_mm,
                       float* __restrict__ blade_frost_mm,
                       float* __restrict__ blade_p_status,
                       float* __restrict__ blade_k_status,
                       uint32_t rng_seed) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blades) return;
    const uint8_t rank = static_cast<uint8_t>(b % 3u);
    blade_tiller_id[b]     = static_cast<int32_t>(b / 3u);
    blade_leaf_rank[b]     = rank;
    // Youngest inner leaf (rank 2) has tallest emerging sheath; oldest outer leaf (rank 0) has shorter basal sheath
    const float h = bladeHash01(b * 374761393u + rng_seed * 668265263u);
    blade_sheath_frac[b]   = (rank == 2u ? 0.30f : (rank == 1u ? 0.24f : 0.18f)) + (h - 0.5f) * 0.04f;
    blade_vernalization[b] = 0.0f;
    blade_repro_stage[b]   = 0u;
    blade_culm_progress[b] = 0.0f;
    blade_viable_seeds[b]  = 0u;
    blade_leaf_temp_c[b]   = 20.0f;
    blade_dew_mm[b]        = 0.0f;
    blade_frost_mm[b]      = 0.0f;
    blade_p_status[b]      = 1.0f;
    blade_k_status[b]      = 1.0f;
}

// Phase 19: Vernalization (2..9 C) -> Photoperiod (>12.5 hr) -> Culm Bolting -> Spikelet Heading -> Seed Shedding
__global__ void __launch_bounds__(256)
stepReproductivePhaseKernel(uint32_t total_blades,
                            const uint8_t* __restrict__ blade_active,
                            const float* __restrict__ blade_ox,
                            const float* __restrict__ blade_oz,
                            const float* __restrict__ blade_cur_len,
                            float* __restrict__ blade_max_len,
                            float* __restrict__ blade_wsc,
                            const uint8_t* __restrict__ blade_leaf_rank,
                            float* __restrict__ blade_vernalization,
                            uint8_t* __restrict__ blade_repro_stage,
                            float* __restrict__ blade_culm_progress,
                            uint8_t* __restrict__ blade_viable_seeds,
                            uint32_t* __restrict__ shed_seed_count,
                            float* __restrict__ shed_seed_x,
                            float* __restrict__ shed_seed_z,
                            uint32_t max_shed_seeds,
                            float dt_seconds,
                            GrassEnvironment env) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blades || blade_active[b] != 1u) return;

    // 1. Primary induction: Vernalization accumulates between 1 C and 10 C (optimal 2..9 C)
    if (env.air_temp_c >= 1.0f && env.air_temp_c <= 10.0f) {
        const float opt = 1.0f - fabsf(env.air_temp_c - 5.5f) / 5.5f;
        blade_vernalization[b] = fminf(1.0f, blade_vernalization[b] + opt * dt_seconds * 0.015f);
    }

    if (!env.enable_reproduction) return;

    // Only the central/middle phytomer of each 3-leaf tiller bolts a reproductive culm
    // Deterministic 20% of mature vernalized tillers bolt (every 5th tiller -> b % 15 == 1)
    if (blade_leaf_rank[b] != 1u) return;
    if (total_blades > 48u && (b % 15u) != 1u) return;

    uint8_t stage = blade_repro_stage[b];
    if (stage == 0u) {
        // Secondary induction: vernalized + long-day photoperiod (>12.5 hr) + warm spring + mature height (>5 cm) + WSC
        const float min_bolt_len = 0.050f;
        if (blade_vernalization[b] >= 0.99f && env.day_length_hours >= 12.5f &&
            env.air_temp_c >= 10.0f && blade_wsc[b] >= 0.40f && blade_cur_len[b] >= min_bolt_len) {
            blade_repro_stage[b] = 1u; // Bolting
            blade_culm_progress[b] = 0.05f;
            blade_max_len[b] = fmaxf(blade_max_len[b], 0.14f);
            blade_viable_seeds[b] = 6u;
        }
        return;
    }

    // Advance culm elongation -> heading -> anthesis -> ripening -> shedding
    const float gdd_rate = fmaxf(0.0f, env.air_temp_c - 4.9f) / 15.0f;
    float prog = blade_culm_progress[b] + gdd_rate * dt_seconds * 0.04f;
    // Culm elongation acts as a strong carbohydrate sink
    blade_wsc[b] = fmaxf(0.10f, blade_wsc[b] - 0.004f * dt_seconds);

    if (prog >= 1.0f) {
        prog = 1.0f;
        stage = 5u; // Shedding
    } else if (prog >= 0.80f) {
        stage = 4u; // Ripening
    } else if (prog >= 0.60f) {
        stage = 3u; // Anthesis
    } else if (prog >= 0.35f) {
        stage = 2u; // Heading (spikelet emergence)
    } else {
        stage = 1u; // Bolting
    }
    blade_culm_progress[b] = prog;
    blade_repro_stage[b] = stage;

    // Mechanical seed shatter during Shedding (driven by wind gusts or rainfall)
    if (stage == 5u && blade_viable_seeds[b] > 0u) {
        const float wind_mag = sqrtf(env.wind_x * env.wind_x + env.wind_z * env.wind_z);
        const float shatter_drive = wind_mag * 0.8f + env.rainfall_mm_hr * 0.15f + 0.05f;
        if (shatter_drive * dt_seconds > 0.12f) {
            const uint32_t slot = atomicAdd(shed_seed_count, 1u);
            if (slot < max_shed_seeds) {
                const float h1 = bladeHash01(b * 1664525u + slot * 1013904223u);
                const float h2 = bladeHash01(b * 22695477u + slot * 374761393u);
                const float W = fmaxf(env.terrain_width_m, 0.05f);
                const float L = fmaxf(env.terrain_length_m, 0.05f);
                // Ballistic wind drift onto moist soil
                const float dx = env.wind_x * 0.025f + (h1 - 0.5f) * 0.03f;
                const float dz = env.wind_z * 0.025f + (h2 - 0.5f) * 0.03f;
                shed_seed_x[slot] = fminf(fmaxf(blade_ox[b] + dx, 0.008f), W - 0.008f);
                shed_seed_z[slot] = fminf(fmaxf(blade_oz[b] + dz, 0.008f), L - 0.008f);
                blade_viable_seeds[b] = blade_viable_seeds[b] - 1u;
            }
        }
    }
}

// Phase 20: Leaf Surface Energy Balance (Rn + H + LE + G = 0) + P/K Nutritional Status Coupling
__global__ void __launch_bounds__(256)
stepLeafEnergyBalanceKernel(uint32_t total_blades,
                            const uint8_t* __restrict__ blade_active,
                            float* __restrict__ blade_leaf_temp_c,
                            float* __restrict__ blade_dew_mm,
                            float* __restrict__ blade_frost_mm,
                            float* __restrict__ blade_p_status,
                            float* __restrict__ blade_k_status,
                            float* __restrict__ blade_health,
                            float dt_seconds,
                            GrassEnvironment env) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blades || blade_active[b] != 1u) return;

    // 1. Saturation vapor pressure es(T) (kPa) & Dew Point T_dp (C) via Magnus formula
    const float Ta = env.air_temp_c;
    const float es = 0.6108f * expf((17.27f * Ta) / (Ta + 237.3f));
    const float ea = fmaxf(0.02f, es - fmaxf(env.vpd_kpa, 0.0f));
    const float rh = fminf(fmaxf(ea / fmaxf(es, 1e-4f), 0.05f), 1.0f);
    const float gamma_m = logf(rh) + (17.27f * Ta) / (Ta + 237.3f);
    const float t_dp = (237.3f * gamma_m) / fmaxf(17.27f - gamma_m, 1e-3f);

    // 2. Radiative cooling at night (emissivity ~0.95) vs solar warming during day, damped by convective wind mixing
    const float wind_mag = sqrtf(env.wind_x * env.wind_x + env.wind_z * env.wind_z);
    const float conv_mix = 1.0f / (1.0f + 0.85f * wind_mag); // Calm wind allows strong radiative cooling
    const float rn_delta_c = (env.sunlight_intensity < 0.08f)
        ? (-4.2f * conv_mix)                  // Clear night radiative cooling below ambient air temp
        : (2.8f * env.sunlight_intensity * conv_mix); // Solar heating above ambient air temp
    const float target_t_leaf = Ta + rn_delta_c;
    const float t_leaf = blade_leaf_temp_c[b] + (target_t_leaf - blade_leaf_temp_c[b]) * fminf(1.0f, 0.35f * dt_seconds + 0.25f);
    blade_leaf_temp_c[b] = t_leaf;

    float dew = blade_dew_mm[b];
    float frost = blade_frost_mm[b];

    // 3. Rainfall interception wets blades immediately
    if (env.rainfall_mm_hr > 0.01f) {
        const float rain_add = (env.rainfall_mm_hr / 3600.0f) * dt_seconds * 0.6f;
        if (t_leaf > 0.0f) dew = fminf(0.35f, dew + rain_add);
        else               frost = fminf(0.50f, frost + rain_add);
    }

    // 4. Phase transitions: condensation (dew), deposition/freezing (frost/rime), and evaporation/sublimation
    if (t_leaf <= 0.0f) {
        // Freeze any existing liquid dew into rime
        if (dew > 0.0f) {
            const float freeze = fminf(dew, 0.15f * dt_seconds + 0.02f);
            dew -= freeze;
            frost = fminf(0.50f, frost + freeze);
        }
        // Direct vapor deposition (white frost) when below frost/dew point
        if (t_leaf <= t_dp) {
            const float dep = 0.018f * (t_dp - t_leaf + 0.2f) * dt_seconds;
            frost = fminf(0.50f, frost + dep);
        } else if (env.sunlight_intensity > 0.15f || env.vpd_kpa > 0.5f) {
            const float subl = 0.012f * (env.vpd_kpa + env.sunlight_intensity) * dt_seconds;
            frost = fmaxf(0.0f, frost - subl);
        }
    } else {
        // Melt existing frost into liquid dew above 0 C
        if (frost > 0.0f) {
            const float melt = fminf(frost, 0.06f * t_leaf * dt_seconds);
            frost -= melt;
            dew = fminf(0.35f, dew + melt);
        }
        // Dew condensation when leaf cools below dew point; evaporation when warmed above dew point
        if (t_leaf <= t_dp) {
            const float cond = 0.022f * (t_dp - t_leaf + 0.2f) * dt_seconds;
            dew = fminf(0.35f, dew + cond);
        } else {
            const float evap = 0.028f * (fmaxf(env.vpd_kpa, 0.15f) + 0.8f * env.sunlight_intensity) * (1.0f + 0.5f * wind_mag) * dt_seconds;
            dew = fmaxf(0.0f, dew - evap);
        }
    }

    blade_dew_mm[b] = dew;
    blade_frost_mm[b] = frost;

    // 5. Internal P & K nutrition status tracks root-zone availability; K deficiency impairs drought/VPD tolerance
    const float rate = fminf(1.0f, 0.12f * dt_seconds);
    const float p_new = blade_p_status[b] + (fminf(1.2f, fmaxf(0.05f, env.soil_p_avail)) - blade_p_status[b]) * rate;
    const float k_new = blade_k_status[b] + (fminf(1.2f, fmaxf(0.05f, env.soil_k_avail)) - blade_k_status[b]) * rate;
    blade_p_status[b] = p_new;
    blade_k_status[b] = k_new;
    if (k_new < 0.45f && env.vpd_kpa > 1.5f && blade_health) {
        const float k_def = (0.45f - k_new) / 0.45f;
        blade_health[b] = fmaxf(0.05f, blade_health[b] - 0.015f * k_def * (env.vpd_kpa - 1.5f) * dt_seconds);
    }
}

__global__ void __launch_bounds__(256)
setVernalizationKernel(uint32_t total_blades,
                       const uint8_t* __restrict__ blade_active,
                       float* __restrict__ blade_vernalization,
                       float val) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    // Only vernalize currently LIVING mature blades (dormant/unborn seeds stay vernalization = 0!)
    if (b < total_blades && blade_active[b] == 1u) {
        blade_vernalization[b] = val;
    }
}

__global__ void __launch_bounds__(256)
resetMowedReproKernel(uint32_t total_blades,
                      const float* __restrict__ blade_oy,
                      const float* __restrict__ blade_cur_len,
                      uint8_t* __restrict__ blade_repro_stage,
                      float* __restrict__ blade_culm_progress,
                      uint8_t* __restrict__ blade_viable_seeds,
                      float cut_height_m) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blades) return;
    if (blade_oy[b] + blade_cur_len[b] >= cut_height_m) {
        blade_repro_stage[b] = 0u;
        blade_culm_progress[b] = 0.0f;
        blade_viable_seeds[b] = 0u;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Host Implementation
// ---------------------------------------------------------------------------
CellularGrassSim::CellularGrassSim(const CellularGrassConfig& cfg, const GrassPhysiologyParams& phys)
    : cfg_(cfg), phys_(phys) {
    const uint32_t initial_needed = cfg_.num_blades * cfg_.initial_rows * cfg_.cross_sec_cells;
    if (cfg_.max_cells < initial_needed || initial_needed == 0) {
        throw std::invalid_argument("CellularGrassSim: max_cells too small for initial blade topology");
    }

    // Power-of-two ring buffer capacity >= max_cells for single-cycle & (CAP - 1) masking
    uint32_t ring_cap = 1024u;
    while (ring_cap < cfg_.max_cells) {
        ring_cap <<= 1u;
    }
    free_ring_cap_ = ring_cap;

    const size_t cap = cfg_.max_cells;
    const size_t total_blades = totalBladeCapacity();
    d_cell_count_.allocate(1);
    d_free_ring_.allocate(free_ring_cap_);
    d_free_head_.allocate(1);
    d_free_tail_.allocate(1);

    d_blade_active_.allocate(total_blades);
    d_blade_base_cell_.allocate(total_blades * cfg_.cross_sec_cells);
    d_blade_ox_.allocate(total_blades);
    d_blade_oy_.allocate(total_blades);
    d_blade_oz_.allocate(total_blades);
    d_blade_meta_yaw_.allocate(total_blades);
    d_blade_len_scale_.allocate(total_blades);
    d_blade_health_.allocate(total_blades);
    d_blade_wsc_.allocate(total_blades);
    d_blade_gdd_.allocate(total_blades);
    d_blade_max_len_.allocate(total_blades);
    d_blade_cur_len_.allocate(total_blades);
    d_blade_local_rfr_.allocate(total_blades);
    d_blade_gene_vigor_.allocate(total_blades);
    d_blade_gene_resilience_.allocate(total_blades);
    d_blade_gene_arch_.allocate(total_blades);
    d_blade_gene_hue_.allocate(total_blades);
    d_blade_plastic_bx_.allocate(total_blades);
    d_blade_plastic_bz_.allocate(total_blades);
    d_blade_local_o2_.allocate(total_blades);
    d_blade_carbon_export_.allocate(total_blades);
    d_new_tiller_count_.allocate(1);
    d_new_tiller_ids_.allocate(1024);
    d_pull_counts_.allocate(2);
    d_clip_head_cell_.allocate(kMaxClippedRibbons);
    d_clip_write_head_.allocate(1);
    d_tiller_budget_.allocate(1);
    d_stats_buf_.allocate(8);

    const size_t lad_total = static_cast<size_t>(kCanopyNx) * kCanopyNy * kCanopyNz;
    d_canopy_lad_.allocate(lad_total);
    d_canopy_lai_.allocate(lad_total);

    d_active_.allocate(cap);
    d_lifecycle_.allocate(cap);
    d_tissue_.allocate(cap);
    d_anchored_.allocate(cap);
    d_blade_id_.allocate(cap);

    d_px_.allocate(cap); d_py_.allocate(cap); d_pz_.allocate(cap);
    d_px_tmp_.allocate(cap); d_py_tmp_.allocate(cap); d_pz_tmp_.allocate(cap);
    d_prev_x_.allocate(cap); d_prev_y_.allocate(cap); d_prev_z_.allocate(cap);
    d_vx_.allocate(cap); d_vy_.allocate(cap); d_vz_.allocate(cap);
    d_blade_yaw_.allocate(cap);
    d_twist_angle_.allocate(cap);
    d_row_frac_.allocate(cap);
    d_col_norm_.allocate(cap);
    d_dist_from_base_.allocate(cap);

    d_len_rest_.allocate(cap);
    d_rad_rest_.allocate(cap);
    d_water_vol_.allocate(cap);
    d_water_delta_.allocate(cap);
    d_rest_vol_.allocate(cap);
    d_solute_mol_.allocate(cap);
    d_turgor_.allocate(cap);
    d_psi_.allocate(cap);
    d_phloem_p_.allocate(cap);
    d_embolism_.allocate(cap);
    d_carbon_.allocate(cap);
    d_dpm_c_.allocate(cap);
    d_rpm_c_.allocate(cap);
    d_nitrogen_.allocate(cap);
    d_chlorophyll_.allocate(cap);
    d_decay_.allocate(cap);

    d_nb_down_.allocate(cap);
    d_nb_up_.allocate(cap);
    d_nb_left_.allocate(cap);
    d_nb_right_.allocate(cap);

    d_contact_counts_.allocate(kContactHashSize);
    d_contact_slots_.allocate(static_cast<size_t>(kContactHashSize) * kContactBucketCap);
    d_contact_dx_.allocate(cap);
    d_contact_dy_.allocate(cap);
    d_contact_dz_.allocate(cap);

    // Phase 18-20 buffers
    d_blade_tiller_id_.allocate(total_blades);
    d_blade_leaf_rank_.allocate(total_blades);
    d_blade_sheath_frac_.allocate(total_blades);
    d_blade_vernalization_.allocate(total_blades);
    d_blade_repro_stage_.allocate(total_blades);
    d_blade_culm_progress_.allocate(total_blades);
    d_blade_viable_seeds_.allocate(total_blades);
    d_shed_seed_count_.allocate(1);
    d_shed_seed_x_.allocate(256);
    d_shed_seed_z_.allocate(256);
    d_blade_leaf_temp_c_.allocate(total_blades);
    d_blade_dew_mm_.allocate(total_blades);
    d_blade_frost_mm_.allocate(total_blades);
    d_blade_p_status_.allocate(total_blades);
    d_blade_k_status_.allocate(total_blades);
}

void CellularGrassSim::initializeBlades(float origin_x, float origin_y, float origin_z,
                                        float blade_spacing_m, cudaStream_t stream,
                                        float spread_x_m, float spread_z_m,
                                        bool embed_in_soil, float soil_depth_m,
                                        uint32_t rng_seed) {
    d_active_.zeroAsync(stream);
    d_lifecycle_.zeroAsync(stream);
    d_water_delta_.zeroAsync(stream);
    d_free_head_.zeroAsync(stream);
    d_free_tail_.zeroAsync(stream);
    d_blade_active_.zeroAsync(stream);
    d_blade_plastic_bx_.zeroAsync(stream);
    d_blade_plastic_bz_.zeroAsync(stream);
    d_twist_angle_.zeroAsync(stream);
    d_clip_write_head_.zeroAsync(stream);
    {
        std::vector<int32_t> neg_clips(kMaxClippedRibbons, -1);
        d_clip_head_cell_.uploadAsync(neg_clips.data(), neg_clips.size(), stream);
    }
    {
        std::vector<float> neg_o2(totalBladeCapacity(), -1.0f);
        d_blade_local_o2_.uploadAsync(neg_o2.data(), neg_o2.size(), stream);
        std::vector<float> init_c(totalBladeCapacity(), 1.0f);
        d_blade_carbon_export_.uploadAsync(init_c.data(), init_c.size(), stream);
    }
    d_new_tiller_count_.zeroAsync(stream);
    d_shed_seed_count_.zeroAsync(stream);
    d_canopy_lad_.zeroAsync(stream);
    d_canopy_lai_.zeroAsync(stream);
    {
        const uint32_t tb = totalBladeCapacity();
        const uint32_t pblocks = (tb + 255u) / 256u;
        initPhytomerMetaKernel<<<pblocks, 256u, 0, stream>>>(
            tb,
            d_blade_tiller_id_.data(), d_blade_leaf_rank_.data(), d_blade_sheath_frac_.data(),
            d_blade_vernalization_.data(), d_blade_repro_stage_.data(),
            d_blade_culm_progress_.data(), d_blade_viable_seeds_.data(),
            d_blade_leaf_temp_c_.data(), d_blade_dew_mm_.data(), d_blade_frost_mm_.data(),
            d_blade_p_status_.data(), d_blade_k_status_.data(),
            rng_seed);
    }

    const uint32_t total = cfg_.num_blades * cfg_.initial_rows * cfg_.cross_sec_cells;
    constexpr uint32_t kThreads = 256;
    const uint32_t blocks = (total + kThreads - 1) / kThreads;

    initBladesKernel<<<blocks, kThreads, 0, stream>>>(
        d_cell_count_.data(), d_active_.data(), d_lifecycle_.data(), d_tissue_.data(), d_anchored_.data(),
        d_blade_id_.data(),
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_prev_x_.data(), d_prev_y_.data(), d_prev_z_.data(),
        d_vx_.data(), d_vy_.data(), d_vz_.data(),
        d_blade_yaw_.data(), d_row_frac_.data(), d_col_norm_.data(), d_dist_from_base_.data(),
        d_len_rest_.data(), d_rad_rest_.data(),
        d_water_vol_.data(), d_rest_vol_.data(),
        d_solute_mol_.data(), d_turgor_.data(), d_psi_.data(),
        d_phloem_p_.data(), d_embolism_.data(),
        d_carbon_.data(), d_dpm_c_.data(), d_rpm_c_.data(),
        d_nitrogen_.data(), d_chlorophyll_.data(), d_decay_.data(),
        d_nb_down_.data(), d_nb_up_.data(), d_nb_left_.data(), d_nb_right_.data(),
        d_blade_active_.data(), d_blade_base_cell_.data(),
        d_blade_ox_.data(), d_blade_oy_.data(), d_blade_oz_.data(),
        d_blade_meta_yaw_.data(), d_blade_len_scale_.data(),
        d_blade_health_.data(), d_blade_wsc_.data(), d_blade_gdd_.data(),
        d_blade_max_len_.data(), d_blade_cur_len_.data(), d_blade_local_rfr_.data(),
        d_blade_gene_vigor_.data(), d_blade_gene_resilience_.data(),
        d_blade_gene_arch_.data(), d_blade_gene_hue_.data(),
        cfg_.num_blades, cfg_.dormant_blades, cfg_.initial_rows, cfg_.cross_sec_cells,
        origin_x, origin_y, origin_z, blade_spacing_m, spread_x_m, spread_z_m,
        embed_in_soil, soil_depth_m,
        cfg_.initial_cell_len_m, cfg_.initial_cell_rad_m, rng_seed, static_cast<int>(cfg_.cultivar), phys_);

    if (cfg_.dormant_blades > 0) {
        const uint32_t d_blocks = (cfg_.dormant_blades + kThreads - 1) / kThreads;
        initDormantTillersKernel<<<d_blocks, kThreads, 0, stream>>>(
            d_blade_active_.data(), d_blade_base_cell_.data(),
            d_blade_ox_.data(), d_blade_oy_.data(), d_blade_oz_.data(),
            d_blade_meta_yaw_.data(), d_blade_len_scale_.data(),
            d_blade_health_.data(), d_blade_wsc_.data(), d_blade_gdd_.data(),
            d_blade_max_len_.data(), d_blade_cur_len_.data(), d_blade_local_rfr_.data(),
            d_blade_gene_vigor_.data(), d_blade_gene_resilience_.data(),
            d_blade_gene_arch_.data(), d_blade_gene_hue_.data(),
            cfg_.num_blades, cfg_.dormant_blades, cfg_.cross_sec_cells,
            origin_x, origin_y, origin_z, spread_x_m, spread_z_m,
            embed_in_soil, soil_depth_m, rng_seed);
    }
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void CellularGrassSim::step(float dt_seconds, const GrassEnvironment& env, cudaStream_t stream, float mech_dt_seconds) {
    if (dt_seconds <= 0.0f && mech_dt_seconds <= 0.0f) return;
    const float mech_dt = (mech_dt_seconds > 0.0f) ? mech_dt_seconds : dt_seconds;

    constexpr uint32_t kThreads = 256;
    const uint32_t max_blocks = (cfg_.max_cells + kThreads - 1) / kThreads;
    const uint32_t ring_mask = free_ring_cap_ - 1u;
    const uint32_t total_b = totalBladeCapacity();
    const uint32_t b_blocks = (total_b + kThreads - 1) / kThreads;

    // 0. Phase 8: 3D Canopy Leaf-Area Density & Overhead LAI for local PAR + 660/730 nm R:FR shading
    d_canopy_lad_.zeroAsync(stream);
    accumulateCanopyLadKernel<<<max_blocks, kThreads, 0, stream>>>(
        d_cell_count_.data(), d_active_.data(), d_lifecycle_.data(),
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_len_rest_.data(), d_rad_rest_.data(), d_canopy_lad_.data(),
        env.terrain_width_m, env.terrain_length_m, env.soil_depth_m);
    integrateCanopyLaiKernel<<<(kCanopyNx * kCanopyNz + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        d_canopy_lad_.data(), d_canopy_lai_.data());

    // 0.5. Phase 8 & 10: Per-blade local R:FR, WSC fructan balance, 4-mode mortality, local puddle O2, & turgor recovery
    stepBladeMortalityAndTurnoverKernel<<<b_blocks, kThreads, 0, stream>>>(
        total_b, cfg_.cross_sec_cells, cfg_.max_cells,
        d_blade_active_.data(), d_blade_base_cell_.data(),
        d_blade_ox_.data(), d_blade_oy_.data(), d_blade_oz_.data(),
        d_blade_health_.data(), d_blade_wsc_.data(), d_blade_gdd_.data(),
        d_blade_local_rfr_.data(), d_blade_local_o2_.data(), d_blade_carbon_export_.data(),
        d_blade_plastic_bx_.data(), d_blade_plastic_bz_.data(),
        d_blade_gene_resilience_.data(),
        d_canopy_lai_.data(),
        d_active_.data(), d_lifecycle_.data(), d_turgor_.data(), d_embolism_.data(),
        d_nitrogen_.data(), d_dpm_c_.data(), d_chlorophyll_.data(),
        d_nb_down_.data(), d_nb_up_.data(), d_nb_left_.data(), d_nb_right_.data(),
        d_clip_head_cell_.data(), d_clip_write_head_.data(), kMaxClippedRibbons - 1u,
        dt_seconds, env);

    updatePhysiologyKernel<<<max_blocks, kThreads, 0, stream>>>(
        d_cell_count_.data(), d_active_.data(), d_lifecycle_.data(), d_tissue_.data(), d_anchored_.data(),
        d_blade_id_.data(),
        d_px_.data(), d_py_.data(), d_pz_.data(), d_canopy_lai_.data(),
        d_blade_cur_len_.data(), d_blade_max_len_.data(), d_blade_local_rfr_.data(),
        d_blade_gene_vigor_.data(),
        d_dist_from_base_.data(),
        d_len_rest_.data(), d_rad_rest_.data(),
        d_water_vol_.data(), d_rest_vol_.data(),
        d_solute_mol_.data(), d_turgor_.data(), d_psi_.data(),
        d_phloem_p_.data(), d_embolism_.data(),
        d_carbon_.data(), d_dpm_c_.data(), d_rpm_c_.data(),
        d_nitrogen_.data(), d_chlorophyll_.data(), d_nb_down_.data(),
        dt_seconds, phys_, env);

    accumulateTransportKernel<<<max_blocks, kThreads, 0, stream>>>(
        d_cell_count_.data(), d_active_.data(), d_lifecycle_.data(), d_tissue_.data(), d_blade_id_.data(),
        d_psi_.data(), d_phloem_p_.data(), d_embolism_.data(), d_rest_vol_.data(),
        d_water_delta_.data(), d_carbon_.data(), d_nitrogen_.data(),
        d_nb_up_.data(), d_nb_right_.data(), dt_seconds, phys_);

    applyWaterDeltaKernel<<<max_blocks, kThreads, 0, stream>>>(
        d_cell_count_.data(), d_active_.data(), d_lifecycle_.data(),
        d_rest_vol_.data(), d_water_vol_.data(), d_water_delta_.data());

    // Snapshot ring-buffer tail and current cell_count before lock-free pop pass (mitosis & tillering)
    uint32_t cached_tail = 0;
    uint32_t current_n = 0;
    d_free_tail_.downloadAsync(&cached_tail, 1, stream);
    d_cell_count_.downloadAsync(&current_n, 1, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
    current_n = (current_n < cfg_.max_cells) ? current_n : cfg_.max_cells;

    if (current_n > 0) {
        const uint32_t mito_blocks = (current_n + kThreads - 1) / kThreads;
        meristemMitosisKernel<<<mito_blocks, kThreads, 0, stream>>>(
            d_cell_count_.data(), cfg_.max_cells,
            d_free_head_.data(), cached_tail, d_free_ring_.data(), ring_mask,
            d_active_.data(), d_lifecycle_.data(), d_tissue_.data(), d_anchored_.data(),
            d_blade_id_.data(), d_blade_cur_len_.data(), d_blade_max_len_.data(), d_blade_local_rfr_.data(),
            d_px_.data(), d_py_.data(), d_pz_.data(),
            d_prev_x_.data(), d_prev_y_.data(), d_prev_z_.data(),
            d_vx_.data(), d_vy_.data(), d_vz_.data(),
            d_blade_yaw_.data(), d_row_frac_.data(), d_col_norm_.data(), d_dist_from_base_.data(),
            d_len_rest_.data(), d_rad_rest_.data(),
            d_water_vol_.data(), d_rest_vol_.data(),
            d_solute_mol_.data(), d_turgor_.data(), d_psi_.data(),
            d_phloem_p_.data(), d_embolism_.data(),
            d_carbon_.data(), d_dpm_c_.data(), d_rpm_c_.data(),
            d_nitrogen_.data(), d_chlorophyll_.data(), d_decay_.data(),
            d_nb_down_.data(), d_nb_up_.data(), d_nb_left_.data(), d_nb_right_.data(),
            current_n, phys_);
    }

    // Phase 7 & 8: Per-blade Local R:FR Tillering Trigger (only sprouts where local canopy opened!)
    // Accumulate biological time so at 1x real-time tillers sprout on realistic multi-hour timescales, not every frame.
    tiller_accum_hr_ += dt_seconds;
    if (cfg_.dormant_blades > 0 && tiller_accum_hr_ >= 0.20f && env.air_temp_c > 4.9f &&
        env.sunlight_intensity > 0.25f && env.crown_water_potential_pa > -0.60e6f &&
        env.soil_p_avail >= 0.35f) {
        const uint32_t budget = (tiller_accum_hr_ >= 0.40f) ? 4u : 2u;
        tiller_accum_hr_ = 0.0f;
        d_tiller_budget_.uploadAsync(&budget, 1, stream);
        activateTillersKernel<<<b_blocks, kThreads, 0, stream>>>(
            d_cell_count_.data(), cfg_.max_cells,
            d_free_head_.data(), cached_tail, d_free_ring_.data(), ring_mask,
            d_tiller_budget_.data(),
            d_new_tiller_count_.data(), d_new_tiller_ids_.data(), 1024u,
            d_blade_active_.data(), d_blade_base_cell_.data(),
            d_blade_ox_.data(), d_blade_oy_.data(), d_blade_oz_.data(),
            d_blade_meta_yaw_.data(), d_blade_len_scale_.data(),
            d_blade_local_rfr_.data(), d_blade_wsc_.data(), d_blade_health_.data(),
            cfg_.num_blades,
            d_active_.data(), d_lifecycle_.data(), d_tissue_.data(), d_anchored_.data(),
            d_blade_id_.data(),
            d_px_.data(), d_py_.data(), d_pz_.data(),
            d_prev_x_.data(), d_prev_y_.data(), d_prev_z_.data(),
            d_vx_.data(), d_vy_.data(), d_vz_.data(),
            d_blade_yaw_.data(), d_row_frac_.data(), d_col_norm_.data(), d_dist_from_base_.data(),
            d_len_rest_.data(), d_rad_rest_.data(),
            d_water_vol_.data(), d_rest_vol_.data(),
            d_solute_mol_.data(), d_turgor_.data(), d_psi_.data(),
            d_phloem_p_.data(), d_embolism_.data(),
            d_carbon_.data(), d_dpm_c_.data(), d_rpm_c_.data(),
            d_nitrogen_.data(), d_chlorophyll_.data(), d_decay_.data(),
            d_nb_down_.data(), d_nb_up_.data(), d_nb_left_.data(), d_nb_right_.data(),
            total_b, cfg_.cross_sec_cells,
            cfg_.initial_cell_len_m, cfg_.initial_cell_rad_m, phys_);
    }

    // Phase 19: Vernalization -> Photoperiod -> Culm Bolting -> Spikelet Heading -> Seed Shedding
    stepReproductivePhaseKernel<<<b_blocks, kThreads, 0, stream>>>(
        total_b, d_blade_active_.data(),
        d_blade_ox_.data(), d_blade_oz_.data(),
        d_blade_cur_len_.data(), d_blade_max_len_.data(),
        d_blade_wsc_.data(), d_blade_leaf_rank_.data(),
        d_blade_vernalization_.data(), d_blade_repro_stage_.data(),
        d_blade_culm_progress_.data(), d_blade_viable_seeds_.data(),
        d_shed_seed_count_.data(), d_shed_seed_x_.data(), d_shed_seed_z_.data(), 256u,
        dt_seconds, env);

    // Phase 20: Leaf Surface Energy Balance + P/K Nutritional Status
    stepLeafEnergyBalanceKernel<<<b_blocks, kThreads, 0, stream>>>(
        total_b, d_blade_active_.data(),
        d_blade_leaf_temp_c_.data(), d_blade_dew_mm_.data(), d_blade_frost_mm_.data(),
        d_blade_p_status_.data(), d_blade_k_status_.data(), d_blade_health_.data(),
        dt_seconds, env);

    wind_time_s_ = (env.sim_time_s > 0.0f) ? env.sim_time_s : (wind_time_s_ + mech_dt);

    solveBladeChainsKernel<<<max_blocks, kThreads, 0, stream>>>(
        d_cell_count_.data(), cfg_.max_cells,
        d_active_.data(), d_lifecycle_.data(), d_anchored_.data(),
        d_blade_id_.data(), d_col_norm_.data(), d_blade_gene_arch_.data(),
        d_blade_plastic_bx_.data(), d_blade_plastic_bz_.data(),
        d_blade_leaf_rank_.data(), d_blade_sheath_frac_.data(),
        d_blade_repro_stage_.data(), d_blade_dew_mm_.data(), d_blade_frost_mm_.data(),
        d_blade_cur_len_.data(),
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_vx_.data(), d_vy_.data(), d_vz_.data(),
        d_blade_yaw_.data(), d_twist_angle_.data(), d_row_frac_.data(), d_dist_from_base_.data(),
        d_len_rest_.data(), d_turgor_.data(), d_nb_up_.data(),
        mech_dt, wind_time_s_, env);

    stepFallingLitterKernel<<<max_blocks, kThreads, 0, stream>>>(
        d_cell_count_.data(), d_active_.data(), d_lifecycle_.data(),
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_vx_.data(), d_vy_.data(), d_vz_.data(),
        d_turgor_.data(), mech_dt, env);

    // Phase 17: GPU 3D Spatial-Hash Inter-Blade Capsule Contact Solver (prevents blades & litter clipping through each other)
    for (int citer = 0; citer < 2; ++citer) {
        d_contact_counts_.zeroAsync(stream);
        hashBladeSpineCellsKernel<<<max_blocks, kThreads, 0, stream>>>(
            d_cell_count_.data(), d_active_.data(), d_lifecycle_.data(), d_anchored_.data(),
            d_col_norm_.data(), d_row_frac_.data(),
            d_px_.data(), d_py_.data(), d_pz_.data(),
            d_contact_counts_.data(), d_contact_slots_.data(),
            kContactHashSize - 1u, kContactBucketCap);

        resolveBladeContactKernel<<<max_blocks, kThreads, 0, stream>>>(
            d_cell_count_.data(), d_active_.data(), d_lifecycle_.data(), d_anchored_.data(),
            d_blade_id_.data(), d_col_norm_.data(), d_row_frac_.data(), d_rad_rest_.data(),
            d_nb_up_.data(), d_px_.data(), d_py_.data(), d_pz_.data(),
            d_contact_counts_.data(), d_contact_slots_.data(),
            kContactHashSize - 1u, kContactBucketCap,
            d_contact_dx_.data(), d_contact_dy_.data(), d_contact_dz_.data());

        applyBladeContactAndReprojectKernel<<<max_blocks, kThreads, 0, stream>>>(
            d_cell_count_.data(), cfg_.max_cells,
            d_active_.data(), d_lifecycle_.data(), d_anchored_.data(), d_blade_id_.data(),
            d_col_norm_.data(), d_len_rest_.data(), d_turgor_.data(), d_nb_up_.data(),
            d_contact_dx_.data(), d_contact_dy_.data(), d_contact_dz_.data(),
            d_px_.data(), d_py_.data(), d_pz_.data());

        applyLitterContactKernel<<<max_blocks, kThreads, 0, stream>>>(
            d_cell_count_.data(), d_active_.data(), d_lifecycle_.data(), d_anchored_.data(),
            d_contact_dx_.data(), d_contact_dy_.data(), d_contact_dz_.data(),
            d_px_.data(), d_py_.data(), d_pz_.data());
    }

    for (int iter = 0; iter < 2; ++iter) {
        solveLateralCrossSectionKernel<<<max_blocks, kThreads, 0, stream>>>(
            d_cell_count_.data(), d_active_.data(), d_lifecycle_.data(), d_tissue_.data(), d_anchored_.data(),
            d_blade_id_.data(),
            d_px_.data(), d_py_.data(), d_pz_.data(),
            d_px_tmp_.data(), d_py_tmp_.data(), d_pz_tmp_.data(),
            d_blade_yaw_.data(), d_rad_rest_.data(), d_turgor_.data(),
            d_nb_left_.data(), d_nb_right_.data());
        std::swap(d_px_, d_px_tmp_);
        std::swap(d_py_, d_py_tmp_);
        std::swap(d_pz_, d_pz_tmp_);
    }

    for (int iter = 0; iter < 3; ++iter) {
        solveLitterThreadKernel<<<max_blocks, kThreads, 0, stream>>>(
            d_cell_count_.data(), d_active_.data(), d_lifecycle_.data(),
            d_nb_down_.data(), d_len_rest_.data(), d_blade_yaw_.data(),
            d_px_.data(), d_py_.data(), d_pz_.data(),
            d_vx_.data(), d_vy_.data(), d_vz_.data(), mech_dt, env);
    }

    GRASS_CUDA_CHECK(cudaGetLastError());
}

void CellularGrassSim::stepLitterDecomposition(float dt_seconds, RichardsSolver3D& richards, cudaStream_t stream) {
    if (dt_seconds <= 0.0f) return;
    constexpr uint32_t kThreads = 256;
    const uint32_t max_blocks = (cfg_.max_cells + kThreads - 1) / kThreads;
    const uint32_t ring_mask = free_ring_cap_ - 1u;
    const auto& rcfg = richards.config();
    const float voxel_vol = rcfg.dx * rcfg.dy * rcfg.dz;

    stepLitterDecompositionKernel<<<max_blocks, kThreads, 0, stream>>>(
        d_cell_count_.data(),
        d_free_tail_.data(), d_free_ring_.data(), ring_mask,
        d_active_.data(), d_lifecycle_.data(), d_anchored_.data(),
        d_nb_down_.data(), d_nb_up_.data(), d_nb_left_.data(), d_nb_right_.data(),
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_dpm_c_.data(), d_rpm_c_.data(), d_nitrogen_.data(),
        d_decay_.data(), d_chlorophyll_.data(),
        richards.thetaDevicePtr(), richards.tempDevicePtr(),
        richards.nitrateDevicePtr(), richards.bioDevicePtr(), richards.humusDevicePtr(),
        rcfg.nx, rcfg.ny, rcfg.nz,
        1.0f / rcfg.dx, 1.0f / rcfg.dy, 1.0f / rcfg.dz,
        voxel_vol, richards.params().theta_r, richards.params().theta_s, richards.params().clay_percent,
        dt_seconds, phys_);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void CellularGrassSim::shearAtHeight(float cut_height_m, cudaStream_t stream, bool delete_cut_cells) {
    constexpr uint32_t kThreads = 256;
    const uint32_t max_blocks = (cfg_.max_cells + kThreads - 1) / kThreads;
    const uint32_t ring_mask = free_ring_cap_ - 1u;

    severBladeChainsKernel<<<max_blocks, kThreads, 0, stream>>>(
        d_cell_count_.data(), cfg_.max_cells,
        d_free_tail_.data(), d_free_ring_.data(), ring_mask,
        d_active_.data(), d_lifecycle_.data(), d_anchored_.data(),
        d_blade_id_.data(), d_col_norm_.data(), d_blade_wsc_.data(),
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_vx_.data(), d_vy_.data(), d_vz_.data(),
        d_nb_down_.data(), d_nb_up_.data(), d_nb_left_.data(), d_nb_right_.data(),
        d_clip_head_cell_.data(), d_clip_write_head_.data(), kMaxClippedRibbons - 1u,
        /*use_sphere=*/false, cut_height_m, 0.0f, 0.0f, 0.0f, 0.0f, delete_cut_cells);
    const uint32_t tb = totalBladeCapacity();
    resetMowedReproKernel<<<(tb + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        tb, d_blade_oy_.data(), d_blade_cur_len_.data(),
        d_blade_repro_stage_.data(), d_blade_culm_progress_.data(), d_blade_viable_seeds_.data(),
        cut_height_m);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void CellularGrassSim::snipSphere(float cx, float cy, float cz, float radius_m, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    const uint32_t max_blocks = (cfg_.max_cells + kThreads - 1) / kThreads;
    const uint32_t ring_mask = free_ring_cap_ - 1u;

    severBladeChainsKernel<<<max_blocks, kThreads, 0, stream>>>(
        d_cell_count_.data(), cfg_.max_cells,
        d_free_tail_.data(), d_free_ring_.data(), ring_mask,
        d_active_.data(), d_lifecycle_.data(), d_anchored_.data(),
        d_blade_id_.data(), d_col_norm_.data(), d_blade_wsc_.data(),
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_vx_.data(), d_vy_.data(), d_vz_.data(),
        d_nb_down_.data(), d_nb_up_.data(), d_nb_left_.data(), d_nb_right_.data(),
        d_clip_head_cell_.data(), d_clip_write_head_.data(), kMaxClippedRibbons - 1u,
        /*use_sphere=*/true, 0.0f, cx, cy, cz, radius_m * radius_m, /*delete_cut_cells=*/false);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void CellularGrassSim::applyStompTrample(float cx_m, float cz_m, float radius_m, float force_n, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    const uint32_t total_b = totalBladeCapacity();
    applyStompTrampleKernel<<<(total_b + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        total_b, cfg_.cross_sec_cells, cfg_.max_cells,
        d_blade_active_.data(), d_blade_base_cell_.data(),
        d_blade_ox_.data(), d_blade_oz_.data(),
        d_blade_plastic_bx_.data(), d_blade_plastic_bz_.data(),
        d_active_.data(), d_lifecycle_.data(), d_turgor_.data(), d_twist_angle_.data(),
        d_nb_up_.data(), cx_m, cz_m, radius_m, force_n);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void CellularGrassSim::applyTouchGrass(float cx_m, float cy_m, float cz_m, float radius_m,
                                       float drag_dx_m, float drag_dz_m, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    const uint32_t max_blocks = (cfg_.max_cells + kThreads - 1) / kThreads;
    applyTouchGrassKernel<<<max_blocks, kThreads, 0, stream>>>(
        d_cell_count_.data(), d_active_.data(), d_lifecycle_.data(), d_anchored_.data(),
        d_row_frac_.data(),
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_vx_.data(), d_vy_.data(), d_vz_.data(),
        cx_m, cy_m, cz_m, radius_m, drag_dx_m, drag_dz_m);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

CellularGrassSim::PullResult CellularGrassSim::applyPullUproot(
    float cx_m, float cz_m, float radius_m, float pull_angle_rad,
    RichardsSolver3D& richards, RootSystemSim& roots, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    const uint32_t total_b = totalBladeCapacity();
    const auto& rcfg = richards.config();
    d_pull_counts_.zeroAsync(stream);

    applyPullUprootKernel<<<(total_b + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        total_b, cfg_.cross_sec_cells, cfg_.max_cells,
        d_blade_active_.data(), d_blade_base_cell_.data(),
        d_blade_ox_.data(), d_blade_oz_.data(),
        d_active_.data(), d_lifecycle_.data(),
        d_vx_.data(), d_vy_.data(), d_vz_.data(),
        d_nb_down_.data(), d_nb_up_.data(), d_nb_left_.data(), d_nb_right_.data(),
        richards.headDevicePtr(), richards.compactionDevicePtr(), richards.rootRarDevicePtr(),
        rcfg.nx, rcfg.ny, rcfg.nz, 1.0f / rcfg.dx, 1.0f / rcfg.dz,
        cx_m, cz_m, radius_m * radius_m, pull_angle_rad, richards.params(), d_pull_counts_.data());
    GRASS_CUDA_CHECK(cudaGetLastError());

    uint32_t counts[2] = {0u, 0u};
    d_pull_counts_.downloadAsync(counts, 2, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));

    if (counts[0] > 0u) {
        // Intact uprooting leaves a small divot and removes connected roots from soil!
        richards.applyDigImpulse(cx_m, cz_m, radius_m * 0.75f, 0.005f, stream);
        roots.uprootRootsInCylinder(cx_m, cz_m, radius_m, stream);
    }

    PullResult res{};
    res.uprooted_blades = counts[0];
    res.snapped_blades  = counts[1];
    return res;
}

void CellularGrassSim::syncWithLiveSoilSurface(const RichardsSolver3D& richards, RootSystemSim& roots, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    const uint32_t total_b = totalBladeCapacity();
    const auto& rcfg = richards.config();
    syncWithLiveSoilSurfaceKernel<<<(total_b + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        total_b, cfg_.cross_sec_cells, cfg_.max_cells,
        d_blade_active_.data(), d_blade_base_cell_.data(),
        d_blade_ox_.data(), d_blade_oy_.data(), d_blade_oz_.data(),
        d_blade_local_o2_.data(), d_blade_local_rfr_.data(),
        d_active_.data(), d_lifecycle_.data(), d_anchored_.data(),
        d_nb_down_.data(), d_nb_up_.data(), d_nb_left_.data(), d_nb_right_.data(),
        richards.surfaceHeightDevicePtr(), richards.o2DevicePtr(),
        rcfg.nx, rcfg.ny, rcfg.nz, 1.0f / rcfg.dx, 1.0f / rcfg.dz);
    GRASS_CUDA_CHECK(cudaGetLastError());
    (void)roots;
}

uint32_t CellularGrassSim::sowSeedsAt(float cx_m, float cz_m, float radius_m,
                                      const RichardsSolver3D& richards, RootSystemSim& roots,
                                      cudaStream_t stream, uint32_t max_new_seeds, uint32_t rng_seed) {
    const uint32_t total_b = totalBladeCapacity();
    if (total_b == 0 || max_new_seeds == 0) return 0;

    std::vector<uint8_t> h_ba(total_b);
    d_blade_active_.downloadAsync(h_ba.data(), total_b, stream);
    std::vector<float> h_surf;
    richards.downloadSurfaceHeight(h_surf, stream);
    const auto& rcfg = richards.config();
    const float W = rcfg.nx * rcfg.dx;
    const float L = rcfg.nz * rcfg.dz;

    // Find available dormant (0) or humified (3) blade slots; if full, reclaim standing-dead (2) slots
    std::vector<uint32_t> free_slots;
    for (uint32_t b = 0; b < total_b && free_slots.size() < max_new_seeds; ++b) {
        if (h_ba[b] == 0 || h_ba[b] == 3) {
            free_slots.push_back(b);
        }
    }
    if (free_slots.size() < max_new_seeds) {
        for (uint32_t b = 0; b < total_b && free_slots.size() < max_new_seeds; ++b) {
            if (h_ba[b] == 2) {
                free_slots.push_back(b);
            }
        }
    }
    if (free_slots.empty()) return 0;

    uint32_t cur_cells = 0, f_head = 0, f_tail = 0;
    d_cell_count_.downloadAsync(&cur_cells, 1, stream);
    d_free_head_.downloadAsync(&f_head, 1, stream);
    d_free_tail_.downloadAsync(&f_tail, 1, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));

    const uint32_t cols = cfg_.cross_sec_cells;
    constexpr uint32_t kSeedRows = 3; // Emerging coleoptile (~4.5 mm tall!)
    const uint32_t cells_per_seed = kSeedRows * cols;
    const uint32_t ring_mask = free_ring_cap_ - 1u;

    std::vector<float> root_cx, root_cy, root_cz;
    std::vector<int32_t> root_bids;
    uint32_t planted = 0;

    for (size_t k = 0; k < free_slots.size(); ++k) {
        std::vector<uint32_t> target_ids(cells_per_seed);
        if (cur_cells + cells_per_seed <= cfg_.max_cells) {
            for (uint32_t j = 0; j < cells_per_seed; ++j) target_ids[j] = cur_cells + j;
            cur_cells += cells_per_seed;
        } else if (static_cast<uint32_t>(f_tail - f_head) >= cells_per_seed) {
            // Recycle humified cell indices from the lock-free ring buffer!
            for (uint32_t j = 0; j < cells_per_seed; ++j) {
                const uint32_t ridx = (f_head + j) & ring_mask;
                uint32_t cid = 0;
                GRASS_CUDA_CHECK(cudaMemcpyAsync(&cid, d_free_ring_.data() + ridx, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
                target_ids[j] = cid;
            }
            GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
            f_head += cells_per_seed;
        } else {
            break;
        }

        const uint32_t b = free_slots[k];
        const uint32_t h = (rng_seed + static_cast<uint32_t>(k) * 747796405u + b * 2891336453u) ^ 0x9e3779b9u;
        const float u1 = static_cast<float>((h ^ (h >> 16)) & 0xFFFFu) / 65535.0f;
        const float u2 = static_cast<float>(((h * 1664525u + 1013904223u) >> 16) & 0xFFFFu) / 65535.0f;
        const float ang = u1 * 6.2831853f;
        const float rad = std::sqrt(u2) * radius_m;
        const float sx = std::min(std::max(cx_m + std::cos(ang) * rad, 0.008f), W - 0.008f);
        const float sz = std::min(std::max(cz_m + std::sin(ang) * rad, 0.008f), L - 0.008f);

        const uint32_t ix = std::min(rcfg.nx - 1u, static_cast<uint32_t>(sx / rcfg.dx));
        const uint32_t iz = std::min(rcfg.nz - 1u, static_cast<uint32_t>(sz / rcfg.dz));
        const float sy = h_surf[static_cast<size_t>(iz) * rcfg.nx + ix];
        const float yaw = u2 * 6.2831853f;
        const float wx = std::cos(yaw), wz = std::sin(yaw);

        std::vector<int32_t> base_ids(cols);
        for (uint32_t r = 0; r < kSeedRows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) {
                const uint32_t li = r * cols + c;
                const uint32_t gi_u = target_ids[li];
                if (gi_u >= cfg_.max_cells) continue;
                const float cn = (cols > 1) ? (2.0f * static_cast<float>(c) / static_cast<float>(cols - 1) - 1.0f) : 0.0f;
                const uint8_t one_u = 1u;
                const uint8_t lc_u = static_cast<uint8_t>(CellLifecycleState::Living);
                const uint8_t anch_u = (r == 0) ? 1u : 0u;
                const uint8_t tiss_u = (r == 0) ? static_cast<uint8_t>(CellTissueType::IntercalaryMeristem)
                                     : ((c == cols / 2) ? static_cast<uint8_t>(CellTissueType::BladeXylem)
                                                        : static_cast<uint8_t>(CellTissueType::BladeMesophyll));
                const uint16_t bid_u = static_cast<uint16_t>(b);
                const float px_f = sx + wx * cn * 0.0005f;
                const float py_f = (sy - 0.002f) + static_cast<float>(r) * 0.0018f;
                const float pz_f = sz + wz * cn * 0.0005f;
                const float lr_f = 0.0016f, rr_f = 0.00032f;
                const float rf_f = static_cast<float>(r) / 15.0f;
                const float v0 = 3.14159265f * rr_f * rr_f * lr_f;
                const float wv_f = v0 * (1.0f + 0.45e6f / phys_.wall_bulk_modulus_pa);
                const float sol_f = (0.65e6f * wv_f) / 2436.0f;
                const float turg_f = 0.45e6f, psi_f = -0.20e6f, phl_f = 0.8e6f, chl_f = 0.65f;
                const float dpm_f = 0.9e-7f, rpm_f = 0.6e-7f, nit_f = 1.0e-8f, car_f = 1.5e-8f, zero_f = 0.0f;
                const int32_t dn_i = (r > 0) ? static_cast<int32_t>(target_ids[(r - 1) * cols + c]) : -1;
                const int32_t up_i = (r + 1 < kSeedRows) ? static_cast<int32_t>(target_ids[(r + 1) * cols + c]) : -1;
                const int32_t lt_i = (c > 0) ? static_cast<int32_t>(target_ids[r * cols + (c - 1)]) : -1;
                const int32_t rt_i = (c + 1 < cols) ? static_cast<int32_t>(target_ids[r * cols + (c + 1)]) : -1;
                if (r == 0) base_ids[c] = static_cast<int32_t>(gi_u);

                auto put = [&](auto& buf, const auto& val) {
                    GRASS_CUDA_CHECK(cudaMemcpyAsync(buf.data() + gi_u, &val, sizeof(val), cudaMemcpyHostToDevice, stream));
                };
                put(d_active_, one_u); put(d_lifecycle_, lc_u); put(d_anchored_, anch_u); put(d_tissue_, tiss_u);
                put(d_blade_id_, bid_u);
                put(d_nb_down_, dn_i); put(d_nb_up_, up_i); put(d_nb_left_, lt_i); put(d_nb_right_, rt_i);
                put(d_px_, px_f); put(d_py_, py_f); put(d_pz_, pz_f);
                put(d_vx_, zero_f); put(d_vy_, zero_f); put(d_vz_, zero_f);
                put(d_len_rest_, lr_f); put(d_rad_rest_, rr_f); put(d_row_frac_, rf_f); put(d_col_norm_, cn);
                put(d_blade_yaw_, yaw); put(d_rest_vol_, v0); put(d_water_vol_, wv_f);
                put(d_turgor_, turg_f); put(d_solute_mol_, sol_f); put(d_psi_, psi_f); put(d_phloem_p_, phl_f);
                put(d_embolism_, zero_f); put(d_chlorophyll_, chl_f); put(d_decay_, zero_f);
                put(d_dpm_c_, dpm_f); put(d_rpm_c_, rpm_f); put(d_nitrogen_, nit_f); put(d_carbon_, car_f);
                put(d_twist_angle_, zero_f);
            }
        }

        const uint8_t one = 1u;
        const float oy = sy - 0.002f, health_one = 1.0f, wsc_init = 0.85f, zero_f = 0.0f;
        const float cexp_init = 0.65f, cur_len_init = 0.005f, max_len_init = 0.12f, neg_o2 = -1.0f;
        GRASS_CUDA_CHECK(cudaMemcpyAsync(d_blade_active_.data() + b, &one, 1, cudaMemcpyHostToDevice, stream));
        GRASS_CUDA_CHECK(cudaMemcpyAsync(d_blade_base_cell_.data() + b * cols, base_ids.data(), cols * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        GRASS_CUDA_CHECK(cudaMemcpyAsync(d_blade_ox_.data() + b, &sx, sizeof(float), cudaMemcpyHostToDevice, stream));
        GRASS_CUDA_CHECK(cudaMemcpyAsync(d_blade_oy_.data() + b, &oy, sizeof(float), cudaMemcpyHostToDevice, stream));
        GRASS_CUDA_CHECK(cudaMemcpyAsync(d_blade_oz_.data() + b, &sz, sizeof(float), cudaMemcpyHostToDevice, stream));
        GRASS_CUDA_CHECK(cudaMemcpyAsync(d_blade_meta_yaw_.data() + b, &yaw, sizeof(float), cudaMemcpyHostToDevice, stream));
        GRASS_CUDA_CHECK(cudaMemcpyAsync(d_blade_health_.data() + b, &health_one, sizeof(float), cudaMemcpyHostToDevice, stream));
        GRASS_CUDA_CHECK(cudaMemcpyAsync(d_blade_wsc_.data() + b, &wsc_init, sizeof(float), cudaMemcpyHostToDevice, stream));
        GRASS_CUDA_CHECK(cudaMemcpyAsync(d_blade_gdd_.data() + b, &zero_f, sizeof(float), cudaMemcpyHostToDevice, stream));
        GRASS_CUDA_CHECK(cudaMemcpyAsync(d_blade_plastic_bx_.data() + b, &zero_f, sizeof(float), cudaMemcpyHostToDevice, stream));
        GRASS_CUDA_CHECK(cudaMemcpyAsync(d_blade_plastic_bz_.data() + b, &zero_f, sizeof(float), cudaMemcpyHostToDevice, stream));
        GRASS_CUDA_CHECK(cudaMemcpyAsync(d_blade_carbon_export_.data() + b, &cexp_init, sizeof(float), cudaMemcpyHostToDevice, stream));
        GRASS_CUDA_CHECK(cudaMemcpyAsync(d_blade_cur_len_.data() + b, &cur_len_init, sizeof(float), cudaMemcpyHostToDevice, stream));
        GRASS_CUDA_CHECK(cudaMemcpyAsync(d_blade_max_len_.data() + b, &max_len_init, sizeof(float), cudaMemcpyHostToDevice, stream));
        GRASS_CUDA_CHECK(cudaMemcpyAsync(d_blade_local_o2_.data() + b, &neg_o2, sizeof(float), cudaMemcpyHostToDevice, stream));

        root_cx.push_back(sx); root_cy.push_back(sy); root_cz.push_back(sz);
        root_bids.push_back(static_cast<int32_t>(b));
        ++planted;
    }

    if (planted > 0) {
        d_cell_count_.uploadAsync(&cur_cells, 1, stream);
        d_free_head_.uploadAsync(&f_head, 1, stream);
        roots.spawnSeedlingRootsAt(root_cx, root_cy, root_cz, stream, root_bids);
    }
    return planted;
}

void CellularGrassSim::consumeNewlyTilleredCrowns(std::vector<float>& cx,
                                                  std::vector<float>& cy,
                                                  std::vector<float>& cz,
                                                  std::vector<int32_t>& blade_ids,
                                                  cudaStream_t stream) {
    cx.clear(); cy.clear(); cz.clear(); blade_ids.clear();
    uint32_t cnt = 0;
    d_new_tiller_count_.downloadAsync(&cnt, 1, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (cnt == 0) return;

    const uint32_t n = (cnt < 1024u) ? cnt : 1024u;
    std::vector<int32_t> ids(n);
    d_new_tiller_ids_.downloadAsync(ids.data(), n, stream);
    const uint32_t total_b = totalBladeCapacity();
    std::vector<float> ox(total_b), oy(total_b), oz(total_b);
    d_blade_ox_.downloadAsync(ox.data(), total_b, stream);
    d_blade_oy_.downloadAsync(oy.data(), total_b, stream);
    d_blade_oz_.downloadAsync(oz.data(), total_b, stream);
    d_new_tiller_count_.zeroAsync(stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));

    for (uint32_t i = 0; i < n; ++i) {
        const int32_t b = ids[i];
        if (b >= 0 && static_cast<uint32_t>(b) < total_b) {
            cx.push_back(ox[b]);
            cy.push_back(oy[b]);
            cz.push_back(oz[b]);
            blade_ids.push_back(b);
        }
    }
}

float CellularGrassSim::queryMeanPlasticBend(cudaStream_t stream) const {
    const uint32_t total_b = totalBladeCapacity();
    std::vector<uint8_t> act(total_b);
    std::vector<float> bx(total_b), bz(total_b);
    d_blade_active_.downloadAsync(act.data(), total_b, stream);
    d_blade_plastic_bx_.downloadAsync(bx.data(), total_b, stream);
    d_blade_plastic_bz_.downloadAsync(bz.data(), total_b, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
    double sum = 0.0;
    uint32_t cnt = 0;
    for (uint32_t b = 0; b < total_b; ++b) {
        if (act[b] == 1) {
            sum += std::sqrt(bx[b] * bx[b] + bz[b] * bz[b]);
            ++cnt;
        }
    }
    return (cnt > 0) ? static_cast<float>(sum / cnt) : 0.0f;
}

float CellularGrassSim::queryMeanTwistAbs(cudaStream_t stream) const {
    uint32_t n = 0;
    d_cell_count_.downloadAsync(&n, 1, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
    n = (n < cfg_.max_cells) ? n : cfg_.max_cells;
    if (n == 0) return 0.0f;
    std::vector<uint8_t> act(n), life(n);
    std::vector<float> tw(n);
    d_active_.downloadAsync(act.data(), n, stream);
    d_lifecycle_.downloadAsync(life.data(), n, stream);
    d_twist_angle_.downloadAsync(tw.data(), n, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
    double sum = 0.0;
    uint32_t cnt = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (act[i] && life[i] == static_cast<uint8_t>(CellLifecycleState::Living)) {
            sum += std::fabs(tw[i]);
            ++cnt;
        }
    }
    return (cnt > 0) ? static_cast<float>(sum / cnt) : 0.0f;
}

void CellularGrassSim::setLitterCNRatioForTest(float target_cn_ratio, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    const uint32_t max_blocks = (cfg_.max_cells + kThreads - 1) / kThreads;
    setLitterCNKernel<<<max_blocks, kThreads, 0, stream>>>(
        d_cell_count_.data(), d_active_.data(), d_lifecycle_.data(),
        d_dpm_c_.data(), d_rpm_c_.data(), d_nitrogen_.data(), target_cn_ratio);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

CellularGrassSim::CellSnapshot CellularGrassSim::downloadSnapshot(cudaStream_t stream) const {
    CellSnapshot snap{};
    d_cell_count_.downloadAsync(&snap.total_allocated, 1, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));

    const uint32_t n = (snap.total_allocated < cfg_.max_cells) ? snap.total_allocated : cfg_.max_cells;
    snap.total_allocated = n;
    snap.px.resize(n); snap.py.resize(n); snap.pz.resize(n);
    snap.turgor_pa.resize(n); snap.water_potential_pa.resize(n);
    snap.water_vol.resize(n); snap.length_rest.resize(n);
    snap.carbon_sugar.resize(n); snap.nitrogen_n.resize(n);
    snap.chlorophyll.resize(n); snap.embolism.resize(n); snap.decay_progress.resize(n);
    snap.dpm_c.resize(n); snap.rpm_c.resize(n);
    snap.active.resize(n); snap.tissue_type.resize(n); snap.lifecycle.resize(n);

    d_px_.downloadAsync(snap.px.data(), n, stream);
    d_py_.downloadAsync(snap.py.data(), n, stream);
    d_pz_.downloadAsync(snap.pz.data(), n, stream);
    d_turgor_.downloadAsync(snap.turgor_pa.data(), n, stream);
    d_psi_.downloadAsync(snap.water_potential_pa.data(), n, stream);
    d_water_vol_.downloadAsync(snap.water_vol.data(), n, stream);
    d_len_rest_.downloadAsync(snap.length_rest.data(), n, stream);
    d_carbon_.downloadAsync(snap.carbon_sugar.data(), n, stream);
    d_nitrogen_.downloadAsync(snap.nitrogen_n.data(), n, stream);
    d_chlorophyll_.downloadAsync(snap.chlorophyll.data(), n, stream);
    d_embolism_.downloadAsync(snap.embolism.data(), n, stream);
    d_decay_.downloadAsync(snap.decay_progress.data(), n, stream);
    d_dpm_c_.downloadAsync(snap.dpm_c.data(), n, stream);
    d_rpm_c_.downloadAsync(snap.rpm_c.data(), n, stream);
    d_active_.downloadAsync(snap.active.data(), n, stream);
    d_tissue_.downloadAsync(snap.tissue_type.data(), n, stream);
    d_lifecycle_.downloadAsync(snap.lifecycle.data(), n, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
    return snap;
}

double CellularGrassSim::computeTotalCellWaterM3(cudaStream_t stream) const {
    const auto snap = downloadSnapshot(stream);
    double total = 0.0;
    for (uint32_t i = 0; i < snap.total_allocated; ++i) {
        if (snap.active[i] && snap.lifecycle[i] == static_cast<uint8_t>(CellLifecycleState::Living)) {
            total += static_cast<double>(snap.water_vol[i]);
        }
    }
    return total;
}

CellularGrassSim::LiveStats CellularGrassSim::queryLiveStats(cudaStream_t stream) const {
    d_stats_buf_.zeroAsync(stream);
    constexpr uint32_t kThreads = 256;
    const uint32_t max_blocks = (cfg_.max_cells + kThreads - 1) / kThreads;
    const uint32_t total_b = totalBladeCapacity();
    const uint32_t b_blocks = (total_b + kThreads - 1) / kThreads;

    computeLiveStatsCellsKernel<<<max_blocks, kThreads, 0, stream>>>(
        d_cell_count_.data(), d_active_.data(), d_lifecycle_.data(), d_stats_buf_.data());

    computeLiveStatsBladesKernel<<<b_blocks, kThreads, 0, stream>>>(
        total_b, cfg_.cross_sec_cells, cfg_.max_cells,
        d_blade_active_.data(), d_blade_base_cell_.data(), d_blade_oy_.data(),
        d_blade_wsc_.data(), d_blade_health_.data(), d_blade_local_rfr_.data(),
        d_active_.data(), d_lifecycle_.data(), d_py_.data(), d_nb_up_.data(),
        d_stats_buf_.data());

    float raw[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t head = 0, tail = 0;
    d_stats_buf_.downloadAsync(raw, 8, stream);
    d_free_head_.downloadAsync(&head, 1, stream);
    d_free_tail_.downloadAsync(&tail, 1, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));

    LiveStats out{};
    out.living_cells = static_cast<uint32_t>(raw[0] + 0.5f);
    out.litter_cells = static_cast<uint32_t>(raw[1] + 0.5f);
    out.active_blades = static_cast<uint32_t>(raw[2] + 0.5f);
    out.dead_blades = static_cast<uint32_t>(raw[4] + 0.5f);
    out.free_list_available = (tail > head) ? (tail - head) : 0u;
    out.mean_blade_height_m = (out.active_blades > 0) ? (raw[3] / static_cast<float>(out.active_blades)) : 0.0f;
    out.mean_wsc = (out.active_blades > 0) ? (raw[5] / static_cast<float>(out.active_blades)) : 0.0f;
    out.mean_health = (out.active_blades > 0) ? (raw[6] / static_cast<float>(out.active_blades)) : 0.0f;
    out.basal_r_fr = (out.active_blades > 0) ? (raw[7] / static_cast<float>(out.active_blades)) : 1.15f;
    // Shoot phloem carbon export budget for roots (scales with living blades, health, and WSC!)
    const float base_frac = static_cast<float>(out.active_blades) / static_cast<float>(cfg_.num_blades > 0 ? cfg_.num_blades : 1u);
    out.shoot_carbon_export = fminf(1.5f, base_frac * out.mean_health * fminf(1.2f, out.mean_wsc * 1.1f));
    return out;
}

float CellularGrassSim::queryLocalRFRAt(float x_m, float z_m, cudaStream_t stream) const {
    const int gx = std::min(std::max(static_cast<int>((x_m / 0.20f) * (kCanopyNx - 1)), 0), static_cast<int>(kCanopyNx) - 1);
    const int gz = std::min(std::max(static_cast<int>((z_m / 0.20f) * (kCanopyNz - 1)), 0), static_cast<int>(kCanopyNz) - 1);
    const size_t idx = (static_cast<size_t>(1) * kCanopyNz + gz) * kCanopyNx + gx;
    float lai = 0.0f;
    GRASS_CUDA_CHECK(cudaMemcpyAsync(&lai, d_canopy_lai_.data() + idx, sizeof(float), cudaMemcpyDeviceToHost, stream));
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
    return 1.15f * std::exp(-0.68f * lai);
}

float CellularGrassSim::evalFarquharAssimilationHost(float par_umol, float temp_c, float n_norm, float ci_ppm) {
    return evalFarquharC3(par_umol, temp_c, n_norm, ci_ppm);
}

float CellularGrassSim::evalMedlynConductanceHost(float an_umol, float vpd_kpa, float beta_soil, float embolism, float ca_ppm) {
    return evalMedlynConductance(an_umol, vpd_kpa, beta_soil, embolism, ca_ppm);
}

void CellularGrassSim::consumeShedSeeds(std::vector<float>& sx, std::vector<float>& sz, cudaStream_t stream) {
    sx.clear(); sz.clear();
    uint32_t count = 0;
    d_shed_seed_count_.downloadAsync(&count, 1, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (count == 0) return;
    const uint32_t n = (count < 256u) ? count : 256u;
    sx.resize(n);
    sz.resize(n);
    d_shed_seed_x_.downloadAsync(sx.data(), n, stream);
    d_shed_seed_z_.downloadAsync(sz.data(), n, stream);
    d_shed_seed_count_.zeroAsync(stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void CellularGrassSim::setVernalizationForTest(float vern_progress, cudaStream_t stream) {
    const uint32_t tb = totalBladeCapacity();
    const uint32_t blocks = (tb + 255u) / 256u;
    setVernalizationKernel<<<blocks, 256u, 0, stream>>>(tb, d_blade_active_.data(), d_blade_vernalization_.data(), vern_progress);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

CellularGrassSim::BiophysicalExtStats CellularGrassSim::queryExtStats(cudaStream_t stream) const {
    const uint32_t tb = totalBladeCapacity();
    std::vector<uint8_t> ba(tb), rs(tb);
    std::vector<float> lt(tb), dw(tb), fr(tb), ps(tb), ks(tb);
    d_blade_active_.downloadAsync(ba.data(), tb, stream);
    d_blade_repro_stage_.downloadAsync(rs.data(), tb, stream);
    d_blade_leaf_temp_c_.downloadAsync(lt.data(), tb, stream);
    d_blade_dew_mm_.downloadAsync(dw.data(), tb, stream);
    d_blade_frost_mm_.downloadAsync(fr.data(), tb, stream);
    d_blade_p_status_.downloadAsync(ps.data(), tb, stream);
    d_blade_k_status_.downloadAsync(ks.data(), tb, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));

    BiophysicalExtStats out{};
    uint32_t live = 0;
    double sum_t = 0.0, sum_d = 0.0, sum_f = 0.0, sum_p = 0.0, sum_k = 0.0;
    for (uint32_t b = 0; b < tb; ++b) {
        if (ba[b] == 1u) {
            ++live;
            sum_t += lt[b];
            sum_d += dw[b];
            sum_f += fr[b];
            sum_p += ps[b];
            sum_k += ks[b];
            if (rs[b] >= 1u && rs[b] <= 4u) ++out.bolting_or_heading_blades;
            if (rs[b] == 5u) ++out.shedding_blades;
        }
    }
    if (live > 0) {
        out.mean_leaf_temp_c = static_cast<float>(sum_t / live);
        out.mean_dew_mm = static_cast<float>(sum_d / live);
        out.mean_frost_mm = static_cast<float>(sum_f / live);
        out.mean_p_status = static_cast<float>(sum_p / live);
        out.mean_k_status = static_cast<float>(sum_k / live);
    }
    return out;
}

} // namespace grass
