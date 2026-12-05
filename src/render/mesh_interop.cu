#include "render/mesh_interop.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace grass {

namespace {

constexpr uint32_t kBladeRings        = 28;
constexpr uint32_t kBladeCols         = 5;
constexpr uint32_t kBladeVerts        = kBladeRings * kBladeCols;                 // 140 shared verts per blade
constexpr uint32_t kBladeIndices      = (kBladeRings - 1) * (kBladeCols - 1) * 6; // 648 indices = 216 tris per blade
constexpr uint32_t kMaxClipRibbons    = CellularGrassSim::kMaxClippedRibbons;     // 2048 smooth mowed/snipped ribbons
constexpr uint32_t kClipRings         = 12;
constexpr uint32_t kClipCols          = 3;
constexpr uint32_t kClipVerts         = kClipRings * kClipCols;                   // 36 shared verts per clipped ribbon
constexpr uint32_t kClipIndices       = (kClipRings - 1) * (kClipCols - 1) * 6;   // 132 indices = 44 tris per clipped ribbon

constexpr uint32_t kRootVertsPerNode  = 8;
constexpr uint32_t kRootIdxPerNode    = 24; // 8 side triangles per root segment
constexpr uint32_t kCutawayNy         = 24; // Vertical subdivision of front cutaway wall for live 3D moisture front!

void throwIfHr(HRESULT hr, const char* msg) {
    if (FAILED(hr)) {
        throw std::runtime_error(std::string("ZeroCopyRtScene DX12 error: ") + msg);
    }
}

__device__ __forceinline__ float quietNaN() {
    return __int_as_float(0x7fc00000);
}

__device__ __forceinline__ float cellHash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return static_cast<float>(x & 0xFFFFu) / 65535.0f;
}

__global__ void __launch_bounds__(256)
initGrassStripAndLitterIndicesKernel(uint32_t* __restrict__ indices,
                                     uint32_t max_blades) {
    const uint32_t blade_quads = max_blades * (kBladeRings - 1) * (kBladeCols - 1);
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Region A: Continuous shared-vertex curved Lolium blade strips
    if (idx < blade_quads) {
        constexpr uint32_t kQuadsPerBlade = (kBladeRings - 1) * (kBladeCols - 1);
        const uint32_t b = idx / kQuadsPerBlade;
        const uint32_t q = idx % kQuadsPerBlade;
        const uint32_t r = q / (kBladeCols - 1);
        const uint32_t c = q % (kBladeCols - 1);

        const uint32_t vbase = b * kBladeVerts;
        const uint32_t v00 = vbase + r * kBladeCols + c;
        const uint32_t v10 = v00 + 1;
        const uint32_t v01 = v00 + kBladeCols;
        const uint32_t v11 = v01 + 1;

        const uint32_t ib = idx * 6;
        indices[ib + 0] = v00; indices[ib + 1] = v10; indices[ib + 2] = v11;
        indices[ib + 3] = v00; indices[ib + 4] = v11; indices[ib + 5] = v01;
        return;
    }

    // Region B: Phase 11 smooth 12x3 clipped-blade ribbons (replaces pixelated square litter chips!)
    const uint32_t clip_quads = kMaxClipRibbons * (kClipRings - 1) * (kClipCols - 1);
    const uint32_t cidx = idx - blade_quads;
    if (cidx < clip_quads) {
        constexpr uint32_t kQuadsPerClip = (kClipRings - 1) * (kClipCols - 1);
        const uint32_t slot = cidx / kQuadsPerClip;
        const uint32_t q    = cidx % kQuadsPerClip;
        const uint32_t r    = q / (kClipCols - 1);
        const uint32_t c    = q % (kClipCols - 1);

        const uint32_t vbase = max_blades * kBladeVerts + slot * kClipVerts;
        const uint32_t v00 = vbase + r * kClipCols + c;
        const uint32_t v10 = v00 + 1;
        const uint32_t v01 = v00 + kClipCols;
        const uint32_t v11 = v01 + 1;

        const uint32_t ib = max_blades * kBladeIndices + cidx * 6;
        indices[ib + 0] = v00; indices[ib + 1] = v10; indices[ib + 2] = v11;
        indices[ib + 3] = v00; indices[ib + 4] = v11; indices[ib + 5] = v01;
    }
}

__global__ void __launch_bounds__(256)
initRootIndicesKernel(uint32_t* __restrict__ indices, uint32_t count) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    const uint32_t v = i * 8;
    const uint32_t base = i * 24;
    const uint32_t tris[24] = {
        v+0, v+1, v+5,  v+0, v+5, v+4,
        v+1, v+2, v+6,  v+1, v+6, v+5,
        v+2, v+3, v+7,  v+2, v+7, v+6,
        v+3, v+0, v+4,  v+3, v+4, v+7
    };
    #pragma unroll
    for (int k = 0; k < 24; ++k) indices[base + k] = tris[k];
}

__global__ void __launch_bounds__(256)
initSoilIndicesKernel(uint32_t* __restrict__ indices, uint32_t nx, uint32_t nz) {
    const uint32_t cells_top = (nx - 1) * (nz - 1);
    const uint32_t cells_front = (nx - 1) * (kCutawayNy - 1);
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 1. Top skinned surface quads
    if (idx < cells_top) {
        const uint32_t ix = idx % (nx - 1);
        const uint32_t iz = idx / (nx - 1);
        const uint32_t v00 = iz * nx + ix;
        const uint32_t v10 = v00 + 1;
        const uint32_t v01 = v00 + nx;
        const uint32_t v11 = v01 + 1;

        const uint32_t base = idx * 6;
        indices[base + 0] = v00; indices[base + 1] = v01; indices[base + 2] = v11;
        indices[base + 3] = v00; indices[base + 4] = v11; indices[base + 5] = v10;
        return;
    }

    // 2. Subdivided front cutaway cross-section (nx * kCutawayNy vertices)
    if (idx < cells_top + cells_front) {
        const uint32_t fidx = idx - cells_top;
        const uint32_t ix = fidx % (nx - 1);
        const uint32_t iy = fidx / (nx - 1);
        const uint32_t v_base = nx * nz;
        const uint32_t v00 = v_base + iy * nx + ix;
        const uint32_t v10 = v00 + 1;
        const uint32_t v01 = v00 + nx;
        const uint32_t v11 = v01 + 1;

        const uint32_t base = (cells_top + fidx) * 6;
        indices[base + 0] = v00; indices[base + 1] = v10; indices[base + 2] = v11;
        indices[base + 3] = v00; indices[base + 4] = v11; indices[base + 5] = v01;
        return;
    }

    // 3. Seamless 24-row vertically subdivided back/left/right side walls (eliminates vertical streaks & shows true 3D wetting fronts!) + bottom quad
    const uint32_t back_quads  = (nx - 1) * (kCutawayNy - 1);
    const uint32_t left_quads  = (nz - 1) * (kCutawayNy - 1);
    const uint32_t right_quads = (nz - 1) * (kCutawayNy - 1);
    const uint32_t v_back  = nx * nz + nx * kCutawayNy;
    const uint32_t v_left  = v_back  + nx * kCutawayNy;
    const uint32_t v_right = v_left  + nz * kCutawayNy;
    const uint32_t v_bot   = v_right + nz * kCutawayNy;

    const uint32_t q_back_start  = cells_top + cells_front;
    const uint32_t q_left_start  = q_back_start  + back_quads;
    const uint32_t q_right_start = q_left_start  + left_quads;
    const uint32_t q_bot_start   = q_right_start + right_quads;
    const uint32_t q_water_start = q_bot_start + 1;
    const uint32_t v_water       = v_bot + 4;

    if (idx >= q_back_start && idx < q_left_start) {
        const uint32_t bq = idx - q_back_start;
        const uint32_t ix = bq % (nx - 1);
        const uint32_t iy = bq / (nx - 1);
        const uint32_t v00 = v_back + iy * nx + ix;
        const uint32_t v10 = v00 + 1;
        const uint32_t v01 = v00 + nx;
        const uint32_t v11 = v01 + 1;
        const uint32_t ib = idx * 6;
        indices[ib + 0] = v00; indices[ib + 1] = v01; indices[ib + 2] = v11;
        indices[ib + 3] = v00; indices[ib + 4] = v11; indices[ib + 5] = v10;
        return;
    }
    if (idx >= q_left_start && idx < q_right_start) {
        const uint32_t lq = idx - q_left_start;
        const uint32_t iz = lq % (nz - 1);
        const uint32_t iy = lq / (nz - 1);
        const uint32_t v00 = v_left + iy * nz + iz;
        const uint32_t v10 = v00 + 1;
        const uint32_t v01 = v00 + nz;
        const uint32_t v11 = v01 + 1;
        const uint32_t ib = idx * 6;
        indices[ib + 0] = v00; indices[ib + 1] = v10; indices[ib + 2] = v11;
        indices[ib + 3] = v00; indices[ib + 4] = v11; indices[ib + 5] = v01;
        return;
    }
    if (idx >= q_right_start && idx < q_bot_start) {
        const uint32_t rq = idx - q_right_start;
        const uint32_t iz = rq % (nz - 1);
        const uint32_t iy = rq / (nz - 1);
        const uint32_t v00 = v_right + iy * nz + iz;
        const uint32_t v10 = v00 + 1;
        const uint32_t v01 = v00 + nz;
        const uint32_t v11 = v01 + 1;
        const uint32_t ib = idx * 6;
        indices[ib + 0] = v00; indices[ib + 1] = v01; indices[ib + 2] = v11;
        indices[ib + 3] = v00; indices[ib + 4] = v11; indices[ib + 5] = v10;
        return;
    }
    if (idx == q_bot_start) {
        const uint32_t ib = idx * 6;
        indices[ib + 0] = v_bot + 0; indices[ib + 1] = v_bot + 1; indices[ib + 2] = v_bot + 2;
        indices[ib + 3] = v_bot + 0; indices[ib + 4] = v_bot + 2; indices[ib + 5] = v_bot + 3;
        return;
    }
    // 4. Phase 10: Locked-topology ray-traced surface water puddle sheet (sx * sz verts)
    if (idx >= q_water_start && idx < q_water_start + cells_top) {
        const uint32_t wq = idx - q_water_start;
        const uint32_t ix = wq % (nx - 1);
        const uint32_t iz = wq / (nx - 1);
        const uint32_t v00 = v_water + iz * nx + ix;
        const uint32_t v10 = v00 + 1;
        const uint32_t v01 = v00 + nx;
        const uint32_t v11 = v01 + 1;
        const uint32_t ib = idx * 6;
        indices[ib + 0] = v00; indices[ib + 1] = v01; indices[ib + 2] = v11;
        indices[ib + 3] = v00; indices[ib + 4] = v11; indices[ib + 5] = v10;
    }
}

// Phase 7: Continuous shared-vertex curved Lolium perenne blade strip kernel (28 rings x 5 cols).
// Features glossy abaxial midrib keel, folded basal vernation, lanceolate taper, and smooth normals.
// Inactive/dormant blades collapse to degenerate zero-area triangles at the crown origin -> 100% locked topology!
__global__ void __launch_bounds__(128)
updateGrassBladeStripsKernel(RtVertex* __restrict__ verts,
                             uint32_t max_blades,
                             uint32_t sim_total_blades,
                             uint32_t sim_cols,
                             uint32_t max_cells,
                             const uint8_t* __restrict__ blade_active,
                             const int32_t* __restrict__ blade_base_cell,
                             const float* __restrict__ blade_ox,
                             const float* __restrict__ blade_oy,
                             const float* __restrict__ blade_oz,
                             const float* __restrict__ blade_meta_yaw,
                             const float* __restrict__ blade_gene_hue,
                             const float* __restrict__ blade_health,
                             const float* __restrict__ blade_sheath_frac,
                             const uint8_t* __restrict__ blade_repro_stage,
                             const float* __restrict__ blade_dew_mm,
                             const float* __restrict__ blade_frost_mm,
                             const float* __restrict__ blade_p_status,
                             const float* __restrict__ blade_k_status,
                             const uint8_t* __restrict__ active,
                             const uint8_t* __restrict__ lifecycle,
                             const uint16_t* __restrict__ blade_id,
                             const float* __restrict__ px,
                             const float* __restrict__ py,
                             const float* __restrict__ pz,
                             const float* __restrict__ turgor,
                             const float* __restrict__ chlorophyll,
                             const float* __restrict__ embolism,
                             const float* __restrict__ decay,
                             const float* __restrict__ rad_rest,
                             const float* __restrict__ twist_angle,
                             const int32_t* __restrict__ nb_up,
                             float max_z_m) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= max_blades) return;

    const uint32_t vbase = b * kBladeVerts;
    const uint8_t ba = (b < sim_total_blades) ? blade_active[b] : 0u;
    // Render living (1), standing-dead/shriveling (2), and uprooted draping (4) blades as smooth 28x5 botanical ribbons!
    const bool valid_blade = (b < sim_total_blades && (ba == 1 || ba == 2 || ba == 4) && blade_oz[b] <= max_z_m);

    // Collect spine cells from central vascular column with strict blade_id ownership & <=1.4cm laserbeam guard!
    constexpr int kMaxSpine = 64;
    float sx[kMaxSpine], sy[kMaxSpine], sz[kMaxSpine];
    float sturg[kMaxSpine], schl[kMaxSpine], semb[kMaxSpine], srad[kMaxSpine], stwist[kMaxSpine], sdec[kMaxSpine];
    int count = 0;

    if (valid_blade) {
        const uint32_t mid_c = sim_cols / 2;
        int32_t cur = blade_base_cell[b * sim_cols + mid_c];
        while (cur >= 0 && static_cast<uint32_t>(cur) < max_cells &&
               active[cur] && blade_id[cur] == static_cast<uint16_t>(b) &&
               lifecycle[cur] != static_cast<uint8_t>(CellLifecycleState::Humified) &&
               count < kMaxSpine) {
            const float cx = px[cur], cy = py[cur], cz = pz[cur];
            if (count > 0) {
                const float ddx = cx - sx[count - 1];
                const float ddy = cy - sy[count - 1];
                const float ddz = cz - sz[count - 1];
                if (ddx * ddx + ddy * ddy + ddz * ddz > 0.014f * 0.014f) break; // Zero laserbeams!
            }
            sx[count] = cx;
            sy[count] = cy;
            sz[count] = cz;
            sturg[count] = (ba == 1) ? fminf(fmaxf(turgor[cur] / 0.60e6f, 0.0f), 1.2f) : 0.0f;
            schl[count]  = chlorophyll[cur];
            semb[count]  = embolism[cur];
            srad[count]  = rad_rest[cur];
            stwist[count] = twist_angle ? twist_angle[cur] : 0.0f;
            sdec[count]  = decay ? decay[cur] : 0.0f;
            ++count;
            cur = nb_up[cur];
        }
    }

    // Collapse dormant, mowed-to-zero, or cutaway-clipped blades to degenerate zero-area triangles
    if (!valid_blade || count < 2) {
        const float cx = (b < sim_total_blades) ? blade_ox[b] : 0.10f;
        const float cy = (b < sim_total_blades) ? blade_oy[b] : 0.05f;
        const float cz = (b < sim_total_blades) ? fminf(blade_oz[b], max_z_m - 0.002f) : 0.10f;
        for (uint32_t k = 0; k < kBladeVerts; ++k) {
            RtVertex& v = verts[vbase + k];
            v.px = cx; v.py = cy; v.pz = cz; v.pad0 = 0.0f;
            v.nx = 0.0f; v.ny = 1.0f; v.nz = 0.0f; v.pad1 = 0.0f;
            v.attr0 = 0.0f; v.attr1 = 0.0f; v.attr2 = 1.0f; v.attr3 = 0.0f;
        }
        return;
    }

    const float yaw = blade_meta_yaw[b];
    const float wx = cosf(yaw), wz = sinf(yaw);
    const float h_blade = blade_gene_hue ? blade_gene_hue[b] : cellHash(b * 37u + 11u);
    const float b_health = blade_health ? blade_health[b] : 1.0f;

    // Resample cellular spine smoothly onto kBladeRings = 28 longitudinal rings
    float rx[kBladeRings], ry[kBladeRings], rz[kBladeRings];
    float rturg[kBladeRings], rchl[kBladeRings], remb[kBladeRings], rrad[kBladeRings], rtwist[kBladeRings], rdec[kBladeRings];

    for (uint32_t r = 0; r < kBladeRings; ++r) {
        const float u = static_cast<float>(r) / static_cast<float>(kBladeRings - 1);
        const float fidx = u * static_cast<float>(count - 1);
        const int i0 = min(static_cast<int>(fidx), count - 1);
        const int i1 = min(i0 + 1, count - 1);
        const float frac = fidx - static_cast<float>(i0);

        rx[r]    = sx[i0]    + (sx[i1]    - sx[i0])    * frac;
        ry[r]    = sy[i0]    + (sy[i1]    - sy[i0])    * frac;
        rz[r]    = sz[i0]    + (sz[i1]    - sz[i0])    * frac;
        rturg[r] = sturg[i0] + (sturg[i1] - sturg[i0]) * frac;
        rchl[r]  = schl[i0]  + (schl[i1]  - schl[i0])  * frac;
        remb[r]  = semb[i0]  + (semb[i1]  - semb[i0])  * frac;
        rrad[r]  = srad[i0]  + (srad[i1]  - srad[i0])  * frac;
        rtwist[r] = stwist[i0] + (stwist[i1] - stwist[i0]) * frac;
        rdec[r]  = sdec[i0]  + (sdec[i1]  - sdec[i0])  * frac;
    }

    // Write 28 x 5 curved V-grooved monocot vertices with smooth interpolated normals + Cosserat ribbon twist
    for (uint32_t r = 0; r < kBladeRings; ++r) {
        const float u = static_cast<float>(r) / static_cast<float>(kBladeRings - 1);
        const uint32_t rm = (r > 0) ? (r - 1) : 0;
        const uint32_t rp = (r + 1 < kBladeRings) ? (r + 1) : (kBladeRings - 1);

        // Longitudinal tangent T
        float tx = rx[rp] - rx[rm];
        float ty = ry[rp] - ry[rm];
        float tz = rz[rp] - rz[rm];
        const float inv_t = rsqrtf(tx*tx + ty*ty + tz*tz + 1e-12f);
        tx *= inv_t; ty *= inv_t; tz *= inv_t;

        // Cosserat twist rotation of blade width W around tangent T
        const float ct = cosf(rtwist[r]);
        const float st = sinf(rtwist[r]);
        // Base face normal N0 = normalize(cross(W0, T))
        float nx0 = -wz * ty;
        float ny0 =  wz * tx - wx * tz;
        float nz0 =  wx * ty;
        const float inv_n0 = rsqrtf(nx0*nx0 + ny0*ny0 + nz0*nz0 + 1e-12f);
        nx0 *= inv_n0; ny0 *= inv_n0; nz0 *= inv_n0;

        const float rwx = wx * ct + nx0 * st;
        const float rwy = ny0 * st;
        const float rwz = wz * ct + nz0 * st;
        const float nx  = nx0 * ct - wx * st;
        const float ny  = ny0 * ct;
        const float nz  = nz0 * ct - wz * st;

        // Phase 18-20: Basal sheath tubular fold, reproductive spikelet lobes, & dew/frost packing
        const float sheath_f = blade_sheath_frac ? blade_sheath_frac[b] : 0.22f;
        const uint8_t rstage = blade_repro_stage ? blade_repro_stage[b] : 0u;
        const float dew_n    = blade_dew_mm   ? fminf(1.0f, blade_dew_mm[b] / 0.25f) : 0.0f;
        const float frost_n  = blade_frost_mm ? fminf(1.0f, blade_frost_mm[b] / 0.30f) : 0.0f;
        const float dew_q    = floorf(dew_n * 4.0f + 0.5f);   // 0..4 -> *2 = 0..8
        const float frost_q  = floorf(frost_n * 4.0f + 0.5f); // 0..4 -> *12 = 0..48 (max pad0 = 67 < 99.5 litter!)

        const float drought_curl = 0.42f + 0.58f * fminf(rturg[r], 1.0f);
        const float shrivel = fmaxf(0.22f, 1.0f - 0.65f * rdec[r]);
        const float basal_fold = 0.68f + 0.32f * fminf(u / fmaxf(sheath_f, 0.10f), 1.0f);
        float tip_taper = (count >= 10) ? (1.0f - 0.72f * powf(u, 2.4f)) : (1.0f - 0.25f * u);
        float spike_chl_mult = 1.0f;
        float spike_side_shift = 0.0f;
        if (rstage >= 2u && u > 0.62f) {
            // Alternating edgewise Lolium perenne spikelets along narrow zigzag rachis
            const float sp_u = (u - 0.62f) / 0.38f;
            const float wave = sinf(sp_u * 7.0f * 3.14159265f);
            const float lobe = fabsf(wave);
            tip_taper = (0.24f + 1.40f * powf(lobe, 1.35f)) * (1.0f - 0.28f * sp_u * sp_u);
            spike_side_shift = (wave >= 0.0f ? 1.0f : -1.0f) * powf(lobe, 1.1f) * 0.65f;
            spike_chl_mult = (rstage >= 4u) ? 0.45f : 0.85f;
        }
        const float half_w = fmaxf(fmaxf(rrad[0] * 3.8f, 0.00145f) * basal_fold * tip_taper * drought_curl * shrivel, 0.00024f);
        const float spike_pad = (rstage >= 4u) ? 4.0f : ((rstage >= 2u) ? 2.0f : 0.0f);
        const float p_def = blade_p_status ? fminf(1.0f, fmaxf(0.0f, (0.55f - blade_p_status[b]) / 0.45f)) : 0.0f;
        const float k_def = blade_k_status ? fminf(1.0f, fmaxf(0.0f, (0.55f - blade_k_status[b]) / 0.45f)) : 0.0f;
        const float p_def_q = floorf(p_def * 3.0f + 0.5f); // 0..3 -> *8
        const float k_def_q = floorf(k_def * 3.0f + 0.5f); // 0..3 -> *32

        // V-channel / U-groove depth (deeper during drought bulliform curling & basal tubular sheath)
        const float keel_depth = half_w * (0.28f + 0.45f * (1.0f - drought_curl) + 0.35f * (1.0f - basal_fold));

        #pragma unroll
        for (uint32_t c = 0; c < kBladeCols; ++c) {
            const float cn = (static_cast<float>(c) / static_cast<float>(kBladeCols - 1)) * 2.0f - 1.0f; // -1..+1
            const float lat = (cn + spike_side_shift) * half_w;
            // Central abaxial midrib keel recessed at cn=0; for reproductive spikelets, bulge OUTWARD into a 3D plump ovoid!
            const bool is_sp = (rstage >= 2u && u > 0.62f);
            const float groove = is_sp
                ? ((1.0f - cn * cn) * half_w * 0.62f)
                : ((fabsf(cn) * 0.7f + cn * cn * 0.3f) * keel_depth);

            // Smooth cross-section normal tilting (convex 3D cylinder on spikelets, V-groove on vegetative blades)
            const float slope_sign = (cn > 0.0f) ? 1.0f : ((cn < 0.0f) ? -1.0f : 0.0f);
            const float nrm_tilt = is_sp ? (0.72f * cn) : (-slope_sign * 0.32f * fabsf(cn));
            float vnx = nx + rwx * nrm_tilt;
            float vny = ny + rwy * nrm_tilt;
            float vnz = nz + rwz * nrm_tilt;
            const float inv_vn = rsqrtf(vnx*vnx + vny*vny + vnz*vnz + 1e-12f);
            vnx *= inv_vn; vny *= inv_vn; vnz *= inv_vn;

            RtVertex& v = verts[vbase + r * kBladeCols + c];
            v.px = rx[r] + rwx * lat + nx * groove;
            v.py = ry[r] + rwy * lat + ny * groove;
            v.pz = rz[r] + rwz * lat + nz * groove;
            v.pad0 = 10.0f + u + dew_q * 2.0f + frost_q * 12.0f; // Collision-free [10..67] < 99.5 litter threshold!
            v.nx = vnx; v.ny = vny; v.nz = vnz;
            v.pad1 = remb[r] + spike_pad + p_def_q * 8.0f + k_def_q * 32.0f;
            v.attr0 = rturg[r];
            v.attr1 = rchl[r] * spike_chl_mult * (0.25f + 0.75f * b_health) * (1.0f - 0.85f * rdec[r]);
            v.attr2 = static_cast<float>(c) / static_cast<float>(kBladeCols - 1); // Transverse blade UV u in [0..1]
            v.attr3 = h_blade;
        }
    }
}

// Phase 11: Smooth 12x3 curved clipped-blade ribbons for mowed/snipped/senesced grass (replaces pixelated litter chips!)
__global__ void __launch_bounds__(128)
updateClippedRibbonsKernel(RtVertex* __restrict__ verts,
                           uint32_t vert_offset,
                           uint32_t max_clips,
                           uint32_t max_cells,
                           const int32_t* __restrict__ clip_head_cell,
                           const uint8_t* __restrict__ active,
                           const uint8_t* __restrict__ lifecycle,
                           const uint16_t* __restrict__ blade_id,
                           const float* __restrict__ px,
                           const float* __restrict__ py,
                           const float* __restrict__ pz,
                           const float* __restrict__ chlorophyll,
                           const float* __restrict__ decay,
                           const float* __restrict__ blade_yaw,
                           const float* __restrict__ rad_rest,
                           const int32_t* __restrict__ nb_up,
                           float max_z_m) {
    const uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= max_clips) return;

    const uint32_t vbase = vert_offset + slot * kClipVerts;
    const int32_t head = clip_head_cell ? clip_head_cell[slot] : -1;

    constexpr int kMaxClipSpine = 32;
    float sx[kMaxClipSpine], sy[kMaxClipSpine], sz[kMaxClipSpine];
    float schl[kMaxClipSpine], sdec[kMaxClipSpine], srad[kMaxClipSpine];
    int count = 0;
    float yaw = 0.0f;

    if (head >= 0 && static_cast<uint32_t>(head) < max_cells &&
        active[head] && pz[head] <= max_z_m &&
        (lifecycle[head] == static_cast<uint8_t>(CellLifecycleState::DetachedFalling) ||
         lifecycle[head] == static_cast<uint8_t>(CellLifecycleState::SettledLitter))) {
        const uint16_t bid = blade_id[head];
        yaw = blade_yaw[head];
        int32_t cur = head;
        while (cur >= 0 && static_cast<uint32_t>(cur) < max_cells &&
               active[cur] && blade_id[cur] == bid &&
               (lifecycle[cur] == static_cast<uint8_t>(CellLifecycleState::DetachedFalling) ||
                lifecycle[cur] == static_cast<uint8_t>(CellLifecycleState::SettledLitter)) &&
               count < kMaxClipSpine) {
            const float cx = px[cur], cy = py[cur], cz = pz[cur];
            if (count > 0) {
                const float ddx = cx - sx[count - 1];
                const float ddy = cy - sy[count - 1];
                const float ddz = cz - sz[count - 1];
                if (ddx * ddx + ddy * ddy + ddz * ddz > 0.014f * 0.014f) break; // Zero laserbeams!
            }
            sx[count] = cx; sy[count] = cy; sz[count] = cz;
            schl[count] = chlorophyll[cur];
            sdec[count] = decay[cur];
            srad[count] = rad_rest[cur];
            ++count;
            cur = nb_up[cur];
        }
    }

    if (count < 2) {
        for (uint32_t k = 0; k < kClipVerts; ++k) {
            RtVertex& v = verts[vbase + k];
            v.px = 0.10f; v.py = 0.05f; v.pz = 0.10f; v.pad0 = 0.0f;
            v.nx = 0.0f; v.ny = 1.0f; v.nz = 0.0f; v.pad1 = 0.0f;
            v.attr0 = 0.0f; v.attr1 = 0.0f; v.attr2 = 0.0f; v.attr3 = 0.0f;
        }
        return;
    }

    const float wx = cosf(yaw), wz = sinf(yaw);
    const float h = cellHash(slot * 37u + 19u);
    float rx[kClipRings], ry[kClipRings], rz[kClipRings], rchl[kClipRings], rdec[kClipRings];
    for (uint32_t r = 0; r < kClipRings; ++r) {
        const float u = static_cast<float>(r) / static_cast<float>(kClipRings - 1);
        const float fidx = u * static_cast<float>(count - 1);
        const int i0 = min(static_cast<int>(fidx), count - 1);
        const int i1 = min(i0 + 1, count - 1);
        const float frac = fidx - static_cast<float>(i0);
        rx[r] = sx[i0] + (sx[i1] - sx[i0]) * frac;
        ry[r] = sy[i0] + (sy[i1] - sy[i0]) * frac;
        rz[r] = sz[i0] + (sz[i1] - sz[i0]) * frac;
        rchl[r] = schl[i0] + (schl[i1] - schl[i0]) * frac;
        rdec[r] = sdec[i0] + (sdec[i1] - sdec[i0]) * frac;
    }

    for (uint32_t r = 0; r < kClipRings; ++r) {
        const float u = static_cast<float>(r) / static_cast<float>(kClipRings - 1);
        const uint32_t rm = (r > 0) ? (r - 1) : 0;
        const uint32_t rp = (r + 1 < kClipRings) ? (r + 1) : (kClipRings - 1);
        float tx = rx[rp] - rx[rm], ty = ry[rp] - ry[rm], tz = rz[rp] - rz[rm];
        const float inv_t = rsqrtf(tx*tx + ty*ty + tz*tz + 1e-12f);
        tx *= inv_t; ty *= inv_t; tz *= inv_t;

        float lx = -tz, lz = tx;
        const float l2 = lx * lx + lz * lz;
        if (l2 < 1e-6f) { lx = wx; lz = wz; }
        else { const float inv_l = rsqrtf(l2); lx *= inv_l; lz *= inv_l; }

        const float shrivel = fmaxf(0.22f, 1.0f - 0.65f * rdec[r]);
        const float taper = 1.0f - 0.60f * powf(u, 2.0f);
        const float half_w = fmaxf(srad[0] * 3.0f, 0.0011f) * taper * shrivel;

        #pragma unroll
        for (uint32_t c = 0; c < kClipCols; ++c) {
            const float cn = static_cast<float>(c) - 1.0f;
            RtVertex& v = verts[vbase + r * kClipCols + c];
            v.px = rx[r] + lx * (cn * half_w);
            v.py = ry[r] + fabsf(cn) * half_w * 0.25f - 0.0005f * rdec[r];
            v.pz = rz[r] + lz * (cn * half_w);
            v.pad0 = 100.0f + rdec[r]; // >= 99.5 activates decomposing litter shading in grass_rt.hlsl
            v.nx = 0.0f; v.ny = 1.0f; v.nz = 0.0f;
            v.pad1 = rdec[r];
            v.attr0 = fmaxf(0.0f, 0.70f * (1.0f - rdec[r])); // Fresh green when just cut -> gradually desiccates via RothC decay
            v.attr1 = rchl[r] * (1.0f - 0.85f * rdec[r]);
            v.attr2 = static_cast<float>(c) * 0.5f;
            v.attr3 = h;
        }
    }
}

__global__ void __launch_bounds__(256)
updateRainMeshKernel(RtVertex* __restrict__ verts,
                     uint32_t max_drops,
                     const uint8_t* __restrict__ active,
                     const float* __restrict__ px,
                     const float* __restrict__ py,
                     const float* __restrict__ pz,
                     const float* __restrict__ vx,
                     const float* __restrict__ vy,
                     const float* __restrict__ vz,
                     const float* __restrict__ rad) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= max_drops) return;

    const uint32_t vbase = i * 4u;
    if (!active[i]) {
        const float qnan = quietNaN();
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            verts[vbase + k].px = qnan;
            verts[vbase + k].py = qnan;
            verts[vbase + k].pz = qnan;
        }
        return;
    }

    const float x = px[i], y = py[i], z = pz[i];
    const float dvx = vx[i], dvy = vy[i], dvz = vz[i];
    const float vlen = sqrtf(dvx * dvx + dvy * dvy + dvz * dvz + 1e-6f);
    // Cinematic motion-blurred shutter streak (~9 ms exposure -> delicate razor-thin water streak!)
    const float streak = fminf(0.085f, fmaxf(0.018f, vlen * 0.009f));
    const float tx = dvx / vlen, ty = dvy / vlen, tz = dvz / vlen;
    // Perpendicular width vector
    float wx = -tz, wz = tx;
    const float wlen = sqrtf(wx * wx + wz * wz + 1e-12f);
    wx /= wlen; wz /= wlen;
    const float hw = fmaxf(0.00048f, rad[i] * 0.52f);

    // Quad from tail (p - t*streak) to head (p)
    const float x0 = x - tx * streak, y0 = y - ty * streak, z0 = z - tz * streak;
    const float nx = -wz, ny = 0.25f, nz = wx;

    auto setV = [&](uint32_t k, float vx_p, float vy_p, float vz_p, float u, float v) {
        RtVertex& rv = verts[vbase + k];
        rv.px = vx_p; rv.py = vy_p; rv.pz = vz_p; rv.pad0 = 0.0f;
        rv.nx = nx;   rv.ny = ny;   rv.nz = nz;   rv.pad1 = 0.0f;
        rv.attr0 = u; rv.attr1 = v; rv.attr2 = 0.0f; rv.attr3 = 0.0f;
    };
    setV(0, x0 - wx * hw, y0, z0 - wz * hw, 0.0f, 0.0f);
    setV(1, x0 + wx * hw, y0, z0 + wz * hw, 1.0f, 0.0f);
    setV(2, x  + wx * hw, y,  z  + wz * hw, 1.0f, 1.0f);
    setV(3, x  - wx * hw, y,  z  - wz * hw, 0.0f, 1.0f);
}

__global__ void __launch_bounds__(256)
updateDewBeadsMeshKernel(RtVertex* __restrict__ verts,
                         uint32_t max_beads,
                         const uint8_t* __restrict__ state,
                         const float* __restrict__ px,
                         const float* __restrict__ py,
                         const float* __restrict__ pz,
                         const float* __restrict__ rad) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= max_beads) return;

    const uint32_t vbase = i * 6u;
    if (state[i] == 0u) {
        const float qnan = quietNaN();
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            verts[vbase + k].px = qnan;
            verts[vbase + k].py = qnan;
            verts[vbase + k].pz = qnan;
        }
        return;
    }

    const float cx = px[i], cy = py[i], cz = pz[i];
    const float r  = rad[i];
    // Slightly oblate 3D water bead (surface tension flattens vertical axis ~0.88x) with smooth radial sphere normals
    const float dirs[6][3] = {
        { 1.0f,  0.0f,  0.0f}, {-1.0f,  0.0f,  0.0f},
        { 0.0f,  1.0f,  0.0f}, { 0.0f, -1.0f,  0.0f},
        { 0.0f,  0.0f,  1.0f}, { 0.0f,  0.0f, -1.0f}
    };
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        RtVertex& v = verts[vbase + k];
        v.px = cx + dirs[k][0] * r;
        v.py = cy + dirs[k][1] * r * 0.88f;
        v.pz = cz + dirs[k][2] * r;
        v.pad0 = 0.0f;
        v.nx = dirs[k][0]; v.ny = dirs[k][1]; v.nz = dirs[k][2];
        v.pad1 = 0.0f;
        v.attr0 = 0.5f; v.attr1 = 0.5f; v.attr2 = r; v.attr3 = 1.0f; // attr3 = 1.0 marks 3D spherical dew bead!
    }
}

__global__ void __launch_bounds__(256)
updateRootMeshKernel(RtVertex* __restrict__ verts,
                     const uint8_t* __restrict__ active,
                     const int32_t* __restrict__ parent,
                     const float* __restrict__ px,
                     const float* __restrict__ py,
                     const float* __restrict__ pz,
                     const float* __restrict__ radius,
                     uint32_t max_nodes,
                     float max_z_m) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= max_nodes) return;

    const uint32_t base = i * 8;
    const int32_t p = parent[i];
    bool invalid = (!active[i] || p < 0 || static_cast<uint32_t>(p) >= max_nodes || !active[p] ||
                    pz[i] > max_z_m + 0.001f || pz[p] > max_z_m + 0.001f);
    if (!invalid) {
        const float dx = px[i] - px[p], dy = py[i] - py[p], dz = pz[i] - pz[p];
        if (dx*dx + dy*dy + dz*dz > 0.008f * 0.008f) invalid = true;
    }
    if (invalid) {
        const float qnan = quietNaN();
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            verts[base + k].px = qnan;
            verts[base + k].py = qnan;
            verts[base + k].pz = qnan;
            verts[base + k].attr2 = 2.0f;
        }
        return;
    }

    const float ax = px[p], ay = py[p], az = pz[p];
    const float bx = px[i], by = py[i], bz = pz[i];
    const float r0 = fmaxf(radius[p] * 1.6f, 0.00026f);
    const float r1 = fmaxf(radius[i] * 1.6f, 0.00026f);

    // Build orthonormal frame around segment (b - a)
    float tx = bx - ax, ty = by - ay, tz = bz - az;
    const float inv_t = rsqrtf(tx*tx + ty*ty + tz*tz + 1e-12f);
    tx *= inv_t; ty *= inv_t; tz *= inv_t;

    // Reference axis not parallel to tangent
    float ux = (fabsf(ty) < 0.9f) ? 0.0f : 1.0f;
    float uy = (fabsf(ty) < 0.9f) ? 1.0f : 0.0f;
    float uz = 0.0f;

    // side1 = normalize(cross(t, u))
    float s1x = ty * uz - tz * uy;
    float s1y = tz * ux - tx * uz;
    float s1z = tx * uy - ty * ux;
    const float inv_s1 = rsqrtf(s1x*s1x + s1y*s1y + s1z*s1z + 1e-12f);
    s1x *= inv_s1; s1y *= inv_s1; s1z *= inv_s1;

    // side2 = cross(t, s1)
    const float s2x = ty * s1z - tz * s1y;
    const float s2y = tz * s1x - tx * s1z;
    const float s2z = tx * s1y - ty * s1x;

    const float c4[4] = {1.0f, 0.0f, -1.0f, 0.0f};
    const float s4[4] = {0.0f, 1.0f,  0.0f, -1.0f};
    const float h = cellHash(i);

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float nx = c4[k] * s1x + s4[k] * s2x;
        const float ny = c4[k] * s1y + s4[k] * s2y;
        const float nz = c4[k] * s1z + s4[k] * s2z;

        RtVertex& va = verts[base + k];
        va.px = ax + nx * r0; va.py = ay + ny * r0; va.pz = az + nz * r0; va.pad0 = 0.0f;
        va.nx = nx; va.ny = ny; va.nz = nz; va.pad1 = 0.0f;
        va.attr0 = 0.8f; va.attr1 = 0.6f; va.attr2 = 2.0f; va.attr3 = h;

        RtVertex& vb = verts[base + 4 + k];
        vb.px = bx + nx * r1; vb.py = by + ny * r1; vb.pz = bz + nz * r1; vb.pad0 = 0.0f;
        vb.nx = nx; vb.ny = ny; vb.nz = nz; vb.pad1 = 0.0f;
        vb.attr0 = 0.8f; vb.attr1 = 0.6f; vb.attr2 = 2.0f; vb.attr3 = h;
    }
}

__global__ void __launch_bounds__(256)
updateSoilMeshKernel(RtVertex* __restrict__ verts,
                     const float* __restrict__ richards_theta,
                     const float* __restrict__ richards_humus,
                     const float* __restrict__ richards_surface_y,
                     const float* __restrict__ richards_pond_depth,
                     uint32_t sx, uint32_t sz,
                     float width_m, float depth_m, float length_m,
                     uint32_t r_nx, uint32_t r_ny, uint32_t r_nz,
                     float theta_r, float theta_s,
                     int soil_type_id,
                     float cutaway_z_frac) {
    const uint32_t top_n = sx * sz;
    const uint32_t front_n = sx * kCutawayNy;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    const float clamped_cut = fminf(fmaxf(cutaway_z_frac, 0.15f), 1.0f);
    const float z_max = clamped_cut * length_m;
    const float base_top_y = depth_m * 0.78f;

    auto sampleField2D = [&](const float* field, float x, float z, float fallback) {
        if (!field) return fallback;
        const float fx = fminf(fmaxf((x / width_m) * static_cast<float>(r_nx - 1), 0.0f), static_cast<float>(r_nx - 1));
        const float fz = fminf(fmaxf((z / length_m) * static_cast<float>(r_nz - 1), 0.0f), static_cast<float>(r_nz - 1));
        const int x0 = min(static_cast<int>(fx), static_cast<int>(r_nx) - 1);
        const int z0 = min(static_cast<int>(fz), static_cast<int>(r_nz) - 1);
        const int x1 = min(x0 + 1, static_cast<int>(r_nx) - 1);
        const int z1 = min(z0 + 1, static_cast<int>(r_nz) - 1);
        const float tx = fx - static_cast<float>(x0);
        const float tz = fz - static_cast<float>(z0);
        const float v00 = field[static_cast<size_t>(z0) * r_nx + x0];
        const float v10 = field[static_cast<size_t>(z0) * r_nx + x1];
        const float v01 = field[static_cast<size_t>(z1) * r_nx + x0];
        const float v11 = field[static_cast<size_t>(z1) * r_nx + x1];
        return (v00 * (1.0f - tx) + v10 * tx) * (1.0f - tz) + (v01 * (1.0f - tx) + v11 * tx) * tz;
    };

    auto topElevation = [&](float x, float z) {
        return sampleField2D(richards_surface_y, x, z, soilTopElevation(x, z, depth_m));
    };

    auto sampleSoil = [&](float x, float y, float z, float& out_moist, float& out_hum) {
        const int rx = min(max(static_cast<int>((x / width_m) * (r_nx - 1)), 0), static_cast<int>(r_nx) - 1);
        const int ry = min(max(static_cast<int>((y / base_top_y) * (r_ny - 1)), 0), static_cast<int>(r_ny) - 1);
        const int rz = min(max(static_cast<int>((z / length_m) * (r_nz - 1)), 0), static_cast<int>(r_nz) - 1);
        const size_t vidx = (static_cast<size_t>(ry) * r_nz + rz) * r_nx + rx;
        const float theta = richards_theta[vidx];
        out_moist = fminf(fmaxf((theta - theta_r) / fmaxf(theta_s - theta_r, 1e-4f), 0.0f), 1.0f);
        out_hum = richards_humus ? fminf(fmaxf(richards_humus[vidx], 0.0f), 5.0f) : 0.1f;
    };

    // 1. Top sculpted soil surface
    if (idx < top_n) {
        const uint32_t ix = idx % sx;
        const uint32_t iz = idx / sx;
        const float u = static_cast<float>(ix) / static_cast<float>(sx - 1);
        const float v = static_cast<float>(iz) / static_cast<float>(sz - 1);

        const float x = u * width_m;
        const float z = v * z_max;
        const float y = topElevation(x, z);
        float moist = 0.0f, hum = 0.1f;
        sampleSoil(x, base_top_y, z, moist, hum);

        // Live finite-difference slope normal from mutable soil heightfield (captures dug craters, rims & footprints!)
        const float eps_x = width_m / static_cast<float>(sx - 1);
        const float eps_z = length_m / static_cast<float>(sz - 1);
        const float dhdx = (topElevation(fminf(x + eps_x, width_m), z) - topElevation(fmaxf(x - eps_x, 0.0f), z)) / (2.0f * eps_x);
        const float dhdz = (topElevation(x, fminf(z + eps_z, length_m)) - topElevation(x, fmaxf(z - eps_z, 0.0f))) / (2.0f * eps_z);
        float nx = -dhdx, ny = 1.0f, nz = -dhdz;
        const float inv_n = rsqrtf(nx * nx + ny * ny + nz * nz);

        RtVertex& vert = verts[idx];
        vert.px = x; vert.py = y; vert.pz = z; vert.pad0 = 0.0f;
        vert.nx = nx * inv_n; vert.ny = ny * inv_n; vert.nz = nz * inv_n; vert.pad1 = 0.0f;
        vert.attr0 = moist;
        vert.attr1 = hum;
        vert.attr2 = 0.0f;
        vert.attr3 = static_cast<float>(soil_type_id);
        return;
    }

    // 2. Subdivided front cutaway cross-section wall sampling LIVE 3D Richards moisture with depth!
    if (idx < top_n + front_n) {
        const uint32_t fidx = idx - top_n;
        const uint32_t ix = fidx % sx;
        const uint32_t iy = fidx / sx;
        const float u = static_cast<float>(ix) / static_cast<float>(sx - 1);
        const float v = static_cast<float>(iy) / static_cast<float>(kCutawayNy - 1);

        const float x = u * width_m;
        const float top_y = topElevation(x, z_max);
        const float y = v * top_y;
        float moist = 0.0f, hum = 0.1f;
        sampleSoil(x, y, z_max, moist, hum);

        RtVertex& vert = verts[idx];
        vert.px = x; vert.py = y; vert.pz = z_max;
        vert.pad0 = (clamped_cut < 0.995f) ? 1.0f : 0.0f; // pad0=1 marks cutaway glass face ONLY when sliced (< 1.0)
        vert.nx = 0.0f; vert.ny = 0.0f; vert.nz = 1.0f; vert.pad1 = 0.0f;
        vert.attr0 = moist;
        vert.attr1 = hum;
        vert.attr2 = 0.0f;
        vert.attr3 = static_cast<float>(soil_type_id);
        return;
    }

    // 3. Seamless 24-row vertically subdivided back/left/right side walls sampling live 3D Richards moisture & humus!
    const uint32_t v_back  = top_n + front_n;
    const uint32_t v_left  = v_back  + sx * kCutawayNy;
    const uint32_t v_right = v_left  + sz * kCutawayNy;
    const uint32_t v_bot   = v_right + sz * kCutawayNy;

    auto writeVert = [&](uint32_t vi, float x, float y, float z, float nx, float ny, float nz) {
        float moist = 0.0f, hum = 0.1f;
        sampleSoil(x, y, z, moist, hum);
        RtVertex& vv = verts[vi];
        vv.px = x; vv.py = y; vv.pz = z; vv.pad0 = 0.0f;
        vv.nx = nx; vv.ny = ny; vv.nz = nz; vv.pad1 = 0.0f;
        vv.attr0 = moist; vv.attr1 = hum; vv.attr2 = 0.0f; vv.attr3 = static_cast<float>(soil_type_id);
    };

    if (idx >= v_back && idx < v_left) {
        const uint32_t k = idx - v_back;
        const uint32_t ix = k % sx;
        const uint32_t iy = k / sx;
        const float x = (static_cast<float>(ix) / static_cast<float>(sx - 1)) * width_m;
        const float v = static_cast<float>(iy) / static_cast<float>(kCutawayNy - 1);
        const float top_y = topElevation(x, 0.0f);
        writeVert(idx, x, v * top_y, 0.0f, 0.0f, 0.0f, -1.0f);
        return;
    }
    if (idx >= v_left && idx < v_right) {
        const uint32_t k = idx - v_left;
        const uint32_t iz = k % sz;
        const uint32_t iy = k / sz;
        const float z = (static_cast<float>(iz) / static_cast<float>(sz - 1)) * z_max;
        const float v = static_cast<float>(iy) / static_cast<float>(kCutawayNy - 1);
        const float top_y = topElevation(0.0f, z);
        writeVert(idx, 0.0f, v * top_y, z, -1.0f, 0.0f, 0.0f);
        return;
    }
    if (idx >= v_right && idx < v_bot) {
        const uint32_t k = idx - v_right;
        const uint32_t iz = k % sz;
        const uint32_t iy = k / sz;
        const float z = (static_cast<float>(iz) / static_cast<float>(sz - 1)) * z_max;
        const float v = static_cast<float>(iy) / static_cast<float>(kCutawayNy - 1);
        const float top_y = topElevation(width_m, z);
        writeVert(idx, width_m, v * top_y, z, 1.0f, 0.0f, 0.0f);
        return;
    }
    if (idx == v_bot) {
        writeVert(v_bot + 0, 0.0f,    0.0f, 0.0f,  0.0f, -1.0f, 0.0f);
        writeVert(v_bot + 1, width_m, 0.0f, 0.0f,  0.0f, -1.0f, 0.0f);
        writeVert(v_bot + 2, width_m, 0.0f, z_max, 0.0f, -1.0f, 0.0f);
        writeVert(v_bot + 3, 0.0f,    0.0f, z_max, 0.0f, -1.0f, 0.0f);
        return;
    }

    // 4. Phase 10: Locked-topology ray-traced surface water puddle sheet (raised above soil only where pond_depth > 0.3 mm!)
    const uint32_t v_water = v_bot + 4;
    if (idx >= v_water && idx < v_water + top_n) {
        const uint32_t widx = idx - v_water;
        const uint32_t ix = widx % sx;
        const uint32_t iz = widx / sx;
        const float u = static_cast<float>(ix) / static_cast<float>(sx - 1);
        const float v = static_cast<float>(iz) / static_cast<float>(sz - 1);
        const float x = u * width_m;
        const float z = v * z_max;
        const float sy = topElevation(x, z);
        const bool on_border = (ix == 0u || ix == sx - 1u || iz == 0u || iz == sz - 1u);
        const float pw = on_border ? 0.0f : sampleField2D(richards_pond_depth, x, z, 0.0f);
        // Smooth shoreline feathering eliminates jagged sawtooth puddle edges
        const float shore = fminf(fmaxf((pw - 1.5e-4f) / 1.2e-3f, 0.0f), 1.0f);
        const float wy = sy + pw - (1.0f - shore) * 0.0022f;

        RtVertex& wv = verts[idx];
        wv.px = x; wv.py = wy; wv.pz = z; wv.pad0 = 2.0f; // pad0=2 marks ray-traced puddle water surface!
        wv.nx = 0.0f; wv.ny = 1.0f; wv.nz = 0.0f; wv.pad1 = 0.0f;
        wv.attr0 = 1.0f;
        wv.attr1 = 0.0f;
        wv.attr2 = pw; // Water depth in meters for Beer-Lambert muddy absorption
        wv.attr3 = static_cast<float>(soil_type_id);
    }
}

Microsoft::WRL::ComPtr<ID3D12Resource> createDefaultBuffer(ID3D12Device5* dev,
                                                           size_t size_bytes,
                                                           D3D12_RESOURCE_FLAGS flags,
                                                           D3D12_RESOURCE_STATES init_state) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    hp.CreationNodeMask = 1;
    hp.VisibleNodeMask = 1;

    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = size_bytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;

    Microsoft::WRL::ComPtr<ID3D12Resource> res;
    throwIfHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, init_state, nullptr, IID_PPV_ARGS(&res)),
              "CreateCommittedResource (default)");
    return res;
}

Microsoft::WRL::ComPtr<ID3D12Resource> createUploadBuffer(ID3D12Device5* dev, size_t size_bytes) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_UPLOAD;
    hp.CreationNodeMask = 1;
    hp.VisibleNodeMask = 1;

    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = size_bytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = D3D12_RESOURCE_FLAG_NONE;

    Microsoft::WRL::ComPtr<ID3D12Resource> res;
    throwIfHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&res)),
              "CreateCommittedResource (upload)");
    return res;
}

} // namespace

// ---------------------------------------------------------------------------
// Host Implementation
// ---------------------------------------------------------------------------
ZeroCopyRtScene::ZeroCopyRtScene(const Dx12Context& dx12,
                                 uint32_t cuda_node_mask,
                                 uint32_t max_grass_cells,
                                 uint32_t max_root_nodes,
                                 uint32_t soil_grid_nx,
                                 uint32_t soil_grid_nz,
                                 uint32_t max_grass_blades)
    : max_grass_cells_(max_grass_cells),
      max_grass_blades_(max_grass_blades),
      max_root_nodes_(max_root_nodes),
      soil_nx_(soil_grid_nx),
      soil_nz_(soil_grid_nz) {
    grass_stats_.vertex_count   = max_grass_blades_ * kBladeVerts + kMaxClipRibbons * kClipVerts;
    grass_stats_.index_count    = max_grass_blades_ * kBladeIndices + kMaxClipRibbons * kClipIndices;
    grass_stats_.triangle_count = grass_stats_.index_count / 3;

    root_stats_.vertex_count   = max_root_nodes_ * kRootVertsPerNode;
    root_stats_.index_count    = max_root_nodes_ * kRootIdxPerNode;
    root_stats_.triangle_count = root_stats_.index_count / 3;

    soil_stats_.vertex_count   = soil_nx_ * soil_nz_ * 2 + (soil_nx_ * 2 + soil_nz_ * 2) * kCutawayNy + 4;
    soil_stats_.index_count    = ((soil_nx_ - 1) * (soil_nz_ - 1) * 2
                                + ((soil_nx_ - 1) * 2 + (soil_nz_ - 1) * 2) * (kCutawayNy - 1) + 1) * 6;
    soil_stats_.triangle_count = soil_stats_.index_count / 3;

    rain_stats_.vertex_count   = RainParticleSim::kMaxDrops * 4u + RainParticleSim::kMaxDewBeads * 6u;
    rain_stats_.index_count    = RainParticleSim::kMaxDrops * 6u + RainParticleSim::kMaxDewBeads * 24u;
    rain_stats_.triangle_count = rain_stats_.index_count / 3;

    auto makeShared = [&](size_t bytes, SharedDx12Buffer& dx_buf, CudaExternalBuffer& cu_buf) {
        dx_buf = dx12.createSharedBuffer(bytes, cuda_node_mask);
        cu_buf = CudaExternalBuffer(dx_buf.shared_handle, dx_buf.allocation_size, dx_buf.requested_size);
        dx_buf.shared_handle = nullptr;
    };

    makeShared(grass_stats_.vertex_count * sizeof(RtVertex), grass_vb_, cuda_grass_vb_);
    makeShared(grass_stats_.index_count * sizeof(uint32_t),  grass_ib_, cuda_grass_ib_);
    makeShared(root_stats_.vertex_count * sizeof(RtVertex),  root_vb_,  cuda_root_vb_);
    makeShared(root_stats_.index_count * sizeof(uint32_t),   root_ib_,  cuda_root_ib_);
    makeShared(soil_stats_.vertex_count * sizeof(RtVertex),  soil_vb_,  cuda_soil_vb_);
    makeShared(soil_stats_.index_count * sizeof(uint32_t),   soil_ib_,  cuda_soil_ib_);
    makeShared(rain_stats_.vertex_count * sizeof(RtVertex),  rain_vb_,  cuda_rain_vb_);
    makeShared(rain_stats_.index_count * sizeof(uint32_t),   rain_ib_,  cuda_rain_ib_);

    shared_fence_ = dx12.createSharedFence(0);
    cuda_fence_ = CudaExternalFence(shared_fence_.shared_handle);
    shared_fence_.shared_handle = nullptr;

    CudaStream init_stream;
    initStaticIndexBuffers(init_stream.get());
    init_stream.synchronize();

    allocateAccelerationStructures(dx12);
}

ZeroCopyRtScene::~ZeroCopyRtScene() = default;

void ZeroCopyRtScene::initStaticIndexBuffers(cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;

    const uint32_t grass_items = max_grass_blades_ * (kBladeRings - 1) * (kBladeCols - 1)
                               + kMaxClipRibbons * (kClipRings - 1) * (kClipCols - 1);
    initGrassStripAndLitterIndicesKernel<<<(grass_items + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<uint32_t*>(cuda_grass_ib_.devicePtr()), max_grass_blades_);
    initRootIndicesKernel<<<(max_root_nodes_ + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<uint32_t*>(cuda_root_ib_.devicePtr()), max_root_nodes_);

    const uint32_t soil_quads = soil_stats_.index_count / 6u;
    initSoilIndicesKernel<<<(soil_quads + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<uint32_t*>(cuda_soil_ib_.devicePtr()), soil_nx_, soil_nz_);
    GRASS_CUDA_CHECK(cudaGetLastError());

    // Static quad indices for 3D raindrop streaks + octahedron indices for 3D physical dew beads
    std::vector<uint32_t> rain_ib(rain_stats_.index_count);
    for (uint32_t i = 0; i < RainParticleSim::kMaxDrops; ++i) {
        const uint32_t vb = i * 4u, ib = i * 6u;
        rain_ib[ib + 0] = vb + 0; rain_ib[ib + 1] = vb + 1; rain_ib[ib + 2] = vb + 2;
        rain_ib[ib + 3] = vb + 0; rain_ib[ib + 4] = vb + 2; rain_ib[ib + 5] = vb + 3;
    }
    const uint32_t dew_vb_base = RainParticleSim::kMaxDrops * 4u;
    const uint32_t dew_ib_base = RainParticleSim::kMaxDrops * 6u;
    const uint32_t oct_tris[24] = {
        2, 0, 4,  2, 4, 1,  2, 1, 5,  2, 5, 0,
        3, 4, 0,  3, 1, 4,  3, 5, 1,  3, 0, 5
    };
    for (uint32_t i = 0; i < RainParticleSim::kMaxDewBeads; ++i) {
        const uint32_t vb = dew_vb_base + i * 6u;
        const uint32_t ib = dew_ib_base + i * 24u;
        for (uint32_t k = 0; k < 24u; ++k) rain_ib[ib + k] = vb + oct_tris[k];
    }
    GRASS_CUDA_CHECK(cudaMemcpyAsync(cuda_rain_ib_.devicePtr(), rain_ib.data(),
                                     rain_ib.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    std::vector<RtVertex> rain_vb_init(rain_stats_.vertex_count);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (auto& v : rain_vb_init) { v.px = qnan; v.py = qnan; v.pz = qnan; }
    GRASS_CUDA_CHECK(cudaMemcpyAsync(cuda_rain_vb_.devicePtr(), rain_vb_init.data(),
                                     rain_vb_init.size() * sizeof(RtVertex), cudaMemcpyHostToDevice, stream));
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void ZeroCopyRtScene::createBlasForMesh(const Dx12Context& dx12,
                                        ID3D12Resource* vb, uint32_t vcount,
                                        ID3D12Resource* ib, uint32_t icount,
                                        BlasResources& out_blas) {
    out_blas.geom_desc = {};
    out_blas.geom_desc.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
    out_blas.geom_desc.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
    out_blas.geom_desc.Triangles.VertexBuffer.StartAddress = vb->GetGPUVirtualAddress();
    out_blas.geom_desc.Triangles.VertexBuffer.StrideInBytes = sizeof(RtVertex);
    out_blas.geom_desc.Triangles.VertexCount = vcount;
    out_blas.geom_desc.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
    out_blas.geom_desc.Triangles.IndexBuffer = ib->GetGPUVirtualAddress();
    out_blas.geom_desc.Triangles.IndexCount = icount;
    out_blas.geom_desc.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;

    out_blas.inputs = {};
    out_blas.inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    out_blas.inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
                          | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    out_blas.inputs.NumDescs = 1;
    out_blas.inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    out_blas.inputs.pGeometryDescs = &out_blas.geom_desc;

    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
    dx12.device()->GetRaytracingAccelerationStructurePrebuildInfo(&out_blas.inputs, &info);

    const size_t scratch_bytes = std::max(info.ScratchDataSizeInBytes, info.UpdateScratchDataSizeInBytes);
    out_blas.result = createDefaultBuffer(
        dx12.device(), info.ResultDataMaxSizeInBytes,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
    out_blas.scratch = createDefaultBuffer(
        dx12.device(), std::max<size_t>(scratch_bytes, 256),
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COMMON);
}

void ZeroCopyRtScene::allocateAccelerationStructures(const Dx12Context& dx12) {
    createBlasForMesh(dx12, grass_vb_.resource.Get(), grass_stats_.vertex_count,
                      grass_ib_.resource.Get(), grass_stats_.index_count, grass_blas_);
    createBlasForMesh(dx12, root_vb_.resource.Get(), root_stats_.vertex_count,
                      root_ib_.resource.Get(), root_stats_.index_count, root_blas_);
    createBlasForMesh(dx12, soil_vb_.resource.Get(), soil_stats_.vertex_count,
                      soil_ib_.resource.Get(), soil_stats_.index_count, soil_blas_);
    createBlasForMesh(dx12, rain_vb_.resource.Get(), rain_stats_.vertex_count,
                      rain_ib_.resource.Get(), rain_stats_.index_count, rain_blas_);

    // Phase 14: Pre-allocate TLAS for 0=Soil, 1=Hero Grass, 2=Roots, 3=Raindrops (+ optional meadow tiles)
    constexpr uint32_t kMaxTlasInstances = 52;
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS tlas_inputs{};
    tlas_inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    tlas_inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
    tlas_inputs.NumDescs = kMaxTlasInstances;
    tlas_inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;

    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tlas_info{};
    dx12.device()->GetRaytracingAccelerationStructurePrebuildInfo(&tlas_inputs, &tlas_info);

    tlas_res_ = createDefaultBuffer(
        dx12.device(), tlas_info.ResultDataMaxSizeInBytes,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
    tlas_scratch_ = createDefaultBuffer(
        dx12.device(), std::max<size_t>(tlas_info.ScratchDataSizeInBytes, 256),
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COMMON);

    instance_descs_ = createUploadBuffer(dx12.device(), kMaxTlasInstances * sizeof(D3D12_RAYTRACING_INSTANCE_DESC));
    setMeadowTiling(false, 0.20f);
}

void ZeroCopyRtScene::setMeadowTiling(bool enabled, float tile_size_m) {
    constexpr uint32_t kMaxTlasInstances = 52;
    D3D12_RAYTRACING_INSTANCE_DESC* descs = nullptr;
    throwIfHr(instance_descs_->Map(0, nullptr, reinterpret_cast<void**>(&descs)), "Map instance_descs");
    std::memset(descs, 0, kMaxTlasInstances * sizeof(D3D12_RAYTRACING_INSTANCE_DESC));

    const D3D12_GPU_VIRTUAL_ADDRESS blas_addrs[4] = {
        soil_blas_.result->GetGPUVirtualAddress(),
        grass_blas_.result->GetGPUVirtualAddress(),
        root_blas_.result->GetGPUVirtualAddress(),
        rain_blas_.result->GetGPUVirtualAddress()
    };

    for (uint32_t i = 0; i < 4; ++i) {
        descs[i].Transform[0][0] = 1.0f;
        descs[i].Transform[1][1] = 1.0f;
        descs[i].Transform[2][2] = 1.0f;
        descs[i].InstanceID = i;
        // Bit 0 (0x01): primary & shadow rays; Bit 1 (0x02): raindrops; Bit 2 (0x04): roots behind cutaway glass
        descs[i].InstanceMask = (i == 3u) ? 0x02u : ((i == 2u) ? 0x05u : 0x01u);
        descs[i].AccelerationStructure = blas_addrs[i];
    }

    if (enabled) {
        uint32_t idx = 4;
        const float half = tile_size_m * 0.5f;
        for (int gz = -3; gz <= 3; ++gz) {
            for (int gx = -3; gx <= 3; ++gx) {
                if (gx == 0 && gz == 0) continue; // Center tile is the live hero grass!
                if (idx >= kMaxTlasInstances) break;
                // Rotate surrounding tiles by 0/90/180/270 deg around tile center to break repetition
                const int rot = ((gx * 73 + gz * 37) & 3);
                const float cs[4] = {1.0f, 0.0f, -1.0f, 0.0f};
                const float sn[4] = {0.0f, 1.0f, 0.0f, -1.0f};
                const float c = cs[rot], s = sn[rot];
                const float cx = static_cast<float>(gx) * tile_size_m + half;
                const float cz = static_cast<float>(gz) * tile_size_m + half;
                descs[idx].Transform[0][0] =  c;
                descs[idx].Transform[0][2] =  s;
                descs[idx].Transform[0][3] = cx - c * half - s * half;
                descs[idx].Transform[1][1] = 1.0f;
                descs[idx].Transform[2][0] = -s;
                descs[idx].Transform[2][2] =  c;
                descs[idx].Transform[2][3] = cz + s * half - c * half;
                descs[idx].InstanceID = 1; // Shade identically as grass!
                descs[idx].InstanceMask = 0xFF;
                descs[idx].AccelerationStructure = blas_addrs[1];
                ++idx;
            }
        }
        active_tlas_instances_ = idx;
    } else {
        active_tlas_instances_ = 4;
    }
    instance_descs_->Unmap(0, nullptr);
}

void ZeroCopyRtScene::updateGrassMeshCuda(const CellularGrassSim& grass, float max_z_m, cudaStream_t stream) {
    constexpr uint32_t kBladeThreads = 128;
    const uint32_t blade_blocks = (max_grass_blades_ + kBladeThreads - 1) / kBladeThreads;
    updateGrassBladeStripsKernel<<<blade_blocks, kBladeThreads, 0, stream>>>(
        static_cast<RtVertex*>(cuda_grass_vb_.devicePtr()),
        max_grass_blades_,
        grass.totalBladeCapacity(),
        grass.config().cross_sec_cells,
        grass.config().max_cells,
        grass.bladeActiveDevicePtr(),
        grass.bladeBaseCellDevicePtr(),
        grass.bladeOriginXDevicePtr(),
        grass.bladeOriginYDevicePtr(),
        grass.bladeOriginZDevicePtr(),
        grass.bladeMetaYawDevicePtr(),
        grass.bladeGeneHueDevicePtr(),
        grass.bladeHealthDevicePtr(),
        grass.bladeSheathFracDevicePtr(),
        grass.bladeReproStageDevicePtr(),
        grass.bladeDewMmDevicePtr(),
        grass.bladeFrostMmDevicePtr(),
        grass.bladePStatusDevicePtr(),
        grass.bladeKStatusDevicePtr(),
        grass.activeDevicePtr(),
        grass.lifecycleDevicePtr(),
        grass.bladeIdDevicePtr(),
        grass.posXDevicePtr(),
        grass.posYDevicePtr(),
        grass.posZDevicePtr(),
        grass.turgorDevicePtr(),
        grass.chlorophyllDevicePtr(),
        grass.embolismDevicePtr(),
        grass.decayProgressDevicePtr(),
        grass.radRestDevicePtr(),
        grass.twistAngleDevicePtr(),
        grass.nbUpDevicePtr(),
        max_z_m);

    const uint32_t clip_blocks = (kMaxClipRibbons + kBladeThreads - 1) / kBladeThreads;
    updateClippedRibbonsKernel<<<clip_blocks, kBladeThreads, 0, stream>>>(
        static_cast<RtVertex*>(cuda_grass_vb_.devicePtr()),
        max_grass_blades_ * kBladeVerts,
        kMaxClipRibbons,
        grass.config().max_cells,
        grass.clipHeadCellDevicePtr(),
        grass.activeDevicePtr(),
        grass.lifecycleDevicePtr(),
        grass.bladeIdDevicePtr(),
        grass.posXDevicePtr(),
        grass.posYDevicePtr(),
        grass.posZDevicePtr(),
        grass.chlorophyllDevicePtr(),
        grass.decayProgressDevicePtr(),
        grass.bladeYawDevicePtr(),
        grass.radRestDevicePtr(),
        grass.nbUpDevicePtr(),
        max_z_m);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void ZeroCopyRtScene::updateRootMeshCuda(const RootSystemSim& roots, float max_z_m, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    const uint32_t blocks = (max_root_nodes_ + kThreads - 1) / kThreads;
    updateRootMeshKernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<RtVertex*>(cuda_root_vb_.devicePtr()),
        roots.activeDevicePtr(),
        roots.parentDevicePtr(),
        roots.posXDevicePtr(),
        roots.posYDevicePtr(),
        roots.posZDevicePtr(),
        roots.radiusDevicePtr(),
        max_root_nodes_,
        max_z_m);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void ZeroCopyRtScene::updateSoilMeshCuda(const RichardsSolver3D& richards,
                                         float cutaway_z_fraction,
                                         cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    const uint32_t total = soil_stats_.vertex_count;
    const uint32_t blocks = (total + kThreads - 1) / kThreads;
    const auto& rcfg = richards.config();
    const float width_m = static_cast<float>(rcfg.nx) * rcfg.dx;
    const float depth_m = static_cast<float>(rcfg.ny) * rcfg.dy;
    const float length_m = static_cast<float>(rcfg.nz) * rcfg.dz;
    updateSoilMeshKernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<RtVertex*>(cuda_soil_vb_.devicePtr()),
        richards.thetaDevicePtr(),
        richards.humusDevicePtr(),
        richards.surfaceHeightDevicePtr(),
        richards.pondDepthDevicePtr(),
        soil_nx_, soil_nz_,
        width_m, depth_m, length_m,
        rcfg.nx, rcfg.ny, rcfg.nz,
        richards.params().theta_r, richards.params().theta_s,
        richards.params().soil_type_id,
        cutaway_z_fraction);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void ZeroCopyRtScene::updateRainMeshCuda(const RainParticleSim& rain, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    const uint32_t blocks = (RainParticleSim::kMaxDrops + kThreads - 1) / kThreads;
    updateRainMeshKernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<RtVertex*>(cuda_rain_vb_.devicePtr()),
        RainParticleSim::kMaxDrops,
        rain.activeDevicePtr(),
        rain.posXDevicePtr(), rain.posYDevicePtr(), rain.posZDevicePtr(),
        rain.velXDevicePtr(), rain.velYDevicePtr(), rain.velZDevicePtr(),
        rain.radiusDevicePtr());
    const uint32_t dew_blocks = (RainParticleSim::kMaxDewBeads + kThreads - 1) / kThreads;
    updateDewBeadsMeshKernel<<<dew_blocks, kThreads, 0, stream>>>(
        static_cast<RtVertex*>(cuda_rain_vb_.devicePtr()) + RainParticleSim::kMaxDrops * 4u,
        RainParticleSim::kMaxDewBeads,
        rain.dewStateDevicePtr(),
        rain.dewPosXDevicePtr(), rain.dewPosYDevicePtr(), rain.dewPosZDevicePtr(),
        rain.dewRadiusDevicePtr());
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void ZeroCopyRtScene::syncAndUpdateAccelerationStructures(const Dx12Context& dx12,
                                                          ID3D12GraphicsCommandList4* cmd_list,
                                                          cudaStream_t stream,
                                                          bool force_full_rebuild) {
    // 1. Signal shared fence from CUDA stream, wait on DX12 command queue (zero CPU stall!)
    ++fence_val_;
    cuda_fence_.signalAsync(fence_val_, stream);
    throwIfHr(dx12.commandQueue()->Wait(shared_fence_.fence.Get(), fence_val_), "CommandQueue::Wait");

    const bool do_refit = blas_initialized_ && !force_full_rebuild;

    auto recordBlas = [&](BlasResources& blas) {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC desc{};
        desc.Inputs = blas.inputs;
        if (do_refit) {
            desc.Inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
            desc.SourceAccelerationStructureData = blas.result->GetGPUVirtualAddress();
        }
        desc.DestAccelerationStructureData = blas.result->GetGPUVirtualAddress();
        desc.ScratchAccelerationStructureData = blas.scratch->GetGPUVirtualAddress();
        cmd_list->BuildRaytracingAccelerationStructure(&desc, 0, nullptr);
    };

    recordBlas(soil_blas_);
    recordBlas(grass_blas_);
    recordBlas(root_blas_);
    recordBlas(rain_blas_);

    // UAV barrier after all 4 BLAS builds/refits before building TLAS
    D3D12_RESOURCE_BARRIER uav_barriers[4]{};
    uav_barriers[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav_barriers[0].UAV.pResource = soil_blas_.result.Get();
    uav_barriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav_barriers[1].UAV.pResource = grass_blas_.result.Get();
    uav_barriers[2].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav_barriers[2].UAV.pResource = root_blas_.result.Get();
    uav_barriers[3].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav_barriers[3].UAV.pResource = rain_blas_.result.Get();
    cmd_list->ResourceBarrier(4, uav_barriers);

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC tlas_desc{};
    tlas_desc.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    tlas_desc.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
    tlas_desc.Inputs.NumDescs = active_tlas_instances_;
    tlas_desc.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    tlas_desc.Inputs.InstanceDescs = instance_descs_->GetGPUVirtualAddress();
    tlas_desc.DestAccelerationStructureData = tlas_res_->GetGPUVirtualAddress();
    tlas_desc.ScratchAccelerationStructureData = tlas_scratch_->GetGPUVirtualAddress();
    cmd_list->BuildRaytracingAccelerationStructure(&tlas_desc, 0, nullptr);

    D3D12_RESOURCE_BARRIER tlas_uav{};
    tlas_uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    tlas_uav.UAV.pResource = tlas_res_.Get();
    cmd_list->ResourceBarrier(1, &tlas_uav);

    blas_initialized_ = true;
}

void ZeroCopyRtScene::waitForDx12OnCuda(const Dx12Context& dx12, cudaStream_t stream) {
    ++fence_val_;
    throwIfHr(dx12.commandQueue()->Signal(shared_fence_.fence.Get(), fence_val_), "CommandQueue::Signal");
    cuda_fence_.waitAsync(fence_val_, stream);
}

} // namespace grass
