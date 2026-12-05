#include "soil/rain_particles.h"
#include <algorithm>
#include <cmath>

namespace grass {
namespace {

__device__ __forceinline__ float hash01(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return static_cast<float>(x & 0xFFFFu) / 65535.0f;
}

__global__ void __launch_bounds__(256)
initRainDropsKernel(uint32_t count,
                    float center_x, float center_z, float span_m, float soil_top_y,
                    float* __restrict__ px, float* __restrict__ py, float* __restrict__ pz,
                    float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
                    float* __restrict__ rad, uint8_t* __restrict__ active) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    const float h1 = hash01(i * 747796405u + 17u);
    const float h2 = hash01(i * 2891336453u + 53u);
    const float h3 = hash01(i * 1597334677u + 97u);
    const float h4 = hash01(i * 2246822519u + 131u);

    const float half = span_m * 0.5f;
    px[i] = center_x + (h1 * 2.0f - 1.0f) * half;
    py[i] = soil_top_y + 0.02f + h2 * 1.65f;
    pz[i] = center_z + (h3 * 2.0f - 1.0f) * half;

    // Marshall-Palmer drop radius 0.45..1.65 mm; Gunn-Kinzer terminal velocity ~4.5..8.5 m/s
    const float r_m = (0.45f + h4 * 1.20f) * 1e-3f;
    const float vt = 4.2f + 3.8f * h4;
    rad[i] = r_m;
    vx[i] = 0.0f;
    vy[i] = -vt;
    vz[i] = 0.0f;
    active[i] = 0;
}

__global__ void __launch_bounds__(256)
stepRainDropsKernel(uint32_t max_drops, uint32_t target_active,
                    float dt, float wind_x, float wind_z,
                    float center_x, float center_z, float span_m, float soil_top_y,
                    const float* __restrict__ surface_y,
                    uint32_t r_nx, uint32_t r_nz, float plot_w, float plot_l,
                    float* __restrict__ px, float* __restrict__ py, float* __restrict__ pz,
                    float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
                    const float* __restrict__ rad, uint8_t* __restrict__ active,
                    uint32_t* __restrict__ hit_count) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= max_drops) return;

    if (i >= target_active) {
        active[i] = 0;
        return;
    }
    active[i] = 1;

    const float half = span_m * 0.5f;
    // Gunn-Kinzer terminal velocity coupled with aerodynamic wind drag
    const float r_mm = rad[i] * 1000.0f;
    const float vt = fminf(9.0f, 3.6f + 2.8f * r_mm);
    const float target_vx = wind_x * 1.15f;
    const float target_vz = wind_z * 1.15f;

    float cvx = vx[i] + (target_vx - vx[i]) * fminf(1.0f, dt * 6.0f);
    float cvy = vy[i] + (-vt - vy[i]) * fminf(1.0f, dt * 8.0f);
    float cvz = vz[i] + (target_vz - vz[i]) * fminf(1.0f, dt * 6.0f);

    float nx = px[i] + cvx * dt;
    float ny = py[i] + cvy * dt;
    float nz = pz[i] + cvz * dt;

    // Wrap horizontally around the active view/plot span so wind-drifted rain stays continuous
    if (nx < center_x - half) nx += span_m;
    if (nx > center_x + half) nx -= span_m;
    if (nz < center_z - half) nz += span_m;
    if (nz > center_z + half) nz -= span_m;

    // Sample live Richards soil surface height if inside plot footprint
    float ground_y = soil_top_y;
    if (surface_y && nx >= 0.0f && nx <= plot_w && nz >= 0.0f && nz <= plot_l) {
        const int rx = min(max(static_cast<int>((nx / plot_w) * static_cast<float>(r_nx - 1)), 0), static_cast<int>(r_nx) - 1);
        const int rz = min(max(static_cast<int>((nz / plot_l) * static_cast<float>(r_nz - 1)), 0), static_cast<int>(r_nz) - 1);
        ground_y = surface_y[static_cast<size_t>(rz) * r_nx + rx];
    }

    if (ny <= ground_y) {
        atomicAdd(hit_count, 1u);
        const uint32_t s = i * 747796405u + static_cast<uint32_t>(fabsf(nx + nz) * 10000.0f);
        nx = center_x + (hash01(s + 11u) * 2.0f - 1.0f) * half;
        nz = center_z + (hash01(s + 29u) * 2.0f - 1.0f) * half;
        ny = soil_top_y + 1.45f + hash01(s + 47u) * 0.45f;
        cvx = target_vx;
        cvy = -vt;
        cvz = target_vz;
    }

    px[i] = nx; py[i] = ny; pz[i] = nz;
    vx[i] = cvx; vy[i] = cvy; vz[i] = cvz;
}

__global__ void __launch_bounds__(256)
stepDewBeadsKernel(uint32_t max_beads,
                   float dt,
                   uint32_t total_blades,
                   uint32_t cols,
                   uint32_t max_cells,
                   const uint8_t* __restrict__ blade_active,
                   const int32_t* __restrict__ blade_base_cell,
                   const float* __restrict__ blade_dew_mm,
                   const uint8_t* __restrict__ cell_active,
                   const int32_t* __restrict__ nb_up,
                   const int32_t* __restrict__ nb_down,
                   const float* __restrict__ cell_px,
                   const float* __restrict__ cell_py,
                   const float* __restrict__ cell_pz,
                   const float* __restrict__ surface_y,
                   uint32_t r_nx, uint32_t r_nz, float plot_w, float plot_l,
                   uint8_t* __restrict__ dew_state,
                   uint32_t* __restrict__ dew_blade,
                   int32_t* __restrict__ dew_cell,
                   float* __restrict__ dew_s,
                   float* __restrict__ dew_rad,
                   float* __restrict__ dew_px,
                   float* __restrict__ dew_py,
                   float* __restrict__ dew_pz,
                   float* __restrict__ dew_vy,
                   uint32_t* __restrict__ dew_stats) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= max_beads || total_blades == 0u || cols == 0u) return;

    uint8_t st = dew_state[i];

    // 1. Detached falling bead: free-fall under gravity until hitting live soil surface
    if (st == 2u) {
        float vy = dew_vy[i] - 9.80665f * dt;
        float ny = dew_py[i] + vy * dt;
        const float x = dew_px[i];
        const float z = dew_pz[i];
        float ground_y = 0.0f;
        if (surface_y && x >= 0.0f && x <= plot_w && z >= 0.0f && z <= plot_l) {
            const int rx = min(max(static_cast<int>((x / plot_w) * static_cast<float>(r_nx - 1)), 0), static_cast<int>(r_nx) - 1);
            const int rz = min(max(static_cast<int>((z / plot_l) * static_cast<float>(r_nz - 1)), 0), static_cast<int>(r_nz) - 1);
            ground_y = surface_y[static_cast<size_t>(rz) * r_nx + rx];
        }
        if (ny <= ground_y) {
            dew_state[i] = 0u;
            atomicAdd(&dew_stats[2], 1u); // drip_events
            return;
        }
        dew_py[i] = ny;
        dew_vy[i] = vy;
        atomicAdd(&dew_stats[0], 1u);
        return;
    }

    // 2. Spawn/assign bead onto a living blade only when real condensation/interception has formed (blade_dew_mm >= 0.045 mm)
    if (st == 0u) {
        const uint32_t b = (i * 2654435761u) % total_blades;
        if (!blade_active[b] || blade_dew_mm[b] < 0.045f) return;
        const uint32_t mid_c = (i % 3u == 0u) ? 0u : ((i % 3u == 1u) ? (cols - 1u) : (cols / 2u));
        int32_t cur = blade_base_cell[b * cols + mid_c];
        if (cur < 0 || static_cast<uint32_t>(cur) >= max_cells || !cell_active[cur]) return;
        // Walk up a deterministic number of rows (3..16) to place bead on upper/mid lamina
        const uint32_t target_row = 3u + (static_cast<uint32_t>(hash01(i * 747796405u + 19u) * 14.0f));
        for (uint32_t r = 0; r < target_row; ++r) {
            const int32_t nxt = nb_up[cur];
            if (nxt < 0 || static_cast<uint32_t>(nxt) >= max_cells || !cell_active[nxt]) break;
            cur = nxt;
        }
        dew_state[i] = 1u;
        dew_blade[i] = b;
        dew_cell[i]  = cur;
        dew_s[i]     = 0.5f;
        dew_rad[i]   = 0.26e-3f; // Start as tiny pinned micro-droplet, grows slowly via condensation
        dew_px[i]    = cell_px[cur];
        dew_py[i]    = cell_py[cur];
        dew_pz[i]    = cell_pz[cur];
        dew_vy[i]    = 0.0f;
        atomicAdd(&dew_stats[0], 1u);
        return;
    }

    // 3. Pinned / Sliding bead on a living blade
    const uint32_t b = dew_blade[i];
    int32_t cid = dew_cell[i];
    if (b >= total_blades || !blade_active[b] || blade_dew_mm[b] < 0.01f ||
        cid < 0 || static_cast<uint32_t>(cid) >= max_cells || !cell_active[cid]) {
        dew_state[i] = 0u;
        return;
    }

    // Bead radius tracks real blade_dew_mm (driven by T_leaf vs T_dewpoint, RH/VPD, sun, wind, & sim time)
    // Most beads stay pinned; only heavy dew (> 0.20 mm) grows past Furmidge detachment radius (~0.98 mm)
    const float target_r = fminf(1.06e-3f, (0.24f + 3.8f * blade_dew_mm[b]) * 1e-3f);
    float r = dew_rad[i] + (target_r - dew_rad[i]) * fminf(1.0f, dt * 0.25f);
    dew_rad[i] = r;

    // Determine downhill neighbor along the blade (either nb_up if tip droops, or nb_down if upright)
    const int32_t up = nb_up[cid];
    const int32_t dn = nb_down[cid];
    int32_t next_c = -1;
    float tx = 0.0f, ty = -1.0f, tz = 0.0f, seg_len = 0.002f;

    auto tryDir = [&](int32_t nb) {
        if (nb >= 0 && static_cast<uint32_t>(nb) < max_cells && cell_active[nb]) {
            const float dx = cell_px[nb] - cell_px[cid];
            const float dy = cell_py[nb] - cell_py[cid];
            const float dz = cell_pz[nb] - cell_pz[cid];
            const float d = sqrtf(dx * dx + dy * dy + dz * dz + 1e-10f);
            if (dy < -1e-5f) {
                next_c = nb;
                tx = dx / d; ty = dy / d; tz = dz / d;
                seg_len = d;
                return true;
            }
        }
        return false;
    };
    if (!tryDir(up)) {
        tryDir(dn);
    }

    // Furmidge surface-tension pinning vs. gravity along blade tangent:
    // F_grav = m * g * |ty|, F_pin = 2 * pi * r * gamma * k_hyst
    constexpr float kRhoW  = 998.2f;
    constexpr float kGamma = 0.0728f;
    const float vol = 4.18879f * r * r * r;
    const float f_grav = kRhoW * vol * 9.80665f * fabsf(ty);
    const float f_pin  = 6.2831853f * r * kGamma * 0.0095f; // Critical detachment radius ~0.98 mm on vertical blade

    float s = dew_s[i];
    if (f_grav > f_pin && next_c >= 0) {
        // Gentle viscous-damped sliding along the waxy cuticle
        const float v_slide = fminf(0.045f, (f_grav - f_pin) / (18.849556f * 1.002e-3f * r) * 0.025f);
        s += (v_slide * dt) / fmaxf(seg_len, 1e-4f);
        atomicAdd(&dew_stats[1], 1u); // slide_events
        if (s >= 1.0f) {
            cid = next_c;
            s -= 1.0f;
            dew_cell[i] = cid;
            // If bead slid down to the soil crown (nb_down < 0), it soaks into the dirt and despawns cleanly!
            const int32_t nxt_dn = nb_down[cid];
            if (nxt_dn < 0) {
                dew_state[i] = 0u;
                atomicAdd(&dew_stats[2], 1u); // absorbed into topsoil
                return;
            }
            // If bead slid to a drooping tip with no further downhill cell, detach and drip!
            const int32_t nxt_up = nb_up[cid];
            if (nxt_up < 0 && ty < -0.25f) {
                dew_state[i] = 2u;
                dew_vy[i] = -0.15f;
                dew_px[i] = cell_px[cid];
                dew_py[i] = cell_py[cid] - r;
                dew_pz[i] = cell_pz[cid];
                atomicAdd(&dew_stats[0], 1u);
                return;
            }
        }
        dew_s[i] = fminf(fmaxf(s, 0.0f), 1.0f);
    }

    // Position bead slightly proud of the blade surface; if it touches the soil surface, soak into dirt & despawn!
    float bx = cell_px[cid], by = cell_py[cid], bz = cell_pz[cid];
    if (next_c >= 0) {
        bx += (cell_px[next_c] - bx) * dew_s[i];
        by += (cell_py[next_c] - by) * dew_s[i];
        bz += (cell_pz[next_c] - bz) * dew_s[i];
    }
    if (surface_y && bx >= 0.0f && bx <= plot_w && bz >= 0.0f && bz <= plot_l) {
        const int rx = min(max(static_cast<int>((bx / plot_w) * static_cast<float>(r_nx - 1)), 0), static_cast<int>(r_nx) - 1);
        const int rz = min(max(static_cast<int>((bz / plot_l) * static_cast<float>(r_nz - 1)), 0), static_cast<int>(r_nz) - 1);
        if (by <= surface_y[static_cast<size_t>(rz) * r_nx + rx] + 0.0025f) {
            dew_state[i] = 0u;
            atomicAdd(&dew_stats[2], 1u);
            return;
        }
    }
    dew_px[i] = bx;
    dew_py[i] = by + r * 0.35f;
    dew_pz[i] = bz;
    atomicAdd(&dew_stats[0], 1u);
}

} // namespace

RainParticleSim::RainParticleSim() {
    d_px_.allocate(kMaxDrops);
    d_py_.allocate(kMaxDrops);
    d_pz_.allocate(kMaxDrops);
    d_vx_.allocate(kMaxDrops);
    d_vy_.allocate(kMaxDrops);
    d_vz_.allocate(kMaxDrops);
    d_rad_.allocate(kMaxDrops);
    d_active_.allocate(kMaxDrops);
    d_hit_count_.allocate(1);

    d_dew_state_.allocate(kMaxDewBeads);
    d_dew_blade_.allocate(kMaxDewBeads);
    d_dew_cell_.allocate(kMaxDewBeads);
    d_dew_s_.allocate(kMaxDewBeads);
    d_dew_rad_.allocate(kMaxDewBeads);
    d_dew_px_.allocate(kMaxDewBeads);
    d_dew_py_.allocate(kMaxDewBeads);
    d_dew_pz_.allocate(kMaxDewBeads);
    d_dew_vy_.allocate(kMaxDewBeads);
    d_dew_stats_.allocate(3);
}

void RainParticleSim::initialize(float center_x, float center_z, float span_m, float soil_top_y, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256;
    initRainDropsKernel<<<(kMaxDrops + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        kMaxDrops, center_x, center_z, span_m, soil_top_y,
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_vx_.data(), d_vy_.data(), d_vz_.data(),
        d_rad_.data(), d_active_.data());
    GRASS_CUDA_CHECK(cudaGetLastError());
    d_hit_count_.zeroAsync(stream);
    d_dew_state_.zeroAsync(stream);
    d_dew_stats_.zeroAsync(stream);
}

void RainParticleSim::step(float real_dt,
                           float rainfall_mm_hr,
                           float wind_x,
                           float wind_z,
                           float center_x,
                           float center_z,
                           float span_m,
                           float soil_top_y,
                           const RichardsSolver3D& richards,
                           cudaStream_t stream) {
    if (rainfall_mm_hr <= 0.1f) {
        if (active_drops_ > 0) {
            d_active_.zeroAsync(stream);
            active_drops_ = 0;
        }
        return;
    }

    const float rain_frac = std::min(1.0f, std::max(0.0f, rainfall_mm_hr / 40.0f));
    active_drops_ = std::max(64u, static_cast<uint32_t>(rain_frac * kMaxDrops));

    const auto& rcfg = richards.config();
    const float plot_w = rcfg.dx * static_cast<float>(rcfg.nx);
    const float plot_l = rcfg.dz * static_cast<float>(rcfg.nz);

    constexpr uint32_t kThreads = 256;
    stepRainDropsKernel<<<(kMaxDrops + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        kMaxDrops, active_drops_, real_dt, wind_x, wind_z,
        center_x, center_z, span_m, soil_top_y,
        richards.surfaceHeightDevicePtr(), rcfg.nx, rcfg.nz, plot_w, plot_l,
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_vx_.data(), d_vy_.data(), d_vz_.data(),
        d_rad_.data(), d_active_.data(), d_hit_count_.data());
    GRASS_CUDA_CHECK(cudaGetLastError());
}

uint32_t RainParticleSim::queryHitCount(cudaStream_t stream) const {
    uint32_t c = 0;
    d_hit_count_.downloadAsync(&c, 1, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
    return c;
}

void RainParticleSim::stepDewBeads(float real_dt,
                                   uint32_t total_blades,
                                   uint32_t cols,
                                   uint32_t max_cells,
                                   const uint8_t* blade_active,
                                   const int32_t* blade_base_cell,
                                   const float* blade_dew_mm,
                                   const uint8_t* cell_active,
                                   const int32_t* nb_up,
                                   const int32_t* nb_down,
                                   const float* cell_px,
                                   const float* cell_py,
                                   const float* cell_pz,
                                   const RichardsSolver3D& richards,
                                   cudaStream_t stream) {
    if (!blade_active || !blade_dew_mm || total_blades == 0u) return;
    // Reset active count [0] each step while preserving cumulative slide [1] and drip [2] counters
    uint32_t zero_u = 0u;
    GRASS_CUDA_CHECK(cudaMemcpyAsync(d_dew_stats_.data(), &zero_u, sizeof(uint32_t), cudaMemcpyHostToDevice, stream));

    const auto& rcfg = richards.config();
    const float plot_w = rcfg.dx * static_cast<float>(rcfg.nx);
    const float plot_l = rcfg.dz * static_cast<float>(rcfg.nz);

    constexpr uint32_t kThreads = 256;
    stepDewBeadsKernel<<<(kMaxDewBeads + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        kMaxDewBeads, real_dt, total_blades, cols, max_cells,
        blade_active, blade_base_cell, blade_dew_mm,
        cell_active, nb_up, nb_down, cell_px, cell_py, cell_pz,
        richards.surfaceHeightDevicePtr(), rcfg.nx, rcfg.nz, plot_w, plot_l,
        d_dew_state_.data(), d_dew_blade_.data(), d_dew_cell_.data(),
        d_dew_s_.data(), d_dew_rad_.data(),
        d_dew_px_.data(), d_dew_py_.data(), d_dew_pz_.data(), d_dew_vy_.data(),
        d_dew_stats_.data());
    GRASS_CUDA_CHECK(cudaGetLastError());
}

RainParticleSim::DewBeadStats RainParticleSim::queryDewBeadStats(cudaStream_t stream) const {
    uint32_t raw[3] = {0, 0, 0};
    d_dew_stats_.downloadAsync(raw, 3, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
    return DewBeadStats{raw[0], raw[1], raw[2]};
}

} // namespace grass
