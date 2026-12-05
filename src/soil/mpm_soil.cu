#include "soil/mpm_soil.h"

#include <cmath>
#include <stdexcept>

namespace grass {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Mat3 {
    float m[9]; // row-major: m[r*3 + c]
};

__device__ __forceinline__ Mat3 mat3Identity() {
    return {{1.0f, 0.0f, 0.0f,
             0.0f, 1.0f, 0.0f,
             0.0f, 0.0f, 1.0f}};
}

__device__ __forceinline__ Mat3 mat3Mul(const Mat3& a, const Mat3& b) {
    Mat3 r{};
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            r.m[i * 3 + j] = a.m[i * 3 + 0] * b.m[0 * 3 + j]
                           + a.m[i * 3 + 1] * b.m[1 * 3 + j]
                           + a.m[i * 3 + 2] * b.m[2 * 3 + j];
        }
    }
    return r;
}

__device__ __forceinline__ Mat3 mat3MulT(const Mat3& a, const Mat3& b) {
    // a * b^T
    Mat3 r{};
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            r.m[i * 3 + j] = a.m[i * 3 + 0] * b.m[j * 3 + 0]
                           + a.m[i * 3 + 1] * b.m[j * 3 + 1]
                           + a.m[i * 3 + 2] * b.m[j * 3 + 2];
        }
    }
    return r;
}

__device__ __forceinline__ Mat3 mat3TMul(const Mat3& a, const Mat3& b) {
    // a^T * b
    Mat3 r{};
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            r.m[i * 3 + j] = a.m[0 * 3 + i] * b.m[0 * 3 + j]
                           + a.m[1 * 3 + i] * b.m[1 * 3 + j]
                           + a.m[2 * 3 + i] * b.m[2 * 3 + j];
        }
    }
    return r;
}

// Symmetric 3x3 Jacobi eigendecomposition: S = V * diag(d) * V^T
__device__ __forceinline__ void symEigen3x3(Mat3 s, Mat3& V, float d[3]) {
    V = mat3Identity();
    #pragma unroll
    for (int sweep = 0; sweep < 5; ++sweep) {
        const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int p = pairs[k][0];
            const int q = pairs[k][1];
            const float spq = s.m[p * 3 + q];
            if (fabsf(spq) < 1e-10f) continue;

            const float spp = s.m[p * 3 + p];
            const float sqq = s.m[q * 3 + q];
            const float tau = (sqq - spp) / (2.0f * spq);
            const float t = (tau >= 0.0f)
                ? (1.0f / (tau + sqrtf(1.0f + tau * tau)))
                : (-1.0f / (-tau + sqrtf(1.0f + tau * tau)));
            const float c = rsqrtf(1.0f + t * t);
            const float sn = t * c;

            // Rotate S = G^T * S * G
            s.m[p * 3 + p] = spp - t * spq;
            s.m[q * 3 + q] = sqq + t * spq;
            s.m[p * 3 + q] = 0.0f;
            s.m[q * 3 + p] = 0.0f;

            const int r = 3 - p - q;
            const float srp = s.m[r * 3 + p];
            const float srq = s.m[r * 3 + q];
            s.m[r * 3 + p] = s.m[p * 3 + r] = c * srp - sn * srq;
            s.m[r * 3 + q] = s.m[q * 3 + r] = sn * srp + c * srq;

            // Accumulate eigenvectors V = V * G
            #pragma unroll
            for (int row = 0; row < 3; ++row) {
                const float vp = V.m[row * 3 + p];
                const float vq = V.m[row * 3 + q];
                V.m[row * 3 + p] = c * vp - sn * vq;
                V.m[row * 3 + q] = sn * vp + c * vq;
            }
        }
    }
    d[0] = s.m[0];
    d[1] = s.m[4];
    d[2] = s.m[8];
}

// Fast, zero-spill 3x3 SVD for soil deformation gradients near identity: F = U * diag(sig) * V^T
__device__ __forceinline__ void svd3x3(const Mat3& F, Mat3& U, float sig[3], Mat3& V) {
    Mat3 FtF = mat3TMul(F, F);
    float evals[3];
    symEigen3x3(FtF, V, evals);

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        sig[i] = sqrtf(fmaxf(evals[i], 1e-8f));
    }

    Mat3 FV = mat3Mul(F, V);
    #pragma unroll
    for (int col = 0; col < 3; ++col) {
        const float inv_s = 1.0f / fmaxf(sig[col], 1e-6f);
        U.m[0 * 3 + col] = FV.m[0 * 3 + col] * inv_s;
        U.m[1 * 3 + col] = FV.m[1 * 3 + col] * inv_s;
        U.m[2 * 3 + col] = FV.m[2 * 3 + col] * inv_s;
    }

    // Orthonormalize U columns (Gram-Schmidt) for robustness under extreme compression
    float n0 = rsqrtf(fmaxf(U.m[0]*U.m[0] + U.m[3]*U.m[3] + U.m[6]*U.m[6], 1e-12f));
    U.m[0] *= n0; U.m[3] *= n0; U.m[6] *= n0;

    float dot01 = U.m[0]*U.m[1] + U.m[3]*U.m[4] + U.m[6]*U.m[7];
    U.m[1] -= dot01 * U.m[0]; U.m[4] -= dot01 * U.m[3]; U.m[7] -= dot01 * U.m[6];
    float n1 = rsqrtf(fmaxf(U.m[1]*U.m[1] + U.m[4]*U.m[4] + U.m[7]*U.m[7], 1e-12f));
    U.m[1] *= n1; U.m[4] *= n1; U.m[7] *= n1;

    // Third column = cross(col0, col1)
    U.m[2] = U.m[3] * U.m[7] - U.m[6] * U.m[4];
    U.m[5] = U.m[6] * U.m[1] - U.m[0] * U.m[7];
    U.m[8] = U.m[0] * U.m[4] - U.m[3] * U.m[1];
}

// Capillary bridge cohesion curve: 0 when bone-dry, peaks at ~50% effective saturation,
// drops toward 0 when fully flooded (menisci disappear).
__device__ __forceinline__ float evalMoistureCohesion(float theta, float theta_r, float theta_s, float max_cohesion) {
    const float se = fminf(fmaxf((theta - theta_r) / fmaxf(theta_s - theta_r, 1e-4f), 0.0f), 1.0f);
    // Smooth parabolic capillary bridge factor 4 * Se * (1 - Se) in [0, 1]
    return max_cohesion * (4.0f * se * (1.0f - se));
}

__device__ __forceinline__ size_t gridIndex(uint32_t x, uint32_t y, uint32_t z, uint32_t nx, uint32_t nz) {
    return (static_cast<size_t>(y) * nz + z) * nx + x;
}

__global__ void __launch_bounds__(256)
initParticlesBoxKernel(float* __restrict__ px, float* __restrict__ py, float* __restrict__ pz,
                       float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
                       float* __restrict__ mass, float* __restrict__ vol0,
                       float* __restrict__ F0, float* __restrict__ F4, float* __restrict__ F8,
                       float min_x, float min_y, float min_z,
                       float step_x, float step_y, float step_z,
                       uint32_t nx_p, uint32_t ny_p, uint32_t nz_p,
                       float p_mass, float p_vol) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = nx_p * ny_p * nz_p;
    if (idx >= total) return;

    const uint32_t ix = idx % nx_p;
    const uint32_t iz = (idx / nx_p) % nz_p;
    const uint32_t iy = idx / (nx_p * nz_p);

    px[idx] = min_x + (static_cast<float>(ix) + 0.5f) * step_x;
    py[idx] = min_y + (static_cast<float>(iy) + 0.5f) * step_y;
    pz[idx] = min_z + (static_cast<float>(iz) + 0.5f) * step_z;
    vx[idx] = 0.0f;
    vy[idx] = 0.0f;
    vz[idx] = 0.0f;
    mass[idx] = p_mass;
    vol0[idx] = p_vol;
    F0[idx] = 1.0f;
    F4[idx] = 1.0f;
    F8[idx] = 1.0f;
}

__global__ void __launch_bounds__(256)
p2gKernel(const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
          const float* __restrict__ vx, const float* __restrict__ vy, const float* __restrict__ vz,
          const float* __restrict__ mass, const float* __restrict__ vol0,
          float* __restrict__ C0, float* __restrict__ C1, float* __restrict__ C2,
          float* __restrict__ C3, float* __restrict__ C4, float* __restrict__ C5,
          float* __restrict__ C6, float* __restrict__ C7, float* __restrict__ C8,
          float* __restrict__ F0, float* __restrict__ F1, float* __restrict__ F2,
          float* __restrict__ F3, float* __restrict__ F4, float* __restrict__ F5,
          float* __restrict__ F6, float* __restrict__ F7, float* __restrict__ F8,
          float* __restrict__ grid_m,
          float* __restrict__ grid_mvx, float* __restrict__ grid_mvy, float* __restrict__ grid_mvz,
          const float* __restrict__ richards_theta,
          uint32_t r_nx, uint32_t r_ny, uint32_t r_nz,
          float r_inv_dx, float r_inv_dy, float r_inv_dz,
          float theta_r, float theta_s,
          uint32_t num_particles,
          uint32_t g_nx, uint32_t g_ny, uint32_t g_nz,
          float inv_dx, float inv_dy, float inv_dz,
          float dx, float dy, float dz,
          float dt, float mu, float lambda, float alpha_dp, float max_cohesion) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= num_particles) return;

    const float x = px[p];
    const float y = py[p];
    const float z = pz[p];
    const float pm = mass[p];
    const float pv = vol0[p];

    // Load F and apply Drucker-Prager return mapping with moisture-coupled cohesion
    Mat3 F = {{F0[p], F1[p], F2[p], F3[p], F4[p], F5[p], F6[p], F7[p], F8[p]}};
    Mat3 U, V;
    float sig[3];
    svd3x3(F, U, sig, V);

    float eps[3] = {
        logf(fminf(fmaxf(sig[0], 0.2f), 5.0f)),
        logf(fminf(fmaxf(sig[1], 0.2f), 5.0f)),
        logf(fminf(fmaxf(sig[2], 0.2f), 5.0f))
    };

    float cohesion_pa = 0.0f;
    if (richards_theta != nullptr) {
        const int rx = min(max(static_cast<int>(x * r_inv_dx), 0), static_cast<int>(r_nx) - 1);
        const int ry = min(max(static_cast<int>(y * r_inv_dy), 0), static_cast<int>(r_ny) - 1);
        const int rz = min(max(static_cast<int>(z * r_inv_dz), 0), static_cast<int>(r_nz) - 1);
        const float theta = richards_theta[(static_cast<size_t>(ry) * r_nz + rz) * r_nx + rx];
        cohesion_pa = evalMoistureCohesion(theta, theta_r, theta_s, max_cohesion);
    }

    const float bulk_3 = 3.0f * lambda + 2.0f * mu;
    const float cohesion_strain = cohesion_pa / fmaxf(bulk_3, 1.0f);

    const float tr_eps = eps[0] + eps[1] + eps[2];
    const float mean_eps = tr_eps * (1.0f / 3.0f);
    const float dev[3] = {eps[0] - mean_eps, eps[1] - mean_eps, eps[2] - mean_eps};
    const float dev_norm = sqrtf(dev[0] * dev[0] + dev[1] * dev[1] + dev[2] * dev[2]);

    if (tr_eps > cohesion_strain) {
        // Tension beyond capillary cohesion: project to apex (crumble)
        const float apex = cohesion_strain * (1.0f / 3.0f);
        eps[0] = eps[1] = eps[2] = apex;
    } else {
        const float delta_gamma = dev_norm + (bulk_3 / (2.0f * mu)) * (tr_eps - cohesion_strain) * alpha_dp;
        if (delta_gamma > 0.0f && dev_norm > 1e-8f) {
            const float scale = delta_gamma / dev_norm;
            eps[0] -= scale * dev[0];
            eps[1] -= scale * dev[1];
            eps[2] -= scale * dev[2];
        }
    }

    // Reconstruct projected F and write back
    const float s_new[3] = {expf(eps[0]), expf(eps[1]), expf(eps[2])};
    Mat3 US{};
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        US.m[r * 3 + 0] = U.m[r * 3 + 0] * s_new[0];
        US.m[r * 3 + 1] = U.m[r * 3 + 1] * s_new[1];
        US.m[r * 3 + 2] = U.m[r * 3 + 2] * s_new[2];
    }
    Mat3 F_proj = mat3MulT(US, V);
    F0[p] = F_proj.m[0]; F1[p] = F_proj.m[1]; F2[p] = F_proj.m[2];
    F3[p] = F_proj.m[3]; F4[p] = F_proj.m[4]; F5[p] = F_proj.m[5];
    F6[p] = F_proj.m[6]; F7[p] = F_proj.m[7]; F8[p] = F_proj.m[8];

    // Kirchhoff stress tau = U * diag(2*mu*eps + lambda*tr_eps) * U^T
    const float tr_p = eps[0] + eps[1] + eps[2];
    const float tau_d[3] = {
        2.0f * mu * eps[0] + lambda * tr_p,
        2.0f * mu * eps[1] + lambda * tr_p,
        2.0f * mu * eps[2] + lambda * tr_p
    };
    Mat3 UT{};
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        UT.m[r * 3 + 0] = U.m[r * 3 + 0] * tau_d[0];
        UT.m[r * 3 + 1] = U.m[r * 3 + 1] * tau_d[1];
        UT.m[r * 3 + 2] = U.m[r * 3 + 2] * tau_d[2];
    }
    const Mat3 tau = mat3MulT(UT, U);

    // MLS-MPM affine momentum matrix: affine = pm * C - dt * pv * 4 * inv_dx^2 * tau
    const float inv_d2 = 4.0f * inv_dx * inv_dx;
    const float stress_scale = -dt * pv * inv_d2;
    const Mat3 affine = {{
        pm * C0[p] + stress_scale * tau.m[0], pm * C1[p] + stress_scale * tau.m[1], pm * C2[p] + stress_scale * tau.m[2],
        pm * C3[p] + stress_scale * tau.m[3], pm * C4[p] + stress_scale * tau.m[4], pm * C5[p] + stress_scale * tau.m[5],
        pm * C6[p] + stress_scale * tau.m[6], pm * C7[p] + stress_scale * tau.m[7], pm * C8[p] + stress_scale * tau.m[8]
    }};

    // Quadratic B-spline weights
    const float gx = x * inv_dx;
    const float gy = y * inv_dy;
    const float gz = z * inv_dz;
    const int bx = static_cast<int>(gx - 0.5f);
    const int by = static_cast<int>(gy - 0.5f);
    const int bz = static_cast<int>(gz - 0.5f);
    const float fx = gx - static_cast<float>(bx);
    const float fy = gy - static_cast<float>(by);
    const float fz = gz - static_cast<float>(bz);

    const float wx[3] = {0.5f * (1.5f - fx) * (1.5f - fx), 0.75f - (fx - 1.0f) * (fx - 1.0f), 0.5f * (fx - 0.5f) * (fx - 0.5f)};
    const float wy[3] = {0.5f * (1.5f - fy) * (1.5f - fy), 0.75f - (fy - 1.0f) * (fy - 1.0f), 0.5f * (fy - 0.5f) * (fy - 0.5f)};
    const float wz[3] = {0.5f * (1.5f - fz) * (1.5f - fz), 0.75f - (fz - 1.0f) * (fz - 1.0f), 0.5f * (fz - 0.5f) * (fz - 0.5f)};

    const float pvx = vx[p], pvy = vy[p], pvz = vz[p];

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ix = bx + i;
        if (ix < 0 || ix >= static_cast<int>(g_nx)) continue;
        const float dpos_x = (static_cast<float>(i) - fx) * dx;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int iy = by + j;
            if (iy < 0 || iy >= static_cast<int>(g_ny)) continue;
            const float dpos_y = (static_cast<float>(j) - fy) * dy;
            const float wxy = wx[i] * wy[j];
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int iz = bz + k;
                if (iz < 0 || iz >= static_cast<int>(g_nz)) continue;
                const float dpos_z = (static_cast<float>(k) - fz) * dz;
                const float w = wxy * wz[k];

                const float dmv_x = w * (pm * pvx + affine.m[0]*dpos_x + affine.m[1]*dpos_y + affine.m[2]*dpos_z);
                const float dmv_y = w * (pm * pvy + affine.m[3]*dpos_x + affine.m[4]*dpos_y + affine.m[5]*dpos_z);
                const float dmv_z = w * (pm * pvz + affine.m[6]*dpos_x + affine.m[7]*dpos_y + affine.m[8]*dpos_z);

                const size_t gidx = gridIndex(ix, iy, iz, g_nx, g_nz);
                atomicAdd(&grid_m[gidx], w * pm);
                atomicAdd(&grid_mvx[gidx], dmv_x);
                atomicAdd(&grid_mvy[gidx], dmv_y);
                atomicAdd(&grid_mvz[gidx], dmv_z);
            }
        }
    }
}

__global__ void __launch_bounds__(256)
gridUpdateKernel(const float* __restrict__ grid_m,
                 float* __restrict__ grid_vx, float* __restrict__ grid_vy, float* __restrict__ grid_vz,
                 uint32_t g_nx, uint32_t g_ny, uint32_t g_nz,
                 float dt, float damping) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= g_nx || y >= g_ny || z >= g_nz) return;

    const size_t idx = gridIndex(x, y, z, g_nx, g_nz);
    const float m = grid_m[idx];
    if (m <= 1e-12f) {
        grid_vx[idx] = 0.0f;
        grid_vy[idx] = 0.0f;
        grid_vz[idx] = 0.0f;
        return;
    }

    const float inv_m = 1.0f / m;
    const float damp = expf(-fmaxf(damping, 0.0f) * dt);
    float vx = grid_vx[idx] * inv_m * damp;
    float vy = (grid_vy[idx] * inv_m - 9.80665f * dt) * damp;
    float vz = grid_vz[idx] * inv_m * damp;

    // Terrarium box boundaries (2-cell margin)
    constexpr uint32_t kBound = 2;
    if (x < kBound && vx < 0.0f) vx = 0.0f;
    if (x >= g_nx - kBound && vx > 0.0f) vx = 0.0f;
    if (z < kBound && vz < 0.0f) vz = 0.0f;
    if (z >= g_nz - kBound && vz > 0.0f) vz = 0.0f;
    if (y < kBound) {
        // Sticky-frictional bottom of dirt box
        if (vy < 0.0f) {
            vy = 0.0f;
            vx *= 0.2f;
            vz *= 0.2f;
        }
    }
    if (y >= g_ny - kBound && vy > 0.0f) vy = 0.0f;

    grid_vx[idx] = fminf(fmaxf(vx, -10.0f), 10.0f);
    grid_vy[idx] = fminf(fmaxf(vy, -10.0f), 10.0f);
    grid_vz[idx] = fminf(fmaxf(vz, -10.0f), 10.0f);
}

__global__ void __launch_bounds__(256)
g2pKernel(float* __restrict__ px, float* __restrict__ py, float* __restrict__ pz,
          float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
          float* __restrict__ C0, float* __restrict__ C1, float* __restrict__ C2,
          float* __restrict__ C3, float* __restrict__ C4, float* __restrict__ C5,
          float* __restrict__ C6, float* __restrict__ C7, float* __restrict__ C8,
          float* __restrict__ F0, float* __restrict__ F1, float* __restrict__ F2,
          float* __restrict__ F3, float* __restrict__ F4, float* __restrict__ F5,
          float* __restrict__ F6, float* __restrict__ F7, float* __restrict__ F8,
          const float* __restrict__ grid_vx, const float* __restrict__ grid_vy, const float* __restrict__ grid_vz,
          uint32_t num_particles,
          uint32_t g_nx, uint32_t g_ny, uint32_t g_nz,
          float inv_dx, float inv_dy, float inv_dz,
          float dx, float dy, float dz,
          float width_m, float depth_m, float length_m,
          float dt) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= num_particles) return;

    const float x = px[p];
    const float y = py[p];
    const float z = pz[p];

    const float gx = x * inv_dx;
    const float gy = y * inv_dy;
    const float gz = z * inv_dz;
    const int bx = static_cast<int>(gx - 0.5f);
    const int by = static_cast<int>(gy - 0.5f);
    const int bz = static_cast<int>(gz - 0.5f);
    const float fx = gx - static_cast<float>(bx);
    const float fy = gy - static_cast<float>(by);
    const float fz = gz - static_cast<float>(bz);

    const float wx[3] = {0.5f * (1.5f - fx) * (1.5f - fx), 0.75f - (fx - 1.0f) * (fx - 1.0f), 0.5f * (fx - 0.5f) * (fx - 0.5f)};
    const float wy[3] = {0.5f * (1.5f - fy) * (1.5f - fy), 0.75f - (fy - 1.0f) * (fy - 1.0f), 0.5f * (fy - 0.5f) * (fy - 0.5f)};
    const float wz[3] = {0.5f * (1.5f - fz) * (1.5f - fz), 0.75f - (fz - 1.0f) * (fz - 1.0f), 0.5f * (fz - 0.5f) * (fz - 0.5f)};

    float nvx = 0.0f, nvy = 0.0f, nvz = 0.0f;
    Mat3 C{};
    const float inv_d2 = 4.0f * inv_dx * inv_dx;

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ix = bx + i;
        if (ix < 0 || ix >= static_cast<int>(g_nx)) continue;
        const float dpos_x = (static_cast<float>(i) - fx) * dx;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int iy = by + j;
            if (iy < 0 || iy >= static_cast<int>(g_ny)) continue;
            const float dpos_y = (static_cast<float>(j) - fy) * dy;
            const float wxy = wx[i] * wy[j];
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int iz = bz + k;
                if (iz < 0 || iz >= static_cast<int>(g_nz)) continue;
                const float dpos_z = (static_cast<float>(k) - fz) * dz;
                const float w = wxy * wz[k];

                const size_t gidx = gridIndex(ix, iy, iz, g_nx, g_nz);
                const float gvx = grid_vx[gidx];
                const float gvy = grid_vy[gidx];
                const float gvz = grid_vz[gidx];

                nvx += w * gvx;
                nvy += w * gvy;
                nvz += w * gvz;

                const float ws = w * inv_d2;
                C.m[0] += ws * gvx * dpos_x; C.m[1] += ws * gvx * dpos_y; C.m[2] += ws * gvx * dpos_z;
                C.m[3] += ws * gvy * dpos_x; C.m[4] += ws * gvy * dpos_y; C.m[5] += ws * gvy * dpos_z;
                C.m[6] += ws * gvz * dpos_x; C.m[7] += ws * gvz * dpos_y; C.m[8] += ws * gvz * dpos_z;
            }
        }
    }

    vx[p] = nvx; vy[p] = nvy; vz[p] = nvz;
    C0[p] = C.m[0]; C1[p] = C.m[1]; C2[p] = C.m[2];
    C3[p] = C.m[3]; C4[p] = C.m[4]; C5[p] = C.m[5];
    C6[p] = C.m[6]; C7[p] = C.m[7]; C8[p] = C.m[8];

    // Update F = (I + dt * C) * F
    Mat3 F_old = {{F0[p], F1[p], F2[p], F3[p], F4[p], F5[p], F6[p], F7[p], F8[p]}};
    Mat3 I_dtC = {{
        1.0f + dt * C.m[0], dt * C.m[1],        dt * C.m[2],
        dt * C.m[3],        1.0f + dt * C.m[4], dt * C.m[5],
        dt * C.m[6],        dt * C.m[7],        1.0f + dt * C.m[8]
    }};
    Mat3 F_new = mat3Mul(I_dtC, F_old);
    F0[p] = F_new.m[0]; F1[p] = F_new.m[1]; F2[p] = F_new.m[2];
    F3[p] = F_new.m[3]; F4[p] = F_new.m[4]; F5[p] = F_new.m[5];
    F6[p] = F_new.m[6]; F7[p] = F_new.m[7]; F8[p] = F_new.m[8];

    // Advect strictly inside terrarium bounds
    const float margin_x = 2.0f * dx;
    const float margin_y = 2.0f * dy;
    const float margin_z = 2.0f * dz;
    px[p] = fminf(fmaxf(x + dt * nvx, margin_x), width_m - margin_x);
    py[p] = fminf(fmaxf(y + dt * nvy, margin_y), depth_m - margin_y);
    pz[p] = fminf(fmaxf(z + dt * nvz, margin_z), length_m - margin_z);
}

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    if (isnan(val)) return;
    int* addr_as_i = reinterpret_cast<int*>(addr);
    int old = *addr_as_i;
    int assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(addr_as_i, assumed, __float_as_int(val));
    } while (assumed != old);
}

__global__ void __launch_bounds__(256)
buildSurfaceHeightfieldKernel(const float* __restrict__ px,
                              const float* __restrict__ py,
                              const float* __restrict__ pz,
                              float* __restrict__ surface_y,
                              uint32_t num_particles,
                              uint32_t g_nx, uint32_t g_nz,
                              float inv_dx, float inv_dz) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= num_particles) return;

    const int ix = min(max(static_cast<int>(px[p] * inv_dx), 0), static_cast<int>(g_nx) - 1);
    const int iz = min(max(static_cast<int>(pz[p] * inv_dz), 0), static_cast<int>(g_nz) - 1);
    atomicMaxFloat(&surface_y[static_cast<size_t>(iz) * g_nx + ix], py[p]);
}

} // namespace

// ---------------------------------------------------------------------------
// Host Implementation
// ---------------------------------------------------------------------------
MpmSoilSolver3D::MpmSoilSolver3D(const MpmSoilConfig& cfg, const MpmSoilMaterial& mat)
    : cfg_(cfg), mat_(mat) {
    if (cfg_.grid_nx < 8 || cfg_.grid_ny < 8 || cfg_.grid_nz < 8) {
        throw std::invalid_argument("MpmSoilSolver3D: grid dimensions must be >= 8");
    }
    const size_t gn = static_cast<size_t>(cfg_.grid_nx) * cfg_.grid_ny * cfg_.grid_nz;
    d_grid_m_.allocate(gn);
    d_grid_mvx_.allocate(gn);
    d_grid_mvy_.allocate(gn);
    d_grid_mvz_.allocate(gn);
    d_surface_y_.allocate(static_cast<size_t>(cfg_.grid_nx) * cfg_.grid_nz);
}

void MpmSoilSolver3D::initializeBox(float min_x, float min_y, float min_z,
                                    float max_x, float max_y, float max_z,
                                    uint32_t nx_p, uint32_t ny_p, uint32_t nz_p,
                                    cudaStream_t stream) {
    num_particles_ = nx_p * ny_p * nz_p;
    if (num_particles_ == 0) {
        throw std::invalid_argument("MpmSoilSolver3D::initializeBox: particle count must be > 0");
    }

    d_px_.allocate(num_particles_);
    d_py_.allocate(num_particles_);
    d_pz_.allocate(num_particles_);
    d_vx_.allocate(num_particles_);
    d_vy_.allocate(num_particles_);
    d_vz_.allocate(num_particles_);
    d_mass_.allocate(num_particles_);
    d_vol0_.allocate(num_particles_);
    for (int i = 0; i < 9; ++i) {
        d_C_[i].allocate(num_particles_);
        d_C_[i].zeroAsync(stream);
        d_F_[i].allocate(num_particles_);
        d_F_[i].zeroAsync(stream);
    }

    const float step_x = (max_x - min_x) / static_cast<float>(nx_p);
    const float step_y = (max_y - min_y) / static_cast<float>(ny_p);
    const float step_z = (max_z - min_z) / static_cast<float>(nz_p);
    const float p_vol  = step_x * step_y * step_z;
    const float p_mass = p_vol * mat_.density_kg_m3;

    constexpr uint32_t kThreads = 256;
    const uint32_t blocks = (num_particles_ + kThreads - 1) / kThreads;
    initParticlesBoxKernel<<<blocks, kThreads, 0, stream>>>(
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_vx_.data(), d_vy_.data(), d_vz_.data(),
        d_mass_.data(), d_vol0_.data(),
        d_F_[0].data(), d_F_[4].data(), d_F_[8].data(),
        min_x, min_y, min_z, step_x, step_y, step_z,
        nx_p, ny_p, nz_p, p_mass, p_vol);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void MpmSoilSolver3D::substep(float dt_seconds, const RichardsSolver3D* richards, cudaStream_t stream) {
    if (num_particles_ == 0 || dt_seconds <= 0.0f) return;

    d_grid_m_.zeroAsync(stream);
    d_grid_mvx_.zeroAsync(stream);
    d_grid_mvy_.zeroAsync(stream);
    d_grid_mvz_.zeroAsync(stream);

    const float dx = cfg_.width_m / static_cast<float>(cfg_.grid_nx);
    const float dy = cfg_.depth_m / static_cast<float>(cfg_.grid_ny);
    const float dz = cfg_.length_m / static_cast<float>(cfg_.grid_nz);
    const float inv_dx = 1.0f / dx;
    const float inv_dy = 1.0f / dy;
    const float inv_dz = 1.0f / dz;

    const float E = mat_.youngs_modulus;
    const float nu = mat_.poissons_ratio;
    const float mu = E / (2.0f * (1.0f + nu));
    const float lambda = E * nu / ((1.0f + nu) * (1.0f - 2.0f * nu));
    const float sin_phi = std::sin(mat_.friction_deg * (kPi / 180.0f));
    const float alpha_dp = std::sqrt(2.0f / 3.0f) * (2.0f * sin_phi) / (3.0f - sin_phi);

    const float* r_theta = richards ? richards->thetaDevicePtr() : nullptr;
    const uint32_t r_nx = richards ? richards->config().nx : 1;
    const uint32_t r_ny = richards ? richards->config().ny : 1;
    const uint32_t r_nz = richards ? richards->config().nz : 1;
    const float r_inv_dx = richards ? (1.0f / richards->config().dx) : 0.0f;
    const float r_inv_dy = richards ? (1.0f / richards->config().dy) : 0.0f;
    const float r_inv_dz = richards ? (1.0f / richards->config().dz) : 0.0f;
    const float theta_r = richards ? richards->params().theta_r : 0.05f;
    const float theta_s = richards ? richards->params().theta_s : 0.43f;

    constexpr uint32_t kThreads1D = 256;
    const uint32_t blocks1D = (num_particles_ + kThreads1D - 1) / kThreads1D;

    p2gKernel<<<blocks1D, kThreads1D, 0, stream>>>(
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_vx_.data(), d_vy_.data(), d_vz_.data(),
        d_mass_.data(), d_vol0_.data(),
        d_C_[0].data(), d_C_[1].data(), d_C_[2].data(),
        d_C_[3].data(), d_C_[4].data(), d_C_[5].data(),
        d_C_[6].data(), d_C_[7].data(), d_C_[8].data(),
        d_F_[0].data(), d_F_[1].data(), d_F_[2].data(),
        d_F_[3].data(), d_F_[4].data(), d_F_[5].data(),
        d_F_[6].data(), d_F_[7].data(), d_F_[8].data(),
        d_grid_m_.data(), d_grid_mvx_.data(), d_grid_mvy_.data(), d_grid_mvz_.data(),
        r_theta, r_nx, r_ny, r_nz, r_inv_dx, r_inv_dy, r_inv_dz, theta_r, theta_s,
        num_particles_, cfg_.grid_nx, cfg_.grid_ny, cfg_.grid_nz,
        inv_dx, inv_dy, inv_dz, dx, dy, dz,
        dt_seconds, mu, lambda, alpha_dp, mat_.max_cohesion_pa);
    GRASS_CUDA_CHECK(cudaGetLastError());

    const dim3 block3D(8, 8, 4);
    const dim3 grid3D(
        (cfg_.grid_nx + block3D.x - 1) / block3D.x,
        (cfg_.grid_ny + block3D.y - 1) / block3D.y,
        (cfg_.grid_nz + block3D.z - 1) / block3D.z);

    gridUpdateKernel<<<grid3D, block3D, 0, stream>>>(
        d_grid_m_.data(), d_grid_mvx_.data(), d_grid_mvy_.data(), d_grid_mvz_.data(),
        cfg_.grid_nx, cfg_.grid_ny, cfg_.grid_nz, dt_seconds, mat_.damping);
    GRASS_CUDA_CHECK(cudaGetLastError());

    g2pKernel<<<blocks1D, kThreads1D, 0, stream>>>(
        d_px_.data(), d_py_.data(), d_pz_.data(),
        d_vx_.data(), d_vy_.data(), d_vz_.data(),
        d_C_[0].data(), d_C_[1].data(), d_C_[2].data(),
        d_C_[3].data(), d_C_[4].data(), d_C_[5].data(),
        d_C_[6].data(), d_C_[7].data(), d_C_[8].data(),
        d_F_[0].data(), d_F_[1].data(), d_F_[2].data(),
        d_F_[3].data(), d_F_[4].data(), d_F_[5].data(),
        d_F_[6].data(), d_F_[7].data(), d_F_[8].data(),
        d_grid_mvx_.data(), d_grid_mvy_.data(), d_grid_mvz_.data(),
        num_particles_, cfg_.grid_nx, cfg_.grid_ny, cfg_.grid_nz,
        inv_dx, inv_dy, inv_dz, dx, dy, dz,
        cfg_.width_m, cfg_.depth_m, cfg_.length_m, dt_seconds);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void MpmSoilSolver3D::updateSurfaceHeightfield(cudaStream_t stream) {
    d_surface_y_.zeroAsync(stream);
    if (num_particles_ == 0) return;

    const float inv_dx = static_cast<float>(cfg_.grid_nx) / cfg_.width_m;
    const float inv_dz = static_cast<float>(cfg_.grid_nz) / cfg_.length_m;
    constexpr uint32_t kThreads = 256;
    const uint32_t blocks = (num_particles_ + kThreads - 1) / kThreads;

    buildSurfaceHeightfieldKernel<<<blocks, kThreads, 0, stream>>>(
        d_px_.data(), d_py_.data(), d_pz_.data(), d_surface_y_.data(),
        num_particles_, cfg_.grid_nx, cfg_.grid_nz, inv_dx, inv_dz);
    GRASS_CUDA_CHECK(cudaGetLastError());
}

void MpmSoilSolver3D::downloadPositions(std::vector<float>& out_x,
                                        std::vector<float>& out_y,
                                        std::vector<float>& out_z,
                                        cudaStream_t stream) const {
    out_x.resize(num_particles_);
    out_y.resize(num_particles_);
    out_z.resize(num_particles_);
    d_px_.downloadAsync(out_x.data(), num_particles_, stream);
    d_py_.downloadAsync(out_y.data(), num_particles_, stream);
    d_pz_.downloadAsync(out_z.data(), num_particles_, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void MpmSoilSolver3D::downloadVelocities(std::vector<float>& out_vx,
                                         std::vector<float>& out_vy,
                                         std::vector<float>& out_vz,
                                         cudaStream_t stream) const {
    out_vx.resize(num_particles_);
    out_vy.resize(num_particles_);
    out_vz.resize(num_particles_);
    d_vx_.downloadAsync(out_vx.data(), num_particles_, stream);
    d_vy_.downloadAsync(out_vy.data(), num_particles_, stream);
    d_vz_.downloadAsync(out_vz.data(), num_particles_, stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void MpmSoilSolver3D::downloadSurfaceHeightfield(std::vector<float>& out_h, cudaStream_t stream) const {
    out_h.resize(static_cast<size_t>(cfg_.grid_nx) * cfg_.grid_nz);
    d_surface_y_.downloadAsync(out_h.data(), out_h.size(), stream);
    GRASS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

} // namespace grass
