#pragma once

#include <cmath>
#include <cstdint>
#include <cstddef>

#ifdef __CUDACC__
#define GRASS_HD __host__ __device__ __forceinline__
#else
#define GRASS_HD inline
#endif

namespace grass {

// ---------------------------------------------------------------------------
// Shared Exact Topsoil Surface Elevation (guarantees ZERO floating gap!)
// Used identically by soil mesh, grass crown embedding, root origins, & falling litter.
// ---------------------------------------------------------------------------
GRASS_HD float soilTopElevation(float x, float z, float depth_m = 0.15f) {
    const float base_y = depth_m * 0.78f; // 0.117 m for default 0.15 m deep dirt box
    const float relief = 0.0018f * sinf(x * 42.0f + 0.7f) * cosf(z * 38.0f - 0.4f)
                       + 0.0009f * sinf(x * 115.0f - z * 95.0f);
    return base_y + relief;
}

// ---------------------------------------------------------------------------
// Cell Lifecycle State (Living -> DetachedFalling -> SettledLitter -> Humified)
// ---------------------------------------------------------------------------
enum class CellLifecycleState : uint8_t {
    Living          = 0,
    DetachedFalling = 1,
    SettledLitter   = 2,
    Humified        = 3
};

// ---------------------------------------------------------------------------
// Tissue / Cell Type Enumeration (for Phase 3+ SoA plant cell buffers)
// ---------------------------------------------------------------------------
enum class CellTissueType : uint8_t {
    Empty               = 0,
    RootApicalMeristem  = 1,
    RootCortex          = 2,
    RootEpidermisHair   = 3,
    RootSteleXylem      = 4,
    IntercalaryMeristem = 5, // Basal grass growth zone (regrows after mowing)
    BladeXylem          = 6,
    BladePhloem         = 7,
    BladeMesophyll      = 8,
    BladeEpidermis      = 9,
    BladeBulliform      = 10 // Motor cells driving drought curling/wilting
};

} // namespace grass
