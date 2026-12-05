#pragma once

#include "core/cuda_context.h"
#include "soil/richards_solver.h"
#include <cstdint>

namespace grass {

// Phase 14: Physically based 3D CUDA raindrop particles with Marshall-Palmer drop sizes,
// Gunn-Kinzer terminal fall velocity, wind advection, and live soil/puddle collision.
class RainParticleSim {
public:
    static constexpr uint32_t kMaxDrops    = 12288;
    static constexpr uint32_t kMaxDewBeads = 2048;

    RainParticleSim();

    void initialize(float center_x, float center_z, float span_m, float soil_top_y, cudaStream_t stream);

    // Advance raindrops in wall-clock real_dt seconds; active drop count scales physically with rainfall_mm_hr.
    void step(float real_dt,
              float rainfall_mm_hr,
              float wind_x,
              float wind_z,
              float center_x,
              float center_z,
              float span_m,
              float soil_top_y,
              const RichardsSolver3D& richards,
              cudaStream_t stream);

    // Advance 3D physical dew beads pinned to grass blades (Furmidge surface-tension pinning,
    // gravity sliding along tilted/shaken blades, and tip detachment/dripping onto the soil).
    void stepDewBeads(float real_dt,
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
                      cudaStream_t stream);

    uint32_t maxDrops() const noexcept { return kMaxDrops; }
    uint32_t activeDrops() const noexcept { return active_drops_; }

    const float* posXDevicePtr() const noexcept { return d_px_.data(); }
    const float* posYDevicePtr() const noexcept { return d_py_.data(); }
    const float* posZDevicePtr() const noexcept { return d_pz_.data(); }
    const float* velXDevicePtr() const noexcept { return d_vx_.data(); }
    const float* velYDevicePtr() const noexcept { return d_vy_.data(); }
    const float* velZDevicePtr() const noexcept { return d_vz_.data(); }
    const float* radiusDevicePtr() const noexcept { return d_rad_.data(); }
    const uint8_t* activeDevicePtr() const noexcept { return d_active_.data(); }
    uint32_t queryHitCount(cudaStream_t stream) const;

    // 3D Dew bead device buffers for DXR mesh interop
    const uint8_t* dewStateDevicePtr() const noexcept { return d_dew_state_.data(); }
    const float*   dewPosXDevicePtr() const noexcept  { return d_dew_px_.data(); }
    const float*   dewPosYDevicePtr() const noexcept  { return d_dew_py_.data(); }
    const float*   dewPosZDevicePtr() const noexcept  { return d_dew_pz_.data(); }
    const float*   dewRadiusDevicePtr() const noexcept { return d_dew_rad_.data(); }

    struct DewBeadStats {
        uint32_t active_beads = 0;
        uint32_t slide_events = 0;
        uint32_t drip_events  = 0;
    };
    DewBeadStats queryDewBeadStats(cudaStream_t stream) const;

private:
    uint32_t active_drops_ = 0;
    DeviceBuffer<float> d_px_, d_py_, d_pz_;
    DeviceBuffer<float> d_vx_, d_vy_, d_vz_;
    DeviceBuffer<float> d_rad_;
    DeviceBuffer<uint8_t> d_active_;
    DeviceBuffer<uint32_t> d_hit_count_;

    // 3D Physical Dew Bead state (0=inactive, 1=pinned/sliding on blade, 2=detached/falling)
    DeviceBuffer<uint8_t>  d_dew_state_;
    DeviceBuffer<uint32_t> d_dew_blade_;
    DeviceBuffer<int32_t>  d_dew_cell_;
    DeviceBuffer<float>    d_dew_s_;
    DeviceBuffer<float>    d_dew_rad_;
    DeviceBuffer<float>    d_dew_px_, d_dew_py_, d_dew_pz_, d_dew_vy_;
    DeviceBuffer<uint32_t> d_dew_stats_; // [0]=active, [1]=slide_events, [2]=drip_events
};

} // namespace grass
