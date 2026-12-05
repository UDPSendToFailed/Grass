#pragma once

#include "core/dx12_context.h"
#include "render/mesh_interop.h"

#include <windows.h>
#include <cstdint>
#include <string>

namespace grass {

struct ViewerState {
    float cam_yaw       = 0.55f;
    float cam_pitch     = 0.32f;
    float cam_distance  = 0.34f;
    float target_x      = 0.10f;
    float target_y      = 0.11f;
    float target_z      = 0.10f;

    float rain_mm_hr    = 0.0f;   // 0..45 mm/hr rainfall
    float evap_mm_hr    = 0.12f;  // 0..15 mm/hr surface evaporation (real temperate spring ~2.8 mm/day)
    float sunlight      = 1.0f;   // 0.0..1.8
    float vpd_kpa       = 0.9f;   // 0.2..6.0 kPa (high = drought stress)
    float wind_strength = 0.35f;  // 0..1.5 m/s^2
    float air_temp_c    = 20.0f;  // -15..45 C (Lolium base temp = 4.9 C)
    float time_scale    = 1.0f;   // 1x (real-time) .. 86400x (1 day/sec)
    float mow_height_m  = 0.134f; // Shear height (m)
    int   soil_type     = 0;      // 0 = Loam, 1 = Sand, 2 = Clay
    bool  soil_type_changed = false;
    float turf_density_pct = 45.0f; // 5%..95% of Max Blade Pool (carries over between Orbit & FP!)
    float orbit_plot_m  = 0.20f;  // 0.15..1.00 m in Terrarium Orbit mode
    float fp_plot_m     = 4.00f;  // 1.00..8.00 m in First-Person Meadow mode
    bool  plot_size_changed = false;
    int   max_blade_pool = 4096;  // 1024..65535 configurable GPU blade pool
    bool  blade_pool_changed = false;
    bool  fp_mode       = false;  // Phase 13: First-Person Meadow mode (WASD + crouch + walking footprints!)
    bool  fp_mode_changed = false;
    float fp_x = 0.10f, fp_y = 0.45f, fp_z = 0.35f;
    float fp_yaw = 3.14159f, fp_pitch = -0.35f;
    bool  fp_crouch = false;
    float fp_stride_accum = 0.0f;
    bool  fp_left_foot = false;
    bool  footfall_event = false;
    float footfall_x = 0.0f, footfall_z = 0.0f;
    float soil_top_y = 0.111f;
    bool  diurnal_cycle     = false; // Phase 8: 24-hour day/night cycle
    float time_of_day_hr    = 13.0f; // 0..24 hr
    bool  drought_mode  = false;
    bool  paused        = false;
    bool  request_mow   = false;
    bool  request_reseed = false; // Phase 8: Reset full lawn
    uint32_t tool_mode  = 0;      // 0=Touch Grass (default), 1=Scissors, 2=Dig/Scoop, 3=Trample/Compact, 4=Pour Water, 5=Scatter Seeds
    float touch_dx      = 0.0f;   // World-space cursor drag delta for Touch Grass hand-sweep
    float touch_dz      = 0.0f;
    uint32_t overlay_mode = 0;    // 0 = Photorealistic, 1 = Turgor, 2 = Nitrogen/Chlorophyll, 3 = Embolism/Litter
    float cutaway_z     = 1.0f;   // Default 1.0 = full intact soil cube
    float weather_time_s = 0.0f;  // Wall-clock seconds for 3D rain streak animation

    // Configurable DXR Graphics & Lighting Fidelity
    float gfx_exposure      = 1.05f; // ACES filmic exposure multiplier (0.5..2.0)
    float gfx_sss_strength  = 0.80f; // Chlorophyll backlit subsurface translucency (0.0..1.5)
    int   gfx_gi_samples    = 4;     // 2-bounce RT GI rays per pixel (1..4)
    float gfx_sun_azimuth   = 0.65f; // Manual sun azimuth (radians, when diurnal off)
    float gfx_sun_elevation = 0.85f; // Manual sun elevation (radians, when diurnal off)
    int   gfx_backdrop      = 0;     // 0 = Natural Meadow Plinth, 1 = Neutral Lab Studio

    // Interactive 3D Scissors ray-cast cut point
    bool  scissors_firing = false;
    float scissors_x = 0.0f, scissors_y = 0.0f, scissors_z = 0.0f;
    float scissors_radius = 0.022f;

    // Live simulation telemetry displayed in ImGui HUD
    uint32_t stat_grass_cells = 0;
    uint32_t stat_litter_cells = 0;
    uint32_t stat_active_blades = 0;
    uint32_t stat_dead_blades = 0;
    uint32_t stat_root_nodes  = 0;
    float    stat_mean_height_cm = 0.0f;
    float    stat_basal_r_fr = 0.25f;
    float    stat_mean_wsc = 1.0f;
    float    stat_mean_health = 1.0f;
    float    stat_soil_o2_pct = 20.0f;
    float    stat_crown_psi_mpa = -0.05f;
    float    stat_nitrate_uptake = 0.0f;
    double   stat_sim_hours = 0.0;
    float    stat_fps       = 0.0f;

    // Phase 18-20: Extended biophysical telemetry & MCP vernalization control
    float    stat_leaf_temp_c    = 20.0f;
    float    stat_dew_mm         = 0.0f;
    float    stat_frost_mm       = 0.0f;
    uint32_t stat_bolting_blades = 0;
    uint32_t stat_shedding_blades = 0;
    bool     request_vernalize   = false;
    float    vernalize_value     = 1.0f;

    // Soil pH, N-P-K Chemistry & AMF Symbiosis telemetry & controls
    float    stat_soil_ph        = 6.5f;
    float    stat_p_status       = 1.0f;
    float    stat_k_status       = 1.0f;
    float    stat_amf_pct        = 65.0f;
    float    target_soil_ph      = 6.5f;
    float    target_soil_p       = 1.0f;
    float    target_soil_k       = 1.0f;
    bool     request_soil_chem   = false;
    bool     request_apply_lime  = false;
    bool     request_apply_npk   = false;

    // Lolium perenne cultivar/ploidy preset & Epichloe endophyte symbiosis
    int      cultivar                  = 0;    // 0=Diploid Turf (2x), 1=Tetraploid Forage (4x), 2=Prostrate Wear-Tolerant
    bool     enable_epichloe_endophyte = true; // Systemic Epichloe fungal endophyte (drought/heat buffering)

    // Phase 15: Live MCP / HTTP-JSON diagnostic screenshot capture
    bool        request_screenshot = false;
    std::string screenshot_path    = "scratch_capture.png";

    bool camera_moved   = true;
    bool should_close   = false;
};

// Real-time Win32 + DX12 + DXR 1.1 (RayQuery) interactive viewer.
class DxrViewer {
public:
    DxrViewer(const Dx12Context& dx12,
              ZeroCopyRtScene& rt_scene,
              const std::wstring& shader_dxil_path,
              uint32_t width = 1280,
              uint32_t height = 720);
    ~DxrViewer();

    DxrViewer(const DxrViewer&) = delete;
    DxrViewer& operator=(const DxrViewer&) = delete;

    // Pump Win32 messages and update ViewerState from mouse/keyboard input.
    void pollEvents();

    // Update DXR acceleration structures from CUDA, dispatch RayQuery compute shader, and present.
    void renderFrame(const Dx12Context& dx12,
                     ZeroCopyRtScene& rt_scene,
                     cudaStream_t cuda_stream,
                     bool scene_moved,
                     bool force_blas_rebuild = false);

    // Rebind SRVs after live Max Blade Pool resize & advance First-Person WASD + footfall cadence
    void rebindScene(const Dx12Context& dx12, ZeroCopyRtScene& rt_scene);
    void waitForIdle(const Dx12Context& dx12) { waitForFrame(dx12); }
    void stepFirstPersonCamera(float real_dt);

    ViewerState& state() noexcept { return state_; }
    const ViewerState& state() const noexcept { return state_; }

private:
    static LRESULT CALLBACK wndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp);
    void createWindow(uint32_t width, uint32_t height);
    void createSwapChainAndTargets(const Dx12Context& dx12);
    void createComputePipeline(const Dx12Context& dx12, const std::wstring& shader_dxil_path);
    void createProceduralTexturePipeline(const Dx12Context& dx12, const std::wstring& rt_shader_path);
    void createDescriptorHeap(const Dx12Context& dx12, ZeroCopyRtScene& rt_scene);
    void updateProceduralTextures(ID3D12GraphicsCommandList4* cmd_list);
    void resizeSwapChainIfNeeded(const Dx12Context& dx12);
    void updateScissorsRay(int mouse_x, int mouse_y, bool fire);
    void waitForFrame(const Dx12Context& dx12);

    static constexpr uint32_t kFrameCount = 2;

    HWND hwnd_ = nullptr;
    uint32_t width_ = 1280;
    uint32_t height_ = 720;
    uint32_t pending_width_ = 0;
    uint32_t pending_height_ = 0;
    ViewerState state_{};

    bool dragging_ = false;
    bool rmb_dragging_ = false;
    int last_mouse_x_ = 0;
    int last_mouse_y_ = 0;

    uint32_t frame_index_ = 0;
    uint32_t accum_count_ = 0;
    uint32_t frame_seed_  = 0;

    Microsoft::WRL::ComPtr<IDXGISwapChain3> swap_chain_;
    Microsoft::WRL::ComPtr<ID3D12Resource> back_buffers_[kFrameCount];
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> cmd_allocs_[kFrameCount];
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList4> cmd_list_;

    Microsoft::WRL::ComPtr<ID3D12RootSignature> root_sig_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> pso_;
    Microsoft::WRL::ComPtr<ID3D12RootSignature> proc_root_sig_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> proc_pso_;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> srv_uav_heap_;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> rtv_heap_;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> imgui_srv_heap_;
    uint32_t imgui_srv_next_ = 0;
    uint32_t imgui_srv_inc_  = 0;
    uint32_t rtv_inc_        = 0;

    Microsoft::WRL::ComPtr<ID3D12Resource> accum_tex_;
    Microsoft::WRL::ComPtr<ID3D12Resource> output_tex_;
    Microsoft::WRL::ComPtr<ID3D12Resource> readback_buf_;
    size_t readback_bytes_ = 0;
    Microsoft::WRL::ComPtr<ID3D12Resource> blade_proc_tex_;
    Microsoft::WRL::ComPtr<ID3D12Resource> soil_albedo_proc_tex_;
    Microsoft::WRL::ComPtr<ID3D12Resource> soil_normal_proc_tex_;
    Microsoft::WRL::ComPtr<ID3D12Resource> cb_upload_;

    bool  proc_tex_initialized_ = false;
    int   last_proc_soil_type_ = -1;
    bool  last_proc_drought_ = false;
    float last_proc_litter_ = -1.0f;
    uint32_t last_proc_frame_ = 0;

    Microsoft::WRL::ComPtr<ID3D12Fence> frame_fence_;
    HANDLE fence_event_ = nullptr;
    uint64_t fence_val_ = 0;
};

} // namespace grass
