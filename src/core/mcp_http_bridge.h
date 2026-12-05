#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <queue>
#include <string>
#include <thread>

namespace grass {

struct ViewerState;

struct McpTelemetrySnapshot {
    float    fps = 0.0f;
    double   sim_hours = 0.0;
    uint32_t living_cells = 0;
    uint32_t litter_cells = 0;
    uint32_t active_blades = 0;
    uint32_t dead_blades = 0;
    uint32_t root_nodes = 0;
    uint32_t rain_active_drops = 0;
    float    mean_height_cm = 0.0f;
    float    basal_r_fr = 0.0f;
    float    mean_wsc = 0.0f;
    float    mean_health = 0.0f;
    float    soil_o2_pct = 0.0f;
    float    crown_psi_mpa = 0.0f;
    float    nitrate_uptake = 0.0f;
    bool     fp_mode = false;
    float    plot_width_m = 0.20f;
    int      max_blade_pool = 4096;
    float    turf_density_pct = 45.0f;
    float    rain_mm_hr = 0.0f;
    float    air_temp_c = 20.0f;
    float    vpd_kpa = 0.9f;
    float    sunlight = 1.0f;
    float    wind_strength = 0.35f;
    float    time_scale = 1.0f;
    float    cutaway_z = 1.0f;
    float    leaf_temp_c = 20.0f;
    float    dew_mm = 0.0f;
    float    frost_mm = 0.0f;
    uint32_t bolting_blades = 0;
    uint32_t shedding_blades = 0;
    float    soil_ph = 6.5f;
    float    mean_p_status = 1.0f;
    float    mean_k_status = 1.0f;
    float    amf_pct = 65.0f;
    bool     screenshot_pending = false;
};

struct McpCommand {
    std::string raw_json;
};

// Lightweight loopback-only (127.0.0.1) HTTP-JSON bridge for live MCP inspection & control of grass_sim.
class McpHttpBridge {
public:
    explicit McpHttpBridge(uint16_t port = 7842);
    ~McpHttpBridge();

    McpHttpBridge(const McpHttpBridge&) = delete;
    McpHttpBridge& operator=(const McpHttpBridge&) = delete;

    bool start();
    void stop();
    bool isRunning() const noexcept { return running_.load(); }
    uint16_t port() const noexcept { return port_; }

    // Called from main simulation loop: publishes telemetry & drains pending commands.
    void updateTelemetry(const ViewerState& st, float plot_width_m, uint32_t rain_active_drops);
    bool popCommand(McpCommand& out_cmd);

    // Apply a JSON command directly to ViewerState on the main thread.
    static void applyJsonCommand(const std::string& json_body, ViewerState& st);

private:
    void serverThread();
    std::string buildTelemetryJson();

    uint16_t port_ = 7842;
    std::atomic<bool> running_{false};
    std::thread thread_;
    uintptr_t listen_sock_ = ~uintptr_t(0);

    std::mutex tel_mtx_;
    McpTelemetrySnapshot telemetry_{};

    std::mutex cmd_mtx_;
    std::queue<McpCommand> cmd_queue_;
};

} // namespace grass
