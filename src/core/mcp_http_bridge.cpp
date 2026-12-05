#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

#include "core/mcp_http_bridge.h"
#include "render/dxr_viewer.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <sstream>

namespace grass {

namespace {

bool extractJsonNumber(const std::string& body, const char* key, double& out_val) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    const size_t colon = body.find(':', p + pat.size());
    if (colon == std::string::npos) return false;
    size_t i = colon + 1;
    while (i < body.size() && std::isspace(static_cast<unsigned char>(body[i]))) ++i;
    if (i >= body.size()) return false;
    char* endp = nullptr;
    const double v = std::strtod(body.c_str() + i, &endp);
    if (endp == body.c_str() + i || !std::isfinite(v)) return false;
    out_val = v;
    return true;
}

bool extractJsonBool(const std::string& body, const char* key, bool& out_val) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    const size_t colon = body.find(':', p + pat.size());
    if (colon == std::string::npos) return false;
    size_t i = colon + 1;
    while (i < body.size() && std::isspace(static_cast<unsigned char>(body[i]))) ++i;
    if (body.compare(i, 4, "true") == 0) { out_val = true; return true; }
    if (body.compare(i, 5, "false") == 0) { out_val = false; return true; }
    return false;
}

bool extractJsonString(const std::string& body, const char* key, std::string& out_val) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    const size_t colon = body.find(':', p + pat.size());
    if (colon == std::string::npos) return false;
    const size_t q1 = body.find('"', colon + 1);
    if (q1 == std::string::npos) return false;
    const size_t q2 = body.find('"', q1 + 1);
    if (q2 == std::string::npos) return false;
    out_val = body.substr(q1 + 1, q2 - q1 - 1);
    return true;
}

} // namespace

McpHttpBridge::McpHttpBridge(uint16_t port) : port_(port) {}

McpHttpBridge::~McpHttpBridge() {
    stop();
}

bool McpHttpBridge::start() {
    if (running_.load()) return true;
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;

    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) {
        WSACleanup();
        return false;
    }

    int opt = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK); // 127.0.0.1 only
    addr.sin_port = htons(port_);

    if (bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
        closesocket(s);
        WSACleanup();
        return false;
    }
    if (listen(s, 8) == SOCKET_ERROR) {
        closesocket(s);
        WSACleanup();
        return false;
    }

    listen_sock_ = static_cast<uintptr_t>(s);
    running_.store(true);
    thread_ = std::thread(&McpHttpBridge::serverThread, this);
    return true;
}

void McpHttpBridge::stop() {
    if (!running_.exchange(false)) return;
    if (thread_.joinable()) {
        thread_.join();
    }
    if (listen_sock_ != ~uintptr_t(0)) {
        closesocket(static_cast<SOCKET>(listen_sock_));
        listen_sock_ = ~uintptr_t(0);
    }
    WSACleanup();
}

void McpHttpBridge::updateTelemetry(const ViewerState& st, float plot_width_m, uint32_t rain_active_drops) {
    std::lock_guard<std::mutex> lk(tel_mtx_);
    telemetry_.fps               = st.stat_fps;
    telemetry_.sim_hours         = st.stat_sim_hours;
    telemetry_.living_cells      = st.stat_grass_cells;
    telemetry_.litter_cells      = st.stat_litter_cells;
    telemetry_.active_blades     = st.stat_active_blades;
    telemetry_.dead_blades       = st.stat_dead_blades;
    telemetry_.root_nodes        = st.stat_root_nodes;
    telemetry_.rain_active_drops = rain_active_drops;
    telemetry_.mean_height_cm    = st.stat_mean_height_cm;
    telemetry_.basal_r_fr        = st.stat_basal_r_fr;
    telemetry_.mean_wsc          = st.stat_mean_wsc;
    telemetry_.mean_health       = st.stat_mean_health;
    telemetry_.soil_o2_pct       = st.stat_soil_o2_pct;
    telemetry_.crown_psi_mpa     = st.stat_crown_psi_mpa;
    telemetry_.nitrate_uptake    = st.stat_nitrate_uptake;
    telemetry_.fp_mode           = st.fp_mode;
    telemetry_.plot_width_m      = plot_width_m;
    telemetry_.max_blade_pool    = st.max_blade_pool;
    telemetry_.turf_density_pct  = st.turf_density_pct;
    telemetry_.rain_mm_hr        = st.rain_mm_hr;
    telemetry_.air_temp_c        = st.air_temp_c;
    telemetry_.vpd_kpa           = st.vpd_kpa;
    telemetry_.sunlight          = st.sunlight;
    telemetry_.wind_strength     = st.wind_strength;
    telemetry_.time_scale        = st.time_scale;
    telemetry_.cutaway_z         = st.cutaway_z;
    telemetry_.leaf_temp_c       = st.stat_leaf_temp_c;
    telemetry_.dew_mm            = st.stat_dew_mm;
    telemetry_.frost_mm          = st.stat_frost_mm;
    telemetry_.bolting_blades    = st.stat_bolting_blades;
    telemetry_.shedding_blades   = st.stat_shedding_blades;
    telemetry_.soil_ph           = st.stat_soil_ph;
    telemetry_.mean_p_status     = st.stat_p_status;
    telemetry_.mean_k_status     = st.stat_k_status;
    telemetry_.amf_pct           = st.stat_amf_pct;
    telemetry_.screenshot_pending = st.request_screenshot;
}

bool McpHttpBridge::popCommand(McpCommand& out_cmd) {
    std::lock_guard<std::mutex> lk(cmd_mtx_);
    if (cmd_queue_.empty()) return false;
    out_cmd = std::move(cmd_queue_.front());
    cmd_queue_.pop();
    return true;
}

std::string McpHttpBridge::buildTelemetryJson() {
    McpTelemetrySnapshot t;
    {
        std::lock_guard<std::mutex> lk(tel_mtx_);
        t = telemetry_;
    }
    std::ostringstream oss;
    oss << "{"
        << "\"fps\":" << t.fps << ","
        << "\"sim_hours\":" << t.sim_hours << ","
        << "\"living_cells\":" << t.living_cells << ","
        << "\"litter_cells\":" << t.litter_cells << ","
        << "\"active_blades\":" << t.active_blades << ","
        << "\"dead_blades\":" << t.dead_blades << ","
        << "\"root_nodes\":" << t.root_nodes << ","
        << "\"rain_active_drops\":" << t.rain_active_drops << ","
        << "\"mean_height_cm\":" << t.mean_height_cm << ","
        << "\"basal_r_fr\":" << t.basal_r_fr << ","
        << "\"mean_wsc\":" << t.mean_wsc << ","
        << "\"mean_health\":" << t.mean_health << ","
        << "\"soil_o2_pct\":" << t.soil_o2_pct << ","
        << "\"crown_psi_mpa\":" << t.crown_psi_mpa << ","
        << "\"nitrate_uptake\":" << t.nitrate_uptake << ","
        << "\"fp_mode\":" << (t.fp_mode ? "true" : "false") << ","
        << "\"plot_width_m\":" << t.plot_width_m << ","
        << "\"max_blade_pool\":" << t.max_blade_pool << ","
        << "\"turf_density_pct\":" << t.turf_density_pct << ","
        << "\"rain_mm_hr\":" << t.rain_mm_hr << ","
        << "\"air_temp_c\":" << t.air_temp_c << ","
        << "\"vpd_kpa\":" << t.vpd_kpa << ","
        << "\"sunlight\":" << t.sunlight << ","
        << "\"wind_strength\":" << t.wind_strength << ","
        << "\"time_scale\":" << t.time_scale << ","
        << "\"cutaway_z\":" << t.cutaway_z << ","
        << "\"leaf_temp_c\":" << t.leaf_temp_c << ","
        << "\"dew_mm\":" << t.dew_mm << ","
        << "\"frost_mm\":" << t.frost_mm << ","
        << "\"bolting_blades\":" << t.bolting_blades << ","
        << "\"shedding_blades\":" << t.shedding_blades << ","
        << "\"soil_ph\":" << t.soil_ph << ","
        << "\"mean_p_status\":" << t.mean_p_status << ","
        << "\"mean_k_status\":" << t.mean_k_status << ","
        << "\"amf_pct\":" << t.amf_pct << ","
        << "\"screenshot_pending\":" << (t.screenshot_pending ? "true" : "false")
        << "}";
    return oss.str();
}

void McpHttpBridge::applyJsonCommand(const std::string& body, ViewerState& st) {
    std::string action;
    extractJsonString(body, "action", action);

    double dval = 0.0;
    bool bval = false;
    std::string sval;

    if (action == "set_weather") {
        if (extractJsonNumber(body, "rain_mm_hr", dval))    st.rain_mm_hr = static_cast<float>(std::clamp(dval, 0.0, 100.0));
        if (extractJsonNumber(body, "air_temp_c", dval))    st.air_temp_c = static_cast<float>(std::clamp(dval, -25.0, 55.0));
        if (extractJsonNumber(body, "vpd_kpa", dval))       st.vpd_kpa = static_cast<float>(std::clamp(dval, 0.01, 8.0));
        if (extractJsonNumber(body, "sunlight", dval))      st.sunlight = static_cast<float>(std::clamp(dval, 0.0, 3.0));
        if (extractJsonNumber(body, "wind_strength", dval)) st.wind_strength = static_cast<float>(std::clamp(dval, 0.0, 5.0));
        st.camera_moved = true;
    } else if (action == "set_time_scale") {
        if (extractJsonNumber(body, "time_scale", dval)) st.time_scale = static_cast<float>(std::clamp(dval, 1.0, 86400.0));
        if (extractJsonBool(body, "paused", bval))       st.paused = bval;
        if (extractJsonBool(body, "diurnal_cycle", bval)) st.diurnal_cycle = bval;
    } else if (action == "set_plot") {
        if (extractJsonBool(body, "fp_mode", bval) && bval != st.fp_mode) {
            st.fp_mode = bval;
            st.fp_mode_changed = true;
        }
        if (extractJsonNumber(body, "plot_m", dval)) {
            if (st.fp_mode) st.fp_plot_m = static_cast<float>(dval);
            else            st.orbit_plot_m = static_cast<float>(dval);
            st.plot_size_changed = true;
        }
        if (extractJsonNumber(body, "max_blade_pool", dval)) {
            st.max_blade_pool = std::clamp(static_cast<int>(dval), 1024, 65535);
            st.blade_pool_changed = true;
        }
        if (extractJsonNumber(body, "turf_density_pct", dval)) {
            st.turf_density_pct = std::clamp(static_cast<float>(dval), 5.0f, 92.0f);
            st.request_reseed = true;
        }
        if (extractJsonNumber(body, "soil_type", dval)) {
            st.soil_type = std::clamp(static_cast<int>(dval), 0, 2);
            st.soil_type_changed = true;
        }
        if (extractJsonNumber(body, "cutaway_z", dval)) {
            st.cutaway_z = std::clamp(static_cast<float>(dval), 0.20f, 1.0f);
        }
        st.camera_moved = true;
    } else if (action == "apply_tool") {
        if (extractJsonNumber(body, "tool_mode", dval)) st.tool_mode = static_cast<uint32_t>(std::clamp(static_cast<int>(dval), 0, 5));
        if (extractJsonNumber(body, "x", dval))         st.scissors_x = static_cast<float>(dval);
        if (extractJsonNumber(body, "y", dval))         st.scissors_y = static_cast<float>(dval);
        else                                            st.scissors_y = (st.tool_mode == 1) ? st.mow_height_m : st.soil_top_y;
        if (extractJsonNumber(body, "z", dval))         st.scissors_z = static_cast<float>(dval);
        if (extractJsonNumber(body, "radius", dval))    st.scissors_radius = static_cast<float>(dval);
        st.scissors_firing = true;
    } else if (action == "stop_tool") {
        st.scissors_firing = false;
    } else if (action == "walk_step") {
        if (extractJsonNumber(body, "dx", dval)) {
            st.fp_x += static_cast<float>(dval);
            st.footfall_x = st.fp_x;
            st.footfall_event = true;
        }
        if (extractJsonNumber(body, "dz", dval)) {
            st.fp_z += static_cast<float>(dval);
            st.footfall_z = st.fp_z;
            st.footfall_event = true;
        }
        if (extractJsonBool(body, "crouch", bval)) st.fp_crouch = bval;
        st.camera_moved = true;
    } else if (action == "mow") {
        if (extractJsonNumber(body, "mow_height_m", dval)) st.mow_height_m = static_cast<float>(dval);
        st.request_mow = true;
    } else if (action == "reset_lawn") {
        st.request_reseed = true;
    } else if (action == "set_vernalization") {
        st.vernalize_value = 1.0f;
        if (extractJsonNumber(body, "value", dval)) st.vernalize_value = static_cast<float>(std::clamp(dval, 0.0, 1.0));
        st.request_vernalize = true;
    } else if (action == "set_soil_chemistry") {
        if (extractJsonNumber(body, "ph", dval)) st.target_soil_ph = static_cast<float>(std::clamp(dval, 4.0, 8.5));
        if (extractJsonNumber(body, "p", dval))  st.target_soil_p  = static_cast<float>(std::clamp(dval, 0.0, 2.5));
        if (extractJsonNumber(body, "k", dval))  st.target_soil_k  = static_cast<float>(std::clamp(dval, 0.0, 2.5));
        st.request_soil_chem = true;
    } else if (action == "apply_lime") {
        st.request_apply_lime = true;
    } else if (action == "apply_npk") {
        st.request_apply_npk = true;
    } else if (action == "set_camera") {
        if (extractJsonNumber(body, "yaw", dval))      st.cam_yaw = static_cast<float>(dval);
        if (extractJsonNumber(body, "pitch", dval))    st.cam_pitch = static_cast<float>(dval);
        if (extractJsonNumber(body, "distance", dval)) st.cam_distance = static_cast<float>(dval);
        if (extractJsonNumber(body, "target_x", dval)) st.target_x = static_cast<float>(dval);
        if (extractJsonNumber(body, "target_y", dval)) st.target_y = static_cast<float>(dval);
        if (extractJsonNumber(body, "target_z", dval)) st.target_z = static_cast<float>(dval);
        st.camera_moved = true;
    } else if (action == "capture_screenshot") {
        if (extractJsonString(body, "path", sval) && !sval.empty()) {
            st.screenshot_path = sval;
        }
        st.request_screenshot = true;
    }
}

void McpHttpBridge::serverThread() {
    SOCKET ls = static_cast<SOCKET>(listen_sock_);
    while (running_.load()) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(ls, &rfds);
        timeval tv{0, 100000}; // 100 ms poll timeout
        const int sel = select(0, &rfds, nullptr, nullptr, &tv);
        if (sel <= 0) continue;

        SOCKET cs = accept(ls, nullptr, nullptr);
        if (cs == INVALID_SOCKET) continue;
        DWORD rcv_timeout_ms = 500;
        setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_timeout_ms), sizeof(rcv_timeout_ms));

        std::string req;
        char buf[4096];
        size_t hdr_end = std::string::npos;
        size_t content_len = 0;
        while (true) {
            const int n = recv(cs, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, n);
            if (hdr_end == std::string::npos) {
                hdr_end = req.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    const size_t cl_pos = req.find("Content-Length:");
                    const size_t cl_pos2 = (cl_pos == std::string::npos) ? req.find("content-length:") : cl_pos;
                    if (cl_pos2 != std::string::npos && cl_pos2 < hdr_end) {
                        content_len = static_cast<size_t>(std::strtoull(req.c_str() + cl_pos2 + 15, nullptr, 10));
                    }
                }
            }
            if (hdr_end != std::string::npos && req.size() >= hdr_end + 4 + content_len) {
                break;
            }
            if (req.size() > 65536) break;
        }
        if (!req.empty()) {
            std::string status = "200 OK";
            std::string resp_body = "{\"ok\":true}";

            if (req.rfind("GET /telemetry", 0) == 0) {
                resp_body = buildTelemetryJson();
            } else if (req.rfind("GET /health", 0) == 0) {
                resp_body = "{\"ok\":true}";
            } else if (req.rfind("POST /command", 0) == 0) {
                const std::string body = (hdr_end != std::string::npos) ? req.substr(hdr_end + 4, content_len) : "";
                if (!body.empty()) {
                    std::lock_guard<std::mutex> lk(cmd_mtx_);
                    if (cmd_queue_.size() < 64) {
                        cmd_queue_.push(McpCommand{body});
                    }
                }
            } else {
                status = "404 Not Found";
                resp_body = "{\"error\":\"not_found\"}";
            }

            std::ostringstream hdr;
            hdr << "HTTP/1.1 " << status << "\r\n"
                << "Content-Type: application/json\r\n"
                << "Content-Length: " << resp_body.size() << "\r\n"
                << "Connection: close\r\n\r\n"
                << resp_body;
            const std::string full = hdr.str();
            send(cs, full.c_str(), static_cast<int>(full.size()), 0);
        }
        closesocket(cs);
    }
}

} // namespace grass
