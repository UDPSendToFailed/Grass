#include "core/mcp_http_bridge.h"
#include "render/dxr_viewer.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

#include <iostream>
#include <string>

namespace {

bool require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        return false;
    }
    std::cout << "[PASS] " << msg << "\n";
    return true;
}

std::string httpReq(uint16_t port, const std::string& req) {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return "";
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    if (connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
        closesocket(s);
        return "";
    }
    send(s, req.c_str(), static_cast<int>(req.size()), 0);
    std::string out;
    char buf[2048];
    int n = 0;
    while ((n = recv(s, buf, sizeof(buf), 0)) > 0) {
        out.append(buf, n);
    }
    closesocket(s);
    return out;
}

} // namespace

int main() {
    bool ok = true;
    std::cout << "=== PHASE 15 CTEST: MCP LOOPBACK HTTP-JSON BRIDGE ===\n";

    constexpr uint16_t kTestPort = 17842;
    grass::McpHttpBridge bridge(kTestPort);
    ok &= require(bridge.start(), "McpHttpBridge starts cleanly on 127.0.0.1");

    grass::ViewerState st{};
    st.stat_fps = 120.5f;
    st.stat_grass_cells = 123456;
    st.stat_basal_r_fr = 0.88f;
    bridge.updateTelemetry(st, 4.0f, 5000);

    const std::string tel = httpReq(kTestPort, "GET /telemetry HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    ok &= require(tel.find("\"living_cells\":123456") != std::string::npos &&
                  tel.find("\"rain_active_drops\":5000") != std::string::npos &&
                  tel.find("\"plot_width_m\":4") != std::string::npos,
                  "GET /telemetry returns live JSON metrics");

    const std::string body = "{\"action\":\"set_weather\",\"rain_mm_hr\":28.5,\"air_temp_c\":14.0}";
    const std::string post = "POST /command HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                             std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    const std::string post_resp = httpReq(kTestPort, post);
    ok &= require(post_resp.find("200 OK") != std::string::npos, "POST /command returns 200 OK");

    grass::McpCommand cmd{};
    ok &= require(bridge.popCommand(cmd), "Command queued for main simulation loop");
    grass::McpHttpBridge::applyJsonCommand(cmd.raw_json, st);
    ok &= require(st.rain_mm_hr > 28.0f && st.air_temp_c < 14.5f,
                  "applyJsonCommand mutates ViewerState accurately");

    bridge.stop();
    std::cout << (ok ? "[SUCCESS] ALL PHASE 15 CHECKS PASSED!\n" : "[FAILURE] One or more Phase 15 checks failed.\n");
    return ok ? 0 : 1;
}
