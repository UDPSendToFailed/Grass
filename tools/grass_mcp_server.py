#!/usr/bin/env python3
"""Zero-dependency MCP (Model Context Protocol) stdio server for Cellular Grass & Soil Simulator."""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE_URL = os.environ.get("GRASS_MCP_URL", "http://127.0.0.1:7842")
EXE_PATH = os.environ.get(
    "GRASS_SIM_EXE",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "Release", "grass_sim.exe"),
)
_proc = None


def http_get(path: str):
    with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=3.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post(path: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=3.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


TOOLS = [
    {
        "name": "launch_sim",
        "description": "Launch grass_sim.exe if not already running and wait for its local MCP bridge.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_telemetry",
        "description": "Read live GPU biophysical telemetry (FPS, living/litter cells, tillers, Basal R:FR, WSC, Crown Psi, Soil O2, Nitrate, rain drops, plot config).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "set_weather",
        "description": "Configure live weather parameters (rain_mm_hr, air_temp_c, vpd_kpa, sunlight, wind_strength).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rain_mm_hr": {"type": "number"},
                "air_temp_c": {"type": "number"},
                "vpd_kpa": {"type": "number"},
                "sunlight": {"type": "number"},
                "wind_strength": {"type": "number"},
            },
        },
    },
    {
        "name": "set_time_scale",
        "description": "Set simulation speed multiplier (1..86400), paused state, or 24h diurnal cycle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "time_scale": {"type": "number"},
                "paused": {"type": "boolean"},
                "diurnal_cycle": {"type": "boolean"},
            },
        },
    },
    {
        "name": "set_plot",
        "description": "Configure mode (fp_mode), plot_m, max_blade_pool, turf_density_pct, soil_type (0=Loam,1=Sand,2=Clay), or cutaway_z.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "fp_mode": {"type": "boolean"},
                "plot_m": {"type": "number"},
                "max_blade_pool": {"type": "integer"},
                "turf_density_pct": {"type": "number"},
                "soil_type": {"type": "integer"},
                "cutaway_z": {"type": "number"},
            },
        },
    },
    {
        "name": "apply_tool",
        "description": "Fire an interactive tool at (x, z) with radius (m): 1=Scissors, 2=Dig, 3=Trample, 4=Pour Water, 5=Scatter Seeds.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tool_mode": {"type": "integer", "minimum": 1, "maximum": 5},
                "x": {"type": "number"},
                "z": {"type": "number"},
                "y": {"type": "number"},
                "radius": {"type": "number"},
                "duration_ms": {"type": "integer", "default": 150},
            },
            "required": ["tool_mode", "x", "z"],
        },
    },
    {
        "name": "walk_step",
        "description": "Take a First-Person walking step (dx, dz in meters) and optionally crouch, stamping physical footprints.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dx": {"type": "number", "default": 0.0},
                "dz": {"type": "number", "default": 0.0},
                "crouch": {"type": "boolean"},
            },
        },
    },
    {
        "name": "reset_lawn",
        "description": "Reset and re-seed the entire lawn.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "capture_screenshot",
        "description": "Capture the live DX12/DXR + ImGui frame to a PNG file and return its path.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "default": "mcp_capture.png"},
            },
        },
    },
]


def call_tool(name: str, args: dict):
    global _proc
    if name == "launch_sim":
        try:
            return http_get("/health")
        except Exception:
            _proc = subprocess.Popen([EXE_PATH], cwd=os.path.dirname(EXE_PATH))
            for _ in range(40):
                time.sleep(0.25)
                try:
                    return http_get("/health")
                except Exception:
                    pass
            raise RuntimeError("Timed out waiting for grass_sim.exe MCP bridge on 127.0.0.1:7842")

    if name == "get_telemetry":
        return http_get("/telemetry")

    if name in ("set_weather", "set_time_scale", "set_plot", "walk_step", "reset_lawn"):
        payload = {"action": name, **args}
        return http_post("/command", payload)

    if name == "apply_tool":
        dur = int(args.get("duration_ms", 150))
        payload = {"action": "apply_tool", **args}
        http_post("/command", payload)
        time.sleep(max(0.03, dur / 1000.0))
        return http_post("/command", {"action": "stop_tool"})

    if name == "capture_screenshot":
        path = os.path.abspath(args.get("path", "mcp_capture.png"))
        http_post("/command", {"action": "capture_screenshot", "path": path})
        for _ in range(30):
            time.sleep(0.05)
            t = http_get("/telemetry")
            if not t.get("screenshot_pending", False) and os.path.exists(path):
                return {"ok": True, "path": path, "bytes": os.path.getsize(path)}
        return {"ok": False, "path": path}

    raise ValueError(f"Unknown tool: {name}")


def send_msg(msg: dict):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = req.get("method", "")
        params = req.get("params", {}) or {}

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "grass-sim-mcp", "version": "1.0.0"},
                }
            elif method == "notifications/initialized":
                continue
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                tname = params.get("name", "")
                targs = params.get("arguments", {}) or {}
                out = call_tool(tname, targs)
                result = {"content": [{"type": "text", "text": json.dumps(out, indent=2)}]}
            else:
                result = {}

            if rid is not None:
                send_msg({"jsonrpc": "2.0", "id": rid, "result": result})
        except Exception as exc:
            if rid is not None:
                send_msg({
                    "jsonrpc": "2.0",
                    "id": rid,
                    "error": {"code": -32000, "message": str(exc)},
                })


if __name__ == "__main__":
    main()
