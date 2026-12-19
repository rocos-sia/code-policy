"""Automated verification for Franka-GPT Visual Web Studio (HTTP, JPEG cameras, SSE thinking, NL commands)."""

from __future__ import annotations

import base64
import http.client
import json
import socket
from io import BytesIO
from pathlib import Path
import shutil
import sys
import time
import urllib.error
import urllib.request

from franka_rsi.adapters.perception_adapter import DEFAULT_CELL_PATH
from franka_rsi.evolution.version_manager import DEFAULT_SKILL_LIB_DIR
from franka_rsi.web.server import start_web_server

REPO_ROOT = Path(__file__).resolve().parents[1]
ULTRA_ROOT = REPO_ROOT / "third_party" / "ultra-lavira-code"
if str(ULTRA_ROOT) not in sys.path:
    sys.path.insert(0, str(ULTRA_ROOT))


AUTH = {"Authorization": "Basic " + base64.b64encode(b"studio:offline-test").decode()}


def _get(url: str) -> tuple[int, bytes]:
    with urllib.request.urlopen(urllib.request.Request(url, headers=AUTH), timeout=5.0) as r:
        return r.status, r.read()


def _post_json(url: str, body: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **AUTH},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _offline_http_transport(monkeypatch):
    """When TCP is prohibited, run the same HTTP handler over connected local streams."""
    from franka_rsi.web import server

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM):
            return
    except PermissionError:
        pass

    class MemoryHTTP:
        def __init__(self, handler):
            self.handler = handler
            self.request = BytesIO()
            self.response = BytesIO()

        def sendall(self, data):
            self.request.write(data)

        def makefile(self, mode):
            peer = MemoryHTTP(None)
            peer.request = self.response
            peer.makefile = lambda *args: BytesIO(self.request.getvalue())
            self.handler(peer, ("127.0.0.1", 0), None)
            return BytesIO(self.response.getvalue())

        def close(self):
            pass

    class LocalServer:
        server_address = ("127.0.0.1", 8765)

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    def construct(address, handler):
        def connect(conn):
            conn.sock = MemoryHTTP(handler)

        monkeypatch.setattr(http.client.HTTPConnection, "connect", connect)
        return LocalServer()

    monkeypatch.setattr(server, "ReuseThreadingHTTPServer", construct)


def test_web_studio_cameras_nl_command_and_live_evolution(tmp_path: Path, monkeypatch):
    _offline_http_transport(monkeypatch)
    from franka_rsi.agent import evolution_loop
    from unittest.mock import Mock

    gate = Mock(wraps=evolution_loop.evaluate_regression_gate)
    monkeypatch.setattr(evolution_loop, "evaluate_regression_gate", gate)
    lib_copy = tmp_path / "skill_library"
    shutil.copytree(DEFAULT_SKILL_LIB_DIR, lib_copy, ignore=shutil.ignore_patterns("*.db*"))

    srv, ctrl = start_web_server(
        host="127.0.0.1",
        port=0,
        preset="tabletop_mixed",
        skill_lib_dir=lib_copy,
        auto_connect_realsense=False,
        capture_root=tmp_path / "captures",
        blocking=False,
        password="offline-test",
    )
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        import pytest

        with pytest.raises(urllib.error.HTTPError) as denied:
            urllib.request.urlopen(f"{base}/api/status", timeout=5)
        assert denied.value.code == 401
        status, _ = _post_json(f"{base}/api/load_npz", {"npz_path": str(tmp_path / "outside.npz")})
        assert status == 400
        # 1) HTML Cockpit
        code, html = _get(f"{base}/")
        assert code == 200
        text = html.decode("utf-8")
        assert "Franka-GPT Studio" in text
        assert "/api/stream.mjpg" in text
        assert "/api/events" in text
        assert "/api/real2sim/capture" in text

        # 2) Live MuJoCo + Real2Sim comparison 4-view grids + individual views return valid JPEGs
        for cam in (
            "real2sim",
            "multi",
            "cam_real_rgb",
            "cam_real_depth",
            "cam_head_sim",
            "cam_side_sim",
            "cam_top_sim",
            "cam_wrist_sim",
        ):
            c, jpg = _get(f"{base}/api/frame.jpg?cam={cam}")
            assert c == 200
            assert jpg.startswith(b"\xff\xd8"), f"Expected JPEG header for {cam}"
            assert len(jpg) > 3000, f"Expected rendered JPEG for {cam}, got {len(jpg)} bytes"

        # 2b) RealSense device enumeration & offline capture graceful rejection
        c, raw_devs = _get(f"{base}/api/realsense/devices")
        assert c == 200
        dev_info = json.loads(raw_devs.decode("utf-8"))
        assert dev_info["ok"] is True and dev_info["realsense"]["sdk_available"] is True

        c_off, cap_off = _post_json(f"{base}/api/real2sim/capture", {})
        assert c_off == 409 and cap_off["ok"] is False

        # 3) Status & Skill Library
        c, raw_st = _get(f"{base}/api/status")
        assert c == 200
        st = json.loads(raw_st.decode("utf-8"))
        assert st["ok"] and st["robot"] is not None
        assert st["skills_count"] >= 4

        # 4) Switch to wall_blocked scene & issue natural language command -> triggers live multi-branch evolution!
        c, sc_res = _post_json(f"{base}/api/scene", {"preset": "wall_blocked"})
        assert c == 200 and sc_res["preset"] == "wall_blocked"

        c, cmd_res = _post_json(
            f"{base}/api/command",
            {"command": "抓起靠墙的橙色方块", "backend": "mock", "model": "mock-v1"},
        )
        assert c == 200 and cmd_res["accepted"] is True

        # Wait for background thinking + evolution + live execution to complete
        deadline = time.time() + 25.0
        while time.time() < deadline:
            if not ctrl._busy:
                break
            time.sleep(0.2)
        assert not ctrl._busy, "Studio worker did not finish within timeout"

        # Verify rich thinking trace events were streamed
        hist, q = ctrl.subscribe()
        ctrl.unsubscribe(q)
        phases = [e.get("phase") for e in hist if e.get("type") == "thinking"]
        results = [e for e in hist if e.get("type") == "result"]
        assert "LA_PARSE" in phases
        assert "SKILL_RETRIEVE" in phases
        assert "LLM_EVOLVE" in phases
        assert gate.call_count and gate.call_args.kwargs["historical_cases"]
        assert "SKILL_REGISTER" in phases
        assert "EXEC_LIVE" in phases
        assert results and results[-1]["ok"] is True and results[-1]["evolved"] is True

        # Verify newly evolved skill appears in /api/skills
        _, raw_sk = _get(f"{base}/api/skills")
        sk_names = {s["skill_name"] for s in json.loads(raw_sk.decode("utf-8"))["skills"]}
        assert "grasp_wall_parallel" in sk_names

        # 5) Verify E-STOP endpoint
        c, es_res = _post_json(f"{base}/api/estop", {})
        assert c == 200 and es_res["phase"] == "estop"

        # 6) Verify RealSense D435 frame injection -> one-click Real2Sim capture & MuJoCo rebuild
        from ultra_lavira.franka import robot_spec as RS
        from tests.test_offline import _synth_tabletop_rgbd

        cell = RS.load_cell(str(DEFAULT_CELL_PATH))
        rgb, depth, K, _T_w_usd = _synth_tabletop_rgbd(
            cell,
            [
                ((0.437, -0.023, 0.0), (0.483, 0.023, 0.085), (240, 125, 30)),
                ((0.519, 0.099, 0.0), (0.561, 0.141, 0.075), (40, 180, 95)),
            ],
        )
        ctrl.realsense.inject_frame(rgb, depth, K, serial="TEST-D435-001")

        # Verify live real2sim comparison feed now renders both D435 RGB+Depth and MuJoCo Head+Side
        for cam in ("real2sim", "cam_real_rgb", "cam_real_depth"):
            c, jpg = _get(f"{base}/api/frame.jpg?cam={cam}")
            assert c == 200 and jpg.startswith(b"\xff\xd8") and len(jpg) > 8000

        c, cap = _post_json(f"{base}/api/real2sim/capture", {"use_sam": False})
        assert c == 200 and cap["ok"] is True
        assert cap["objects_detected"] == 2
        assert ctrl.env.estop_latched and ctrl._estop_latched
        assert ctrl.scene.robot_state_source == "sim_assumption"
        code, recovered = _post_json(f"{base}/api/clear_estop", {})
        assert code == 200 and not recovered["estop_latched"]
        cap_dir = Path(cap["capture_dir"])
        assert (cap_dir / "rgb.png").is_file()
        assert (cap_dir / "depth_colormap.png").is_file()
        assert (cap_dir / "frame.npz").is_file()
        assert Path(cap["world_xml"]).is_file()
    finally:
        srv.shutdown()
        srv.server_close()
        ctrl.close()
