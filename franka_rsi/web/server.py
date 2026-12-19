"""Threaded HTTP + SSE + MJPEG Web Studio server for Franka-GPT (zero external web dependencies)."""

from __future__ import annotations

import base64
import secrets
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import threading
import time
from urllib.parse import parse_qs, urlparse

from franka_rsi.adapters.realsense_camera import list_realsense_devices
from franka_rsi.web.controller import FrankaStudioController

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ReuseThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _authorized_path(value: str, roots, suffixes):
    path = Path(value).resolve()
    if path.suffix.lower() not in suffixes or not any(path.is_relative_to(root.resolve()) for root in roots):
        raise ValueError("Path outside authorized data directories")
    return str(path)


def make_handler(ctrl: FrankaStudioController, password: str):
    expected = b"Basic " + base64.b64encode(f"studio:{password}".encode())
    project = STATIC_DIR.parents[2]

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:  # noqa: A002
            pass

        def _authorized(self):
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if (
                host.split(":")[0] not in {"127.0.0.1", "localhost"}
                or (origin is not None and origin != "http://" + host)
                or self.headers.get("Sec-Fetch-Site") == "cross-site"
            ):
                self.send_error(HTTPStatus.FORBIDDEN)
                return False
            if not secrets.compare_digest(self.headers.get("Authorization", "").encode(), expected):
                self.send_response(HTTPStatus.UNAUTHORIZED)
                self.send_header("WWW-Authenticate", 'Basic realm="Franka Studio"')
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                return False
            return True

        def _send_json(self, payload: dict | list, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n <= 0:
                return {}
            if n > 1_048_576:
                raise ValueError(f"Request body too large ({n} bytes > 1 MiB)")
            raw = self.rfile.read(n).decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

        def do_GET(self) -> None:  # noqa: N802
            if not self._authorized():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                html = (STATIC_DIR / "index.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/api/status":
                self._send_json({"ok": True, **ctrl.get_status()})
                return

            if path == "/api/skills":
                self._send_json({"ok": True, "skills": ctrl.list_skills_detail()})
                return

            if path == "/api/realsense/devices":
                self._send_json(
                    {
                        "ok": True,
                        "devices": list_realsense_devices(),
                        "realsense": ctrl.realsense.get_status(),
                    }
                )
                return

            if path == "/api/frame.jpg":
                cam = (qs.get("cam") or [None])[0]
                jpg = ctrl.get_camera_jpeg(cam)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path == "/api/stream.mjpg":
                cam = (qs.get("cam") or [None])[0]
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    while True:
                        jpg = ctrl.get_camera_jpeg(cam)
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n" + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(header + jpg + b"\r\n")
                        self.wfile.flush()
                        time.sleep(0.10)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            if path == "/api/events":
                hist, q = ctrl.subscribe()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    for evt in hist:
                        msg = f"data: {json.dumps(evt, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(msg)
                    self.wfile.flush()
                    while True:
                        try:
                            evt = q.get(timeout=1.5)
                            msg = f"data: {json.dumps(evt, ensure_ascii=False)}\n\n".encode("utf-8")
                            self.wfile.write(msg)
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": heartbeat\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                finally:
                    ctrl.unsubscribe(q)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if not self._authorized():
                return
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
            except Exception as exc:  # noqa: BLE001
                self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/command":
                res = ctrl.submit_command(
                    str(body.get("command", "")),
                    backend=body.get("backend"),
                    model=body.get("model"),
                    reasoning_effort=body.get("reasoning_effort"),
                    fast_mode=body.get("fast_mode"),
                )
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.CONFLICT)
                return

            if path == "/api/scene":
                preset = str(body.get("preset", "tabletop_mixed"))
                if preset not in ("tabletop_mixed", "wall_blocked", "slippery_heavy"):
                    self._send_json({"ok": False, "error": f"Unknown preset: {preset}"}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json({"ok": True, **ctrl.load_preset(preset)})
                return

            if path == "/api/load_npz":
                try:
                    npz = _authorized_path(
                        str(body.get("npz_path", "")), [project / "datasets", ctrl._capture_root], {".npz"}
                    )
                    st = ctrl.load_npz_scene(npz)
                    self._send_json({"ok": True, **st})
                except Exception as exc:  # noqa: BLE001
                    self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/config":
                if "active_camera" in body:
                    ctrl.active_camera = str(body["active_camera"])
                if "show_overlay" in body:
                    ctrl.show_overlay = bool(body["show_overlay"])
                    ctrl.refresh_cameras(force=True)
                if "backend" in body:
                    ctrl.backend_kind = str(body["backend"])
                if "model" in body:
                    ctrl.backend_model = str(body["model"])
                if "reasoning_effort" in body:
                    ctrl.codex_reasoning_effort = str(body["reasoning_effort"])
                if "fast_mode" in body:
                    ctrl.codex_fast_mode = bool(body["fast_mode"])
                self._send_json({"ok": True, **ctrl.get_status()})
                return

            if path == "/api/realsense/connect":
                res = ctrl.connect_realsense(
                    serial=body.get("serial"),
                    width=body.get("width"),
                    height=body.get("height"),
                    fps=body.get("fps"),
                )
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.SERVICE_UNAVAILABLE)
                return

            if path == "/api/realsense/disconnect":
                res = ctrl.disconnect_realsense()
                self._send_json(res, HTTPStatus.OK)
                return

            if path == "/api/realsense/config":
                try:
                    ext_path = body.get("extrinsic_path")
                    tz = body.get("table_z_in_base")
                    if ext_path:
                        path = _authorized_path(str(ext_path), [project / "config"], {".txt", ".npy"})
                        rs_st = ctrl.realsense.set_extrinsic(path, table_z_in_base=tz)
                    elif tz is not None:
                        ctrl.realsense.table_z_in_base = float(tz)
                        rs_st = ctrl.realsense.get_status()
                    else:
                        rs_st = ctrl.realsense.get_status()
                    self._send_json({"ok": True, "realsense": rs_st})
                except Exception as exc:  # noqa: BLE001
                    self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/real2sim/capture":
                res = ctrl.capture_realsense_to_real2sim(use_sam=bool(body.get("use_sam", False)))
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.CONFLICT)
                return

            if path == "/api/clear_estop":
                self._send_json({"ok": True, **ctrl.clear_estop()})
                return

            if path == "/api/estop":
                self._send_json({"ok": True, **ctrl.estop()})
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def start_web_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    preset: str = "tabletop_mixed",
    skill_lib_dir: str | Path | None = None,
    realsense_serial: str | None = None,
    extrinsic_path: str | Path | None = None,
    table_z_in_base: float = 0.0,
    auto_connect_realsense: bool = True,
    capture_root: str | Path | None = None,
    blocking: bool = True,
    password: str | None = None,
) -> tuple[ReuseThreadingHTTPServer, FrankaStudioController]:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("Studio HTTP requires a loopback host")
    generated = not password
    password = password or secrets.token_urlsafe(24)
    kw: dict = {
        "initial_preset": preset,
        "realsense_serial": realsense_serial,
        "extrinsic_path": extrinsic_path,
        "table_z_in_base": table_z_in_base,
        "auto_connect_realsense": auto_connect_realsense,
        "capture_root": capture_root,
    }
    if skill_lib_dir is not None:
        kw["skill_lib_dir"] = skill_lib_dir
    ctrl = FrankaStudioController(**kw)
    try:
        srv = ReuseThreadingHTTPServer((host, int(port)), make_handler(ctrl, password))
    except BaseException:
        ctrl.close()
        raise
    if generated:
        print(f"[Franka-GPT Studio] Local login: studio / {password}", flush=True)
    if blocking:
        actual_port = srv.server_address[1]
        print(f"[Franka-GPT Studio] Running at http://127.0.0.1:{actual_port} (host={host})", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
            ctrl.close()
    else:
        thr = threading.Thread(target=srv.serve_forever, daemon=True)
        thr.start()
    return srv, ctrl
