from __future__ import annotations

import json
import os
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from benchmarks import (
    DEFAULT_TARGETS,
    collect_system_telemetry,
    format_timestamp_local,
    generate_run_insights,
    normalize_pc_name,
    probe_llm_endpoint,
    run_llm_benchmark_suite,
    run_ram_bandwidth_probe,
)
from blade_runner import (
    BLADE_RUNNER_CATEGORIES,
    BLADE_RUNNER_TESTS,
    get_local_ai_models,
    switch_local_ai_model,
)
from storage import LeaderboardStore

BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
APP_HOME = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("TG_DATA_DIR", str(APP_HOME / "data")))
HTML_PATH = BUNDLE_ROOT / "app.html"


def _ensure_seeded_db(db_path: Path) -> Path:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if not db_path.exists():
        bundled_seed = BUNDLE_ROOT / "data" / "testing_grounds.db"
        if bundled_seed.exists() and bundled_seed.resolve() != db_path.resolve():
            shutil.copy2(bundled_seed, db_path)
    return db_path


def _resolve_dashboard_url(target_url: Optional[str]) -> Optional[str]:
    """Derive the Local AI Technician dashboard URL (:8787) for any selected fleet node."""
    raw = (target_url or "").strip()
    if not raw:
        return None
    try:
        parsed = urlparse(raw)
        host = parsed.hostname
        if not host or host in ("127.0.0.1", "localhost"):
            return None
        return f"http://{host}:8787"
    except Exception:
        return None


def probe_all_targets() -> list[dict[str, Any]]:
    def _one(t: dict[str, str]) -> dict[str, Any]:
        p = probe_llm_endpoint(t["llm_url"], timeout=1.8)
        return {**t, **p}

    with ThreadPoolExecutor(max_workers=len(DEFAULT_TARGETS)) as pool:
        return list(pool.map(_one, DEFAULT_TARGETS))


def create_server(host: str = "127.0.0.1", port: int = 8790, db_path: Path | None = None) -> ThreadingHTTPServer:
    resolved_db = _ensure_seeded_db(db_path or (DATA_DIR / "testing_grounds.db"))
    store = LeaderboardStore(resolved_db)
    bench_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: HTTPStatus, payload: Any) -> None:
            raw = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                self._send_html(HTML_PATH.read_text(encoding="utf-8"))
                return

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "app": "The Testing Grounds"})
                return

            if path == "/api/hardware":
                hw = collect_system_telemetry()
                targets = probe_all_targets()
                self._send_json(HTTPStatus.OK, {"hardware": hw, "targets": targets})
                return

            if path == "/api/models":
                target_url = (qs.get("target_url") or [None])[0]
                self._send_json(HTTPStatus.OK, get_local_ai_models(dashboard_url=_resolve_dashboard_url(target_url)))
                return

            if path == "/api/blade-runner/rankings":
                self._send_json(HTTPStatus.OK, store.get_blade_runner_rankings())
                return

            if path == "/api/blade-runner/tests":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "categories": BLADE_RUNNER_CATEGORIES,
                        "tests": [
                            {
                                "id": t["id"],
                                "name": t["name"],
                                "category": t["category"],
                                "difficulty": t["difficulty"],
                            }
                            for t in BLADE_RUNNER_TESTS
                        ],
                    },
                )
                return

            if path == "/api/runs":
                sort_by = (qs.get("sort") or ["score"])[0]
                group_by = (qs.get("group_by") or ["overall"])[0]
                pc = (qs.get("pc") or [""])[0].strip()
                suite = (qs.get("suite") or [""])[0].strip()
                config = (qs.get("config") or [""])[0].strip()
                query = (qs.get("q") or [""])[0].strip()
                date_from = (qs.get("from") or [""])[0].strip()
                date_to = (qs.get("to") or [""])[0].strip()

                runs = store.list_runs(
                    sort_by=sort_by,
                    pc=pc,
                    suite=suite,
                    config=config,
                    query=query,
                    date_from=date_from,
                    date_to=date_to,
                )
                sections = store.list_ranked_sections(
                    group_by=group_by,
                    sort_by=sort_by,
                    pc=pc,
                    suite=suite,
                    config=config,
                    query=query,
                    date_from=date_from,
                    date_to=date_to,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "runs": runs,
                        "sections": sections,
                        "group_by": group_by,
                        "filters": store.get_filter_options(),
                    },
                )
                return

            if path == "/api/compare":
                id_a = (qs.get("a") or [""])[0].strip()
                id_b = (qs.get("b") or [""])[0].strip()
                if not id_a or not id_b:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Provide ?a=<run_id>&b=<run_id>"})
                    return
                try:
                    self._send_json(HTTPStatus.OK, store.compare_runs(id_a, id_b))
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return

            if path == "/api/insights":
                pc = (qs.get("pc") or [""])[0].strip()
                suite = (qs.get("suite") or [""])[0].strip()
                config = (qs.get("config") or [""])[0].strip()
                query = (qs.get("q") or [""])[0].strip()
                date_from = (qs.get("from") or [""])[0].strip()
                date_to = (qs.get("to") or [""])[0].strip()

                hw = collect_system_telemetry()
                all_runs = store.list_runs(sort_by="score")
                gpu = hw.get("gpu") or {}
                local_pc_name = normalize_pc_name(
                    DEFAULT_TARGETS[0]["name"] if DEFAULT_TARGETS else hw.get("hostname", "Local PC")
                )
                local_runs = [r for r in all_runs if r.get("pc_name", "").lower() == local_pc_name.lower()]
                top = local_runs[0] if local_runs else (all_runs[0] if all_runs else {})
                now_iso = datetime.now(timezone.utc).isoformat()
                now_local = format_timestamp_local(now_iso)
                synthetic = {
                    "node_name": local_pc_name,
                    "pc_name": local_pc_name,
                    "created_at": now_iso,
                    "pp_tps": top.get("pp_tps", 0),
                    "tg_tps": top.get("tg_tps", 0),
                    "ttft_ms": top.get("ttft_ms", 0),
                    "backend": top.get("backend", ""),
                    "gpu_name": gpu.get("name"),
                    "vram_used_mib": gpu.get("vram_used_mib"),
                    "vram_total_mib": gpu.get("vram_total_mib"),
                    "gpu_temp_c": gpu.get("temp_c"),
                    "gpu_power_w": gpu.get("power_w"),
                    "gpu_util_pct": gpu.get("util_pct"),
                    "pcie_width": gpu.get("pcie_width"),
                    "pcie_width_max": gpu.get("pcie_width_max"),
                    "ram_total_gb": hw.get("ram_total_gb"),
                    "swap_used_mb": hw.get("swap_used_mb"),
                }
                run_advice = store.list_advice_history(
                    pc=pc,
                    suite=suite,
                    config=config,
                    query=query,
                    date_from=date_from,
                    date_to=date_to,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "hardware": hw,
                        "local_pc_name": local_pc_name,
                        "analyzed_at": now_iso,
                        "analyzed_at_local": now_local,
                        "top_run": top,
                        "rig_tips": generate_run_insights(synthetic),
                        "run_advice": run_advice,
                        "filters": store.get_filter_options(),
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_DELETE(self) -> None:
            path = urlparse(self.path).path
            if path.startswith("/api/runs/"):
                run_id = path[len("/api/runs/") :].strip("/")
                ok = store.delete_run(run_id)
                if ok:
                    self._send_json(HTTPStatus.OK, {"deleted": run_id})
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Run not found: {run_id}"})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON"})
                return

            if path == "/api/runs/hw-probe":
                hw = collect_system_telemetry()
                ram_bw = run_ram_bandwidth_probe(size_mb=128, loops=4)
                gpu = hw.get("gpu") or {}
                local_pc_name = normalize_pc_name(
                    DEFAULT_TARGETS[0]["name"] if DEFAULT_TARGETS else hw.get("hostname", "Local PC")
                )
                now_iso = datetime.now(timezone.utc).isoformat()
                now_local = format_timestamp_local(now_iso)
                tips = generate_run_insights({
                    "node_name": local_pc_name,
                    "pc_name": local_pc_name,
                    "created_at": now_iso,
                    "gpu_name": gpu.get("name"),
                    "vram_used_mib": gpu.get("vram_used_mib"),
                    "vram_total_mib": gpu.get("vram_total_mib"),
                    "gpu_temp_c": gpu.get("temp_c"),
                    "gpu_power_w": gpu.get("power_w"),
                    "pcie_width": gpu.get("pcie_width"),
                    "pcie_width_max": gpu.get("pcie_width_max"),
                    "ram_total_gb": hw.get("ram_total_gb"),
                    "swap_used_mb": hw.get("swap_used_mb"),
                })
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "hardware": hw,
                        "pc_name": local_pc_name,
                        "created_at": now_iso,
                        "timestamp_local": now_local,
                        "ram_bandwidth": ram_bw,
                        "tips": tips,
                    },
                )
                return

            if path == "/api/models/switch":
                profile_id = str(body.get("profile") or "").strip()
                target_url = str(body.get("target_url") or "").strip() or None
                if not profile_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing profile"})
                    return
                if not bench_lock.acquire(blocking=False):
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Cannot switch models while a benchmark is running."})
                    return
                try:
                    res = switch_local_ai_model(profile_id, dashboard_url=_resolve_dashboard_url(target_url))
                    self._send_json(HTTPStatus.OK, res)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                finally:
                    bench_lock.release()
                return

            if path == "/api/runs/benchmark":
                default_target_name = DEFAULT_TARGETS[0]["name"] if DEFAULT_TARGETS else "This PC"
                target_name = str(body.get("target_name") or default_target_name).strip()
                llm_url = str(body.get("llm_url") or "http://127.0.0.1:8080/v1").strip()
                suite = str(body.get("suite") or "standard").strip().lower()
                if suite not in ("quick", "standard", "heavy", "blade_runner"):
                    suite = "standard"
                thinking_mode = str(body.get("thinking_mode") or "off").strip().lower()
                if thinking_mode not in ("off", "low", "high"):
                    thinking_mode = "off"
                label = str(body.get("label") or "").strip()
                backend_override = str(body.get("backend") or "").strip()
                config_note = str(body.get("config_note") or "").strip()

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def _emit(evt: dict[str, Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                if not bench_lock.acquire(blocking=False):
                    _emit({"type": "error", "error": "Another benchmark is already running. Wait for it to finish."})
                    return

                try:
                    _emit({"type": "status", "message": f"Starting {suite.upper()} suite on {target_name}..."})
                    rec = run_llm_benchmark_suite(
                        target_name=target_name,
                        llm_url=llm_url,
                        suite=suite,
                        label=label,
                        backend_override=backend_override,
                        config_note=config_note,
                        thinking_mode=thinking_mode,
                        on_progress=lambda msg: _emit({"type": "status", "message": msg}),
                        on_test_result=lambda tr: _emit({"type": "test_result", "test": tr}),
                    )
                    saved = store.save_run(rec)
                    rankings = store.get_blade_runner_rankings() if suite == "blade_runner" else None
                    _emit({"type": "done", "run": saved, "blade_rankings": rankings})
                except Exception as exc:
                    try:
                        _emit({"type": "error", "error": str(exc)})
                    except Exception:
                        pass
                finally:
                    bench_lock.release()
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    host = os.environ.get("TESTING_GROUNDS_HOST", "0.0.0.0")
    port = int(os.environ.get("TESTING_GROUNDS_PORT", "8790"))
    server = create_server(host=host, port=port)
    print(f"The Testing Grounds — GPU & LLM Testing running at http://{host}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
