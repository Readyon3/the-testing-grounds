from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Optional

def _build_default_targets() -> list[dict[str, str]]:
    pc_name = platform.node().strip() or "This PC"
    return [
        {
            "id": "local-llamacpp",
            "name": f"{pc_name} · llama.cpp (:8080)",
            "llm_url": os.environ.get("TG_LOCAL_LLM_URL", "http://127.0.0.1:8080/v1"),
            "hardware": "Local llama-server / Betelgeuse / KoboldCpp (OpenAI-compatible :8080)",
        },
        {
            "id": "local-ollama",
            "name": f"{pc_name} · Ollama (:11434)",
            "llm_url": "http://127.0.0.1:11434/v1",
            "hardware": "Local Ollama OpenAI-compatible API (:11434)",
        },
        {
            "id": "local-lmstudio",
            "name": f"{pc_name} · LM Studio (:1234)",
            "llm_url": "http://127.0.0.1:1234/v1",
            "hardware": "Local LM Studio Server (:1234)",
        },
        {
            "id": "local-vllm",
            "name": f"{pc_name} · vLLM / Custom (:8000)",
            "llm_url": "http://127.0.0.1:8000/v1",
            "hardware": "Local vLLM / SGLang / MLX / TabbyAPI (:8000)",
        },
    ]


DEFAULT_TARGETS: list[dict[str, str]] = _build_default_targets()

SHORT_PROMPT = (
    "Explain in 4 concise bullet points how GPU memory bandwidth and KV cache quantization "
    "affect local LLM token generation speed."
)

CODING_PROMPT_CHUNK = (
    "def evaluate_node_metrics(node_id: str, temp_c: float, vram_used_mb: int, vram_total_mb: int, tps: float) -> dict:\n"
    "    vram_pct = round((vram_used_mb / max(1, vram_total_mb)) * 100.0, 1)\n"
    "    status = 'thermal_warn' if temp_c >= 80 else ('vram_tight' if vram_pct >= 94 else 'healthy')\n"
    "    return {'node': node_id, 'temp_c': temp_c, 'vram_pct': vram_pct, 'tps': tps, 'status': status}\n\n"
)


def _short_gpu_name(name: str) -> str:
    s = name.strip()
    for prefix in ("NVIDIA GeForce ", "NVIDIA Quadro ", "NVIDIA Tesla ", "NVIDIA "):
        if s.startswith(prefix):
            return s[len(prefix):]
    return s


def collect_gpu_telemetry() -> dict[str, Any]:
    if not shutil.which("nvidia-smi"):
        return {"available": False, "name": "No NVIDIA GPU detected"}
    fields = [
        "index",
        "name",
        "driver_version",
        "memory.used",
        "memory.total",
        "memory.free",
        "temperature.gpu",
        "power.draw",
        "power.limit",
        "clocks.gr",
        "clocks.mem",
        "utilization.gpu",
        "pcie.link.gen.current",
        "pcie.link.gen.max",
        "pcie.link.width.current",
        "pcie.link.width.max",
    ]
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"available": False, "error": proc.stderr.strip() or "nvidia-smi failed"}

        def _num(val: str, as_int: bool = False) -> Optional[float | int]:
            try:
                f = float(val)
                return int(round(f)) if as_int else round(f, 2)
            except Exception:
                return None

        gpus: list[dict[str, Any]] = []
        for line in proc.stdout.strip().splitlines():
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < len(fields):
                continue
            gpus.append({
                "index": _num(parts[0], True),
                "name": parts[1],
                "short_name": _short_gpu_name(parts[1]),
                "driver": parts[2],
                "vram_used_mib": _num(parts[3], True),
                "vram_total_mib": _num(parts[4], True),
                "vram_free_mib": _num(parts[5], True),
                "temp_c": _num(parts[6], True),
                "power_w": _num(parts[7]),
                "power_limit_w": _num(parts[8]),
                "clock_gpu_mhz": _num(parts[9], True),
                "clock_mem_mhz": _num(parts[10], True),
                "util_pct": _num(parts[11], True),
                "pcie_gen": _num(parts[12], True),
                "pcie_gen_max": _num(parts[13], True),
                "pcie_width": _num(parts[14], True),
                "pcie_width_max": _num(parts[15], True),
            })

        if not gpus:
            return {"available": False, "error": "Unexpected nvidia-smi output"}

        primary = gpus[0]
        result: dict[str, Any] = {
            "available": True,
            "gpu_count": len(gpus),
            "gpus": gpus,
            "name": " + ".join(g["short_name"] for g in gpus) if len(gpus) > 1 else primary["name"],
            "driver": primary["driver"],
            "vram_used_mib": sum(g["vram_used_mib"] for g in gpus if g.get("vram_used_mib") is not None),
            "vram_total_mib": sum(g["vram_total_mib"] for g in gpus if g.get("vram_total_mib") is not None),
            "vram_free_mib": sum(g["vram_free_mib"] for g in gpus if g.get("vram_free_mib") is not None),
            "temp_c": max((g["temp_c"] for g in gpus if g.get("temp_c") is not None), default=None),
            "power_w": round(sum(g["power_w"] for g in gpus if g.get("power_w") is not None), 2),
            "power_limit_w": round(sum(g["power_limit_w"] for g in gpus if g.get("power_limit_w") is not None), 2),
            "clock_gpu_mhz": primary["clock_gpu_mhz"],
            "clock_mem_mhz": primary["clock_mem_mhz"],
            "util_pct": max((g["util_pct"] for g in gpus if g.get("util_pct") is not None), default=None),
            "pcie_gen": primary["pcie_gen"],
            "pcie_gen_max": primary["pcie_gen_max"],
            "pcie_width": primary["pcie_width"],
            "pcie_width_max": primary["pcie_width_max"],
        }
        return result
    except Exception as exc:
        return {"available": False, "error": str(exc)}


class GpuLoadSampler:
    """Background nvidia-smi sampler that captures real mid-run GPU power, util, and peak temps."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self._interval_s = max(0.2, float(interval_s))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: list[dict[str, Any]] = []

    def start(self) -> "GpuLoadSampler":
        if not shutil.which("nvidia-smi"):
            return self
        self._thread = threading.Thread(target=self._run, name="gpu-load-sampler", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            snap = collect_gpu_telemetry()
            if snap.get("available"):
                self._samples.append(snap)
            self._stop.wait(self._interval_s)

    def stop_and_merge(self, fallback_gpu: dict[str, Any]) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        merged = dict(fallback_gpu or {})
        if not self._samples:
            return merged
        # Prefer samples where at least one GPU was actively drawing load (>35W or util >0%)
        active = [
            s for s in self._samples
            if (s.get("util_pct") or 0) > 0 or (s.get("power_w") or 0.0) > 35.0
        ]
        pool = active or self._samples
        powers = [float(s["power_w"]) for s in pool if s.get("power_w") is not None]
        all_powers = [float(s["power_w"]) for s in self._samples if s.get("power_w") is not None]
        temps = [int(s["temp_c"]) for s in self._samples if s.get("temp_c") is not None]
        utils = [int(s["util_pct"]) for s in pool if s.get("util_pct") is not None]
        if powers:
            merged["power_w"] = round(sum(powers) / len(powers), 2)
        if all_powers:
            merged["peak_power_w"] = round(max(all_powers), 2)
        if temps:
            merged["temp_c"] = max(temps)
        if utils:
            merged["util_pct"] = int(round(sum(utils) / len(utils)))
        merged["sample_count"] = len(self._samples)
        return merged


def collect_system_telemetry() -> dict[str, Any]:
    cpu_model = platform.processor() or "Unknown CPU"
    threads = os.cpu_count() or 1
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass

    mem_total_mb = 0
    mem_avail_mb = 0
    swap_total_mb = 0
    swap_free_mb = 0
    try:
        with open("/proc/meminfo", encoding="utf-8", errors="replace") as f:
            kv: dict[str, int] = {}
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    toks = v.strip().split()
                    if toks and toks[0].isdigit():
                        kv[k] = int(toks[0])
            mem_total_mb = kv.get("MemTotal", 0) // 1024
            mem_avail_mb = kv.get("MemAvailable", 0) // 1024
            swap_total_mb = kv.get("SwapTotal", 0) // 1024
            swap_free_mb = kv.get("SwapFree", 0) // 1024
    except OSError:
        pass

    if mem_total_mb == 0 and os.name == "nt":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                mem_total_mb = int(stat.ullTotalPhys // (1024 * 1024))
                mem_avail_mb = int(stat.ullAvailPhys // (1024 * 1024))
                swap_total_mb = int(max(stat.ullTotalPageFile - stat.ullTotalPhys, 0) // (1024 * 1024))
                swap_free_mb = int(max(stat.ullAvailPageFile - stat.ullAvailPhys, 0) // (1024 * 1024))
        except Exception:
            pass

    return {
        "hostname": platform.node(),
        "os": platform.platform(),
        "cpu_model": cpu_model,
        "threads": threads,
        "ram_total_gb": round(mem_total_mb / 1024.0, 1),
        "ram_used_gb": round(max(0, mem_total_mb - mem_avail_mb) / 1024.0, 1),
        "ram_avail_gb": round(mem_avail_mb / 1024.0, 1),
        "swap_used_mb": max(0, swap_total_mb - swap_free_mb),
        "gpu": collect_gpu_telemetry(),
    }


def probe_llm_endpoint(llm_url: str, timeout: float = 2.0) -> dict[str, Any]:
    base = (llm_url or "").strip().rstrip("/")
    if not base:
        return {"online": False, "url": base, "model": None, "n_ctx": None}
    models_url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(models_url, headers={"User-Agent": "TheTestingGrounds/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        data = body.get("data") or []
        first = data[0] if data and isinstance(data[0], dict) else {}
        meta = first.get("meta") if isinstance(first.get("meta"), dict) else {}
        return {
            "online": True,
            "url": base,
            "model": first.get("id") or "unknown",
            "n_ctx": meta.get("n_ctx"),
            "size_gb": round(meta["size"] / (1024**3), 2) if isinstance(meta.get("size"), (int, float)) else None,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }
    except Exception as exc:
        return {"online": False, "url": base, "model": None, "n_ctx": None, "error": str(exc)}


def detect_local_backend(llm_url: str) -> str:
    if "127.0.0.1" not in llm_url and "localhost" not in llm_url:
        return "Remote LAN"
    if ":11434" in llm_url:
        return "Ollama (Local)"
    if ":1234" in llm_url:
        return "LM Studio (Local)"
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        return "Apple Metal / MLX" if platform.machine().lower() in ("arm64", "aarch64") else "macOS CPU / Metal"
    if shutil.which("nvidia-smi"):
        return "NVIDIA CUDA"
    if shutil.which("rocminfo"):
        return "AMD ROCm"
    return "Local GPU / CPU"


def run_ram_bandwidth_probe(size_mb: int = 128, loops: int = 4) -> dict[str, Any]:
    buf = bytearray(size_mb * 1024 * 1024)
    t0 = time.monotonic()
    for _ in range(loops):
        _ = bytes(buf)
    dt = max(1e-6, time.monotonic() - t0)
    total_gib = (size_mb * loops) / 1024.0
    # bytes(buf) reads + writes full buffer -> 2x bandwidth
    return {
        "copy_gib_s": round(total_gib / dt, 2),
        "est_rw_gib_s": round((2.0 * total_gib) / dt, 2),
        "elapsed_s": round(dt, 3),
    }


def _stream_completion(
    llm_url: str,
    prompt: str,
    max_tokens: int = 180,
    temperature: float = 0.2,
    timeout: int = 180,
) -> dict[str, Any]:
    base = llm_url.strip().rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    probe = probe_llm_endpoint(base, timeout=3.0)
    req_model = str(probe.get("model") or "auto")
    payload = {
        "model": req_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft_s: Optional[float] = None
    timings: dict[str, Any] = {}
    model_name = "unknown"
    chunks_seen = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                evt = json.loads(body)
            except json.JSONDecodeError:
                continue
            if evt.get("model"):
                model_name = str(evt["model"])
            if isinstance(evt.get("timings"), dict):
                timings = evt["timings"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if (delta.get("content") or delta.get("reasoning_content")) and ttft_s is None:
                    ttft_s = time.monotonic() - t0
                    chunks_seen += 1
                elif delta.get("content") or delta.get("reasoning_content"):
                    chunks_seen += 1

    wall_s = max(0.01, time.monotonic() - t0)
    pp_tps = float(timings.get("prompt_per_second") or 0.0)
    tg_tps = float(timings.get("predicted_per_second") or 0.0)
    prompt_n = int(timings.get("prompt_n") or max(1, len(prompt) // 4))
    pred_n = int(timings.get("predicted_n") or chunks_seen)
    if tg_tps <= 0.0 and pred_n > 0:
        gen_time = max(0.05, wall_s - (ttft_s or 0.0))
        tg_tps = pred_n / gen_time

    return {
        "model": model_name,
        "prompt_tokens": prompt_n,
        "gen_tokens": pred_n,
        "pp_tps": round(pp_tps, 2),
        "tg_tps": round(tg_tps, 2),
        "ttft_ms": round((ttft_s or wall_s) * 1000.0, 1),
        "wall_s": round(wall_s, 2),
    }


SUITE_LABELS: dict[str, str] = {
    "blade_runner": "The Blade Runner (11-Test Capability)",
    "quick": "Quick (Short TG + TTFT)",
    "standard": "Standard (Coding PP + TG)",
    "heavy": "Heavy (Long Coding Stress)",
}


def normalize_pc_name(node_name: str, fallback: str = "Unknown PC") -> str:
    """Extract canonical PC name (e.g. 'HP Z240 (New Rig · CUDA)' -> 'HP Z240')."""
    raw = " ".join(str(node_name or "").strip().split())
    if not raw:
        return fallback
    stripped = re.sub(r"\s*\([^)]*\)\s*$", "", raw).strip()
    return stripped or raw


def format_suite_label(suite: str) -> str:
    key = str(suite or "standard").strip().lower()
    return SUITE_LABELS.get(key, key.replace("_", " ").title())


def build_config_label(run: dict[str, Any]) -> str:
    """Build a human-readable hardware + backend + RAM configuration label for grouping."""
    explicit = str(run.get("configuration") or "").strip()
    if explicit:
        return explicit

    pc_name = normalize_pc_name(str(run.get("node_name") or ""))
    gpu = str(run.get("gpu_name") or "").strip()
    backend = str(run.get("backend") or "Unknown").strip()
    ram_total = run.get("ram_total_gb")
    config_note = str(run.get("config_note") or "").strip()

    parts: list[str] = []
    if gpu and gpu.lower() != "no nvidia gpu detected" and gpu.lower() not in (
        pc_name.lower(),
        str(run.get("node_name") or "").strip().lower(),
    ):
        parts.append(gpu)
    elif pc_name and pc_name != "Unknown PC":
        parts.append(pc_name)

    if backend:
        parts.append(backend)

    if ram_total is not None:
        try:
            ram_f = float(ram_total)
            if ram_f > 0:
                parts.append(f"{round(ram_f, 1):g} GiB RAM")
        except (TypeError, ValueError):
            pass

    if config_note:
        parts.append(config_note)

    return " · ".join(parts) if parts else "Default Configuration"


def parse_timestamp(ts: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 or date/time string into a local timezone-aware datetime."""
    raw = str(ts or "").strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    local_tz = datetime.now().astimezone().tzinfo
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=local_tz)
        return dt.astimezone(local_tz)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(raw, fmt)
            return dt.replace(tzinfo=local_tz)
        except ValueError:
            continue
    return None


def format_timestamp_local(ts: Optional[str]) -> str:
    dt = parse_timestamp(ts)
    if not dt:
        return str(ts or "Unknown time")
    tz_abbr = dt.tzname() or ""
    return f"{dt.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr}".strip()


def format_date_local(ts: Optional[str]) -> str:
    dt = parse_timestamp(ts)
    if not dt:
        return ""
    return dt.strftime("%Y-%m-%d")


def enrich_run_metadata(run: dict[str, Any]) -> dict[str, Any]:
    """Ensure a run dict has normalized PC, configuration, suite label, and local date/time fields."""
    rec = dict(run)
    node_name = str(rec.get("node_name") or "Unknown PC")
    rec["pc_name"] = str(rec.get("pc_name") or normalize_pc_name(node_name))
    rec["suite"] = str(rec.get("suite") or "standard").strip().lower()
    rec["suite_label"] = format_suite_label(rec["suite"])
    rec["configuration"] = build_config_label(rec)
    created_at = str(rec.get("created_at") or "")
    rec["timestamp_local"] = format_timestamp_local(created_at) if created_at else ""
    rec["date_local"] = format_date_local(created_at) if created_at else ""
    if not rec.get("insights"):
        rec["insights"] = generate_run_insights(rec)
    return rec


def compute_overall_score(pp_tps: float, tg_tps: float, ttft_ms: float) -> float:
    """Composite performance index balancing generation speed (60%), prompt eval (30%), and responsiveness (10%)."""
    tg_score = min(1000.0, tg_tps * 16.0)
    pp_score = min(1000.0, pp_tps * 0.9)
    ttft_s = max(0.05, ttft_ms / 1000.0)
    resp_score = min(200.0, 60.0 / ttft_s)
    return round((0.60 * tg_score) + (0.30 * pp_score) + (0.10 * resp_score), 1)


def generate_run_insights(run: dict[str, Any]) -> list[dict[str, str]]:
    """Generate actionable, hardware-grounded tuning insights and advice for a benchmark run."""
    tips: list[dict[str, str]] = []
    pp = float(run.get("pp_tps") or 0.0)
    tg = float(run.get("tg_tps") or 0.0)
    ttft_ms = float(run.get("ttft_ms") or 0.0)
    backend = str(run.get("backend") or "")
    pc_name = str(run.get("pc_name") or normalize_pc_name(str(run.get("node_name") or ""), fallback=""))
    created_at = str(run.get("created_at") or "")
    ts_local = format_timestamp_local(created_at) if created_at else ""
    gpu_temp = run.get("gpu_temp_c")
    gpu_power = run.get("gpu_power_w")
    gpu_peak_power = run.get("gpu_peak_power_w")
    gpu_util = run.get("gpu_util_pct")
    vram_used = run.get("vram_used_mib")
    vram_total = run.get("vram_total_mib")
    pcie_width = run.get("pcie_width")
    pcie_max = run.get("pcie_width_max")
    swap_mb = run.get("swap_used_mb")
    ram_total = run.get("ram_total_gb")

    if "vulkan" in backend.lower() and "nvidia" in str(run.get("gpu_name") or "").lower():
        tips.append({
            "level": "warn",
            "title": "Switch from Vulkan to Native CUDA",
            "detail": (
                f"This run used {backend} on an NVIDIA GPU ({pp:.1f} tok/s prompt eval). "
                "Native CUDA on Pascal/Turing/Ampere typically gives 4x–12x faster prompt eval and +15–30% faster generation."
            ),
        })

    if pp >= 450:
        tips.append({
            "level": "good",
            "title": "Blazing Prompt Processing",
            "detail": (
                f"At {pp:.1f} tok/s prompt eval, reading a 3,000-token code file takes ~{3000/pp:.1f}s — "
                "ideal for multi-round coding tools and F.O.A.F.O automation."
            ),
        })
    elif 0 < pp < 90 and "cpu" not in backend.lower():
        tips.append({
            "level": "warn",
            "title": "Prompt Eval Bottleneck",
            "detail": (
                f"Prompt eval is {pp:.1f} tok/s. Raise `-ub 1024`, enable FlashAttention (`-fa on`), "
                "and verify native CUDA is active instead of Vulkan or CPU fallback."
            ),
        })

    if pcie_width and pcie_max and int(pcie_width) < int(pcie_max):
        tips.append({
            "level": "crit",
            "title": f"PCIe Link Running Narrow (x{pcie_width} of x{pcie_max})",
            "detail": "Reseat GPU into the primary CPU-wired x16 slot to avoid hybrid CPU↔GPU offload stalls.",
        })

    if vram_used and vram_total and vram_total > 0:
        pct = (vram_used / vram_total) * 100.0
        if pct >= 96.0:
            tips.append({
                "level": "info",
                "title": f"VRAM Saturated ({vram_used}/{vram_total} MiB · {pct:.0f}%)",
                "detail": (
                    "GPU memory is packed full. Keep `-np 1` and `-ctk q8_0 -ctv q8_0` to maximize layers on GPU; "
                    "if you need >32k context, test `-ctk q4_0 -ctv q4_0` or a smaller quant."
                ),
            })
        elif pct < 75.0:
            tips.append({
                "level": "good",
                "title": f"Extra VRAM Headroom ({vram_total - vram_used} MiB Free)",
                "detail": "You have plenty of free VRAM — you can raise context (`-c 32768`+) or try a higher-precision quant (Q5_K_M / Q6_K) for sharper code accuracy.",
            })

    if gpu_util is not None and gpu_util < 60 and vram_used and vram_total and vram_used > 6000:
        tips.append({
            "level": "info",
            "title": f"Hybrid CPU+RAM Bandwidth Bound (GPU Util {gpu_util}%)",
            "detail": (
                "The GPU is waiting on CPU-offloaded MoE weights from system RAM. "
                "Symmetric Dual-Channel RAM (matched pairs across Channel A & B) and `--load-mode none` maximize hybrid MoE tok/s."
            ),
        })

    if gpu_temp is not None:
        if gpu_temp >= 82:
            tips.append({
                "level": "crit",
                "title": f"High GPU Temperature ({gpu_temp}°C)",
                "detail": "Approaching thermal throttle. Increase case airflow or set an aggressive fan curve above 70°C.",
            })
        elif gpu_temp <= 65:
            pwr_str = (
                f"{gpu_power} W avg / {gpu_peak_power} W peak"
                if (gpu_power is not None and gpu_peak_power is not None)
                else f"{gpu_power or '?'} W"
            )
            tips.append({
                "level": "good",
                "title": f"Excellent Cooling Headroom ({gpu_temp}°C)",
                "detail": f"Running cool at {gpu_temp}°C ({pwr_str}). Sustained multi-minute coding loops won't thermal throttle.",
            })

    if swap_mb is not None and swap_mb > 256:
        tips.append({
            "level": "warn",
            "title": f"System Swapping Detected ({swap_mb} MiB Swap Used)",
            "detail": "Close heavy browser tabs (use Chromium --app mode!) or reduce context window so model weights never touch disk swap.",
        })

    if ram_total and 18.0 <= float(ram_total) <= 21.0:
        tips.append({
            "level": "info",
            "title": "Intel Flex-Mode RAM (20 GB)",
            "detail": "First 16 GB runs Dual-Channel while the top 4 GB is Single-Channel. Replacing one 4 GB stick on Channel A with an 8 GB stick unlocks 24 GB symmetric Dual-Channel.",
        })

    if ttft_ms > 8000:
        tips.append({
            "level": "info",
            "title": f"Slow Time-To-First-Token ({ttft_ms/1000:.1f}s)",
            "detail": "High TTFT comes from cold prompt evaluation or slow CPU layers. Keep prompt caching warm and use smaller models (9B) for snappy everyday chat.",
        })

    if tg >= 25:
        tips.append({
            "level": "good",
            "title": f"Faster Than Reading Speed ({tg:.1f} tok/s)",
            "detail": "Above ~20 tok/s feels instant for interactive coding and streaming chat.",
        })
    elif 0 < tg < 6:
        tips.append({
            "level": "info",
            "title": f"Edge / CPU-Class Speed ({tg:.1f} tok/s)",
            "detail": "Great for low-power triage, watchdog duties, or background peer swarm subtasks — delegate heavy multi-file coding to Z240.",
        })

    if not tips:
        tips.append({
            "level": "good",
            "title": "Balanced Performance Profile",
            "detail": "Metrics look healthy with no obvious hardware or software bottlenecks detected.",
        })
    if pc_name or ts_local:
        for t in tips:
            if pc_name:
                t["pc_name"] = pc_name
            if created_at:
                t["created_at"] = created_at
            if ts_local:
                t["timestamp_local"] = ts_local
    return tips


def run_llm_benchmark_suite(
    *,
    target_name: str,
    llm_url: str,
    suite: str = "standard",
    label: str = "",
    backend_override: str = "",
    config_note: str = "",
    thinking_mode: str = "off",
    on_progress: Optional[Callable[[str], None]] = None,
    on_test_result: Optional[Callable[[dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    if str(suite or "").strip().lower() == "blade_runner":
        from blade_runner import run_blade_runner_suite

        return run_blade_runner_suite(
            target_name=target_name,
            llm_url=llm_url,
            label=label,
            backend_override=backend_override,
            config_note=config_note,
            thinking_mode=thinking_mode,
            on_progress=on_progress,
            on_test_result=on_test_result,
        )
    emit = on_progress or (lambda _msg: None)
    emit(f"Probing {target_name} ({llm_url})...")
    probe = probe_llm_endpoint(llm_url, timeout=4.0)
    if not probe.get("online"):
        raise RuntimeError(f"LLM endpoint unreachable at {llm_url}: {probe.get('error', 'offline')}")

    sys_before = collect_system_telemetry()
    is_local = ("127.0.0.1" in llm_url) or ("localhost" in llm_url)
    backend = backend_override.strip() or detect_local_backend(llm_url)

    sampler = GpuLoadSampler(interval_s=0.5).start() if is_local else None
    try:
        emit(f"Model detected: {probe['model']} (ctx={probe.get('n_ctx') or 'auto'}). Running Short TG test...")
        short_res = _stream_completion(llm_url, SHORT_PROMPT, max_tokens=160 if suite == "quick" else 200)
        emit(f"Short test done: {short_res['tg_tps']} tok/s gen, TTFT {short_res['ttft_ms']} ms.")

        long_res = short_res
        if suite in ("standard", "heavy"):
            reps = 24 if suite == "standard" else 48
            long_prompt = (
                "Analyze this Python hardware monitoring snippet and give 3 crisp engineering improvements:\n\n"
                + (CODING_PROMPT_CHUNK * reps)
            )
            emit(f"Running Long Coding Prompt Eval ({suite}, ~{reps * 45} tokens)...")
            long_res = _stream_completion(llm_url, long_prompt, max_tokens=180 if suite == "standard" else 260)
            emit(f"Long test done: {long_res['pp_tps']} tok/s PP, {long_res['tg_tps']} tok/s TG.")
    finally:
        sys_after = collect_system_telemetry() if is_local else sys_before
        raw_gpu = sys_after.get("gpu", {}) if is_local else {}
        gpu = sampler.stop_and_merge(raw_gpu) if sampler is not None else raw_gpu
    ram_bw = run_ram_bandwidth_probe(size_mb=64, loops=2) if is_local else {}

    pp_tps = max(long_res["pp_tps"], short_res["pp_tps"])
    tg_tps = round((short_res["tg_tps"] + long_res["tg_tps"]) / 2.0, 2) if suite != "quick" else short_res["tg_tps"]
    ttft_ms = short_res["ttft_ms"]
    power_w = gpu.get("power_w") if is_local else None
    tps_per_watt = round(tg_tps / power_w, 3) if (power_w and power_w > 1.0) else None
    score = compute_overall_score(pp_tps, tg_tps, ttft_ms)

    created_at = datetime.now(timezone.utc).isoformat()
    run_record: dict[str, Any] = {
        "created_at": created_at,
        "label": label.strip() or f"{target_name} · {probe['model']} ({suite})",
        "node_name": target_name,
        "pc_name": normalize_pc_name(target_name),
        "llm_url": llm_url,
        "model": str(probe.get("model") or short_res.get("model") or "unknown"),
        "backend": backend,
        "suite": suite,
        "suite_label": format_suite_label(suite),
        "config_note": config_note.strip(),
        "n_ctx": probe.get("n_ctx"),
        "pp_tps": round(pp_tps, 2),
        "tg_tps": round(tg_tps, 2),
        "short_tg_tps": short_res["tg_tps"],
        "long_tg_tps": long_res["tg_tps"],
        "ttft_ms": ttft_ms,
        "prompt_tokens": long_res["prompt_tokens"],
        "gen_tokens": short_res["gen_tokens"] + (long_res["gen_tokens"] if suite != "quick" else 0),
        "wall_s": round(short_res["wall_s"] + (long_res["wall_s"] if suite != "quick" else 0.0), 2),
        "score": score,
        "gpu_name": gpu.get("name") if is_local else target_name,
        "vram_used_mib": gpu.get("vram_used_mib") if is_local else None,
        "vram_total_mib": gpu.get("vram_total_mib") if is_local else None,
        "gpu_temp_c": gpu.get("temp_c") if is_local else None,
        "gpu_power_w": power_w,
        "gpu_peak_power_w": gpu.get("peak_power_w") if is_local else None,
        "gpu_util_pct": gpu.get("util_pct") if is_local else None,
        "clock_gpu_mhz": gpu.get("clock_gpu_mhz") if is_local else None,
        "clock_mem_mhz": gpu.get("clock_mem_mhz") if is_local else None,
        "pcie_width": gpu.get("pcie_width") if is_local else None,
        "pcie_width_max": gpu.get("pcie_width_max") if is_local else None,
        "ram_total_gb": sys_after.get("ram_total_gb") if is_local else None,
        "ram_used_gb": sys_after.get("ram_used_gb") if is_local else None,
        "swap_used_mb": sys_after.get("swap_used_mb") if is_local else None,
        "ram_bw_gibs": ram_bw.get("est_rw_gib_s") if is_local else None,
        "tps_per_watt": tps_per_watt,
        "is_baseline": False,
    }
    run_record["configuration"] = build_config_label(run_record)
    run_record["timestamp_local"] = format_timestamp_local(created_at)
    run_record["date_local"] = format_date_local(created_at)
    run_record["insights"] = generate_run_insights(run_record)
    return run_record
