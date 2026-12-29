from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from benchmarks import (
    compute_overall_score,
    enrich_run_metadata,
    format_suite_label,
    generate_run_insights,
    parse_timestamp,
)

SEED_BASELINES: list[dict[str, Any]] = [
    {
        "id": "base-z240-1070-35b-vk",
        "created_at": "2026-12-13T03:30:00Z",
        "label": "HP Z240 · GTX 1070 16GB (Vulkan) · Qwen3.6-35B",
        "node_name": "HP Z240 (Old Rig)",
        "llm_url": "http://127.0.0.1:8080/v1",
        "model": "Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
        "backend": "Vulkan",
        "suite": "standard",
        "n_ctx": 32768,
        "pp_tps": 88.7,
        "tg_tps": 18.8,
        "short_tg_tps": 19.1,
        "long_tg_tps": 18.5,
        "ttft_ms": 1450.0,
        "prompt_tokens": 1200,
        "gen_tokens": 380,
        "wall_s": 34.0,
        "gpu_name": "NVIDIA GeForce GTX 1070",
        "vram_used_mib": 7876,
        "vram_total_mib": 8192,
        "gpu_temp_c": 61,
        "gpu_power_w": 72.0,
        "gpu_util_pct": 45,
        "clock_gpu_mhz": 1885,
        "clock_mem_mhz": 4004,
        "pcie_width": 16,
        "pcie_width_max": 16,
        "ram_total_gb": 15.6,
        "ram_used_gb": 9.7,
        "swap_used_mb": 682,
        "is_baseline": True,
    },
    {
        "id": "base-z240-1070-9b-vk",
        "created_at": "2026-12-13T03:35:00Z",
        "label": "HP Z240 · GTX 1070 16GB (Vulkan) · Qwen3.5-9B",
        "node_name": "HP Z240 (Old Rig)",
        "llm_url": "http://127.0.0.1:8080/v1",
        "model": "Qwen3.5-9B-Q4_K_M.gguf",
        "backend": "Vulkan",
        "suite": "standard",
        "n_ctx": 16384,
        "pp_tps": 52.0,
        "tg_tps": 26.3,
        "short_tg_tps": 26.5,
        "long_tg_tps": 26.1,
        "ttft_ms": 1240.0,
        "prompt_tokens": 1200,
        "gen_tokens": 380,
        "wall_s": 28.0,
        "gpu_name": "NVIDIA GeForce GTX 1070",
        "vram_used_mib": 5800,
        "vram_total_mib": 8192,
        "gpu_temp_c": 63,
        "gpu_power_w": 95.0,
        "gpu_util_pct": 95,
        "clock_gpu_mhz": 1885,
        "clock_mem_mhz": 4004,
        "pcie_width": 16,
        "pcie_width_max": 16,
        "ram_total_gb": 15.6,
        "ram_used_gb": 4.8,
        "swap_used_mb": 120,
        "is_baseline": True,
    },
    {
        "id": "base-z240-1080-35b-vk",
        "created_at": "2026-12-15T02:05:00Z",
        "label": "HP Z240 · GTX 1080 20GB (Vulkan) · Qwen3.6-35B",
        "node_name": "HP Z240 (New Rig · Vulkan)",
        "llm_url": "http://127.0.0.1:8080/v1",
        "model": "Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
        "backend": "Vulkan",
        "suite": "standard",
        "n_ctx": 32768,
        "pp_tps": 50.5,
        "tg_tps": 17.35,
        "short_tg_tps": 17.6,
        "long_tg_tps": 17.1,
        "ttft_ms": 2380.0,
        "prompt_tokens": 1228,
        "gen_tokens": 380,
        "wall_s": 48.6,
        "gpu_name": "NVIDIA GeForce GTX 1080",
        "vram_used_mib": 8012,
        "vram_total_mib": 8192,
        "gpu_temp_c": 52,
        "gpu_power_w": 60.5,
        "gpu_util_pct": 37,
        "clock_gpu_mhz": 1987,
        "clock_mem_mhz": 5005,
        "pcie_width": 16,
        "pcie_width_max": 16,
        "ram_total_gb": 19.5,
        "ram_used_gb": 8.9,
        "swap_used_mb": 0,
        "is_baseline": True,
    },
    {
        "id": "base-z240-1080-9b-vk",
        "created_at": "2026-12-15T02:06:00Z",
        "label": "HP Z240 · GTX 1080 20GB (Vulkan) · Qwen3.5-9B",
        "node_name": "HP Z240 (New Rig · Vulkan)",
        "llm_url": "http://127.0.0.1:8080/v1",
        "model": "Qwen3.5-9B-Q4_K_M.gguf",
        "backend": "Vulkan",
        "suite": "standard",
        "n_ctx": 32768,
        "pp_tps": 52.6,
        "tg_tps": 24.3,
        "short_tg_tps": 24.3,
        "long_tg_tps": 24.3,
        "ttft_ms": 2030.0,
        "prompt_tokens": 1224,
        "gen_tokens": 380,
        "wall_s": 40.9,
        "gpu_name": "NVIDIA GeForce GTX 1080",
        "vram_used_mib": 5930,
        "vram_total_mib": 8192,
        "gpu_temp_c": 57,
        "gpu_power_w": 93.2,
        "gpu_util_pct": 96,
        "clock_gpu_mhz": 1974,
        "clock_mem_mhz": 5005,
        "pcie_width": 16,
        "pcie_width_max": 16,
        "ram_total_gb": 19.5,
        "ram_used_gb": 5.2,
        "swap_used_mb": 0,
        "is_baseline": True,
    },
    {
        "id": "base-z240-1080-35b-cuda",
        "created_at": "2026-12-15T02:34:00Z",
        "label": "HP Z240 · GTX 1080 20GB (Native CUDA) · Qwen3.6-35B",
        "node_name": "HP Z240 (New Rig · CUDA)",
        "llm_url": "http://127.0.0.1:8080/v1",
        "model": "Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
        "backend": "Native CUDA",
        "suite": "standard",
        "n_ctx": 32768,
        "pp_tps": 582.7,
        "tg_tps": 20.35,
        "short_tg_tps": 20.9,
        "long_tg_tps": 19.8,
        "ttft_ms": 2100.0,
        "prompt_tokens": 1224,
        "gen_tokens": 380,
        "wall_s": 24.1,
        "gpu_name": "NVIDIA GeForce GTX 1080",
        "vram_used_mib": 7980,
        "vram_total_mib": 8192,
        "gpu_temp_c": 56,
        "gpu_power_w": 68.0,
        "gpu_util_pct": 52,
        "clock_gpu_mhz": 1974,
        "clock_mem_mhz": 4513,
        "pcie_width": 16,
        "pcie_width_max": 16,
        "ram_total_gb": 19.5,
        "ram_used_gb": 9.1,
        "swap_used_mb": 0,
        "is_baseline": True,
    },
    {
        "id": "base-z240-1080-9b-cuda",
        "created_at": "2026-12-15T02:34:20Z",
        "label": "HP Z240 · GTX 1080 20GB (Native CUDA) · Qwen3.5-9B",
        "node_name": "HP Z240 (New Rig · CUDA)",
        "llm_url": "http://127.0.0.1:8080/v1",
        "model": "Qwen3.5-9B-Q4_K_M.gguf",
        "backend": "Native CUDA",
        "suite": "standard",
        "n_ctx": 32768,
        "pp_tps": 663.6,
        "tg_tps": 29.4,
        "short_tg_tps": 29.5,
        "long_tg_tps": 29.3,
        "ttft_ms": 135.0,
        "prompt_tokens": 1224,
        "gen_tokens": 380,
        "wall_s": 14.9,
        "gpu_name": "NVIDIA GeForce GTX 1080",
        "vram_used_mib": 6154,
        "vram_total_mib": 8192,
        "gpu_temp_c": 58,
        "gpu_power_w": 75.54,
        "gpu_util_pct": 97,
        "clock_gpu_mhz": 1974,
        "clock_mem_mhz": 4513,
        "pcie_width": 16,
        "pcie_width_max": 16,
        "ram_total_gb": 19.5,
        "ram_used_gb": 5.2,
        "swap_used_mb": 0,
        "is_baseline": True,
    },
    {
        "id": "base-pi4-qwen25-1.5b",
        "created_at": "2026-12-14T00:38:00Z",
        "label": "Raspberry Pi 4 8GB (ARM64 CPU) · Qwen2.5-1.5B",
        "node_name": "Raspberry Pi 4",
        "llm_url": "local://reference",
        "model": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "backend": "ARM64 CPU",
        "suite": "quick",
        "n_ctx": 8192,
        "pp_tps": 7.4,
        "tg_tps": 2.9,
        "short_tg_tps": 2.9,
        "long_tg_tps": 2.9,
        "ttft_ms": 1600.0,
        "prompt_tokens": 24,
        "gen_tokens": 48,
        "wall_s": 17.0,
        "gpu_name": "Cortex-A72 (4-core ARM64)",
        "vram_used_mib": None,
        "vram_total_mib": None,
        "gpu_temp_c": None,
        "gpu_power_w": 6.5,
        "gpu_util_pct": None,
        "ram_total_gb": 7.6,
        "ram_used_gb": 2.1,
        "swap_used_mb": 0,
        "is_baseline": True,
    },
]


class LeaderboardStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._seed_if_empty()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    label TEXT NOT NULL,
                    node_name TEXT NOT NULL,
                    model TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    suite TEXT NOT NULL,
                    score REAL NOT NULL,
                    pp_tps REAL NOT NULL,
                    tg_tps REAL NOT NULL,
                    ttft_ms REAL NOT NULL,
                    tps_per_watt REAL,
                    is_baseline INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL
                )
                """
            )

    def _seed_if_empty(self) -> None:
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM benchmark_runs").fetchone()[0]
        if count > 0:
            return
        for item in SEED_BASELINES:
            rec = dict(item)
            rec["score"] = compute_overall_score(rec["pp_tps"], rec["tg_tps"], rec["ttft_ms"])
            pw = rec.get("gpu_power_w")
            rec["tps_per_watt"] = round(rec["tg_tps"] / pw, 3) if (pw and pw > 0) else None
            rec["insights"] = generate_run_insights(rec)
            self.save_run(rec)

    def save_run(self, run: dict[str, Any]) -> dict[str, Any]:
        rec = dict(run)
        run_id = str(rec.get("id") or f"run-{uuid.uuid4().hex[:10]}")
        created_at = str(rec.get("created_at") or datetime.now(timezone.utc).isoformat())
        rec["id"] = run_id
        rec["created_at"] = created_at
        if "score" not in rec or rec["score"] is None:
            rec["score"] = compute_overall_score(
                float(rec.get("pp_tps") or 0),
                float(rec.get("tg_tps") or 0),
                float(rec.get("ttft_ms") or 1000),
            )
        if not rec.get("insights"):
            rec["insights"] = generate_run_insights(rec)
        rec = enrich_run_metadata(rec)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO benchmark_runs
                (id, created_at, label, node_name, model, backend, suite, score, pp_tps, tg_tps, ttft_ms, tps_per_watt, is_baseline, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    created_at,
                    str(rec.get("label", run_id)),
                    str(rec.get("node_name", "Local")),
                    str(rec.get("model", "unknown")),
                    str(rec.get("backend", "unknown")),
                    str(rec.get("suite", "standard")),
                    float(rec["score"]),
                    float(rec.get("pp_tps") or 0.0),
                    float(rec.get("tg_tps") or 0.0),
                    float(rec.get("ttft_ms") or 0.0),
                    float(rec["tps_per_watt"]) if rec.get("tps_per_watt") is not None else None,
                    1 if rec.get("is_baseline") else 0,
                    json.dumps(rec),
                ),
            )
        return rec

    @staticmethod
    def _matches_filters(
        item: dict[str, Any],
        *,
        pc: str = "",
        suite: str = "",
        config: str = "",
        query: str = "",
        date_from: str = "",
        date_to: str = "",
    ) -> bool:
        if pc:
            pc_q = pc.strip().lower()
            pc_val = str(item.get("pc_name") or "").lower()
            node_val = str(item.get("node_name") or "").lower()
            if pc_q != pc_val and pc_q not in pc_val and pc_q not in node_val:
                return False

        if suite:
            if str(item.get("suite") or "").strip().lower() != suite.strip().lower():
                return False

        if config:
            cfg_q = config.strip().lower()
            cfg_val = str(item.get("configuration") or "").lower()
            if cfg_q != cfg_val and cfg_q not in cfg_val:
                return False

        if date_from or date_to:
            run_dt = parse_timestamp(item.get("created_at"))
            if run_dt is None:
                return False
            if date_from:
                dt_from = parse_timestamp(date_from)
                if dt_from is not None and run_dt < dt_from:
                    return False
            if date_to:
                raw_to = date_to.strip()
                dt_to = parse_timestamp(raw_to)
                if dt_to is not None:
                    # Date-only upper bound includes the entire day through 23:59:59.999999
                    if len(raw_to) == 10 and raw_to[4] == "-" and raw_to[7] == "-":
                        dt_to = dt_to.replace(hour=23, minute=59, second=59, microsecond=999999)
                    if run_dt > dt_to:
                        return False

        if query:
            terms = [t for t in query.strip().lower().split() if t]
            if terms:
                run_dt = parse_timestamp(item.get("created_at"))
                pretty_dt = run_dt.strftime("%b %d %Y %B %I:%M %p %H:%M:%S") if run_dt else ""
                insights_text = " ".join(
                    f"{t.get('title', '')} {t.get('detail', '')}" for t in (item.get("insights") or [])
                )
                haystack = " ".join(
                    str(x or "")
                    for x in (
                        item.get("id"),
                        item.get("label"),
                        item.get("pc_name"),
                        item.get("node_name"),
                        item.get("model"),
                        item.get("backend"),
                        item.get("suite"),
                        item.get("suite_label"),
                        item.get("configuration"),
                        item.get("config_note"),
                        item.get("gpu_name"),
                        item.get("created_at"),
                        item.get("timestamp_local"),
                        item.get("date_local"),
                        pretty_dt,
                        insights_text,
                    )
                ).lower()
                if not all(term in haystack for term in terms):
                    return False

        return True

    def list_runs(
        self,
        sort_by: str = "score",
        *,
        pc: str = "",
        suite: str = "",
        config: str = "",
        query: str = "",
        date_from: str = "",
        date_to: str = "",
    ) -> list[dict[str, Any]]:
        order_map = {
            "score": "score DESC",
            "tg_tps": "tg_tps DESC",
            "pp_tps": "pp_tps DESC",
            "ttft_ms": "ttft_ms ASC",
            "tps_per_watt": "COALESCE(tps_per_watt, 0) DESC",
            "recent": "created_at DESC",
        }
        order_sql = order_map.get(sort_by, "score DESC")
        with self._connect() as conn:
            rows = conn.execute(f"SELECT payload_json FROM benchmark_runs ORDER BY {order_sql}").fetchall()

        filtered: list[dict[str, Any]] = []
        for overall_idx, row in enumerate(rows, start=1):
            item = enrich_run_metadata(json.loads(row["payload_json"]))
            item["overall_rank"] = overall_idx
            if self._matches_filters(
                item,
                pc=pc,
                suite=suite,
                config=config,
                query=query,
                date_from=date_from,
                date_to=date_to,
            ):
                filtered.append(item)

        for idx, item in enumerate(filtered, start=1):
            item["rank"] = idx
        return filtered

    def list_ranked_sections(
        self,
        group_by: str = "suite",
        sort_by: str = "score",
        *,
        pc: str = "",
        suite: str = "",
        config: str = "",
        query: str = "",
        date_from: str = "",
        date_to: str = "",
    ) -> list[dict[str, Any]]:
        """Group matching runs into independently ranked sections by suite, pc, config, or overall."""
        mode = str(group_by or "overall").strip().lower()
        runs = self.list_runs(
            sort_by=sort_by,
            pc=pc,
            suite=suite,
            config=config,
            query=query,
            date_from=date_from,
            date_to=date_to,
        )
        if not runs:
            return []

        if mode == "overall":
            buckets: dict[str, list[dict[str, Any]]] = {"overall": runs}
        else:
            buckets = {}
            for r in runs:
                if mode == "suite":
                    key = str(r.get("suite") or "standard").lower()
                elif mode == "pc":
                    key = str(r.get("pc_name") or "Unknown PC")
                elif mode == "config":
                    key = str(r.get("configuration") or "Default Configuration")
                else:
                    key = "overall"
                buckets.setdefault(key, []).append(r)

        suite_order = {"blade_runner": 0, "heavy": 1, "standard": 2, "quick": 3}
        sections: list[dict[str, Any]] = []
        for key, items in buckets.items():
            ranked_items: list[dict[str, Any]] = []
            for sec_idx, r in enumerate(items, start=1):
                copy_r = dict(r)
                copy_r["section_rank"] = sec_idx
                copy_r["rank"] = sec_idx
                ranked_items.append(copy_r)

            if mode == "suite":
                title = format_suite_label(key)
                subtitle = f"Test Type: {key.upper()}"
            elif mode == "pc":
                title = key
                configs_seen = sorted({str(x.get("configuration") or "") for x in ranked_items if x.get("configuration")})
                subtitle = f"{len(configs_seen)} config(s) tested"
            elif mode == "config":
                title = key
                pcs_seen = sorted({str(x.get("pc_name") or "") for x in ranked_items if x.get("pc_name")})
                subtitle = "PCs: " + ", ".join(pcs_seen) if pcs_seen else "Configuration Leaderboard"
            else:
                title = "Overall Leaderboard"
                subtitle = "All matching benchmark runs"

            top_score = max(float(x.get("score") or 0.0) for x in ranked_items)
            best_tg = max(float(x.get("tg_tps") or 0.0) for x in ranked_items)
            best_pp = max(float(x.get("pp_tps") or 0.0) for x in ranked_items)
            latest_run = max(ranked_items, key=lambda x: str(x.get("created_at") or ""))

            sections.append(
                {
                    "key": key,
                    "group_by": mode,
                    "title": title,
                    "subtitle": subtitle,
                    "count": len(ranked_items),
                    "top_score": round(top_score, 1),
                    "best_tg_tps": round(best_tg, 2),
                    "best_pp_tps": round(best_pp, 2),
                    "latest_created_at": latest_run.get("created_at") or "",
                    "latest_timestamp_local": latest_run.get("timestamp_local") or "",
                    "runs": ranked_items,
                }
            )

        if mode == "suite":
            sections.sort(key=lambda s: (suite_order.get(s["key"], 99), s["title"]))
        elif sort_by == "recent":
            sections.sort(key=lambda s: s["latest_created_at"], reverse=True)
        else:
            sections.sort(key=lambda s: (s["top_score"], s["count"]), reverse=True)
        return sections

    def get_filter_options(self) -> dict[str, Any]:
        """Return distinct PCs, test types (suites), configurations, and dates present in storage."""
        runs = self.list_runs(sort_by="recent")
        pcs = sorted({str(r["pc_name"]) for r in runs if r.get("pc_name")})
        suite_order = {"blade_runner": 0, "heavy": 1, "standard": 2, "quick": 3}
        suites_raw = sorted(
            {str(r["suite"]) for r in runs if r.get("suite")},
            key=lambda s: (suite_order.get(s, 99), s),
        )
        suites = [{"key": s, "label": format_suite_label(s)} for s in suites_raw]
        configs = sorted({str(r["configuration"]) for r in runs if r.get("configuration")})
        dates = sorted({str(r["date_local"]) for r in runs if r.get("date_local")}, reverse=True)
        return {
            "pcs": pcs,
            "suites": suites,
            "configs": configs,
            "dates": dates,
        }

    def list_advice_history(
        self,
        *,
        pc: str = "",
        suite: str = "",
        config: str = "",
        query: str = "",
        date_from: str = "",
        date_to: str = "",
    ) -> list[dict[str, Any]]:
        """Return per-run tuning advice entries with PC name and date/time metadata, newest first."""
        runs = self.list_runs(
            sort_by="recent",
            pc=pc,
            suite=suite,
            config=config,
            query=query,
            date_from=date_from,
            date_to=date_to,
        )
        entries: list[dict[str, Any]] = []
        for r in runs:
            entries.append(
                {
                    "id": r["id"],
                    "label": r["label"],
                    "pc_name": r["pc_name"],
                    "node_name": r["node_name"],
                    "suite": r["suite"],
                    "suite_label": r["suite_label"],
                    "configuration": r["configuration"],
                    "model": r["model"],
                    "backend": r["backend"],
                    "n_ctx": r.get("n_ctx"),
                    "created_at": r["created_at"],
                    "timestamp_local": r["timestamp_local"],
                    "date_local": r["date_local"],
                    "score": r["score"],
                    "tg_tps": r["tg_tps"],
                    "pp_tps": r["pp_tps"],
                    "ttft_ms": r["ttft_ms"],
                    "gpu_name": r.get("gpu_name"),
                    "gpu_temp_c": r.get("gpu_temp_c"),
                    "gpu_power_w": r.get("gpu_power_w"),
                    "tps_per_watt": r.get("tps_per_watt"),
                    "is_baseline": bool(r.get("is_baseline")),
                    "insights": r.get("insights") or generate_run_insights(r),
                }
            )
        return entries

    def get_run(self, run_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM benchmark_runs WHERE id = ?", (run_id,)).fetchone()
        return enrich_run_metadata(json.loads(row["payload_json"])) if row else None

    def get_blade_runner_rankings(self) -> dict[str, Any]:
        """Rank all Blade Runner runs overall, by each capability category, and by total speed."""
        from blade_runner import BLADE_RUNNER_CATEGORIES, tier_for_score_100

        runs = [
            r
            for r in self.list_runs(sort_by="score")
            if str(r.get("suite") or "").lower() == "blade_runner" and isinstance(r.get("blade_runner"), dict)
        ]

        def _summary_entry(r: dict[str, Any]) -> dict[str, Any]:
            br = r["blade_runner"]
            cats = br.get("categories") or {}
            score_100 = float(br.get("overall_score_100") or r.get("score") or 0.0)
            return {
                "id": r["id"],
                "label": r.get("label"),
                "pc_name": r.get("pc_name") or r.get("node_name"),
                "model": r.get("model"),
                "backend": r.get("backend"),
                "configuration": r.get("configuration"),
                "created_at": r.get("created_at"),
                "timestamp_local": r.get("timestamp_local"),
                "thinking_mode": br.get("thinking_mode", "off"),
                "thinking_label": br.get("thinking_label", "Fast"),
                "overall_score_10": float(br.get("overall_score_10") or 0.0),
                "overall_score_100": score_100,
                "tier": tier_for_score_100(score_100),
                "total_time_s": float(br.get("total_time_s") or r.get("wall_s") or 0.0),
                "tg_tps": float(r.get("tg_tps") or 0.0),
                "tests_passed": int(br.get("tests_passed") or 0),
                "tests_total": int(br.get("tests_total") or 0),
                "categories": cats,
                "tests": br.get("tests") or [],
                "category_ranks": {},
            }

        entries = [_summary_entry(r) for r in runs]
        overall_sorted = sorted(
            entries,
            key=lambda e: (-e["overall_score_100"], e["total_time_s"]),
        )
        for idx, e in enumerate(overall_sorted, start=1):
            e["overall_rank"] = idx

        # Per-category rankings
        category_boards: dict[str, list[dict[str, Any]]] = {}
        for cat in BLADE_RUNNER_CATEGORIES:
            cid = cat["id"]
            cat_sorted = sorted(
                overall_sorted,
                key=lambda e: (
                    -float((e["categories"].get(cid) or {}).get("score_10") or 0.0),
                    float((e["categories"].get(cid) or {}).get("time_s") or 9999.0),
                    -e["overall_score_100"],
                ),
            )
            board: list[dict[str, Any]] = []
            for rank_i, e in enumerate(cat_sorted, start=1):
                e["category_ranks"][cid] = rank_i
                c_data = e["categories"].get(cid) or {}
                board.append(
                    {
                        "rank": rank_i,
                        "id": e["id"],
                        "label": e["label"],
                        "model": e["model"],
                        "pc_name": e["pc_name"],
                        "thinking_label": e["thinking_label"],
                        "score_10": float(c_data.get("score_10") or 0.0),
                        "score_100": float(c_data.get("score_100") or 0.0),
                        "verdict": c_data.get("verdict") or "",
                        "time_s": float(c_data.get("time_s") or 0.0),
                        "avg_tps": float(c_data.get("avg_tps") or e["tg_tps"]),
                        "passed": int(c_data.get("passed") or 0),
                        "total": int(c_data.get("total") or 0),
                        "overall_score_10": e["overall_score_10"],
                        "overall_rank": e["overall_rank"],
                        "timestamp_local": e["timestamp_local"],
                    }
                )
            category_boards[cid] = board

        # Fastest total time board
        fastest_sorted = sorted(
            overall_sorted,
            key=lambda e: (e["total_time_s"] if e["total_time_s"] > 0 else 99999.0, -e["overall_score_100"]),
        )
        fastest_board: list[dict[str, Any]] = []
        for rank_i, e in enumerate(fastest_sorted, start=1):
            e["speed_rank"] = rank_i
            fastest_board.append(
                {
                    "rank": rank_i,
                    "id": e["id"],
                    "label": e["label"],
                    "model": e["model"],
                    "pc_name": e["pc_name"],
                    "thinking_label": e["thinking_label"],
                    "total_time_s": e["total_time_s"],
                    "tg_tps": e["tg_tps"],
                    "overall_score_10": e["overall_score_10"],
                    "overall_score_100": e["overall_score_100"],
                    "overall_rank": e["overall_rank"],
                    "timestamp_local": e["timestamp_local"],
                }
            )

        # Best run per model name (for quick lookup badges inside Local AI Technician)
        by_model: dict[str, dict[str, Any]] = {}
        for e in overall_sorted:
            m = str(e.get("model") or "")
            if m and m not in by_model:
                by_model[m] = {
                    "id": e["id"],
                    "model": m,
                    "overall_rank": e["overall_rank"],
                    "total_runs": len(overall_sorted),
                    "overall_score_10": e["overall_score_10"],
                    "overall_score_100": e["overall_score_100"],
                    "tier": e["tier"],
                    "total_time_s": e["total_time_s"],
                    "tg_tps": e["tg_tps"],
                    "thinking_label": e["thinking_label"],
                    "category_ranks": e["category_ranks"],
                    "categories": e["categories"],
                    "timestamp_local": e["timestamp_local"],
                }

        return {
            "total_runs": len(overall_sorted),
            "categories_meta": BLADE_RUNNER_CATEGORIES,
            "overall": overall_sorted,
            "category_boards": category_boards,
            "fastest": fastest_board,
            "by_model": by_model,
        }

    def delete_run(self, run_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM benchmark_runs WHERE id = ?", (run_id,))
            return cur.rowcount > 0

    def compare_runs(self, id_a: str, id_b: str) -> dict[str, Any]:
        a = self.get_run(id_a)
        b = self.get_run(id_b)
        if not a or not b:
            raise KeyError("One or both benchmark run IDs were not found.")

        def _delta(va: Any, vb: Any, higher_is_better: bool = True) -> dict[str, Any]:
            if va is None or vb is None:
                return {"a": va, "b": vb, "pct": None, "ratio": None, "winner": "tie"}
            fa, fb = float(va), float(vb)
            pct = round(((fb - fa) / fa) * 100.0, 1) if fa != 0 else None
            ratio = round(fb / fa, 2) if fa != 0 else None
            if abs(fb - fa) < 1e-6:
                winner = "tie"
            elif higher_is_better:
                winner = "b" if fb > fa else "a"
            else:
                winner = "b" if fb < fa else "a"
            return {"a": fa, "b": fb, "pct": pct, "ratio": ratio, "winner": winner}

        metrics = {
            "score": _delta(a.get("score"), b.get("score"), True),
            "tg_tps": _delta(a.get("tg_tps"), b.get("tg_tps"), True),
            "pp_tps": _delta(a.get("pp_tps"), b.get("pp_tps"), True),
            "ttft_ms": _delta(a.get("ttft_ms"), b.get("ttft_ms"), False),
            "tps_per_watt": _delta(a.get("tps_per_watt"), b.get("tps_per_watt"), True),
            "gpu_temp_c": _delta(a.get("gpu_temp_c"), b.get("gpu_temp_c"), False),
            "gpu_power_w": _delta(a.get("gpu_power_w"), b.get("gpu_power_w"), False),
        }

        verdict_lines: list[str] = []
        tg_m = metrics["tg_tps"]
        pp_m = metrics["pp_tps"]
        if tg_m["pct"] is not None:
            direction = "faster" if tg_m["pct"] >= 0 else "slower"
            verdict_lines.append(
                f"Run B generates tokens {abs(tg_m['pct']):.1f}% {direction} ({tg_m['b']} vs {tg_m['a']} tok/s)."
            )
        if pp_m["ratio"] is not None and pp_m["pct"] is not None:
            direction = "faster" if pp_m["pct"] >= 0 else "slower"
            verdict_lines.append(
                f"Run B evaluates prompts {abs(pp_m['pct']):.1f}% {direction} ({pp_m['ratio']}x: {pp_m['b']} vs {pp_m['a']} tok/s)."
            )
        if metrics["gpu_power_w"]["a"] and metrics["gpu_power_w"]["b"]:
            p_diff = round(metrics["gpu_power_w"]["b"] - metrics["gpu_power_w"]["a"], 1)
            verdict_lines.append(
                f"Power draw changed by {'+' if p_diff > 0 else ''}{p_diff} W ({metrics['gpu_power_w']['b']} W vs {metrics['gpu_power_w']['a']} W)."
            )

        blade_diff: dict[str, Any] | None = None
        if isinstance(a.get("blade_runner"), dict) and isinstance(b.get("blade_runner"), dict):
            bra, brb = a["blade_runner"], b["blade_runner"]
            cat_diffs: dict[str, Any] = {}
            cats_a = bra.get("categories") or {}
            cats_b = brb.get("categories") or {}
            for cid in cats_a.keys() | cats_b.keys():
                ca = cats_a.get(cid) or {}
                cb = cats_b.get(cid) or {}
                cat_diffs[cid] = {
                    "label": cb.get("label") or ca.get("label") or cid,
                    "score": _delta(ca.get("score_10"), cb.get("score_10"), True),
                    "time_s": _delta(ca.get("time_s"), cb.get("time_s"), False),
                }
            blade_diff = {
                "overall_10": _delta(bra.get("overall_score_10"), brb.get("overall_score_10"), True),
                "total_time_s": _delta(bra.get("total_time_s"), brb.get("total_time_s"), False),
                "categories": cat_diffs,
            }
            s_diff = round((brb.get("overall_score_10") or 0) - (bra.get("overall_score_10") or 0), 2)
            t_diff = round((brb.get("total_time_s") or 0) - (bra.get("total_time_s") or 0), 1)
            verdict_lines.insert(
                0,
                f"Blade Runner Capability: Run B scored {brb.get('overall_score_10')}/10 vs Run A {bra.get('overall_score_10')}/10 "
                f"({'+' if s_diff >= 0 else ''}{s_diff}) in {brb.get('total_time_s')}s vs {bra.get('total_time_s')}s ({'+' if t_diff >= 0 else ''}{t_diff}s).",
            )

        return {
            "run_a": a,
            "run_b": b,
            "metrics": metrics,
            "blade_diff": blade_diff,
            "verdict": verdict_lines,
        }
