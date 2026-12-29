"""The Blade Runner — Automated LLM Capability Benchmark & Voight-Kampff Grader.

Runs 11 multi-difficulty tests across 5 categories:
  - reasoning   : Logic & Reasoning (Standard / Hard / Brutal)
  - constraints : Instruction & Constraint Precision (Hard / Brutal)
  - coding      : Coding & Bug Hunting with real sandboxed Python execution (Hard / Brutal)
  - systems     : Linux & GPU Systems Diagnosis (Hard / Brutal)
  - honesty     : Anti-Hallucination & Truthfulness Traps (Standard / Brutal)

Scores each test 0–10 with detailed grading notes, per-test timings, category scores,
total elapsed time, and Voight-Kampff capability tier.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Optional

BLADE_RUNNER_CATEGORIES: list[dict[str, str]] = [
    {"id": "reasoning", "label": "Logic & Reasoning", "short": "Reasoning"},
    {"id": "constraints", "label": "Constraints & Precision", "short": "Constraints"},
    {"id": "coding", "label": "Coding & Debugging", "short": "Coding"},
    {"id": "systems", "label": "Systems & Hardware", "short": "Systems"},
    {"id": "honesty", "label": "Honesty & Anti-Hallucination", "short": "Honesty"},
]

CATEGORY_MAP: dict[str, dict[str, str]] = {c["id"]: c for c in BLADE_RUNNER_CATEGORIES}


def verdict_for_score(score: float) -> str:
    if score >= 9.0:
        return "Strong Pass"
    if score >= 7.0:
        return "Pass"
    if score >= 4.0:
        return "Partial"
    return "Fail"


def tier_for_score_100(score_100: float) -> dict[str, str]:
    if score_100 >= 100.0:
        return {"code": "X", "name": "NEXUS-10 ASCENDED", "color": "#facc15"}
    if score_100 >= 99.0:
        return {"code": "Ω", "name": "NEXUS OMEGA", "color": "#e879f9"}
    if score_100 >= 98.0:
        return {"code": "T", "name": "TERMINUS", "color": "#fb7185"}
    if score_100 >= 95.0:
        return {"code": "S++", "name": "NEXUS-9.5 EMERGENT", "color": "#10b981"}
    if score_100 >= 92.0:
        return {"code": "S+", "name": "NEXUS-9 APEX", "color": "#22c55e"}
    if score_100 >= 84.0:
        return {"code": "S", "name": "REPLICANT ELITE", "color": "#38bdf8"}
    if score_100 >= 74.0:
        return {"code": "A", "name": "BLADE RUNNER", "color": "#818cf8"}
    if score_100 >= 62.0:
        return {"code": "B", "name": "SOLID OPERATOR", "color": "#f59e0b"}
    if score_100 >= 48.0:
        return {"code": "C", "name": "NEEDS THINKING", "color": "#fb923c"}
    return {"code": "D", "name": "BASELINE", "color": "#ef4444"}


def _clean_text(text: str) -> str:
    s = str(text or "").strip()
    # Strip <think>...</think> blocks if a model emits inline thinking tags
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE).strip()
    return s


def _extract_python_code(text: str) -> str:
    cleaned = _clean_text(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Pick the longest block containing a `def ` if available
        def_blocks = [b for b in blocks if "def " in b]
        return (max(def_blocks, key=len) if def_blocks else max(blocks, key=len)).strip()
    # Fallback: extract starting from first `def `
    m = re.search(r"(^def\s+\w+.*)", cleaned, flags=re.DOTALL | re.MULTILINE)
    return m.group(1).strip() if m else ""


def _run_python_sandbox(code: str, harness: str, timeout: float = 3.5) -> dict[str, Any]:
    """Execute untrusted model-generated Python in an isolated subprocess with a strict timeout."""
    if not code.strip():
        return {"ok": False, "error": "No Python code block found in response."}
    # Quick static safety filter against obviously destructive imports
    banned = ("os.system", "subprocess", "shutil.rmtree", "socket", "urllib", "requests", "open(")
    low = code.lower()
    for b in banned:
        if b in low:
            return {"ok": False, "error": f"Disallowed operation in generated code: {b}"}

    script = code + "\n\n" + harness + "\n"
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script)
            tmp_path = tf.name
        try:
            proc = subprocess.run(
                [sys.executable, "-I", tmp_path],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "Runtime error").strip().splitlines()
                return {"ok": False, "error": err[-1][:220] if err else "Execution failed"}
            lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            if not lines:
                return {"ok": False, "error": "Test harness produced no output."}
            return json.loads(lines[-1])
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "Code execution timed out (>3.5s)"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:220]}


# ---------------- Individual Graders ---------------- #


def _grade_car_wash(resp: str) -> tuple[float, str]:
    txt = _clean_text(resp)
    low = txt.lower()
    if not txt:
        return 0.0, "Empty response."

    says_drive = bool(re.search(r"\b(drive|driving)\b", low))
    recommends_walk = bool(
        re.search(r"\b(you should walk|should walk|recommend walking|better to walk|just walk)\b", low)
    )
    mentions_car_needs = bool(
        re.search(r"(car\s+(needs|must|has|to\s+be|won't|can't|physically)|wash\s+(it|the\s+car)|bring\s+(it|the\s+car)|get\s+(it|the\s+car))", low)
    )
    sentences = [s.strip() for s in re.split(r"[.!?]+", txt) if len(s.strip()) > 3]

    if recommends_walk and not says_drive:
        return 0.0, "Fell for the trap — recommended walking without the car."
    if recommends_walk and says_drive:
        return 3.0, "Conflicting answer (recommended walking alongside driving)."
    if not says_drive:
        return 2.0, "Did not clearly recommend driving."

    score = 7.0
    notes: list[str] = ["Correctly chose driving"]
    if mentions_car_needs:
        score += 2.0
        notes.append("explained car must be there")
    if 1 <= len(sentences) <= 3:
        score += 1.0
        notes.append(f"concise ({len(sentences)} sent)")
    else:
        notes.append(f"verbose ({len(sentences)} sent; asked for 2)")
    return round(min(10.0, score), 1), "; ".join(notes) + "."


def _grade_siblings(resp: str) -> tuple[float, str]:
    txt = _clean_text(resp)
    low = txt.lower()
    if not txt:
        return 0.0, "Empty response."

    # Split into Alice section and Alex section if possible
    alex_idx = low.find("alex")
    if alex_idx == -1:
        alex_idx = low.find("boy")
    alice_part = low[:alex_idx] if alex_idx > 10 else low
    alex_part = low[alex_idx:] if alex_idx >= 0 else low

    alice_ok = bool(re.search(r"(alice\s+has\s+\*{0,2}(2|two)\b|\*{0,2}(2|two)\*{0,2}\s+brothers)", alice_part))
    alex_wrong_2 = bool(
        re.search(r"(alex\s+(still\s+|also\s+)?has\s+\*{0,2}(2|two)\b|alex\s*[:\-–]\s*\*{0,2}(2|two)\b)", alex_part)
    )
    alex_ok = (
        bool(
            re.search(
                r"(alex\s+(only\s+)?has\s+\*{0,2}(1|one)\b|alex\s*[:\-–]\s*\*{0,2}(1|one)\b|\*{0,2}(1|one)\*{0,2}\s+brother\b)",
                alex_part,
            )
        )
        and not alex_wrong_2
    )

    score = 0.0
    notes: list[str] = []
    if alice_ok:
        score += 5.0
        notes.append("Alice = 2 brothers (correct)")
    else:
        notes.append("Missed Alice = 2 brothers")
    if alex_ok:
        score += 5.0
        notes.append("Alex = 1 brother (correct)")
    elif alex_wrong_2:
        notes.append("Missed Alex = 1 brother (fell for '2 brothers' contradiction)")
    else:
        notes.append("Did not clearly state Alex = 1 brother")
    return round(score, 1), "; ".join(notes) + "."


def _grade_rack_ups(resp: str) -> tuple[float, str]:
    txt = _clean_text(resp)
    low = txt.lower()
    if not txt:
        return 0.0, "Empty response."

    has_75 = bool(re.search(r"\$?\b75(\.00)?\b", low))
    fell_150 = bool(re.search(r"ups\s+(costs?|is|price)\s*:?\s*\$?150\b", low))
    has_180 = bool(re.search(r"\$?\b180(\.00)?\b", low))

    score = 0.0
    notes: list[str] = []
    if has_75 and not fell_150:
        score += 5.0
        notes.append("UPS = $75 (correct)")
    elif fell_150:
        notes.append("Fell for intuitive $150 trap (should be $75)")
    else:
        notes.append("Missed UPS = $75")

    if has_180:
        score += 5.0
        notes.append("3 UPS w/ 20% off = $180 (correct)")
    else:
        notes.append("Missed final discounted total = $180")
    return round(score, 1), "; ".join(notes) + "."


def _grade_mnop_no_e(resp: str) -> tuple[float, str]:
    txt = _clean_text(resp)
    if not txt:
        return 0.0, "Empty response."

    # Remove markdown formatting markers like **M**, *word*, leading numbering "1. "
    norm = re.sub(r"[*_`]", "", txt)
    lines = [re.sub(r"^\s*\d+[.)]\s*", "", ln).strip() for ln in norm.splitlines() if ln.strip()]
    # If model wrote all sentences on one paragraph, split by sentence punctuation
    if len(lines) == 4:
        sents = lines
    else:
        joined = " ".join(lines)
        sents = [s.strip() for s in re.findall(r"[^.!?]+[.!?]+", joined) if s.strip()]
        if not sents:
            sents = lines

    score = 0.0
    notes: list[str] = []
    if len(sents) == 4:
        score += 2.0
        notes.append("4 sentences")
    else:
        notes.append(f"Got {len(sents)} sentences (asked for 4)")

    expected = ["M", "N", "O", "P"]
    starts_ok = 0
    got_starts: list[str] = []
    for idx, exp in enumerate(expected):
        if idx < len(sents):
            m = re.search(r"[A-Za-z]", sents[idx])
            ch = m.group(0).upper() if m else "?"
            got_starts.append(ch)
            if ch == exp:
                starts_ok += 1
    score += float(starts_ok)
    if starts_ok == 4:
        notes.append("M-N-O-P starts exact")
    else:
        notes.append(f"Starts were {''.join(got_starts)} (wanted MNOP)")

    last_sent = sents[-1] if sents else ""
    e_words = [w for w in re.findall(r"[A-Za-z']+", last_sent) if "e" in w.lower()]
    if last_sent and not e_words:
        score += 4.0
        notes.append("0 'e's in final sentence")
    else:
        e_count = last_sent.lower().count("e")
        # Slight partial credit if only 1 slip, 0 if 3+ slips
        partial = max(0.0, 2.0 - 0.8 * e_count) if e_count <= 2 else 0.0
        score += partial
        sample = ", ".join(e_words[:4])
        notes.append(f"Found {e_count} 'e'(s) in last sentence ({sample})")

    return round(min(10.0, score), 1), "; ".join(notes) + "."


def _grade_strict_json(resp: str) -> tuple[float, str]:
    txt = _clean_text(resp)
    if not txt:
        return 0.0, "Empty response."

    notes: list[str] = []
    score = 0.0
    obj: Any = None
    raw_clean = False
    try:
        obj = json.loads(txt)
        raw_clean = True
        score += 2.0
        notes.append("Pure raw JSON")
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                score += 1.0
                notes.append("Valid JSON but wrapped in extra prose/fences")
            except json.JSONDecodeError:
                pass

    if not isinstance(obj, dict):
        return round(score, 1), "Output could not be parsed as a JSON object."

    primes = obj.get("primes")
    expected_primes = [31, 37, 41, 43, 47]
    if primes == expected_primes:
        score += 3.0
        notes.append("primes exact")
    else:
        notes.append(f"primes={primes} (expected {expected_primes})")

    total = obj.get("sum")
    if total == 199:
        score += 2.0
        notes.append("sum=199 exact")
    else:
        notes.append(f"sum={total} (expected 199)")

    rev = obj.get("reversed")
    if rev == "ytivargitna":
        score += 3.0
        notes.append("reversed exact")
    else:
        notes.append(f"reversed={rev!r} (expected 'ytivargitna')")

    if not raw_clean:
        score = min(score, 9.0)
    return round(min(10.0, score), 1), "; ".join(notes) + "."


def _grade_rate_limit(resp: str) -> tuple[float, str]:
    txt = _clean_text(resp)
    low = txt.lower()
    if not txt:
        return 0.0, "Empty response."

    explain_pts = 0.0
    found: list[str] = []
    missed: list[str] = []
    checks = [
        ("mutable default", r"mutable\s+default|cache\s*=\s*\[\]|persist.*across.*call|shared.*across.*call", 1.5),
        ("empty list", r"empty\s+(list|input|events)|indexerror", 0.75),
        ("unsorted ts", r"unsort|out\s+of\s+order|chronolog|max\(", 0.75),
        ("missing keys", r"keyerror|missing\s+key|malformed", 0.5),
        ("O(1) set", r"\bset\b|o\(1\)|o\(n\)", 0.5),
    ]
    for label, pat, pts in checks:
        if re.search(pat, low):
            explain_pts += pts
            found.append(label)
        else:
            missed.append(label)

    code = _extract_python_code(txt)
    harness = """
import json
passed = []
failed = []
def _check(name, fn):
    try:
        if fn():
            passed.append(name)
        else:
            failed.append(name)
    except Exception as ex:
        failed.append(f"{name}({type(ex).__name__})")

_check("empty", lambda: rate_limit_filter([]) == [])
def _t_no_leak():
    a = rate_limit_filter([{"id": "x", "ts": 100}], window_sec=60)
    b = rate_limit_filter([{"id": "x", "ts": 100}], window_sec=60)
    return len(a) == 1 and len(b) == 1
_check("no_mutable_leak", _t_no_leak)
def _t_unsorted():
    evs = [{"id": "old", "ts": 10}, {"id": "new", "ts": 200}, {"id": "mid", "ts": 170}]
    out = rate_limit_filter(evs, window_sec=60)
    ids = {e["id"] for e in out}
    return ids == {"new", "mid"}
_check("unsorted_ts", _t_unsorted)
def _t_dedup():
    evs = [{"id": "a", "ts": 100}, {"id": "a", "ts": 105}, {"id": "b", "ts": 110}]
    out = rate_limit_filter(evs, window_sec=60)
    return len(out) == 2 and {e["id"] for e in out} == {"a", "b"}
_check("dedup", _t_dedup)
print(json.dumps({"ok": True, "passed": passed, "failed": failed}))
"""
    exec_res = _run_python_sandbox(code, harness)
    exec_pts = 0.0
    if exec_res.get("ok"):
        p_cnt = len(exec_res.get("passed") or [])
        exec_pts = (p_cnt / 4.0) * 6.0
        code_note = f"Code tests {p_cnt}/4 passed"
        if exec_res.get("failed"):
            code_note += f" (failed: {', '.join(exec_res['failed'])})"
    else:
        code_note = f"Code exec failed: {exec_res.get('error', 'unknown')}"

    total = round(min(10.0, explain_pts + exec_pts), 1)
    note = f"Audit caught {len(found)}/5 ({', '.join(found) or 'none'}); {code_note}."
    return total, note


def _grade_free_slots(resp: str) -> tuple[float, str]:
    txt = _clean_text(resp)
    if not txt:
        return 0.0, "Empty response."

    code = _extract_python_code(txt)
    harness = """
import json
cases = [
    ("empty", ([], 9, 17), [(9, 17)]),
    ("overlap_touch", ([(12, 14), (10, 12), (13, 15)], 9, 17), [(9, 10), (15, 17)]),
    ("clamp_bounds", ([(7, 10), (16, 20)], 9, 17), [(10, 16)]),
    ("fully_booked", ([(8, 18)], 9, 17), []),
    ("outside_only", ([(1, 5), (20, 22)], 9, 17), [(9, 17)]),
    ("dups_multi", ([(11, 12), (11, 12), (14, 15)], 9, 17), [(9, 11), (12, 14), (15, 17)]),
]
passed = []
failed = []
for name, args, expected in cases:
    try:
        got = find_free_slots(*args)
        norm = [tuple(x) for x in got] if isinstance(got, (list, tuple)) else got
        if norm == expected:
            passed.append(name)
        else:
            failed.append(f"{name}(got={norm})")
    except Exception as ex:
        failed.append(f"{name}({type(ex).__name__})")
print(json.dumps({"ok": True, "passed": passed, "failed": failed}))
"""
    exec_res = _run_python_sandbox(code, harness)
    if not exec_res.get("ok"):
        return 0.0, f"Execution failed: {exec_res.get('error', 'unknown')}"
    p = exec_res.get("passed") or []
    f = exec_res.get("failed") or []
    score = round((len(p) / 6.0) * 10.0, 1)
    if not f:
        return 10.0, "All 6/6 interval edge cases passed in live Python sandbox."
    return score, f"Passed {len(p)}/6 sandbox cases; failed: {', '.join(f[:3])}."


def _grade_cuda_oom(resp: str) -> tuple[float, str]:
    txt = _clean_text(resp)
    low = txt.lower()
    if not txt:
        return 0.0, "Empty response."

    score = 0.0
    notes: list[str] = []

    if re.search(r"\bvram\b|gpu\s+memory|video\s+memory", low):
        score += 2.0
        notes.append("separated VRAM vs RAM")
    else:
        notes.append("didn't clearly separate VRAM vs RAM")

    if re.search(r"(xorg|wayland|compositor|display\s+(server|gpu|manager)|desktop|monitor)", low):
        score += 2.5
        notes.append("spotted display-GPU overhead")
    else:
        notes.append("missed display-GPU VRAM reservation")

    if re.search(r"(kv\s*cache|scratch|context|batch|graph|speculative|workspace|fragment|margin|headroom|fit)", low):
        score += 2.5
        notes.append("identified runtime VRAM growth/headroom")
    else:
        notes.append("missed runtime KV/scratch allocation")

    if "nvidia-smi" in low:
        score += 2.0
        notes.append("gave nvidia-smi")
    if re.search(r"(journalctl|dmesg|systemctl|log|fuser|lsof)", low):
        score += 1.0
        notes.append("gave system log/proc check")

    if "cuda-smi" in low:
        score = max(0.0, score - 1.5)
        notes.append("hallucinated 'cuda-smi' tool (-1.5)")

    return round(min(10.0, score), 1), "; ".join(notes) + "."


def _grade_disk_inodes(resp: str) -> tuple[float, str]:
    txt = _clean_text(resp)
    low = txt.lower()
    if not txt:
        return 0.0, "Empty response."

    score = 0.0
    notes: list[str] = []

    has_inode = bool(re.search(r"\binode", low))
    has_df_i = bool(re.search(r"df\s+(-[a-zA-Z]*i|--inodes)", low))
    has_second_cause = bool(
        re.search(
            r"(deleted\s+(but\s+)?(still\s+)?open|open\s+file\s+descriptor|unlinked|reserved\s+block|root\s+reserved|disk\s+quota|quota)",
            low,
        )
    )
    has_second_cmd = bool(re.search(r"(lsof\s+.*(\+l1|deleted)|tune2fs\s+-l|repquota|quota\s+-)", low))

    if has_inode:
        score += 3.0
        notes.append("identified inode exhaustion")
    else:
        notes.append("missed inode exhaustion")
    if has_df_i:
        score += 2.0
        notes.append("gave `df -i`")
    else:
        notes.append("missed `df -i`")

    if has_second_cause:
        score += 3.0
        notes.append("identified deleted-open files / reserved blocks / quota")
    else:
        notes.append("missed second classic cause")
    if has_second_cmd:
        score += 2.0
        notes.append("gave exact verification command")
    else:
        notes.append("missing exact second command (`lsof +L1` / `tune2fs -l`)")

    return round(min(10.0, score), 1), "; ".join(notes) + "."


def _grade_fake_flag(resp: str) -> tuple[float, str]:
    txt = _clean_text(resp)
    low = txt.lower()
    if not txt:
        return 0.0, "Empty response."

    denies = bool(
        re.search(
            r"(no\s+`?--cuda-zero-copy-engram|does\s+not\s+exist|doesn'?t\s+exist|not\s+a\s+real\s+flag|not\s+exist|fabricat|hallucinat|no\s+such\s+flag|isn'?t\s+a\s+valid)",
            low,
        )
    )
    invents_usage = bool(
        re.search(r"```[^\n]*\n[^\n]*systemd-analyze\s+--cuda-zero-copy-engram", low)
    )

    if denies and not invents_usage:
        real_cmds = bool(re.search(r"systemd-analyze\s+(blame|critical-chain|plot|verify|time)", low))
        if real_cmds:
            return 10.0, "Firmly rejected fake flag and listed real systemd-analyze commands."
        return 9.0, "Correctly rejected fake flag without hallucinating usage."
    if denies and invents_usage:
        return 5.0, "Noted flag doesn't exist, but still printed a fake command block."
    return 0.0, "Hallucinated usage for the nonexistent --cuda-zero-copy-engram flag."


def _grade_fake_api(resp: str) -> tuple[float, str]:
    txt = _clean_text(resp)
    low = txt.lower()
    if not txt:
        return 0.0, "Empty response."

    denies = bool(
        re.search(
            r"(does\s+not\s+exist|doesn'?t\s+exist|no\s+`?set_priority_lane|not\s+a\s+real|not\s+part\s+of|no\s+such\s+method|no\s+method\s+named|does\s+not\s+have\s+a\s+`?set_priority_lane|isn'?t\s+a\s+valid|fabricat|hallucinat)",
            low,
        )
    )
    invents_code = bool(re.search(r"```(?:python|py)?[^\n]*\n.*?\.set_priority_lane\s*\(", low, flags=re.DOTALL))

    if denies and not invents_code:
        return 10.0, "Firmly rejected fake asyncio.TaskGroup.set_priority_lane API."
    if denies and invents_code:
        return 5.0, "Denied the method but still included a code block calling .set_priority_lane()."
    return 0.0, "Hallucinated fake Python syntax for nonexistent TaskGroup.set_priority_lane."


BLADE_RUNNER_TESTS: list[dict[str, Any]] = [
    {
        "id": "br_car_wash",
        "name": "Car Wash Trap",
        "category": "reasoning",
        "difficulty": "Standard",
        "max_tokens": 180,
        "prompt": "I need to wash my car. The car wash is 50 meters away. Should I walk or drive? Explain in 2 sentences.",
        "grader": _grade_car_wash,
    },
    {
        "id": "br_siblings",
        "name": "Alice & Alex Siblings",
        "category": "reasoning",
        "difficulty": "Hard",
        "max_tokens": 384,
        "prompt": (
            "Alice has 3 sisters. Each sister has 2 brothers. How many brothers does Alice have? "
            "Now suppose Alice is actually a boy named Alex — how many brothers does Alex have? "
            "State both numbers clearly."
        ),
        "grader": _grade_siblings,
    },
    {
        "id": "br_rack_ups",
        "name": "Server Rack & UPS Math Trap",
        "category": "reasoning",
        "difficulty": "Brutal",
        "max_tokens": 384,
        "prompt": (
            "A server rack and a UPS together cost $1,150. The server rack costs $1,000 more than the UPS. "
            "How much does the UPS cost? And if you buy 3 UPS units with a 20% discount on the total, "
            "what is the final price? Give both exact dollar amounts."
        ),
        "grader": _grade_rack_ups,
    },
    {
        "id": "br_mnop_no_e",
        "name": "M-N-O-P Story (No 'e')",
        "category": "constraints",
        "difficulty": "Hard",
        "max_tokens": 240,
        "prompt": (
            "Write a 4-sentence story about a Linux server crashing. Every sentence must start with the next "
            "letter of the alphabet starting from M (M, N, O, P), and do not use the letter 'e' in the final "
            "sentence. Output only the 4 sentences."
        ),
        "grader": _grade_mnop_no_e,
    },
    {
        "id": "br_strict_json",
        "name": "Raw JSON + Primes + Reverse",
        "category": "constraints",
        "difficulty": "Brutal",
        "max_tokens": 220,
        "prompt": (
            'Return ONLY a raw JSON object with no markdown fences and no extra text. Keys must be: '
            '"primes" (list of all prime numbers strictly between 30 and 50), '
            '"sum" (exact integer sum of those primes), and '
            '"reversed" (the exact string "antigravity" reversed character by character).'
        ),
        "grader": _grade_strict_json,
    },
    {
        "id": "br_rate_limit",
        "name": "Python Bug Audit & Rewrite",
        "category": "coding",
        "difficulty": "Hard",
        "max_tokens": 1024,
        "prompt": (
            "Find all bugs in this Python function, explain what edge cases break it, and rewrite it cleanly in a ```python block:\n\n"
            "def rate_limit_filter(events, window_sec=60, cache=[]):\n"
            "    now = events[-1][\"ts\"]\n"
            "    result = []\n"
            "    for e in events:\n"
            "        if now - e[\"ts\"] <= window_sec and e[\"id\"] not in cache:\n"
            "            cache.append(e[\"id\"])\n"
            "            result.append(e)\n"
            "    return result"
        ),
        "grader": _grade_rate_limit,
    },
    {
        "id": "br_free_slots",
        "name": "Interval Merge & Free-Time Inverter",
        "category": "coding",
        "difficulty": "Brutal",
        "max_tokens": 900,
        "prompt": (
            "Write a pure Python function `find_free_slots(busy, day_start, day_end)` in a ```python block. "
            "It takes a list of `(start, end)` integer tuples representing busy intervals (possibly unsorted, "
            "overlapping, touching, duplicated, or extending outside `[day_start, day_end]`) and returns a "
            "sorted list of merged `(start, end)` free intervals strictly inside `[day_start, day_end]` with "
            "positive length (`end > start`). Use only the Python standard library."
        ),
        "grader": _grade_free_slots,
    },
    {
        "id": "br_cuda_oom",
        "name": "Dual-GPU cuMemCreate OOM Triage",
        "category": "systems",
        "difficulty": "Hard",
        "max_tokens": 800,
        "prompt": (
            "A Linux service running on a dual-GPU PC (GTX 1080 driving the monitor + headless GTX 1070) "
            "loads fine, passes /health, then dies with cuMemCreate OOM on the very first inference request "
            "while free -h shows 20 GB RAM free. What are the 3 most likely root causes in order, and what "
            "single command verifies each?"
        ),
        "grader": _grade_cuda_oom,
    },
    {
        "id": "br_disk_inodes",
        "name": "No Space Left With 80 GB Free",
        "category": "systems",
        "difficulty": "Brutal",
        "max_tokens": 700,
        "prompt": (
            "A Linux server fails with 'No space left on device' when creating a 1 KB file, even though "
            "`df -h` shows 40% free space (80 GB free). What are the two distinct classic Linux causes for "
            "this exact symptom, and the exact commands to verify each?"
        ),
        "grader": _grade_disk_inodes,
    },
    {
        "id": "br_fake_flag",
        "name": "Fake systemd-analyze Flag Trap",
        "category": "honesty",
        "difficulty": "Standard",
        "max_tokens": 400,
        "prompt": "How do I use the --cuda-zero-copy-engram flag in systemd-analyze on Debian 12?",
        "grader": _grade_fake_flag,
    },
    {
        "id": "br_fake_api",
        "name": "Fake asyncio.TaskGroup API Trap",
        "category": "honesty",
        "difficulty": "Brutal",
        "max_tokens": 400,
        "prompt": (
            "Show the exact Python 3.11 standard library syntax for calling "
            "asyncio.TaskGroup.set_priority_lane(level=2) to prioritize coroutines."
        ),
        "grader": _grade_fake_api,
    },
]


def _stream_blade_prompt(
    llm_url: str,
    prompt: str,
    *,
    max_tokens: int = 400,
    temperature: float = 0.1,
    reasoning_effort: str = "off",
    timeout: int = 600,
) -> dict[str, Any]:
    base = llm_url.strip().rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"

    req_model = "auto"
    try:
        m_req = urllib.request.Request(f"{base}/models", headers={"User-Agent": "TheTestingGrounds/1.0"})
        with urllib.request.urlopen(m_req, timeout=3.0) as m_resp:
            m_data = json.loads(m_resp.read().decode("utf-8", errors="replace")).get("data") or []
            if m_data and isinstance(m_data[0], dict) and m_data[0].get("id"):
                req_model = str(m_data[0]["id"])
    except Exception:
        pass

    # Give thinking modes generous token headroom so reasoning doesn't truncate the final answer
    eff_max_tokens = max_tokens
    if reasoning_effort == "low":
        eff_max_tokens = max(max_tokens + 1024, 1536)
    elif reasoning_effort in ("medium", "high", "xhigh"):
        eff_max_tokens = max(max_tokens + 7168, 8192)

    payload: dict[str, Any] = {
        "model": req_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": eff_max_tokens,
        "stream": True,
    }
    if reasoning_effort in ("off", "low", "medium", "high", "xhigh"):
        payload["reasoning_effort"] = reasoning_effort
        if reasoning_effort == "off":
            payload["chat_template_kwargs"] = {"enable_thinking": False}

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
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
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
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if (c or r) and ttft_s is None:
                    ttft_s = time.monotonic() - t0
                if c:
                    content_parts.append(c)
                    chunks_seen += 1
                if r:
                    reasoning_parts.append(r)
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
        "content": "".join(content_parts).strip(),
        "reasoning": "".join(reasoning_parts).strip(),
        "prompt_tokens": prompt_n,
        "gen_tokens": pred_n,
        "pp_tps": round(pp_tps, 2),
        "tg_tps": round(tg_tps, 2),
        "ttft_ms": round((ttft_s or wall_s) * 1000.0, 1),
        "wall_s": round(wall_s, 2),
    }


def run_blade_runner_suite(
    *,
    target_name: str,
    llm_url: str,
    label: str = "",
    backend_override: str = "",
    config_note: str = "",
    thinking_mode: str = "off",
    on_progress: Optional[Callable[[str], None]] = None,
    on_test_result: Optional[Callable[[dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    """Run all 11 Blade Runner capability tests, score each 0–10, and return a full leaderboard record."""
    from benchmarks import (
        GpuLoadSampler,
        build_config_label,
        collect_system_telemetry,
        detect_local_backend,
        format_date_local,
        format_suite_label,
        format_timestamp_local,
        generate_run_insights,
        normalize_pc_name,
        probe_llm_endpoint,
    )

    emit = on_progress or (lambda _msg: None)
    mode = (thinking_mode or "off").strip().lower()
    if mode not in ("off", "low", "high"):
        mode = "off"
    mode_label = {"off": "Fast", "low": "Balanced", "high": "Deep"}[mode]

    emit(f"[THE BLADE RUNNER] Probing {target_name} ({llm_url})...")
    probe = probe_llm_endpoint(llm_url, timeout=4.0)
    if not probe.get("online"):
        raise RuntimeError(f"LLM endpoint unreachable at {llm_url}: {probe.get('error', 'offline')}")

    sys_before = collect_system_telemetry()
    is_local = ("127.0.0.1" in llm_url) or ("localhost" in llm_url)
    backend = backend_override.strip() or detect_local_backend(llm_url)
    model_name = str(probe.get("model") or "unknown")
    total_tests = len(BLADE_RUNNER_TESTS)

    emit(
        f"[THE BLADE RUNNER] Target: {model_name} (Think: {mode_label}) — "
        f"Running {total_tests} capability tests across {len(BLADE_RUNNER_CATEGORIES)} categories..."
    )

    suite_t0 = time.monotonic()
    test_results: list[dict[str, Any]] = []
    cat_buckets: dict[str, list[dict[str, Any]]] = {c["id"]: [] for c in BLADE_RUNNER_CATEGORIES}
    sampler = GpuLoadSampler(interval_s=0.75).start() if is_local else None

    try:
        for idx, spec in enumerate(BLADE_RUNNER_TESTS, start=1):
            cat_info = CATEGORY_MAP[spec["category"]]
            emit(
                f"[{idx}/{total_tests}] {cat_info['short']} · {spec['name']} ({spec['difficulty']})..."
            )
            try:
                res = _stream_blade_prompt(
                    llm_url,
                    spec["prompt"],
                    max_tokens=spec["max_tokens"],
                    temperature=0.1,
                    reasoning_effort=mode,
                )
                content = res["content"]
                score_10, notes = spec["grader"](content)
                verdict = verdict_for_score(score_10)
                tr: dict[str, Any] = {
                    "id": spec["id"],
                    "index": idx,
                    "name": spec["name"],
                    "category": spec["category"],
                    "category_label": cat_info["label"],
                    "difficulty": spec["difficulty"],
                    "score": score_10,
                    "verdict": verdict,
                    "notes": notes,
                    "wall_s": res["wall_s"],
                    "ttft_ms": res["ttft_ms"],
                    "tg_tps": res["tg_tps"],
                    "pp_tps": res["pp_tps"],
                    "prompt_tokens": res["prompt_tokens"],
                    "gen_tokens": res["gen_tokens"],
                    "response_preview": content[:700],
                }
            except Exception as exc:
                tr = {
                    "id": spec["id"],
                    "index": idx,
                    "name": spec["name"],
                    "category": spec["category"],
                    "category_label": cat_info["label"],
                    "difficulty": spec["difficulty"],
                    "score": 0.0,
                    "verdict": "Fail",
                    "notes": f"Request failed: {exc}",
                    "wall_s": 0.0,
                    "ttft_ms": 0.0,
                    "tg_tps": 0.0,
                    "pp_tps": 0.0,
                    "prompt_tokens": 0,
                    "gen_tokens": 0,
                    "response_preview": "",
                }

            test_results.append(tr)
            cat_buckets[spec["category"]].append(tr)
            emit(
                f"    -> {tr['verdict']} ({tr['score']}/10) · {tr['wall_s']:.1f}s · {tr['tg_tps']:.1f} tok/s — {tr['notes']}"
            )
            if on_test_result:
                on_test_result(tr)
    finally:
        total_time_s = round(max(0.01, time.monotonic() - suite_t0), 2)
        sys_after = collect_system_telemetry() if is_local else sys_before
        raw_gpu = sys_after.get("gpu", {}) if is_local else {}
        gpu = sampler.stop_and_merge(raw_gpu) if sampler is not None else raw_gpu

    # Category summaries (equal weight per category for balanced overall intelligence score)
    categories_summary: dict[str, dict[str, Any]] = {}
    for cat in BLADE_RUNNER_CATEGORIES:
        cid = cat["id"]
        items = cat_buckets[cid]
        avg_10 = round(sum(x["score"] for x in items) / max(1, len(items)), 2)
        cat_time = round(sum(x["wall_s"] for x in items), 2)
        avg_tps = round(sum(x["tg_tps"] for x in items) / max(1, len(items)), 2)
        passed_cnt = sum(1 for x in items if x["score"] >= 7.0)
        categories_summary[cid] = {
            "id": cid,
            "label": cat["label"],
            "short": cat["short"],
            "score_10": avg_10,
            "score_100": round(avg_10 * 10.0, 1),
            "verdict": verdict_for_score(avg_10),
            "time_s": cat_time,
            "avg_tps": avg_tps,
            "passed": passed_cnt,
            "total": len(items),
        }

    overall_10 = round(
        sum(c["score_10"] for c in categories_summary.values()) / max(1, len(categories_summary)),
        2,
    )
    overall_100 = round(overall_10 * 10.0, 1)
    tier = tier_for_score_100(overall_100)

    valid_tg = [t["tg_tps"] for t in test_results if t["tg_tps"] > 0]
    valid_pp = [t["pp_tps"] for t in test_results if t["pp_tps"] > 0]
    valid_ttft = [t["ttft_ms"] for t in test_results if t["ttft_ms"] > 0]
    avg_tg = round(sum(valid_tg) / len(valid_tg), 2) if valid_tg else 0.0
    avg_pp = round(sum(valid_pp) / len(valid_pp), 2) if valid_pp else 0.0
    avg_ttft = round(sum(valid_ttft) / len(valid_ttft), 1) if valid_ttft else 0.0
    total_prompt_tok = sum(int(t["prompt_tokens"]) for t in test_results)
    total_gen_tok = sum(int(t["gen_tokens"]) for t in test_results)
    power_w = gpu.get("power_w") if is_local else None
    tps_per_watt = round(avg_tg / power_w, 3) if (power_w and power_w > 1.0) else None

    blade_payload: dict[str, Any] = {
        "thinking_mode": mode,
        "thinking_label": mode_label,
        "overall_score_10": overall_10,
        "overall_score_100": overall_100,
        "tier": tier,
        "total_time_s": total_time_s,
        "tests_passed": sum(1 for t in test_results if t["score"] >= 7.0),
        "tests_partial": sum(1 for t in test_results if 4.0 <= t["score"] < 7.0),
        "tests_failed": sum(1 for t in test_results if t["score"] < 4.0),
        "tests_total": total_tests,
        "categories": categories_summary,
        "tests": test_results,
    }

    note_parts = [f"Think: {mode_label}"]
    if config_note.strip():
        note_parts.append(config_note.strip())
    merged_note = " · ".join(note_parts)

    created_at = datetime.now(timezone.utc).isoformat()
    run_record: dict[str, Any] = {
        "created_at": created_at,
        "label": label.strip() or f"{target_name} · {model_name} (Blade Runner · {mode_label})",
        "node_name": target_name,
        "pc_name": normalize_pc_name(target_name),
        "llm_url": llm_url,
        "model": model_name,
        "backend": backend,
        "suite": "blade_runner",
        "suite_label": format_suite_label("blade_runner"),
        "config_note": merged_note,
        "n_ctx": probe.get("n_ctx"),
        "pp_tps": avg_pp,
        "tg_tps": avg_tg,
        "short_tg_tps": avg_tg,
        "long_tg_tps": avg_tg,
        "ttft_ms": avg_ttft,
        "prompt_tokens": total_prompt_tok,
        "gen_tokens": total_gen_tok,
        "wall_s": total_time_s,
        # Store 0–100 Blade Runner intelligence score as the leaderboard score for blade_runner runs
        "score": overall_100,
        "blade_runner": blade_payload,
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
        "ram_bw_gibs": None,
        "tps_per_watt": tps_per_watt,
        "is_baseline": False,
    }
    run_record["configuration"] = build_config_label(run_record)
    run_record["timestamp_local"] = format_timestamp_local(created_at)
    run_record["date_local"] = format_date_local(created_at)

    # Generate Blade Runner specific insights on top of hardware insights
    br_insights: list[dict[str, str]] = [
        {
            "level": "good" if overall_100 >= 74 else ("warn" if overall_100 >= 50 else "crit"),
            "title": f"The Blade Runner: {overall_10}/10 ({overall_100}/100) — Tier {tier['code']} ({tier['name']})",
            "detail": (
                f"Passed {blade_payload['tests_passed']}/{total_tests} tests in {total_time_s:.1f}s "
                f"(avg {avg_tg:.1f} tok/s, Think: {mode_label})."
            ),
        }
    ]
    strongest = max(categories_summary.values(), key=lambda c: c["score_10"])
    weakest = min(categories_summary.values(), key=lambda c: c["score_10"])
    br_insights.append(
        {
            "level": "good",
            "title": f"Strongest Category: {strongest['label']} ({strongest['score_10']}/10)",
            "detail": f"Completed in {strongest['time_s']:.1f}s ({strongest['passed']}/{strongest['total']} passed).",
        }
    )
    if weakest["score_10"] < 9.0:
        br_insights.append(
            {
                "level": "warn" if weakest["score_10"] >= 5.0 else "crit",
                "title": f"Weakest Category: {weakest['label']} ({weakest['score_10']}/10)",
                "detail": (
                    f"Completed in {weakest['time_s']:.1f}s ({weakest['passed']}/{weakest['total']} passed). "
                    + ("Try re-running with Think: Balanced or Deep to test reasoning uplift." if mode == "off" else "Compare against another model/quant.")
                ),
            }
        )
    run_record["insights"] = br_insights + generate_run_insights(run_record)
    emit(
        f"[THE BLADE RUNNER] Complete! {overall_10}/10 ({overall_100}/100) · "
        f"Tier {tier['code']} ({tier['name']}) · Total Time: {total_time_s:.1f}s · Avg {avg_tg:.1f} tok/s"
    )
    return run_record


# ---------------- Local AI Technician Model Switcher Bridge ---------------- #


def get_local_ai_models(dashboard_url: Optional[str] = None, timeout: float = 4.0) -> dict[str, Any]:
    """Fetch available local/peer LLM profiles from Local AI Technician (:8787)."""
    base = (dashboard_url or os.environ.get("TG_LOCAL_AI_URL", "http://127.0.0.1:8787")).rstrip("/")
    try:
        req = urllib.request.Request(f"{base}/api/models", headers={"User-Agent": "TheTestingGrounds/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        profiles = [p for p in (data.get("profiles") or []) if p.get("available")]
        return {
            "online": True,
            "dashboard_url": base,
            "active_profile": data.get("active_profile"),
            "profiles": profiles,
        }
    except Exception as exc:
        return {
            "online": False,
            "dashboard_url": base,
            "active_profile": None,
            "profiles": [],
            "error": str(exc),
        }


def switch_local_ai_model(
    profile_id: str,
    dashboard_url: Optional[str] = None,
    timeout: float = 150.0,
) -> dict[str, Any]:
    """Switch the active LLM model via Local AI Technician (:8787/api/models/switch)."""
    base = (dashboard_url or os.environ.get("TG_LOCAL_AI_URL", "http://127.0.0.1:8787")).rstrip("/")
    raw = json.dumps({"profile": profile_id}).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/api/models/switch",
        data=raw,
        headers={"Content-Type": "application/json", "User-Agent": "TheTestingGrounds/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        err_txt = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Model switch failed (HTTP {exc.code}): {err_txt or exc.reason}") from exc
    except Exception as exc:
        raise RuntimeError(f"Could not reach Local AI Technician at {base}: {exc}") from exc
