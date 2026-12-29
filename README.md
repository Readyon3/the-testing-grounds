# The Testing Grounds — Local LLM Speed & Blade Runner Benchmark

Benchmark **your own local LLM** (Ollama, LM Studio, llama.cpp, vLLM, MLX, KoboldCpp, or any OpenAI-compatible server) right on your PC — **100% offline and local**, pre-loaded with **Top 5 unique reference scores** from each benchmark suite so you can race your rig against the Hall of Fame!

## What's Inside
- **The Blade Runner (0–100 Intelligence & Hallucination Test):** 11 graded tests across reasoning, strict JSON, coding/auditing, systems debugging, and fake-flag/fake-API hallucination traps.
- **Speed Suites (`Quick`, `Standard`, `Heavy`):** Measures prompt eval (`PP tok/s`), token generation (`TG tok/s`), time-to-first-token (`TTFT`), and GPU/VRAM/power telemetry.
- **Pre-Seeded Top 5 Reference Leaderboard:** Comes pre-loaded offline with Top 5 unique models per suite (Blade Runner, Standard, Heavy, Quick) stored locally in `data/testing_grounds.db`.
- **100% Local & Private:** Zero cloud uploads, zero third-party `pip` packages, and zero connection to anyone else's PC or network.

## Quick Start (Zero Dependencies — Just Python 3.9+)
1. Start your local LLM runner on your PC:
   - **Ollama:** `http://127.0.0.1:11434/v1` (make sure a model is pulled/loaded)
   - **LM Studio:** Start the Local Server on `http://127.0.0.1:1234/v1`
   - **llama.cpp / llama-server / Betelgeuse:** `http://127.0.0.1:8080/v1`
   - **vLLM / MLX / Custom:** `http://127.0.0.1:8000/v1` (or type any URL in the UI)
2. Launch **The Testing Grounds**:
   - **Windows:** Double-click `Start-Windows.bat`
   - **macOS:** Double-click `Start-Mac.command` *(or run `python3 launch.py` in Terminal)*
   - **Linux:** Run `./start-linux.sh` *(or `python3 launch.py`)*
3. Your browser opens automatically to `http://127.0.0.1:8790`! Pick your local runner preset, choose **Blade Runner** (or Standard / Heavy / Quick), and hit **Run Benchmark**.

## Notes
- Your own benchmark runs are saved locally in `data/testing_grounds.db` on your machine.
- To run on a custom port, set `TG_PORT=8899` before launching.
