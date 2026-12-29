#!/usr/bin/env python3
"""Cross-platform launcher for The Testing Grounds (Community Edition).

Starts the local web server (100% offline/local — never connects to any external PC)
and opens the dashboard automatically in the default web browser.
"""
from __future__ import annotations

import os
import socket
import sys
import threading
import time
import webbrowser

from server import create_server


def _pick_free_port(host: str, preferred: int) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred


def main() -> None:
    host = os.environ.get("TG_HOST", "127.0.0.1")
    preferred_port = int(os.environ.get("TG_PORT", "8790"))
    no_browser = os.environ.get("TG_NO_BROWSER", "0") == "1" or "--no-browser" in sys.argv

    port = _pick_free_port(host, preferred_port)
    url = f"http://{host}:{port}"
    httpd = create_server(host=host, port=port)

    print("=" * 62, flush=True)
    print("  THE TESTING GROUNDS — Local LLM Benchmark & Blade Runner", flush=True)
    print("=" * 62, flush=True)
    print(f"  Dashboard URL : {url}", flush=True)
    print("  Privacy       : 100% local on YOUR PC (no cloud/LAN calls)", flush=True)
    print("  Press Ctrl+C in this window to stop the server.", flush=True)
    print("=" * 62, flush=True)

    if not no_browser:
        def _open_browser() -> None:
            time.sleep(0.8)
            try:
                webbrowser.open(url)
            except Exception:
                pass
        threading.Thread(target=_open_browser, daemon=True).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down The Testing Grounds...", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
