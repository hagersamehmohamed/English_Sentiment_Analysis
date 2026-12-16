"""Wait for a local HTTP server endpoint to return HTTP 200 (used by Start_GUI.bat)."""

from __future__ import annotations

import socket
import sys
import time
import urllib.request


def is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def wait_for_http(url: str, timeout_sec: float = 60.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if 200 <= resp.status < 400:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check-port":
        sys.exit(0 if is_port_open(sys.argv[2], int(sys.argv[3])) else 1)
    if mode == "wait-http":
        sys.exit(0 if wait_for_http(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 60.0) else 1)
    sys.exit(2)
