"""Gradio GUI package connected to the FastAPI Sentiment Analysis backend."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def sanitize_windows_sslkeylogfile() -> bool:
    """Clear problematic Windows AV SSLKEYLOGFILE device paths in-process only."""
    if os.name != "nt":
        return False
    val = os.environ.get("SSLKEYLOGFILE", "")
    if val and (val.startswith("\\\\.\\") or "aswMonFltProxy" in val):
        os.environ.pop("SSLKEYLOGFILE", None)
        return True
    return False


sanitize_windows_sslkeylogfile()
