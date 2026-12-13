"""FastAPI backend package for English Sentiment Analysis."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def sanitize_windows_sslkeylogfile() -> bool:
    """Clear problematic Windows AV SSLKEYLOGFILE device paths in-process only.

    Avast/AVG Web Shield injects ``SSLKEYLOGFILE=\\\\.\\aswMonFltProxy\\...`` into
    process environments, which causes OpenSSL 3.5+ inside standalone Windows
    Python builds (without OPENSSL_Applink) to abort during ``ssl.create_default_context()``.
    Clearing it inside the current process avoids modifying global Windows settings.
    """
    if os.name != "nt":
        return False
    val = os.environ.get("SSLKEYLOGFILE", "")
    if val and (val.startswith("\\\\.\\") or "aswMonFltProxy" in val):
        os.environ.pop("SSLKEYLOGFILE", None)
        return True
    return False


sanitize_windows_sslkeylogfile()
