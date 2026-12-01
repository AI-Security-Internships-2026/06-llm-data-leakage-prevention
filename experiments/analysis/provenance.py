"""experiments/analysis/provenance.py -- record how a result file was produced.

Every experiment entry point should store ``run_provenance()`` in its output so the
exact command, code version and environment are recoverable (Issue #2/#10 requirement:
"save ... the exact command used, model/backend version, hardware/environment").
"""
from __future__ import annotations

import datetime
import os
import platform
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str):
    try:
        return subprocess.check_output(["git", *args], cwd=_ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _gpu():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def run_provenance(extra: dict | None = None) -> dict:
    status = _git("status", "--porcelain")
    out = {
        "command": " ".join([Path(sys.executable).name] + sys.argv),
        "cwd": os.getcwd(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hostname": platform.node(),
        "gpu": _gpu(),
    }
    if extra:
        out.update(extra)
    return out
