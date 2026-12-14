"""Rust hot-path core (clipmind-core) — optional speed, identical behavior.

When the Rust binary is present, brain scoring / ASS caption generation /
audio-energy / hook validation run in Rust (JSON in, JSON out). When it
is absent — or anything about the call fails — the identical Python
implementation runs instead. Parity is enforced by tests/test_rustcore.py.

Build it once:
    cd rust/clipmind-core && cargo build --release

Binary lookup: $CLIPMIND_CORE, then rust/clipmind-core/target/release/
next to this package, then PATH. Set CLIPMIND_NO_RUST=1 to force the
Python implementation (used by the fallback tests).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CANDIDATE = os.path.join(_REPO, "rust", "clipmind-core", "target",
                          "release", "clipmind-core")


def find_binary() -> str | None:
    if os.environ.get("CLIPMIND_NO_RUST"):
        return None
    env = os.environ.get("CLIPMIND_CORE")
    if env and os.path.isfile(env) and os.access(env, os.X_OK):
        return env
    if os.path.isfile(_CANDIDATE) and os.access(_CANDIDATE, os.X_OK):
        return _CANDIDATE
    return shutil.which("clipmind-core")


def available() -> bool:
    return find_binary() is not None


def run(payload: dict, timeout: float = 120.0) -> dict | None:
    """One JSON round-trip to clipmind-core; None on any failure."""
    binary = find_binary()
    if not binary:
        return None
    try:
        proc = subprocess.run([binary], input=json.dumps(payload),
                              capture_output=True, text=True,
                              timeout=timeout)
        if proc.returncode != 0:
            return None
        out = json.loads(proc.stdout)
        return out if out.get("ok") else None
    except Exception:  # noqa: BLE001 - Python fallback always works
        return None
