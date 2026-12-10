"""Lightweight checks for the external LLaVA-Rad source dependency."""

from __future__ import annotations

import subprocess
from pathlib import Path


OFFICIAL_LLAVA_RAD_COMMIT = "1fc44096cc5766c28d8a3329240c8423100ce3df"
REQUIRED_LLAVA_RAD_PATHS = (
    "llava/__init__.py",
    "llava/model/__init__.py",
    "llava/model/builder.py",
)


def _git_commit(root: Path) -> str | None:
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip().lower() or None


def verify_official_llava_rad(root: str | Path) -> dict[str, object]:
    """Check the pinned revision when available and the required import layout.

    Harmless local files and platform-specific metadata must not prevent a
    faithful run.
    """

    root = Path(root).expanduser().resolve()
    failures: list[str] = []
    if not root.is_dir():
        failures.append(f"source directory is missing: {root}")
    missing = [relative for relative in REQUIRED_LLAVA_RAD_PATHS if not (root / relative).is_file()]
    if missing:
        failures.append("missing required files: " + ", ".join(missing))
    commit = _git_commit(root)
    if commit is not None and commit != OFFICIAL_LLAVA_RAD_COMMIT:
        failures.append(
            f"Git revision {commit} != registered revision {OFFICIAL_LLAVA_RAD_COMMIT}"
        )
    return {
        "schema": "geoplan_llava_rad_source_check_v2",
        "source_root": str(root),
        "official_commit": OFFICIAL_LLAVA_RAD_COMMIT,
        "detected_commit": commit,
        "required_paths": list(REQUIRED_LLAVA_RAD_PATHS),
        "valid": not failures,
        # Kept as a compatibility alias for existing callers.
        "untouched": not failures,
        "failures": failures,
    }
