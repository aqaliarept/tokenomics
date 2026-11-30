"""Retired pre-registrations (adopt-budget-first-fund D1.2, ADR-0068).

A later decision may remove code a frozen pre-registration fingerprints. The version is then retired, never
re-frozen: `registry/retired.json` names its experiment, run commit and decision record. Its pin check passes only
through that record (the frozen file unchanged), and its driver refuses real runs and recomputes at HEAD with
`refusal()`, which names the commit that reproduces the experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

RETIRED_PATH = Path(__file__).resolve().parent / "registry" / "retired.json"
FORMAT = "prereg-retired-v1"


def record(version: str, path: Path | None = None) -> dict[str, Any] | None:
    """The retirement record of `version`, or None when it is not retired (or the file is missing)."""
    p = RETIRED_PATH if path is None else Path(path)
    try:
        doc = json.loads(p.read_text())
        rec = doc.get("versions", {}).get(version) if doc.get("format") == FORMAT else None
    except (OSError, ValueError, AttributeError):  # missing or malformed: no record
        return None
    return dict(rec) if isinstance(rec, dict) and rec else None


def pin_problems(version: str, prereg_path: Path, pinned_sha256: str | None, driver: str, path: Path | None = None
                 ) -> list[str] | None:
    """None when `version` has no record (the caller runs its ordinary pin check). Else the record's problems: it
    must name the calling driver (`driver`, its module name), the frozen file and the pinned SHA-256, the frozen file
    must still hash to it, and it must name the experiment, run commit and decision record."""
    rec = record(version, path)
    if rec is None:
        return None
    p: list[str] = []
    if rec.get("driver") != driver:
        p.append(f"{version}: the retirement record names driver {rec.get('driver')!r}, not {driver!r}")
    if rec.get("prereg_file") != Path(prereg_path).name:
        p.append(f"{version}: the retirement record names file {rec.get('prereg_file')!r}, not "
                 f"{Path(prereg_path).name!r}")
    if not pinned_sha256 or rec.get("prereg_sha256") != pinned_sha256:
        p.append(f"{version}: the retirement record names SHA-256 {rec.get('prereg_sha256')}, the driver pins "
                 f"{pinned_sha256}")
    if not Path(prereg_path).exists() or hashlib.sha256(Path(prereg_path).read_bytes()).hexdigest() != pinned_sha256:
        p.append(f"{version}: the frozen file {Path(prereg_path).name} no longer hashes to its pin")
    for k in ("experiment", "run_commit", "decision"):
        if not rec.get(k):
            p.append(f"{version}: the retirement record lacks {k}")
    return p


def refusal(version: str, path: Path | None = None) -> str:
    """The message a retired driver refuses with."""
    rec = record(version, path) or {}
    return (f"pre-registration {version} is retired ({rec.get('decision', 'ADR-0068')}): the code it pins was removed "
            f"at HEAD. {rec.get('experiment', '?')} stays reproducible at its run commit {rec.get('run_commit', '?')}; "
            f"check out {rec.get('run_commit', '?')} to reproduce it")
