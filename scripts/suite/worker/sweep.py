"""Reboot-proof worker sweep (the director, 2026-12-02): every run's guard and watchdog live on the research VM, so a
VM reboot or an OOM kill of both would leave a worker billing. Each launch writes a state file
`/var/tmp/worker-guards/<server ID>` (JSON: id, created epoch, vCPU, stop in vCPU-h; `guard_state.sh`). This sweep,
from a user crontab every 10 minutes:
- a state file whose server is gone -> the file is removed;
- a server whose life (now - created) x vCPU / 3600 has reached its stop -> `hcloud server delete <ID>`, logged, the
  file removed.
It deletes only servers that have a state file, by ID; never by name pattern or age alone. An API error other than
"not found" leaves the file and the server alone (logged). The token is read from ~/hcloud.env inside the process,
handed to hcloud in its environment, never printed and never sourced.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

STATE_DIR = Path(os.environ.get("WORKER_GUARDS_DIR", "/var/tmp/worker-guards"))
TOKEN_FILE = Path(os.environ.get("HCLOUD_TOKEN_FILE", str(Path.home() / "hcloud.env")))
HCLOUD = os.environ.get("HCLOUD_BIN") or shutil.which("hcloud") or str(Path.home() / ".local/bin/hcloud")


def _log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


def _hcloud(args: list[str], token: str) -> subprocess.CompletedProcess:
    return subprocess.run([HCLOUD, *args], env=os.environ | {"HCLOUD_TOKEN": token}, capture_output=True, text=True,
                          timeout=120)


def sweep(now: float | None = None) -> dict[str, list[str]]:
    """One pass over the state files; returns what it did per state (gone / deleted / kept / error)."""
    now = time.time() if now is None else now
    out: dict[str, list[str]] = {"gone": [], "deleted": [], "kept": [], "error": []}
    if not STATE_DIR.exists():
        return out
    files = sorted(p for p in STATE_DIR.iterdir() if p.is_file() and p.name.isdigit())
    if not files:
        return out
    token = TOKEN_FILE.read_text().strip()
    for f in files:
        try:
            st = json.loads(f.read_text())
            sid, created, vcpu, stop = str(st["id"]), float(st["created"]), float(st["vcpu"]), float(st["stop"])
        except (ValueError, KeyError, OSError) as exc:
            _log(f"[sweep] {f.name}: unreadable state ({exc}); left alone")
            out["error"].append(f.name)
            continue
        if sid != f.name:
            _log(f"[sweep] {f.name}: the state names server {sid}; left alone")
            out["error"].append(f.name)
            continue
        r = _hcloud(["server", "describe", sid, "-o", "format={{.ID}}"], token)
        if r.returncode != 0:
            if "not found" in (r.stderr + r.stdout).lower():
                f.unlink()
                _log(f"[sweep] server {sid} gone: state removed")
                out["gone"].append(sid)
            else:
                _log(f"[sweep] server {sid}: describe failed (rc {r.returncode}); left alone")
                out["error"].append(sid)
            continue
        life = (now - created) * vcpu / 3600.0
        if life >= stop:
            d = _hcloud(["server", "delete", sid], token)
            if d.returncode == 0:
                f.unlink()
                _log(f"[sweep] server {sid} DELETED: life {life:.3f} vCPU-h >= stop {stop}")
                out["deleted"].append(sid)
            else:
                _log(f"[sweep] server {sid}: delete failed (rc {d.returncode}) at life {life:.3f} >= {stop}")
                out["error"].append(sid)
        else:
            out["kept"].append(sid)
    return out


if __name__ == "__main__":
    res = sweep()
    if any(res.values()):
        _log(f"[sweep] {json.dumps(res, sort_keys=True)}")
    sys.exit(0)
