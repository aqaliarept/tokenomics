"""The worker sweep and the watchdog-target refusal (the director, 2026-12-02): `worker/sweep.py` with a fake `hcloud`
(a server gone, one under its stop, one over it, one without a state file left untouched), `worker/guard_state.sh`'s
state file, and `worker/check_target.sh` refusing a target that holds git-tracked files, called before any server is
created by every launch script."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

WORKER = Path(__file__).resolve().parents[1] / "worker"
ROOT = Path(__file__).resolve().parents[3]

FAKE = """#!/bin/bash
# fake hcloud: servers are files in $FAKE_SERVERS; every call logged with whether a token was handed over
echo "$* token=${HCLOUD_TOKEN:+set}" >> "$FAKE_SERVERS/calls.log"
case "$1 $2" in
  "server describe") [ -f "$FAKE_SERVERS/$3" ] && { echo "$3"; exit 0; }; echo "hcloud: server not found: $3" >&2; exit 1;;
  "server delete") [ -f "$FAKE_SERVERS/$3" ] && { rm "$FAKE_SERVERS/$3"; echo "Server $3 deleted"; exit 0; }; exit 1;;
esac
exit 2
"""


@pytest.fixture()
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    servers, guards = tmp_path / "servers", tmp_path / "guards"
    servers.mkdir()
    fake = tmp_path / "hcloud"
    fake.write_text(FAKE)
    fake.chmod(0o755)
    token = tmp_path / "hcloud.env"
    token.write_text("SECRET-TOKEN-VALUE\n")
    monkeypatch.setenv("FAKE_SERVERS", str(servers))
    monkeypatch.setenv("WORKER_GUARDS_DIR", str(guards))
    monkeypatch.setenv("HCLOUD_TOKEN_FILE", str(token))
    monkeypatch.setenv("HCLOUD_BIN", str(fake))
    monkeypatch.setattr("sys.dont_write_bytecode", True)  # no __pycache__ beside the worker scripts
    spec = importlib.util.spec_from_file_location("sweep", WORKER / "sweep.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod, servers, guards


def _state(sid: str, created: float, vcpu: int, stop: float) -> None:
    subprocess.run(["bash", str(WORKER / "guard_state.sh"), sid, str(created), str(vcpu), str(stop)], check=True)


def test_sweep_removes_gone_deletes_over_stop_keeps_under_and_ignores_unstated(world, capsys) -> None:
    sweep, servers, guards = world
    now = 1_000_000.0
    for sid in ("200", "300", "400"):  # 100: gone; 400: a server without a state file
        (servers / sid).write_text("")
    _state("100", now - 7200, 4, 3.0)
    _state("200", now - 3600, 4, 7.5)   # 4.0 vCPU-h < 7.5
    _state("300", now - 3 * 3600, 4, 7.5)  # 12.0 >= 7.5
    assert json.loads((guards / "300").read_text()) == {"id": "300", "created": now - 10800, "vcpu": 4.0, "stop": 7.5}
    res = sweep.sweep(now)
    assert res == {"gone": ["100"], "deleted": ["300"], "kept": ["200"], "error": []}
    assert sorted(p.name for p in guards.iterdir()) == ["200"]
    assert sorted(p.name for p in servers.iterdir() if p.name.isdigit()) == ["200", "400"]
    calls = (servers / "calls.log").read_text()
    assert "400" not in calls and "delete 300" in calls and "delete 200" not in calls
    assert all(line.endswith("token=set") for line in calls.splitlines())
    out = capsys.readouterr()
    assert "SECRET" not in out.out + out.err + calls
    assert "server 300 DELETED" in out.out


def test_sweep_leaves_server_and_state_alone_on_an_api_error(world, monkeypatch) -> None:
    sweep, servers, guards = world
    _state("500", 0.0, 4, 1.0)
    (servers / "500").write_text("")
    monkeypatch.setattr(sweep, "HCLOUD", "/bin/false")
    assert sweep.sweep(1e9) == {"gone": [], "deleted": [], "kept": [], "error": ["500"]}
    assert (guards / "500").exists() and (servers / "500").exists()


def test_check_target_refuses_a_directory_with_tracked_files() -> None:
    chk = ["bash", str(WORKER / "check_target.sh")]
    env = os.environ | {"CHECK_ROOT": str(ROOT)}
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--", "scripts/suite/worker"], capture_output=True,
                             text=True, check=True).stdout
    assert tracked
    r = subprocess.run([*chk, str(ROOT / "scripts/suite/worker")], env=env, capture_output=True, text=True)
    assert r.returncode == 3 and "REFUSED" in r.stderr
    assert subprocess.run([*chk, str(ROOT / "experiments/no-such-attempt-dir")], env=env).returncode == 0
    assert subprocess.run([*chk, "/var/tmp/somewhere/out"], env=env).returncode == 0


@pytest.mark.parametrize("script", [
    "scripts/suite/small_worker.sh",
    "openspec/changes/archive/2026-12-26-rebuild-learned-stack/notes/1.3-scripts/launch.sh",
    "openspec/changes/archive/2026-12-26-rebuild-learned-stack/notes/1.3-scripts/launch_run.sh",
    "openspec/changes/archive/2026-12-26-rebuild-learned-stack/notes/3.1-scripts/launch.sh",
    "openspec/changes/archive/2026-12-26-rebuild-learned-stack/notes/3.1-scripts/launch_ceiling.sh",
    "openspec/changes/archive/2026-12-26-rebuild-learned-stack/notes/3.1-scripts/launch_attempt3.sh",
    "openspec/changes/archive/2026-12-26-rebuild-learned-stack/notes/1.3-scripts/launch_fit_trace.sh",
    "openspec/changes/archive/2026-12-26-rebuild-learned-stack/notes/3.1-scripts/launch_funnel.sh",
])
def test_every_launch_checks_its_target_before_create_and_writes_a_state_file(script: str) -> None:
    text = (ROOT / script).read_text()
    check, create, describe = (text.index("check_target.sh"), text.index("hcloud server create"),
                               text.index("hcloud server describe"))
    state = text.index("guard_state.sh")
    assert check < create < describe < state < text.index("guard.sh \"$ID\"")
    if "watchdog.sh \"$ID\" \"$IP\" /srv/research/tokenomics/runs/rb" in text:
        assert re.search(r'watchdog\.sh "\$ID" "\$IP" /srv/research/tokenomics/runs/rb\w+ "\$TARGET"', text)
