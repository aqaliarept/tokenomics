"""Wave 2's extra members from the membership probe (add-gate-v3 design.md R9 ruling 18, task 15.5).

Ruling 17 chooses wave 2's members (W2) from 12-producer evidence only; EXP-0150's probe showed a member that leads at
42 producers and can never be chosen there. Ruling 18 plays every draft roster member at replicate 0 on the first
episode of each 42-producer development gate world (`probes/timing_screen_v3.py --members roster --sizes 42`) and
fixes, before any row exists, the rule: the extra members are every member whose units reach `threshold` (0.93, else
0.95 when the 7.1 estimate with 0.93 is above 40 compute vCPU-h) of the best member's units on at least one of those
worlds. The screen adds them to W2 (`gate_cli.run_screen --wave2-extra`), pinned by the file's sha256.

The list is a pure function of the probe rows, the registry and the roster: `derive` rebuilds it byte for byte, and
`--check` refuses a list that does not reproduce. The file also carries ruling 18's report (never deciding the list):
per 42-producer world the best member overall, with the `random` producer, with the `random` router and with
neither; per gate family the median best fill against the registry's saturation ceiling (`saturated` = at or
above it: the screen's headroom check would refuse that family, so the run stops before the screen).

Usage (from tokenomics/):
    python -m tokenomics.eval.wave2_extra --rows R.jsonl --registry D.json --roster ROSTER.json --threshold 0.93 \
        --out wave2_extra.json
    python -m tokenomics.eval.wave2_extra --check wave2_extra.json --rows R.jsonl --registry D.json --roster ROSTER.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import median
from typing import Sequence

from .registry import DEVELOPMENT, Registry, load_registry
from .roster import Roster, load_roster

FORMAT = "gate-v3-wave2-extra-v1"
SIZE = 42
THRESHOLDS = (0.93, 0.95, 0.99)  # ruling 18: 0.93, else 0.95 (estimate above 40); R10 ruling 9: 0.99
RULE = ("W2 = ruling 17's set + every draft roster member whose units reach `threshold` x the best member's units on "
        "at least one 42-producer development gate world (first episode, replicate 0; add-gate-v3 R9 ruling 18)")
RULE_R9 = ("W2 = the wave-1 argmax winners + every k5_rf5x member + both k5_rf5 selection members + every draft roster "
           "member whose units reach `threshold` x the best member's units on at least one 42-producer development gate "
           "world (first episode, replicate 0; add-gate-v3 R10 ruling 9; entity_planner members only through these)")


def rule_text(threshold: float) -> str:
    """The rule the list records: ruling 9's W2 at its line 0.99, ruling 17 / 18's otherwise."""
    return RULE_R9 if threshold == 0.99 else RULE
RANDOM = "random"
# 15.5 review 4: what the saturation stop reads is an approximation of the screen's headroom check
APPROXIMATION = ("the saturation stop reads the full-roster argmax member's fill on the first episode at replicate 0; "
                 "the screen's headroom check reads the W2 argmax over replicate-mean units on every episode")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def probe_worlds(registry: Registry) -> list:
    return [e for e in registry.gate_worlds(DEVELOPMENT) if e.size == SIZE]


def read_rows(paths: Sequence[Path], registry: Registry, roster: Roster, horizon: int = 100
              ) -> dict[tuple[str, str], dict]:
    """(world, member) -> the probe row, for the probe's grid only: every roster member on every 42-producer development
    gate world, the world's first episode, replicate 0, `horizon` (100; another only for a dry run), untagged, under the registry's world rules.
    Refuses a failed or doubled row in the grid and a missing cell; rows outside the grid are ignored."""
    worlds = {e.id: e for e in probe_worlds(registry)}
    members = set(roster.member_ids)
    got: dict[tuple[str, str], dict] = {}
    for path in paths:
        for n, line in enumerate(Path(path).read_text().splitlines(), 1):
            if not line.strip():
                continue
            r = json.loads(line)
            e = worlds.get(r.get("world"))
            if (e is None or r.get("member") not in members or r.get("horizon") != horizon or r.get("tag")
                    or r.get("replicate") != 0 or r.get("episode") != e.episode_seeds[0]):
                continue
            if r.get("fund_mechanism") != registry.fund_mechanism or \
                    r.get("partial_delivery") != registry.partial_delivery:
                raise ValueError(f"{path}:{n}: a row under other world rules than the registry's")
            if r.get("failure") is not None:
                raise ValueError(f"{path}:{n}: {r['world']} {r['member']} failed: {r['failure']}")
            key = (r["world"], r["member"])
            if key in got:
                raise ValueError(f"{path}:{n}: {key} appears twice")
            got[key] = r
    missing = [(w, m) for w in worlds for m in roster.member_ids if (w, m) not in got]
    if missing:
        raise ValueError(f"{len(missing)} probe cell(s) missing, first {missing[:3]}; ruling 18 needs every member on "
                         "every 42-producer development gate world")
    return got


def _fill(r: dict) -> float | None:
    o, f = r.get("ordered_units"), r.get("fulfilled_units")
    return None if o is None or f is None or not o else f / o


def _best(cands: list[tuple[str, dict]]) -> dict | None:
    if not cands:
        return None
    top = max(r["units"] for _, r in cands)
    m = min(m for m, r in cands if r["units"] == top)  # ties: the first id, as the hindsight baseline's pick
    r = dict(cands)[m]
    return {"member": m, "units": r["units"], "fill": _fill(r), "dead": r["dead"]}


def derive(rows: dict[tuple[str, str], dict], registry: Registry, roster: Roster, threshold: float,
           row_files: Sequence[tuple[str, str]], horizon: int = 100) -> dict:
    """The list document; a pure function of its inputs (`row_files` = (name, sha256) of the row files)."""
    if threshold not in THRESHOLDS:
        raise ValueError(f"ruling 18 / R10 ruling 9's line is one of {THRESHOLDS}, got {threshold}")
    worlds = probe_worlds(registry)
    order = {m: i for i, m in enumerate(roster.member_ids)}
    per_world, qualify, zero = {}, set(), []
    for e in worlds:
        cands = [(m, rows[(e.id, m)]) for m in roster.member_ids]
        best = _best(cands)
        assert best is not None
        if best["units"] <= 0:  # 15.5 review 3: every member would reach 0.93 x 0; the world selects nobody
            zero.append(e.id)
            hit: list[str] = []
        else:
            hit = sorted((m for m, r in cands if r["units"] >= threshold * best["units"]), key=order.__getitem__)
        qualify |= set(hit)
        prod = {m: m.split("/")[0] for m, _ in cands}
        rout = {m: m.split("/")[1] for m, _ in cands}
        per_world[e.id] = {
            "family": e.family, "regime": e.regime, "episode": e.episode_seeds[0], "best": best,
            "reach": hit,
            "best_random_producer": _best([(m, r) for m, r in cands if prod[m] == RANDOM]),
            "best_random_router": _best([(m, r) for m, r in cands if rout[m] == RANDOM]),
            "best_neither": _best([(m, r) for m, r in cands if RANDOM not in (prod[m], rout[m])])}
    fams: dict[str, list[float]] = {}
    for w, d in per_world.items():
        if d["best"]["fill"] is not None:
            fams.setdefault(d["family"], []).append(d["best"]["fill"])
    headroom = {f: {"worlds": len(v), "median_best_fill": median(v), "ceiling": registry.saturation_ceiling,
                    "saturated": median(v) >= registry.saturation_ceiling} for f, v in sorted(fams.items())}
    used = [[w, m, rows[(w, m)]["units"]] for w in sorted(per_world) for m in roster.member_ids]
    return {"format": FORMAT, "rule": rule_text(threshold), "threshold": threshold, "size": SIZE, "horizon": horizon,
            "registry_version": registry.version, "roster_version": roster.version,
            "row_files": [{"name": n, "sha256": s} for n, s in row_files],
            "rows_used_sha256": sha256_bytes(json.dumps(used, separators=(",", ":")).encode()),
            "worlds": [e.id for e in worlds],
            "members": sorted(qualify, key=order.__getitem__),
            "per_world": per_world, "headroom": headroom, "zero_best_worlds": zero,
            "approximation": APPROXIMATION,
            "saturated": sorted(f for f, h in headroom.items() if h["saturated"])}


def dumps(doc: dict) -> bytes:
    return (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode()


def build(rows_paths: Sequence[Path], registry_path: Path, roster_path: Path, threshold: float,
          horizon: int = 100) -> bytes:
    registry, roster = load_registry(registry_path), load_roster(roster_path)
    rows = read_rows(rows_paths, registry, roster, horizon)
    files = [(Path(p).name, sha256_bytes(Path(p).read_bytes())) for p in rows_paths]
    return dumps(derive(rows, registry, roster, threshold, files, horizon))


def load_extra(path: Path, registry: Registry, roster: Roster, *, dry_run: bool = False) -> tuple[tuple[str, ...], str]:
    """(members, sha256) of a list file for the screen: the format, members in the roster; a real screen also needs the
    list made for this very registry and roster."""
    raw = Path(path).read_bytes()
    doc = json.loads(raw)
    if doc.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} file")
    if doc.get("threshold") not in THRESHOLDS:
        raise ValueError(f"{path}: threshold {doc.get('threshold')!r} is not one of ruling 18 / R10 ruling 9's {THRESHOLDS}")
    if not dry_run and doc.get("horizon") != 100:
        raise ValueError(f"{path}: derived from horizon-{doc.get('horizon')} rows; a real screen needs horizon 100")
    if not dry_run and (doc["registry_version"] != registry.version or doc["roster_version"] != roster.version):
        raise ValueError(f"{path}: made for registry {doc['registry_version'][:12]} / roster "
                         f"{doc['roster_version'][:12]}, the screen runs {registry.version[:12]} / {roster.version[:12]}")
    missing = sorted(set(doc["members"]) - set(roster.member_ids))
    if missing:
        raise ValueError(f"{path}: members {missing[:3]} are not in roster {roster.name!r}")
    order = {m: i for i, m in enumerate(roster.member_ids)}
    return tuple(sorted(doc["members"], key=order.__getitem__)), sha256_bytes(raw)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--rows", action="append", required=True, help="probe JSONL (repeatable)")
    ap.add_argument("--registry", required=True)
    ap.add_argument("--roster", required=True)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--out", help="the list file to write")
    ap.add_argument("--check", help="a list file: exit 0 when it reproduces from the rows, else 2")
    ap.add_argument("--horizon", type=int, default=100, help="the rows' horizon (another than 100: dry runs only)")
    a = ap.parse_args(argv)
    paths = [Path(p) for p in a.rows]
    try:
        if a.check:
            old = Path(a.check).read_bytes()
            d = json.loads(old)
            new = build(paths, Path(a.registry), Path(a.roster), d["threshold"], d.get("horizon", 100))
            print("MATCH" if new == old else "MISMATCH")
            return 0 if new == old else 2
        if a.threshold is None or not a.out:
            ap.error("--threshold and --out (or --check)")
        text = build(paths, Path(a.registry), Path(a.roster), a.threshold, a.horizon)
    except ValueError as exc:
        print(f"[wave2_extra] refused: {exc}", file=sys.stderr)
        return 2
    Path(a.out).write_bytes(text)
    doc = json.loads(text)
    print(json.dumps({"members": len(doc["members"]), "threshold": doc["threshold"], "saturated": doc["saturated"],
                      "sha256": sha256_bytes(text)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
