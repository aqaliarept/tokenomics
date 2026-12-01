"""The worlds of the learned-stack rebuild (rebuild-learned-stack design.md D7, task 1.1; ADR-0070).

Two lists, each on streams of its own, under the rules of every new world set (`spend_cutoff`, `by_part`, TTL 2,
horizon 100):

- **T, the training list** (`rb-train-v1-<family>`): the gate's families at its sizes, not filtered (easy and hard
  draws both train). Every draw is checked against `order_es_worlds.training_reserved_union()`; a world or episode
  seed in it refuses the draw, so T never touches a gate, atlas, M4 / M6 or V seed.
- **V, the validation list** (`rb-valid-v1-<family>`): hard-family draws kept by the pre-screen's revised keep rule
  `r10` (ruling 16; by import: `prescreen.selection_jobs`, its selection episodes, `prescreen.judge`), standard-family
  draws as drawn. Every V
  pool draw, kept or not, is reserved as source `rb_validation` in the newest tier
  (`order_es_worlds.post_v29_reserved_seeds`); V is refused if it meets a seed of the older tiers.

Hard families are drawn as the pre-screen draws them (`registry._region_draw`, the regime halves, the ρ band, the
choice rule); `sparse_wide` is registry v2's generator at a world seed of the stream. Every stage check reads V; the
gate's worlds are never trained on (design.md D7, D8). Notes: openspec/changes/rebuild-learned-stack/notes/1.1.md.

Usage (from tokenomics/):
    python -m tokenomics.train.rb_worlds --mode select --workers N --source-commit C --out-dir D
    python -m tokenomics.train.rb_worlds --mode valid --selection D/selection.json --out D/valid_worlds.json
Dry run: --dry-run --horizon 12 --sizes 12 --scale 8 (targets divided; a dry selection drafts no V list unless
--allow-dry-run-selection).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

from ..eval.gate import CALM, SHOCKED, EpisodeRow
from ..eval.registry import (
    GATE,
    R9_POOL,
    R9_REGIME_INDICES,
    R9_RHO_MAX,
    R9_SELECTION_EPISODES,
    V3_FUND_MECHANISM,
    V3_PARTIAL_DELIVERY,
    WORLD_SPACE_GENERATOR,
    WorldEntry,
    _region_draw,
    _rho,
    r9_choice,
    selection_seed,
)

DRIVER = "tokenomics.train.rb_worlds"
FORMAT = "rb-worlds-selection-v1"
VALID_FORMAT = "rb-valid-worlds-v1"
TRAIN_ATLAS, VALID_ATLAS = "rb-train-v1", "rb-valid-v1"
TRAIN_STAGE, VALID_STAGE = "rb-train", "rb-valid"
RESERVED_SOURCE = "rb_validation"
SPLIT = "development"  # WorldEntry's split field; the lists are no gate split
HARD = ("ws_loaded", "ws_wide")
STANDARD = "sparse_wide"
FAMILIES: dict[int, tuple[str, ...]] = {12: ("ws_loaded", STANDARD), 42: ("ws_loaded", "ws_wide", STANDARD)}
SIZES = (12, 42)
REGIMES = (CALM, SHOCKED)
POOL = R9_POOL  # 512 indices per (list, family, size): calm 0-255, shocked 256-511
HALVES = R9_REGIME_INDICES
EPISODES = 2
HORIZON = 100
# T's default counts (calm, shocked) per size and family; a stage's pre-registration takes a prefix (notes/1.1.md)
T_COUNTS: dict[int, dict[str, tuple[int, int]]] = {
    12: {"ws_loaded": (32, 16), STANDARD: (16, 8)},
    42: {"ws_loaded": (8, 4), "ws_wide": (8, 4), STANDARD: (8, 4)}}
# V's targets (design.md D7): 12: 24 hard (16 / 8) + 8 standard; 42: 6 ws_loaded + 6 ws_wide (8 calm, 4 shocked) + 4
V_TARGETS: dict[int, dict[str, tuple[int, int]]] = {
    12: {"ws_loaded": (16, 8), STANDARD: (6, 2)},
    42: {"ws_loaded": (4, 2), "ws_wide": (4, 2), STANDARD: (3, 1)}}
V_BUDGET_FACTOR = 8  # candidates per kept world a hard V cell may play at most
KEEP_RULE = "r10"  # ruling 16: V's keep rule is the pre-screen's revised one (add-gate-v3 R10 ruling 3)
MIN_BATCH = 4
SELECTION_FILE, LOCK_FILE = "selection.json", "selection_lock.json"
# Ruling 2 (director, 2026-12-01): until gate v3 is frozen its draft registry's seeds stand in no reserved tier, so T
# and V are checked against every world and episode seed of the draft (gate, guard and reserve worlds, both splits).
# At the freeze (add-gate-v3 9.1) the frozen registry's seeds enter the newest tier and this check is dropped.
DRAFT_REGISTRY = Path(__file__).resolve().parents[3] / "experiments" / "EXP-0150-gate-v3-widening" / "artifacts" / \
    "worlds_v3_draft.json"
DRAFT_REGISTRY_SHA256 = "88a08df0a9503c29dbe85c3c0ce7f8361601f4fafcc267af5895a28ab98868fc"
# R10's draft (EXP-0153's pre-screen, screened by EXP-0154): ruling 2 checks T and V against both drafts' seeds
DRAFT_REGISTRY_R10 = Path(__file__).resolve().parents[3] / "experiments" / "EXP-0153-gate-v3-prescreen-r10" / \
    "artifacts" / "worlds_v3_draft.json"
DRAFT_REGISTRY_R10_SHA256 = "289ede5c8b38cb7c0d0d79497bfc5237f20ed46307b9e9a0cd01dc7d71dad092"
DRAFT_REGISTRIES = ((DRAFT_REGISTRY, DRAFT_REGISTRY_SHA256), (DRAFT_REGISTRY_R10, DRAFT_REGISTRY_R10_SHA256))


def stream(atlas: str, family: str) -> str:
    return f"{atlas}-{family}"


def world_id(tag: str, family: str, size: int, regime: str, index: int) -> str:
    return f"rb-{tag}-{family}-{size}-{regime}-{index:03d}"


def _levers(regime: str) -> tuple[bool, str]:
    from ..eval.world_space import CYCLIC, DRIFT

    return (False, CYCLIC) if regime == CALM else (True, DRIFT)


@dataclass(frozen=True)
class Draw:
    """One pool draw: hard families carry the choice, ρ and the in-band candidate index; standard draws carry None."""

    index: int
    seed: int
    choice: str | None
    rho: float | None
    candidate: int | None


def draws(atlas: str, family: str, size: int, regime: str) -> list[Draw]:
    """Every draw of the regime's half, in index order: hard families as `prescreen.draws` (ρ band, the k-th in-band
    draw's choice), the standard family every index."""
    from ..eval.world_space import world_seed

    lo, hi = HALVES[regime]
    if family == STANDARD:
        return [Draw(i, world_seed(stream(atlas, family), size, i), None, None, i - lo) for i in range(lo, hi)]
    shocks, pattern = _levers(regime)
    out, k = [], 0
    for i in range(lo, hi):
        choice = r9_choice(family, k)
        point = _region_draw(stream(atlas, family), size, POOL, choice, shocks, pattern)[i]
        rho = _rho(point.config())
        ok = 0 < rho <= R9_RHO_MAX
        out.append(Draw(i, point.seed, choice, rho, k if ok else None))
        k += ok
    return out


def entry(atlas: str, family: str, size: int, regime: str, d: Draw, *, selection: bool = False) -> WorldEntry:
    """The draw as a world the gate's job runner plays, under the new rules; `selection` = V's candidate form (the 3
    selection seeds), else 2 episodes of the list's stage."""
    from ..eval.shock_profiles import SHOCKS_I
    from ..eval.world_space import episode_seeds

    tag = "t" if atlas == TRAIN_ATLAS else "v"
    wid = world_id(tag, family, size, regime, d.index)
    if family == STANDARD:
        params: dict = {"fanout": 2, "producers": size, "regime": regime}
        params |= {"schedule_length": 7} if regime == CALM else {"shock_profile": SHOCKS_I}
        gen = {"generator": "sparse_wide_family", "params": params}
    else:
        shocks, pattern = _levers(regime)
        point = _region_draw(stream(atlas, family), size, POOL, d.choice, shocks, pattern)[d.index]  # type: ignore[arg-type]
        params = {"producers": size, "levers": point.levers.to_dict(), "shock_window": list(point.shock_window)}
        if regime == SHOCKED:
            params["shock_profile"] = SHOCKS_I
        gen = {"generator": WORLD_SPACE_GENERATOR, "params": params}
    eps = (tuple(selection_seed(stream(atlas, family), size, d.index, j) for j in range(R9_SELECTION_EPISODES))
           if selection else episode_seeds(wid, EPISODES, TRAIN_STAGE if tag == "t" else VALID_STAGE))
    return WorldEntry(id=wid, split=SPLIT, family=family, size=size, regime=regime, world_seed=d.seed,
                      episode_seeds=eps, generator=gen, status=GATE, fund_mechanism=V3_FUND_MECHANISM,
                      partial_delivery=V3_PARTIAL_DELIVERY)


# --- reserved seeds ---


def valid_reserved_seeds() -> set[int]:
    """Source `rb_validation`: every V pool draw of both halves, kept or not, for every size and family V draws:
    its world seed, its selection seeds (hard families) and its `rb-valid` episode seeds. Hashes only, no world is
    built (the ids name the draw)."""
    from ..eval.world_space import episode_seeds, world_seed

    out: set[int] = set()
    for size in SIZES:
        for family in FAMILIES[size]:
            s = stream(VALID_ATLAS, family)
            for regime in REGIMES:
                lo, hi = HALVES[regime]
                for i in range(lo, hi):
                    out.add(world_seed(s, size, i))
                    out.update(episode_seeds(world_id("v", family, size, regime, i), EPISODES, VALID_STAGE))
                    if family != STANDARD:
                        out.update(selection_seed(s, size, i, j) for j in range(R9_SELECTION_EPISODES))
    return out


def _seeds(e: WorldEntry) -> set[int]:
    return {e.world_seed, *e.episode_seeds}


def _check(e: WorldEntry, reserved: Mapping[int, str] | set[int], what: str) -> None:
    hit = sorted(_seeds(e) & set(reserved))
    if hit:
        who = reserved.get(hit[0], "a reserved source") if isinstance(reserved, Mapping) else "a reserved source"
        raise ValueError(f"{what} {e.id}: seed {hit[0]} is reserved ({who}); refusing the draw")


def draft_registries_seeds() -> dict[int, str]:
    """Ruling 2 over every gate v3 draft so far (EXP-0150's and R10's EXP-0153 draft), each read by its pinned sha256:
    the union of their world and episode seeds, mapped to the first world naming each."""
    out: dict[int, str] = {}
    for path, sha in DRAFT_REGISTRIES:
        for seed, src in draft_registry_seeds(path, sha).items():
            out.setdefault(seed, src)
    return out


def draft_registry_seeds(path: Path = DRAFT_REGISTRY, sha256: str = DRAFT_REGISTRY_SHA256) -> dict[int, str]:
    """Ruling 2: every world and episode seed of one gate v3 draft registry, mapped to its world; the file is read by
    its pinned sha256 (refused otherwise)."""
    raw = Path(path).read_bytes()
    if sha256_bytes(raw) != sha256:
        raise ValueError(f"{path}: sha256 {sha256_bytes(raw)[:12]} is not the v3 draft's {sha256[:12]}")
    out: dict[int, str] = {}
    for e in json.loads(raw)["entries"]:
        out.setdefault(int(e["world_seed"]), f"v3 draft registry world {e['id']}")
        for x in e["episode_seeds"]:
            out.setdefault(int(x), f"v3 draft registry episode of {e['id']}")
    return out


def _older_tiers() -> dict[int, str]:
    """Every seed of the three tiers but `rb_validation`, and (ruling 2) of every gate v3 draft registry, mapped to its
    source (V must be disjoint from them)."""
    from .order_es_worlds import every_reserved_seeds

    return draft_registries_seeds() | {s: src for src, seeds in every_reserved_seeds().items()
                                     if src != RESERVED_SOURCE for s in seeds}


# --- T ---


def train_list(counts: Mapping[int, Mapping[str, tuple[int, int]]] = T_COUNTS,
               reserved: Mapping[int, str] | None = None) -> list[WorldEntry]:
    """T: per size, family and regime the first n draws in index order (in band for hard families), 2 `rb-train`
    episodes each. A draw meeting a reserved seed (`training_reserved_union`) refuses the list."""
    if reserved is None:  # the three tiers (training_reserved_union) and, by ruling 2, the v3 draft registry
        from .order_es_worlds import every_reserved_seeds

        reserved = draft_registries_seeds() | {s: src for src, seeds in every_reserved_seeds().items() for s in seeds}
    out = []
    for size in sorted(counts):
        for family, (n_calm, n_shocked) in counts[size].items():
            for regime, n in ((CALM, n_calm), (SHOCKED, n_shocked)):
                got = [d for d in draws(TRAIN_ATLAS, family, size, regime) if d.candidate is not None][:n]
                if len(got) < n:
                    raise ValueError(f"T {family} {size} {regime}: {len(got)} in-band draws, {n} asked")
                for d in got:
                    e = entry(TRAIN_ATLAS, family, size, regime, d)
                    _check(e, reserved, "training draw")
                    out.append(e)
    return out


# --- V's selection ---


@dataclass
class VCell:
    family: str
    size: int
    regime: str
    target: int
    draws: list[Draw]
    decisions: dict[int, dict] = field(default_factory=dict)

    @property
    def candidates(self) -> list[Draw]:
        return [d for d in self.draws if d.candidate is not None]

    @property
    def budget(self) -> int:
        return V_BUDGET_FACTOR * self.target

    def prefix(self) -> list[Draw]:
        out = []
        for d in self.candidates[:self.budget]:
            if d.candidate not in self.decisions:
                break
            out.append(d)
        return out

    def kept(self) -> list[Draw]:
        from ..eval.prescreen import KEEP

        return [d for d in self.prefix() if self.decisions[d.candidate]["decision"] == KEEP][:self.target]  # type: ignore[index]

    def done(self) -> bool:
        return len(self.kept()) >= self.target or len(self.prefix()) >= min(self.budget, len(self.candidates))

    def used(self) -> list[Draw]:
        from ..eval.prescreen import KEEP

        out, n = [], 0
        for d in self.prefix():
            out.append(d)
            n += self.decisions[d.candidate]["decision"] == KEEP  # type: ignore[index]
            if n >= self.target:
                break
        return out

    def next_batch(self) -> list[Draw]:
        if self.done():
            return []
        need = self.target - len(self.kept())
        start = len(self.prefix())
        todo = [d for d in self.candidates[start:self.budget] if d.candidate not in self.decisions]
        return todo[:max(2 * need, MIN_BATCH)]


def scaled_targets(sizes: Sequence[int], scale: int) -> dict[int, dict[str, tuple[int, int]]]:
    """V's targets for the sizes played; a dry run's scale divides them, calm kept at least twice shocked."""
    out = {}
    for size in sizes:
        out[size] = {}
        for family, (c, s) in V_TARGETS[size].items():
            s2 = max(1, s // scale)
            out[size][family] = (max(2 * s2, c // scale), s2)
    return out


def plan_cells(targets: Mapping[int, Mapping[str, tuple[int, int]]]) -> list[VCell]:
    return [VCell(family, size, regime, n, draws(VALID_ATLAS, family, size, regime))
            for size in sorted(targets) for family, (c, s) in targets[size].items() if family != STANDARD
            for regime, n in ((CALM, c), (SHOCKED, s))]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _cid(c: VCell, d: Draw) -> str:
    return world_id("v", c.family, c.size, c.regime, d.index)


def _play(out: Path, spec: dict, cells: list[VCell], horizon: int, workers: int,
          run_job_fn: Callable[[dict], dict[str, str]], log: Callable[[str], None]) -> int:
    """Play the hard cells' candidates in waves until every cell is decided, from the rows on disk (a rerun resumes).
    The waves, the members and the keep rule are the pre-screen's (`prescreen.judge`); -1 on a contract failure."""
    from ..eval import gate_cli as g
    from ..eval.prescreen import judge, selection_jobs, selection_runs

    want = selection_runs(KEEP_RULE) * R9_SELECTION_EPISODES
    episodes = out / "episodes.csv"
    wave = 0
    while True:
        rows = g.read_rows(episodes) if episodes.exists() and episodes.stat().st_size else []
        by: dict[str, list[EpisodeRow]] = {}
        for r in rows:
            by.setdefault(r.world, []).append(r)
        for c in cells:
            for d in c.candidates:
                rs = by.get(_cid(c, d), [])
                if d.candidate not in c.decisions and len(rs) == want:
                    c.decisions[d.candidate] = judge(rs, c.regime, KEEP_RULE)  # type: ignore[index]
        batch = [(c, d) for c in cells for d in c.next_batch()]
        if not batch:
            return wave
        wave += 1
        jobs = [j for c, d in batch
                for j in selection_jobs(entry(VALID_ATLAS, c.family, c.size, c.regime, d, selection=True), KEEP_RULE)]
        keys = {g.job_key(j["world"], j["episode"], j["subject"], j["replicate"]) for j in jobs}
        log(f"[rb_worlds] wave {wave}: {len(batch)} candidates, {len(jobs)} jobs")
        g._execute(out, spec, rows, jobs, keys, workers, (horizon, None, None), run_job_fn, log)
        if g.read_failures(out):
            spec["status"] = g.INVALID
            g._write_spec(out, spec)
            log("[rb_worlds] contract failure(s): invalid")
            return -1


def _draw_doc(d: Draw, decision: dict | None = None) -> dict:
    return {"index": d.index, "seed": d.seed, "choice": d.choice, "rho": d.rho, **(decision or {})}


def selection_doc(cells: list[VCell], targets: Mapping[int, Mapping[str, tuple[int, int]]], pins: Mapping) -> dict:
    from ..eval.prescreen import DEATH, FLOOR_DROP, KEEP, LINE

    hard = []
    for c in cells:
        used = c.used()
        hard.append({
            "family": c.family, "size": c.size, "regime": c.regime, "target": c.target, "budget": c.budget,
            "kept": [_draw_doc(d, c.decisions[d.candidate]) for d in c.kept()],  # type: ignore[index]
            "candidates_used": len(used),
            "decided": {r: sum(c.decisions[d.candidate]["decision"] == r for d in used)  # type: ignore[index]
                        for r in (KEEP, LINE, FLOOR_DROP, DEATH)},
            "short": c.target - len(c.kept())})
    standard = [{"size": size, "regime": regime, "draws": [
        _draw_doc(d) for d in draws(VALID_ATLAS, STANDARD, size, regime)[:n]]}
        for size in sorted(targets) if STANDARD in targets[size]
        for regime, n in zip(REGIMES, targets[size][STANDARD])]
    return {"format": FORMAT, "pins": dict(pins), "hard": hard, "standard": standard,
            "short": [f"{h['family']}/{h['size']}/{h['regime']}: {h['short']} short" for h in hard if h["short"]]}


def select_pins(*, horizon: int, dry_run: bool, sizes: Sequence[int], scale: int) -> dict:
    from ..eval.prescreen import FLOOR, LINES, RULES

    return {"driver": DRIVER, "format": FORMAT, "atlas": VALID_ATLAS, "horizon": horizon, "dry_run": dry_run,
            "sizes": list(sizes), "scale": scale, "targets": {str(k): v for k, v in scaled_targets(sizes, scale).items()},
            "budget_factor": V_BUDGET_FACTOR, "pool": POOL, "lines": LINES, "fill_floor": FLOOR,
            "keep_rule": KEEP_RULE, "members": list(RULES[KEEP_RULE].member_ids),
            "replicates": {f"{p}/{o}": n for p, o, n in RULES[KEEP_RULE].members},
            "survivors": list(RULES[KEEP_RULE].survivors),
            "selection_episodes": R9_SELECTION_EPISODES, "rho_max": R9_RHO_MAX,
            "fund_mechanism": V3_FUND_MECHANISM, "partial_delivery": V3_PARTIAL_DELIVERY}


def select(out: Path, *, workers: int, horizon: int = HORIZON, source_commit: str | None = None,
           dry_run: bool = False, sizes: Sequence[int] = SIZES, scale: int = 1,
           run_job_fn: Callable[[dict], dict[str, str]] | None = None, log: Callable[[str], None] = print) -> int:
    """V's selection: refuses V if one of its seeds is in an older reserved tier; plays the hard cells; writes the
    locked selection. 0 = locked, 2 = invalid."""
    from ..eval import gate_cli as g
    from ..eval.provenance import source_fingerprint

    if not dry_run and (horizon != HORIZON or tuple(sizes) != SIZES or scale != 1):
        raise ValueError("a real selection plays both sizes at horizon 100, unscaled; filters need --dry-run")
    if not dry_run and (not source_commit or len(source_commit) != 40):
        raise ValueError("a real selection needs a 40-hex --source-commit")
    older = set(_older_tiers())
    clash = sorted(valid_reserved_seeds() & older)
    if clash:
        raise ValueError(f"V's pool meets {len(clash)} seed(s) of an older reserved tier (first {clash[0]}); refusing")
    targets = scaled_targets(sizes, scale)
    source = source_fingerprint(source_commit or None)
    pins = json.loads(json.dumps(select_pins(horizon=horizon, dry_run=dry_run, sizes=sizes, scale=scale) | {
        "source": {"tree_sha256": source["tree_sha256"], "commit": source["commit"]}}))  # as spec.json reads back
    out.mkdir(parents=True, exist_ok=True)
    spec_path = out / "spec.json"
    old = json.loads(spec_path.read_text()) if spec_path.exists() else None
    if old is not None and old.get("pins") != pins:
        raise ValueError(f"{out} holds a selection with other pins; refusing to resume")
    if (out / "episodes.csv").exists() and old is None:
        raise ValueError(f"{out}/episodes.csv exists without spec.json; refusing to resume")
    from ..eval.prescreen import selection_rosters

    spec = g._open_spec(out, old, workers, {"experiment": out.name, "driver": DRIVER, "mode": "select",
                                            "kind": "dry-run" if dry_run else "select", "pins": pins,
                                            "rosters": [r.payload() | {"content_hash": r.version}
                                                        for r in selection_rosters(KEEP_RULE)],
                                            "source": source})
    g._write_spec(out, spec)
    g.ensure_failures_file(out)
    cells = plan_cells(targets)
    waves = _play(out, spec, cells, horizon, workers, run_job_fn or g.run_job, log)
    if waves < 0:
        return 2
    doc = selection_doc(cells, targets, pins)
    text = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode()
    digest = sha256_bytes(text)
    lock = out / LOCK_FILE
    if lock.exists():
        locked = json.loads(lock.read_text())["selection_sha256"]
        if locked != digest:
            raise ValueError(f"{lock} locks selection {locked}, the rows give {digest}: refusing to overwrite")
    else:
        tmp = out / (SELECTION_FILE + ".tmp")
        tmp.write_bytes(text)
        tmp.replace(out / SELECTION_FILE)
        ltmp = lock.with_suffix(".tmp")
        ltmp.write_text(json.dumps({"format": FORMAT, "selection_sha256": digest, "dry_run": dry_run,
                                    "locked_at": datetime.now(timezone.utc).isoformat()}, indent=1) + "\n")
        ltmp.replace(lock)
    spec["status"] = "complete"
    spec["result"] = {"selection_sha256": digest, "waves": waves, "short": doc["short"]}
    g._write_spec(out, spec)
    log(f"[rb_worlds] V selection {digest} locked; short: {doc['short'] or 'none'}")
    return 0


def load_selection(path: Path) -> tuple[dict, str]:
    lock_path = path.parent / LOCK_FILE
    if not path.exists() or not lock_path.exists():
        raise ValueError(f"{path}: no locked selection ({path.name} and {LOCK_FILE} must both exist)")
    text = path.read_bytes()
    digest = sha256_bytes(text)
    if json.loads(lock_path.read_text()).get("selection_sha256") != digest:
        raise ValueError(f"{path}: sha256 {digest} is not the locked one")
    return json.loads(text), digest


def valid_list(selection: Path, *, allow_dry_run: bool = False) -> list[WorldEntry]:
    """V as worlds: the kept hard draws and the standard draws of a locked selection, 2 `rb-valid` episodes each,
    checked against the older reserved tiers."""
    doc, _ = load_selection(selection)
    if doc["pins"]["dry_run"] and not allow_dry_run:
        raise ValueError(f"{selection} is a dry run's selection; V is built from a real one")
    out = []
    for h in doc["hard"]:
        for k in h["kept"]:
            out.append(entry(VALID_ATLAS, h["family"], h["size"], h["regime"],
                             Draw(k["index"], k["seed"], k["choice"], k["rho"], 0)))
    for s in doc["standard"]:
        for k in s["draws"]:
            out.append(entry(VALID_ATLAS, STANDARD, s["size"], s["regime"], Draw(k["index"], k["seed"], None, None, 0)))
    older = _older_tiers()
    for e in out:
        _check(e, older, "V world")
    return out


def write_valid(selection: Path, out: Path, *, allow_dry_run: bool = False) -> str:
    doc, digest = load_selection(selection)
    worlds = valid_list(selection, allow_dry_run=allow_dry_run)
    text = json.dumps({"format": VALID_FORMAT, "selection_sha256": digest, "dry_run": doc["pins"]["dry_run"],
                       "worlds": [e.to_dict() | {"fund_mechanism": e.fund_mechanism,
                                                 "partial_delivery": e.partial_delivery} for e in worlds]},
                      indent=1, sort_keys=True) + "\n"
    out.write_text(text)
    return sha256_bytes(text.encode())


def _exit_marker(out: Path | None, mode: str, code: int, error: str = "") -> None:
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{mode}.exit.tmp"
    tmp.write_text(json.dumps({"format": "rb-worlds-exit-v1", "exit_code": code, "error": error,
                               "time": datetime.now(timezone.utc).isoformat()}) + "\n")
    tmp.replace(out / f"{mode}.exit")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("select", "valid"), default="select")
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--source-commit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--sizes", default="12,42")
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--selection")
    ap.add_argument("--out")
    ap.add_argument("--allow-dry-run-selection", action="store_true")
    a = ap.parse_args(argv)
    if a.mode == "valid":  # the marker `valid.exit` sits beside --out (the 1.1 review)
        if not a.selection or not a.out:
            _exit_marker(Path(a.out).parent if a.out else None, "valid", 2, "--mode valid needs --selection and --out")
            ap.error("--mode valid needs --selection and --out")
        where = Path(a.out).parent
        try:
            print(write_valid(Path(a.selection), Path(a.out), allow_dry_run=a.allow_dry_run_selection))
        except ValueError as exc:
            print(f"[rb_worlds] refused: {exc}", file=sys.stderr)
            _exit_marker(where, "valid", 2, str(exc))
            return 2
        except Exception:  # noqa: BLE001 - the watchdog needs a marker
            _exit_marker(where, "valid", 1, traceback.format_exc()[-2000:])
            raise
        _exit_marker(where, "valid", 0)
        return 0
    if not a.out_dir:
        ap.error("--mode select needs --out-dir")
    out = Path(a.out_dir)
    try:
        code = select(out, workers=a.workers, horizon=a.horizon, source_commit=a.source_commit, dry_run=a.dry_run,
                      sizes=[int(x) for x in a.sizes.split(",")], scale=a.scale)
    except ValueError as exc:
        print(f"[rb_worlds] refused: {exc}", file=sys.stderr)
        _exit_marker(out, "select", 2, str(exc))
        return 2
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        _exit_marker(out, "select", 1, traceback.format_exc()[-2000:])
        raise
    _exit_marker(out, "select", code)
    return code


if __name__ == "__main__":
    sys.exit(main())
