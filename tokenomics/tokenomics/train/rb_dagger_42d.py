"""EXP-0179: the final tier's level taught from `follow:1`'s rule (rebuild ruling 81). No rollout, no solve: the level
labels of every round's records relabelled for the final tier, one fit, the gate and the reads.

**Step 1, play only, the rule at 12 (a stop condition):** `s5` (EXP-0176) with `follow:1` (EXP-0178's arm,
`eval/rb_level_arms42`: the final tier's L-hat = 1 x 3 x the per-cycle input need of the orders routed to the producer,
from its own view) on V at 12 (the 28 world-episodes, `rb_dagger_level.v12_jobs`), plus `own` on one world-episode (must
equal EXP-0176's `s5` V-12 row: units, death, the full-order fields, the head's counts). **`follow_at_12`** when it is
not `short` against `s5`'s recorded V-12 rows by the 3 SE floor in either cell (`rb_dagger_42.v12_reading`) and no play
dies; else stop (exit 3, `follow_not_at_12`): the fallback is sized and goes to the director.

**Step 2, the relabelled records.** Every producer record of every round (0-2 at 12, EXP-0169's kept records; A, B, C
at 42, EXP-0172 / 0173 / 0176's) is copied with the **final tier's** level labels replaced by the rule's value on the
record's own state, everything else unchanged:
- the final tier: a producer that declares (product column 0) a product at the world's top `product_depth` (product
  column 3, `log1p`) over the records of its world file; cross-checked against `fund_trace.producer_roles` on the
  world's configuration: the two sets must be equal and non-empty, and a world outside the training list refuses the
  run;
- y_g = 3 x sum over the producer's product rows x with an edge x -> g (`prod_in_ix`) of `recent_routed_qty`(x) (product
  column 7, `expm1`) x `recipe_input_units`(x) (column 5, `expm1`), over m (`max_replenish`, global `COL_MAXR`), the
  label's own scale (L / m); exact because every final product has one input (`recipe_input_count`, column 4, is 1: a
  final product with more refuses the run);
- the mask, the toggles, the intermediate tier's levels and the orderer records unchanged.

**The labels are continuous** (the rule's value, as `follow:1` played it; the labeller's were integers, ceil'd): the
level head's loss is the Poisson deviance on y = L / m (`rb_dagger_level.level_deviance`), whose saturated term y - y
log y is defined for any y >= 0, so a continuous y needs no change; the decode is unchanged (the ask max(0, L-hat - p)
continuous, the wanted units rounded). **The relabel's effect is reported before the fit** (`relabel`, per family on the
final tier: the mean old label against the mean new one, in units of m).

**Step 3, one fit, warm from `s5`:** the level head gets **one more own-state input on its input rows at zero weight**
(`level_own`, a `Linear(1, 1)` without bias summed onto the head's raw output: the start equal bit for bit, checked):
log1p of the routed need a cycle over m (the same sum without the factor 3; for a product with several inputs its units
split evenly over them), computed in the forward pass from the recorded columns as the toggles' margin and fill are.
Round C's aggregation (`rb_dagger_42c.aggregate_c`: the 42-producer orderer records capped at 46%) and fit
(`fit_level_c`: the epoch chosen on held 42-producer records, every epoch saved) on the relabelled records; `s5`'s
learned accept head kept as it is. The student is `s6`.

**Step 4, the gate:** `s6` (with `s5`'s accept head) over EXP-0172's 4 held-out 42-producer world-episodes above `s5`'s
recorded **50,008** (demand digests equal), else stop (exit 3) and to the director.

**Step 5, the reading:** V at 42 (EXP-0170's nine) **`holds_at_42`** when no play dies, `s6` is at 0.95 of R or more on
at least 7 of the 9 **and** its mean full-order ratio to R (all nine) is 0.95 or more (`rb_level_arms42.arm_reading`
plus the death clause); else `not_yet_at_42`. V at 12 against `s5`'s recorded rows for no regression
(`rb_dagger_42.v12_reading`), with the lead over R reported. Reported: `s6` against `s5`, the full-order ratios, the
calm-wide world-episodes.

**Size (DIAGNOSTICS 61, EXP-0176's measured seconds):** the V-12 plays at `s5`'s measured V-12 seconds, the relabel
pass at its measured seconds per file (`RELABEL_S`: 1.07 s a 12-producer file, 3.76 s a 42-producer one, in parallel),
the fit at round C's measured level-fit wall (595 s, peak 12.3 GB: a ccx23) plus the routed-need input's measured 16 s,
the gate and V-42 plays at `s5`'s measured 42-producer seconds; each class x 1.5; guard = 1.5 x estimate inside
`ALLOWANCE` (4.00: the director's room 3.94, the superviser's extension to 4.00 for the measured fit cost). Events
recorded on every play.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import platform
import sys
import time
import traceback
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import rb_dagger as dg
from . import rb_dagger_42 as D
from . import rb_dagger_42b as B
from . import rb_dagger_42c as C
from . import rb_dagger_level as L
from . import rb_dagger_level_amend as A
from . import rb_dagger_level_amend2 as A2

DRIVER = "tokenomics.train.rb_dagger_42d"
FORMAT = "rb-dagger-42d-v1"
DATASET = "EXP-0179-dagger42d"
REPO = L.REPO
DECODE = D.DECODE
EXP0176 = "experiments/EXP-0176-rb-dagger42c/artifacts/run/read"
S5 = f"{EXP0176}/models/s5.pt"
S5_HEAD = f"{EXP0176}/models/s5_accept.pt"
S5_ROWS = {"gate": f"{EXP0176}/gate_rows.jsonl", "v42": f"{EXP0176}/v42_rows.jsonl", "v12": f"{EXP0176}/v12_rows.jsonl"}
S5_FIT = f"{EXP0176}/fits/s5.json"
RECORDS_C = "/srv/research/event-data/EXP-0176-rb-dagger42c/run/read/records/rC"  # outside git
RECORDS_C_PIN = {"files": 16, "digest": "f8fcbc48fd81fb87fb2f98ca74f8c175aa8cddc9fddc91935c300f07a11f20e6"}
S5_GATE_SUM = 50008.0
OWN_V12 = ("rb-v-ws_loaded-12-calm-020|451129306",)
FOLLOW_ARM = "follow:1"
FOLLOW_WINDOW = 3
# product row columns (`producer_scorer._product_features`, log1p'd quantities) and the global m column
COL_ELIG, COL_DEPTH, COL_COUNT, COL_UNITS, COL_ROUTED = 0, 3, 4, 5, 7
ROUTED_NEED_FIT_S = 16.0  # measured: 11.1 us a call on a round-C record, about 1.4 M calls over the fit's batches
TIER_CHECK_S = 0.05  # measured 0.01-0.02 s a world (a fresh system and producer_roles), rounded up
RELABEL_S = {"12": 1.07, "42": 3.76}  # measured on the research VM: one record file loaded, relabelled and saved
ALLOWANCE = 4.00  # ruling 81: room 3.94 (the director), up to 4.00 for the measured fit cost (the superviser)
SETUP_S = D.SETUP_S
STOP_FACTOR = D.STOP_FACTOR
TYPES = D.TYPES
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_dagger_42d_v1.json"
PREREG_SHA256 = "499ec0107c467a054c04d34edd9760f8d6274f0abee70e4638b6a59e672e8c3c"


HEADS_SOURCE_SHA256 = "320450adc2f235789e9acabff171eabb216f27e54c956de96a359b10f4596d37"  # A2.heads_batch, copied


def copied_problems() -> list[str]:
    import inspect

    got = hashlib.sha256(inspect.getsource(A2.heads_batch).encode()).hexdigest()
    return [] if got == HEADS_SOURCE_SHA256 else [f"rb_dagger_level_amend2.heads_batch changed since it was copied "
                                                  f"({HEADS_SOURCE_SHA256[:12]} -> {got[:12]})"]


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _key(x: Mapping[str, Any]) -> str:
    return f"{x['world']}|{int(x['episode'])}"


# --- the rule on a record ---


def routed_need(f: Mapping[str, Any]) -> np.ndarray:
    """Per input row of a producer record, the per-cycle input need of the units routed to it: the sum over its product
    rows x with an edge x -> g of routed(x) x units(x) / count(x) (the own-view EMA through the recipe; exact for a
    single-input product)."""
    P = np.asarray(f["product"], np.float64)
    n_in = np.asarray(f["input"]).shape[0]
    out = np.zeros(n_in, np.float64)
    if not n_in or not P.shape[0]:
        return out
    per_unit = np.expm1(P[:, COL_ROUTED]) * np.round(np.expm1(P[:, COL_UNITS])) / \
        np.maximum(1.0, np.round(np.expm1(P[:, COL_COUNT])))
    edges = f["prod_in_ix"] if "prod_in_ix" in f else f["prod_in"]  # a record holds the array, a live view the list
    e = np.asarray(edges, np.int64).reshape(-1, 2)
    if e.shape[0]:
        np.add.at(out, e[:, 1], per_unit[e[:, 0]])  # vectorised (the fit calls it on every record of every batch)
    return out


def final_pids(recs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]) -> set[str]:
    """The producers of a world file that declare a product at the world's top depth (the queries' tier rule)."""
    top = 0.0
    for f, _y in recs:
        P = np.asarray(f["product"], np.float64)
        if P.shape[0]:
            top = max(top, float(np.round(np.expm1(P[:, COL_DEPTH])).max()))
    out = set()
    for f, y in recs:
        P = np.asarray(f["product"], np.float64)
        if P.shape[0] and np.any((P[:, COL_ELIG] > 0.5) & (np.round(np.expm1(P[:, COL_DEPTH])) == top)):
            out.add(str(y["pid"]))
    return out


def relabel(recs: list, finals: set[str]) -> tuple[list, dict[str, Any]]:
    """The records with the final tier's level labels replaced by the rule's value (y = 3 x need / m on masked rows);
    counts of records changed; raises on a multi-input final product."""
    out, n_final, n_rows, old, new = [], 0, 0, 0.0, 0.0
    for f, y in recs:
        if str(y["pid"]) not in finals or not len(y["level"]):
            out.append((f, y))
            continue
        P = np.asarray(f["product"], np.float64)
        elig = P[:, COL_ELIG] > 0.5
        if np.any(np.round(np.expm1(P[elig, COL_COUNT])) > 1):
            raise ValueError(f"a final-tier record of {y['pid']} declares a product with more than one input")
        _p, m = L.position_and_m(f)
        need = routed_need(f)
        mask = np.asarray(y["mask"], np.float32)
        lev = np.where(mask > 0, FOLLOW_WINDOW * need / m, 0.0).astype(np.float32)
        old += float(np.asarray(y["level"], np.float64)[mask > 0].sum())
        new += float(lev[mask > 0].sum())
        n_final += 1
        n_rows += int((mask > 0).sum())
        out.append((f, dict(y) | {"level": lev}))
    return out, {"final_records": n_final, "label_rows": n_rows, "label_sum_old": old, "label_sum_new": new}


def world_finals(world: str, entries: Mapping[str, Any]) -> set[str]:
    """`fund_trace.producer_roles`' final producers of a world (its configuration, a fresh system)."""
    from ..eval import rb_teacher_grid as gr
    from ..eval import rb_teacher_read as tr
    from ..eval.fund_trace import producer_roles

    j = gr._job(entries[world], 1, "tier", tr.combination(), gr.HEADROOM)
    env = L.env_for(j)
    env.reset(seed=int(j["episode"]))
    return {str(p) for p, t in producer_roles(env.system).items() if t == "final"}


def relabel_one(args: tuple[str, str, str, list[str] | None]) -> dict[str, Any]:
    """One record file copied with its final tier relabelled; the tier from the records checked against
    `producer_roles`' (`expected`; None for a world outside the training list)."""
    w, p, q, expected = args
    r = dg.load_records(Path(p))
    fin = final_pids(r["producer"])
    if expected is None:
        raise ValueError(f"{w}: a world outside the training list")
    if not fin or fin != set(expected):
        raise ValueError(f"{w}: final tier from the records {sorted(fin)} is not producer_roles' {sorted(expected)}")
    prod, st = relabel(r["producer"], fin)
    dg.save_records(Path(q), {"producer": prod, "orderer": r["orderer"]})
    fam = next((x for x in ("ws_wide", "ws_loaded", "sparse_wide") if x in w), "other")
    st = st | {"file": Path(p).name, "finals": sorted(fin), "family": fam, "copy_sha256": _sha(Path(q))}
    Path(str(q) + ".stats.json").write_text(json.dumps(st, sort_keys=True) + "\n")  # after the copy, with its hash
    return st


def _kept(q: Path) -> bool:
    """A relabelled copy is reused only with its stats and its hash matching them."""
    s = Path(str(q) + ".stats.json")
    if not q.exists() or not s.exists():
        return False
    return json.loads(s.read_text()).get("copy_sha256") == _sha(q)


def relabel_files(files: Sequence[tuple[str, Path]], dest: Path, workers: int = 1
                  ) -> tuple[list[tuple[str, Path]], dict[str, Any]]:
    """Each record file copied under `dest` with its final tier relabelled (in parallel; a kept copy is reused); the
    tier cross-checked per world against `producer_roles` on its configuration."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from . import rb_imitation as ri

    entries = {str(e.id): e for e in ri.train_list()}
    expected = {w: sorted(world_finals(w, entries)) for w in sorted({w for w, _p in files}) if w in entries}
    out = [(w, dest / Path(p).parent.name / Path(p).name) for w, p in files]
    todo = [(w, str(p), str(q), expected.get(w)) for (w, p), (_w, q) in zip(files, out) if not _kept(q)]
    if workers <= 1:
        for x in todo:
            relabel_one(x)
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            list(ex.map(relabel_one, todo))
    stats = [json.loads(Path(str(q) + ".stats.json").read_text()) for _w, q in out]
    keys = ("final_records", "label_rows", "label_sum_old", "label_sum_new")
    tot = {k: sum(x[k] for x in stats) for k in keys}
    fams: dict[str, dict[str, float]] = {}
    for x in stats:
        c = fams.setdefault(x["family"], {k: 0.0 for k in keys})
        for k in keys:
            c[k] += x[k]
    by_family = {f: c | {"mean_old": c["label_sum_old"] / c["label_rows"] if c["label_rows"] else None,
                         "mean_new": c["label_sum_new"] / c["label_rows"] if c["label_rows"] else None}
                 for f, c in fams.items()}
    return out, tot | {"final_tier_by_family": by_family, "files": len(out), "relabelled_now": len(todo),
                       "tier_checked_worlds": len(expected),
                       "worlds_outside_list": sorted({w for w, _p in files} - set(expected))}


# --- the level head's own-state input ---


def _rn_class() -> Any:
    from torch import nn

    base = A2._os_class()

    class RoutedNeedProducer(base):  # type: ignore[misc, valid-type]
        """`s5`'s producer with one more own-state input on the level head's input rows (ruling 81)."""

        routed_need = True

        def __init__(self, *a: Any, **k: Any) -> None:
            super().__init__(*a, **k)
            self.level_own = nn.Linear(1, 1, bias=False)  # summed onto the level head's raw output
            with __import__("torch").no_grad():
                self.level_own.weight.zero_()

    return RoutedNeedProducer


def widen_level(sp: Any) -> Any:
    net = _rn_class()(copies=sp.copies, form=sp.form, b0=float(sp.b0))
    if sp.turn is not None:
        net.add_turn_heads(**sp.turn.config())
    state = {k: v.clone() for k, v in sp.state_dict().items()}
    state["level_own.weight"] = net.level_own.weight.detach().clone()
    net.load_state_dict(state)
    return net


def need_input(fs: Sequence[Mapping[str, Any]], m: np.ndarray) -> Any:
    import torch

    need = np.concatenate([routed_need(f) for f in fs]) if fs else np.zeros(0)
    return torch.from_numpy(np.log1p(need / np.maximum(1.0, m)).astype(np.float32)).unsqueeze(-1)


def heads_batch(net: Any, fs: Sequence[Mapping[str, Any]]) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    """`rb_dagger_level_amend2.heads_batch` (copied: that module is pinned) with `level_own` on a routed-need net
    (amendment 2's otherwise)."""
    import torch

    from . import rb_student_v2 as v2

    if not getattr(net, "routed_need", False):
        return A2.heads_batch(net, fs)
    h, pooled, seg, _ = v2.student_trunk_batch(net, list(fs))
    pm = [L.position_and_m(f) for f in fs]
    p = np.concatenate([a for a, _ in pm]) if pm else np.zeros(0)
    m = np.concatenate([np.full(len(a), b) for a, b in pm]) if pm else np.zeros(0)
    if h["input"].shape[0]:
        x = torch.cat([h["input"], pooled[seg["input"]]], 1)
        raw = net.level_raw(x, torch.from_numpy((p / m).astype(np.float32))) + \
            net.level_own(need_input(fs, m)).squeeze(-1)
        with torch.no_grad():
            lev = net.level_over_m(raw.detach()).double() * torch.from_numpy(m)
            ask = torch.clamp(lev - torch.from_numpy(p), min=0.0)
            ask = torch.minimum(ask, L.ACT_TOP * torch.from_numpy(m))
        own = A2.own_state(fs, ask, seg["input"], len(fs))
    else:
        raw = torch.zeros(0)
        own = A2.own_state(fs, torch.zeros(0), torch.zeros(0, dtype=torch.long), len(fs))
    gates = net.gates(pooled) + net.gates_own(own)
    return gates, raw, p, m


def load_level(path: str) -> tuple[Any, Any]:
    import torch

    from . import rb_student_v2 as v2

    d = torch.load(path, weights_only=True)
    if not d.get("routed_need"):
        return A2.load_level(path)
    sp = _rn_class()(copies=d["producer_copies"], form=d["form"], b0=d["b0"])
    if d.get("turn"):
        sp.add_turn_heads(**d["turn"])
    sp.load_state_dict(d["producer"])
    so = v2.StudentV2Orderer(copies=d["orderer_copies"])
    so.load_state_dict(d["orderer"])
    return sp, so


def save_level(path: Path, sp: Any, so: Any) -> str:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"producer": sp.state_dict(), "orderer": so.state_dict(), "producer_copies": sp.copies,
                "orderer_copies": so.copies, "form": sp.form, "b0": float(sp.b0),
                "turn": sp.turn.config() if sp.turn is not None else None, "own_state": True,
                "routed_need": bool(getattr(sp, "routed_need", False))}, path)
    return _sha(path)


@contextlib.contextmanager
def routed_need_heads() -> Iterator[None]:
    """Amendment 2's own-state heads with this module's heads, loader and saver on top (module attributes, restored);
    this run's dataset name."""
    with A2.own_state_heads():
        saved = (L.heads_batch, L.load_level, L.save_level)
        L.heads_batch, L.load_level, L.save_level = heads_batch, load_level, save_level  # type: ignore[assignment]
        A.DATASET = DATASET
        try:
            yield
        finally:
            L.heads_batch, L.load_level, L.save_level = saved  # type: ignore[assignment]


def start_check(sp: Any, net: Any, fs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The widened net equals `s5` on records (gates and the level head's raw output), bit for bit."""
    import torch

    with torch.no_grad():
        g0, r0, _p, _m = A2.heads_batch(sp, fs)
        g1, r1, _p, _m = heads_batch(net, fs)
    return {"decisions": len(fs), "equal": bool(torch.equal(g0, g1) and torch.equal(r0, r1))}


# --- plays ---


def play6(args: tuple[dict, str, str, str, str]) -> dict[str, Any]:
    """An `s6` play with `acc:exp` and `s5`'s accept head; the head's declines in `accept_head`."""
    from ..eval.events import driver_tables, store
    from ..eval.rb_accept12_probe import _accept_replaced
    from . import rb_accept_head as H

    job, models, head_path, out, group = args
    pol = H.StudentAccept(H.load_head(head_path))
    with routed_need_heads(), _accept_replaced(pol):
        A.DATASET = DATASET
        row = A.play_labelled((job, models, DECODE, out, group, False))
    if pol.rows:
        w = store.SegmentWriter(Path(row["es_work"]))
        driver_tables.write(w, int(row["es_episode_id"]), {"accept_head": [dict(r, seq=i)
                                                                           for i, r in enumerate(pol.rows)]})
        w.close()
    return row | {"group": group, "models": Path(models).stem,
                  "head_declines": int(sum(r["declined"] for r in pol.rows)),
                  "head_composites": int(sum(r["composites"] for r in pol.rows))}


def play_follow12(args: tuple[dict, str]) -> dict[str, Any]:
    """Step 1: `s5` with `follow:1` (or `own`) on a V-12 world-episode (`rb_level_arms42.play`)."""
    import torch

    from ..eval import rb_level_arms42 as M

    job, out = args
    torch.set_num_threads(1)
    return M.play(job, out, str(REPO / S5), str(REPO / S5_HEAD), DATASET) | {"group": "follow12"}


def follow12_jobs(horizon: int = L.HORIZON, n: int | None = None) -> list[dict]:
    out = []
    for j in L.v12_jobs(n, horizon):
        for arm in ("own", FOLLOW_ARM):
            if arm == "own" and _key(j) not in OWN_V12:
                continue
            out.append(dict(j) | {"arm": arm, "job_id": f"follow12:{arm}|{_key(j)}", "kind": "follow12"})
    return out


# --- readings ---


def s5_rows(name: str) -> dict[str, Mapping[str, Any]]:
    return {_key(r): r for r in dg._read(REPO / S5_ROWS[name])}


def follow12_reading(rows: Sequence[Mapping[str, Any]], dry: bool = False) -> dict[str, Any]:
    from ..eval import rb_orderer_swap42 as S

    s5 = s5_rows("v12")
    invalid = []
    for r in rows:
        if r["arm"] == "own" and not dry:
            ref = s5.get(_key(r))
            if ref is None or S._own_fields(ref) != S._own_fields(r):
                invalid.append(f"{r['job_id']}: own differs from s5's EXP-0176 V-12 row")
    fr = {_key(r): r for r in rows if r["arm"] == FOLLOW_ARM}
    v = D.v12_reading(fr, s5)
    deaths = sorted(k for k, r in fr.items() if r["dead"])
    ok = v["reading"] == "no_regression" and not deaths
    return {"reading": "follow_at_12" if ok else "follow_not_at_12", "invalid": invalid, "v12": v, "deaths": deaths}


def v42_reading(rows: Mapping[str, Mapping[str, Any]], n: int = 9) -> dict[str, Any]:
    from ..eval import rb_level_arms42 as M

    rd = M.arm_reading(rows, D.v42_refs(), n)
    holds = rd["reading"] == "lifts" and not rd["deaths"]
    return rd | {"reading": "holds_at_42" if holds else "not_yet_at_42"}


# --- size ---


def size_plan(type_: str = "ccx23") -> dict[str, Any]:
    from ..eval import rb_transfer42_read as T

    w = TYPES[type_]
    f = STOP_FACTOR
    s5 = {k: s5_rows(k) for k in S5_ROWS}
    v12 = [f * (float(r["seconds"]) + L.RECORD_S) for r in s5["v12"].values()]
    p1 = v12 + [max(v12)]  # 28 follow plays and own
    relabel = f * (D.N12_FILES * RELABEL_S["12"] + (32 + 16 + 16) * RELABEL_S["42"]) / w  # in parallel
    fit = f * (float(json.loads((REPO / S5_FIT).read_text())["wall_s"]) + ROUTED_NEED_FIT_S)  # loads included
    p42 = [f * (float(r["seconds"]) + T.RECORD_42_S) for k in ("gate", "v42") for r in s5[k].values()]
    plays = p42 + v12
    tier = f * TIER_CHECK_S * 120  # about 110 worlds, measured 0.02 s each
    work = (max(sum(p1) / w, max(p1)) + relabel + tier + fit + max(sum(plays) / w, max(plays)) + 60.0)
    est = (work + SETUP_S) * w / 3600
    guard = f * est
    return {"run": guard <= ALLOWANCE, "type": type_, "workers": w, "estimate_vcpu_h": round(est, 3),
            "guard_vcpu_h": round(guard, 3), "work_s": round(work), "stop_s": int(f * work), "allowance": ALLOWANCE,
            "parts_s": {"follow12": round(sum(p1)), "relabel": round(relabel), "tier_check": round(tier),
                        "fit": round(fit), "plays": round(sum(plays))},
            "memory": {"fit_peak_mb_round_c": float(json.loads((REPO / S5_FIT).read_text())["peak_rss_mb"]),
                       "note": "the same records and cap as round C's fit: a ccx23 (16 GB)"},
            "rule": "DIAGNOSTICS 61: each class at its measured seconds x 1.5; guard = 1.5 x estimate"}


# --- run ---


def run(out: Path, records_r0: Path, records_r12: Path, records_a: Path, records_b: Path, records_c: Path,
        sizes: Mapping[str, Any], workers: int, source_commit: str, dry: bool, horizon: int = L.HORIZON,
        filt: Mapping[str, int | None] | None = None) -> int:
    import gc

    from ..eval import rb_transfer42_read as T
    from ..eval.events import driver_tables, store
    from ..eval.events import rb_record as rr

    filt = dict(filt or {})
    out.mkdir(parents=True, exist_ok=True)
    stamps = {"start": time.time()}
    segs = rr.Segments(out / "events", DATASET)
    doc: dict[str, Any] = {"format": FORMAT, "dry_run": dry, "source_commit": source_commit, "sizes": dict(sizes),
                           "prereg_sha256": PREREG_SHA256}
    row_files = ("follow12_rows.jsonl", "gate_rows.jsonl", "v42_rows.jsonl", "v12_rows.jsonl")

    def sweep() -> None:
        pend = [(int(r["es_episode_id"]), Path(r["es_work"])) for fl in row_files for r in dg._read(out / fl)
                if Path(r.get("es_work", "")).exists()]
        if pend:
            segs.close(pend)

    def write(d: Mapping[str, Any]) -> None:
        sweep()
        man = segs.finish(source_commit)
        con = store.connect()
        ver = list(store.verify(con, out / "events" / "dataset", man) or [])
        store.attach_views(con, str(out / "events" / "dataset"))
        have = {int(x[0]) for x in con.execute("SELECT episode_id FROM episodes").fetchall()}
        rows = [r for fl in row_files for r in dg._read(out / fl)]
        ver += [f"row {r.get('job_id') or r.get('play_key')}: episode not in the dataset" for r in rows
                if int(r["es_episode_id"]) not in have]
        driver_tables.attach_views(con, str(out / "events" / "dataset"))
        ver += C.head_check(con, rows)
        d = dict(d) | {"events": {"manifest_sha256": store.manifest_sha256(man), "verify": ver or "MATCH"}}
        if ver:
            d |= {"status": "invalid", "invalid": list(d.get("invalid") or []) + [f"dataset: {x}" for x in ver]}
        (out / "reading.json").write_text(json.dumps(d | {"seconds": {k: round(v - stamps["start"], 1)
                                                                       for k, v in stamps.items()}},
                                                     indent=1, sort_keys=True, default=str) + "\n")

    def close(r: Mapping[str, Any]) -> None:
        segs.close([(int(r["es_episode_id"]), Path(r["es_work"]))])

    def pooled(fn: Any, items: Sequence[Any], key_of: Any, path: Path, row_key: str) -> list[dict]:
        done = {r[row_key] for r in dg._read(path)}
        B.pool_append(fn, [x for x in items if key_of(x) not in done], workers, path, close)
        return dg._read(path)

    sweep()
    # step 1: the rule at 12
    C._phase(out, "follow12")
    fj = follow12_jobs(horizon, filt.get("v12"))
    rows1 = pooled(play_follow12, [(j, str(out / "events")) for j in fj], lambda x: x[0]["job_id"],
                   out / "follow12_rows.jsonl", "job_id")
    r1 = follow12_reading(rows1, dry)
    doc["follow12"] = r1
    stamps["follow12"] = time.time()
    if r1["invalid"] and not dry:
        write(doc | {"status": "invalid", "invalid": r1["invalid"]})
        return 2
    if r1["reading"] != "follow_at_12" and not dry:
        write(doc | {"status": "stopped", "stop": "follow_not_at_12"})
        return 3
    # step 2: the relabelled records
    C._phase(out, "relabel")
    ws = D.worlds()
    f12 = D.files12(records_r0, records_r12)
    if filt.get("worlds"):
        keep = sorted({w for w, _p, _d in f12})[:2]
        f12 = [x for x in f12 if x[0] in keep]
    a_jobs = D.round_jobs(ws["round"][:filt["worlds"]] if filt.get("worlds") else ws["round"], D.SPACING, horizon)
    b_jobs = B.round_jobs(ws["round"][:filt["worlds"]] if filt.get("worlds") else ws["round"], horizon)
    c_jobs = C.round_jobs(ws["round"][:filt["worlds"]] if filt.get("worlds") else ws["round"], horizon)
    f42 = [(j["world"], records_a / D._rec_path(Path("."), j).name) for j in a_jobs] + \
        [(j["world"], records_b / B._rec_path(Path("."), j).name) for j in b_jobs] + \
        [(j["world"], records_c / C._rec_path(Path("."), j).name) for j in c_jobs]
    f42 = [(w, p) for w, p in f42 if p.exists()]
    rel12, st12 = relabel_files([(w, p) for w, p, _d in f12], out / "relabelled" / "r12", workers)
    rel42, st42 = relabel_files(f42, out / "relabelled" / "r42", workers)
    doc["relabel"] = {"12": st12, "42": st42}
    stamps["relabel"] = time.time()
    # step 3: the fit
    C._phase(out, "level_fit")
    held42 = dg.heldout_worlds([{"world": str(e.id)} for e in ws["round"]])
    held12 = dg.heldout_worlds([{"world": w} for w, _p, _d in f12])
    mp = out / "models" / "s6.pt"
    fits = out / "fits"
    fits.mkdir(parents=True, exist_ok=True)
    if not mp.exists():
        t0 = time.time()
        with routed_need_heads():
            sp5, so = A2.load_level(str(REPO / S5))
            sp = widen_level(sp5)
            train, hold, hold42, counts = C.aggregate_c(rel12, rel42, held12 | held42)
            chk = start_check(sp5, sp, [f for f, _ in (hold["producer"] or train["producer"])[:256]])
            if not chk["equal"] and not dry:
                write(doc | {"status": "invalid", "invalid": ["start check: the widened net differs from s5"],
                             "start_check": chk})
                return 2
            fr = C.fit_level_c(sp, so, train, hold, hold42, out / "models" / "epochs") | {
                "counts": counts, "warm": S5, "start_check": chk, "wall_s": round(time.time() - t0, 1),
                "peak_rss_mb": B._peak_rss_mb()}
            fr["models_sha256"] = save_level(mp, sp, so)
        (fits / "s6.json").write_text(json.dumps(fr, indent=1, sort_keys=True, default=str) + "\n")
        del train, hold, hold42
        gc.collect()
    fr = json.loads((fits / "s6.json").read_text())
    doc["fit"] = fr
    stamps["level_fit"] = time.time()
    if fr["diverged"]:
        write(doc | {"status": "stopped", "stop": "s6 diverged"})
        return 3
    # step 4: the gate
    C._phase(out, "gate")
    hp = REPO / S5_HEAD
    gj = [D._job(e, horizon, "gate") for e in ws["gate"]][:filt.get("gate") or 4]
    rows_g = pooled(play6, [(j, str(mp), str(hp), str(out / "events"), "gate_s6") for j in gj],
                    lambda x: D.play_key(x[4], x[1], x[0]), out / "gate_rows.jsonl", "play_key")
    g = B.gate_reading({_key(r): r for r in rows_g}, s5_rows("gate"), len(gj))
    doc["gate"] = g
    stamps["gate"] = time.time()
    if not g["continue"] and not dry:
        write(doc | {"status": "stopped", "stop": "no_convergence"})
        return 3
    # step 5: the reads
    C._phase(out, "reads")
    v42 = [j for j in T.jobs(horizon) if j["stack"] == "s2"][:filt.get("v42") or 9]
    rows_42 = {_key(r): r for r in pooled(play6, [(j, str(mp), str(hp), str(out / "events"), "v42") for j in v42],
                                          lambda x: D.play_key(x[4], x[1], x[0]), out / "v42_rows.jsonl", "play_key")}
    v12 = L.v12_jobs(filt.get("v12"), horizon)
    rows_12 = {_key(r): r for r in pooled(play6, [(j, str(mp), str(hp), str(out / "events"), "v12") for j in v12],
                                          lambda x: D.play_key(x[4], x[1], x[0]), out / "v12_rows.jsonl", "play_key")}
    R12 = L.r_rows(L.references()["members"]) if not dry else {}
    doc |= {"status": "valid", "v42": v42_reading(rows_42, len(v42)), "v12": D.v12_reading(rows_12, s5_rows("v12")),
            "v12_lead_over_R": dg.paired(rows_12, R12, sorted(k for k in R12 if k in rows_12)) if R12 else None,
            "v42_against_s5": {k: float(r["units"]) / float(s5_rows("v42")[k]["units"]) for k, r in rows_42.items()
                               if k in s5_rows("v42")}}
    stamps["end"] = time.time()
    write(doc)
    return 0 if doc["status"] == "valid" else 2


def recompute(out: Path) -> int:
    old = json.loads((out / "reading.json").read_text())
    new: dict[str, Any] = {}
    if "follow12" in old:
        f = follow12_reading(dg._read(out / "follow12_rows.jsonl"), bool(old.get("dry_run")))
        new["follow12"] = f
    if "gate" in old:
        new["gate"] = B.gate_reading({_key(r): r for r in dg._read(out / "gate_rows.jsonl")}, s5_rows("gate"),
                                     old["gate"]["world_episodes"])
    if "v42" in old:
        rows = {_key(r): r for r in dg._read(out / "v42_rows.jsonl")}
        new["v42"] = v42_reading(rows, len(rows) if old.get("dry_run") else 9)
    if "v12" in old:
        new["v12"] = D.v12_reading({_key(r): r for r in dg._read(out / "v12_rows.jsonl")}, s5_rows("v12"))
    diff = [k for k in new if json.dumps(new[k], sort_keys=True, default=str) !=
            json.dumps(old.get(k), sort_keys=True, default=str)]
    print("MATCH" if not diff else f"MISMATCH {diff}")
    return 0 if not diff else 2


# --- pre-registration ---


def document() -> dict[str, Any]:
    from ..eval import rb_level_arms42 as M
    from ..eval import rb_orderer_swap42 as S

    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    ws = D.worlds()
    return json.loads(json.dumps({
        "format": "rb-prereg-dagger-42d-v1", "driver": DRIVER, "ruling": "rebuild ruling 81 (the director)",
        "method": __doc__, "round_worlds": [str(e.id) for e in ws["round"]],
        "gate_worlds": [str(e.id) for e in ws["gate"]], "s5_gate_sum": S5_GATE_SUM, "own_v12": list(OWN_V12),
        "follow_arm": FOLLOW_ARM, "follow_window": FOLLOW_WINDOW, "columns": [COL_ELIG, COL_DEPTH, COL_COUNT,
                                                                               COL_UNITS, COL_ROUTED],
        "allowance_vcpu_h": ALLOWANCE, "dataset": DATASET, "sample": dict(dg.SAMPLE),
        "orderer_cap_42": C.ORDERER_CAP_42, "line_42": D.LINE_42, "min_42": D.MIN_42,
        "heads_source_sha256": HEADS_SOURCE_SHA256, "relabel_s": dict(RELABEL_S), "tier_check_s": TIER_CHECK_S,
        "routed_need_fit_s": ROUTED_NEED_FIT_S,
        "inputs": {p: _sha(REPO / p) for p in (S5, S5_HEAD, S5_FIT, *S5_ROWS.values(), D.EXP0170_ROWS)},
        "records": {"round_a": dict(D.RESUME_RECORDS), "round_b": dict(C.RECORDS_B_PIN), "round_c": dict(RECORDS_C_PIN),
                    "round0_digest": A.pinned_records_digest(), "rounds12_digest": D.R12_DIGEST},
        "pins": {"dagger42c": C.PREREG_SHA256, "level_arms42": M.PREREG_SHA256, "orderer_swap42": S.PREREG_SHA256,
                 "amend1": A.PREREG_SHA256, "amend2": A2.PREREG_SHA256, "v1": L.PREREG_SHA256},
        "x86": True, "source_sha256": hashlib.sha256(body.encode()).hexdigest()}))


def prereg_problems() -> list[str]:
    if not PREREG_SHA256 or not PREREG.exists():
        return [f"{PREREG.name} is not pinned"]
    raw = PREREG.read_bytes()
    out = [] if hashlib.sha256(raw).hexdigest() == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc, want = json.loads(raw), document()
    return out + [f"{PREREG.name}: {k} differs" for k in sorted(set(doc) | set(want)) if doc.get(k) != want.get(k)]


def freeze() -> str:
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--records-r0", help="EXP-0169's round-0 records (outside git)")
    ap.add_argument("--records-r12", default=D.RECORDS_R12)
    ap.add_argument("--records-a", default=C.RECORDS_A)
    ap.add_argument("--records-b", default=C.RECORDS_B)
    ap.add_argument("--records-c", default=RECORDS_C)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx23", choices=tuple(TYPES))
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=L.HORIZON)
    ap.add_argument("--worlds", type=int, help="dry run: the first n round world-episodes (and 2 worlds at 12)")
    ap.add_argument("--gate", type=int)
    ap.add_argument("--v42", type=int)
    ap.add_argument("--v12", type=int)
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.out_dir:
        print("[dagger42d] refused: --out-dir is required", file=sys.stderr)
        return 2
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stale = out / f"{a.mode}.exit"
    if stale.exists():
        stale.unlink()

    def exit_(code: int, err: str = "") -> int:
        tmp = out / f"{a.mode}.exit.tmp"
        tmp.write_text(json.dumps({"format": FORMAT + "-exit", "exit_code": code, "error": err, "host": platform.node(),
                                   "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        tmp.replace(out / f"{a.mode}.exit")
        return code

    filt = {"worlds": a.worlds, "gate": a.gate, "v42": a.v42, "v12": a.v12}
    try:
        if a.mode == "recompute":
            return exit_(recompute(out))
        if not a.dry_run:
            from ..eval import rb_level_arms42 as M

            problems = prereg_problems() + copied_problems() + M.copied_problems() + L.prereg_problems() + \
                L.copied_problems()
            if sum(float(r["units"]) for r in s5_rows("gate").values()) != S5_GATE_SUM or len(s5_rows("gate")) != 4:
                problems.append("s5's pinned gate rows do not sum to S5_GATE_SUM")
            if any(v is not None for v in filt.values()) or a.horizon != L.HORIZON:
                problems.append("a filter needs --dry-run")
            if a.mode == "run" and len(a.source_commit) != 40:
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if problems:
                raise ValueError("; ".join(problems))
        if a.mode == "size":
            plan = size_plan(a.type) | {"prereg_sha256": PREREG_SHA256, "dry_run": a.dry_run}
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            return exit_(0 if plan["run"] else 3)
        sizes = json.loads((out / "sizes.json").read_text()) if (out / "sizes.json").exists() else {}
        if not a.dry_run:
            if sizes.get("prereg_sha256") != PREREG_SHA256 or sizes.get("dry_run"):
                raise ValueError("no real sizes.json under the pinned pre-registration")
            if not sizes.get("run"):
                return exit_(3, "sizes.json says run: false")
        if not a.records_r0:
            raise ValueError("--records-r0 is required")
        r0, r12, ra, rb, rc = (Path(x) for x in (a.records_r0, a.records_r12, a.records_a, a.records_b, a.records_c))
        if not a.dry_run:
            f12 = D.files12(r0, r12)
            d0 = A.records_digest([x for x in f12 if x[2] in ("base", "teacher")])
            d12 = A.records_digest([x for x in f12 if x[2] in ("r1", "r2")])
            da = A.records_digest([(None, p, None) for p in sorted(ra.glob("*.pkl.gz"))])
            db = A.records_digest([(None, p, None) for p in sorted(rb.glob("*.pkl.gz"))])
            dc = A.records_digest([(None, p, None) for p in sorted(rc.glob("*.pkl.gz"))])
            if d0 != A.pinned_records_digest() or d12 != D.R12_DIGEST or da != D.RESUME_RECORDS["digest"] or \
                    db != C.RECORDS_B_PIN["digest"] or dc != RECORDS_C_PIN["digest"]:
                raise ValueError("the kept records differ from their pinned digests")
        return exit_(run(out, r0, r12, ra, rb, rc, sizes, a.workers, a.source_commit, a.dry_run, a.horizon, filt))
    except ValueError as exc:
        print(f"[dagger42d] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
