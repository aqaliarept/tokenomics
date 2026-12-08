"""Measurement 59.2 (rebuild ruling 62): why the replenish head is flat on held-out loaded worlds. 59.1 read `family`
(neither the driver nor the split); three causes stay open, each with its own response: `trunk` (s2's frozen trunk and a
linear readout of it), `timing` (the need is learnt, the cycle of the teacher's batch is not), `plan` (the ask is not a
function of what a producer sees), and `gap` (a fit tracks in sample by cell and not held out). Offline on 59.1's kept
records (no regeneration); nothing pinned is edited: 59.1's driver (`rb_dagger_offline`, pre-registration d1c57f5f) and
EXP-0164's (`rb_dagger`) run by import, `rb_dagger.fit_student` copied for arm E with a drift guard (`COPIED`).

0. **Inputs, checked before anything is read (a miss stops, exit 4):** 59.1's records against its
   `records_manifest.json`, its event dataset against its `dataset_manifest.json`, its `rollouts.jsonl` and
   `offline.json` by SHA-256, EXP-0164's models against their fit records.
1. **Series keys from the event record:** a producer record is one producing decision, in play order; record i of an
   episode is row i of `producer_command` ordered by (cycle, seq), so a masked input row is keyed (episode, producer,
   input product, cycle). Checked: the counts per episode equal, every replenishment order placed in the episode is for
   an (owner, product) its aligned records list; on the teacher-driven held-out episodes the share of input rows whose
   label in units (round(expm1(u) x `max_replenish`)) equals the units placed is reported.
2. **In-sample rows by cell (row 1):** s2's training sample (`rb_dagger.aggregate`, as the run drew it) split by family
   x driver (the stride's job-order index gives each sampled record its rollout), each cell against its own best
   constant, for the head as run, M1, M2 (59.1's fits, refitted and checked equal to 59.1's to 1e-6, saved) and arm E.
3. **Window rows (row 2):** on every held-out cell and V, per series, non-overlapping windows of k = 1, 2, 4, 8 cycles
   ((cycle - 1) // k), the window's label and prediction **means** (the sum over k: k = 1 is the row itself and the loss
   keeps the form the line was set on), M1's loss (mean(mu - y log mu), mu floored at exp(-20) as M1's clamp) of every
   arm's played mean against the cell's best constant (the mean of the window means). The rows are a query
   (`WINDOW_SQL`) over the input rows written as Parquet (`ask_rows.parquet`).
4. **Arm E, the next run's student as it would be fitted:** `rb_student_v2.from_base` (copies chosen on every round-0
   record), **the start checked as an equality** before any fit (gates and u on every held-out producer record, the
   orderer on the first `ORDERER_CHECK` held-out orderer records, ruling 60's tolerances); the replenish loss M1's on y
   = q / `max_replenish` through the head's log form (eta = log(expm1(u)), u clamped as eta >= -20, <= the head's edge),
   the trunk free, the gates and the orderer as run; s2's training sample; `rb_dagger.fit_student`'s schedule (4 epochs,
   +2 while the held-out score falls by more than 1%, at most 8; the played epoch by the held-out curve). Rows 1 and 2.
5. **The closed loop (ruling 59's check; not a reading, it decides the next fit's form):** on the swap's three V-12 calm
   world-episodes, events recorded, arms the base stack, (c) s2's gates and orderer with the base stack's replenish
   quantities, s2 with M1's head, s2 with M2's head (probability x size), E. The base stack's units must equal
   EXP-0164's monitor rows (else exit 4); the present teacher's EXP-0160 rows beside them where they exist.

**The pre-stated reading** (`reading`): the cells are `ws_loaded/base` and `ws_loaded/teacher` held out; a model tracks
when its loss ratio is at most 0.70 (59.1's line); a cell with fewer than 1,000 ask decisions decides nothing (then
`undefined`). `gap` = M1 tracks in sample on both cells and is flat held out on at least one; else `trunk` = E tracks at k
= 1 on both; else `timing` = E tracks at k = 4 on both; else `plan`. **The closed loop:** E within 3% of the base stack's
units on all three worlds -> `next_fit` = `v2_m1_end_to_end` (ruling 60's student with M1 end to end into the next DAgger
pre-registration, whatever the label); else `to_director` with the label and the curves.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import platform
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import rb_dagger as dg
from . import rb_dagger_offline as rbo

DRIVER = "tokenomics.train.rb_dagger_offline2"
FORMAT = "rb-dagger-offline2-v1"
REPO = dg.REPO
EXP = rbo.EXP
OFF = REPO / "experiments" / "EXP-0164-rb-dagger" / "artifacts" / "offline"  # 59.1's committed outputs
EXP0160_ROWS = REPO / "experiments" / "EXP-0160-rb-teacher-read" / "artifacts" / "read" / "rows.jsonl"
RECORDS = Path("/srv/research/dagger-records/EXP-0164/run/off")  # 59.1's run directory (records/, rollouts.jsonl)
DATASET_DIR = Path("/srv/research/event-data/EXP-0164-regen")
LINE = rbo.LINE  # 0.30: tracks when the loss ratio is at most 0.70
THIN = rbo.THIN
WINDOWS = (1, 2, 4, 8)
READ_CELLS = ("ws_loaded/base", "ws_loaded/teacher")
CLOSE = 0.03  # the closed loop: E within 3% of the base stack's units on every world
ETA_MIN, ETA_MAX = -20.0, 8.0  # M1's clamp (rb_dagger_offline.fit_m1)
ORDERER_CHECK = 5000
LOOP_DATASET = "EXP-0164-loop"
LOOP_ARMS = ("base", "c", "s2_m1", "s2_m2", "e")
# sizing (measured): 59.1's checks phase (round 0 loaded, s0's aggregate + refit, s2's aggregate) bounds the round-0 pass
# + s2's aggregate; 59.1's measurement phase is one embedding pass (train + held + V) with M1 / M2's fits; s2's fit;
# EXP-0164's monitor price + 59.1's recording cost per closed-loop episode; 59.1 resume's worker life minus its job
# (setup + staging the records and the dataset)
AGGREGATE_S = 514.5
EMBED_S = 42.7
FIT_S = 466.3
FIT_RATIO = 1.192  # E's fit seconds over s2's form's (rb_dagger.fit_student), same 2-world sample, 2 epochs, best of 2 each
# (notes/off2-scripts/fit_ratio.py on the research VM, 2026-12-08: v1 9.67 / 8.75 s, E 10.74 / 10.42 s)
LOOP_EPISODE_S = 13.174836935000002 + rbo.RECORD_S
SETUP_S = 214
STOP_FACTOR = 1.5
TYPES = {"ccx23": 4, "ccx33": 8}
ALLOWANCE = 4.0  # rebuild ruling 62, from stage 3
COPIED = {"rb_dagger.fit_student": "60fc018ad5caf2304d21f40a2ea8a97923d67220f4fc9a5e0e0a5905564ad349"}
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_dagger_offline2_v1.json"
PREREG_SHA256 = ""

WINDOW_SQL = """
WITH w AS (
    SELECT cell, episode_id, producer, product, (cycle - 1) // $k AS win,
           avg(y) AS y, avg(mu_as_run) AS as_run, avg(mu_m1) AS m1, avg(mu_m2) AS m2, avg(mu_e) AS e
    FROM read_parquet($path)
    GROUP BY cell, episode_id, producer, product, (cycle - 1) // $k
),
c AS (SELECT cell, avg(y) AS m FROM w GROUP BY cell)
SELECT w.cell, count(*) AS windows, any_value(c.m) AS constant_mean,
       avg(c.m - w.y * ln(greatest(c.m, exp(-20)))) AS constant_loss,
       avg(w.as_run - w.y * ln(greatest(w.as_run, exp(-20)))) AS as_run,
       avg(w.m1 - w.y * ln(greatest(w.m1, exp(-20)))) AS m1,
       avg(w.m2 - w.y * ln(greatest(w.m2, exp(-20)))) AS m2,
       avg(w.e - w.y * ln(greatest(w.e, exp(-20)))) AS e
FROM w JOIN c USING (cell)
GROUP BY w.cell
ORDER BY w.cell
"""


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _src_sha(obj: Any) -> str:
    return hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()


def copied_problems() -> list[str]:
    got = _src_sha(dg.fit_student)
    want = COPIED["rb_dagger.fit_student"]
    return [] if got == want else [f"rb_dagger.fit_student changed since it was copied ({want[:12]} -> {got[:12]})"]


def peak_rss() -> int:
    return rbo.peak_rss()


# --- 0. inputs ---


def input_problems(root: Path, dataset_dir: Path) -> list[str]:
    from ..eval.events import store

    out = list(rbo.model_problems())
    want = json.loads((OFF / "records_manifest.json").read_text())["files"]
    if rbo.manifest(root / "records")["files"] != want:
        out.append("records differ from 59.1's records_manifest.json")
    man = json.loads((OFF / "dataset_manifest.json").read_text())
    out += [f"dataset: {x}" for x in store.verify(store.connect(), dataset_dir, man)]
    roll = rbo.AMENDMENT["builds_on"]["rollouts_jsonl_sha256"]
    if _sha(root / "rollouts.jsonl") != roll:
        out.append("rollouts.jsonl is not 59.1's")
    return out


# --- 1. keys ---


def labelled_files(js: Sequence[Mapping[str, Any]], rdir: Path) -> list[tuple[str, Path, str]]:
    """(world, records path, driver) in s2's aggregation order (`rb_dagger_offline.files_of`)."""
    out = []
    for d in ("base", "teacher", "r1", "r2"):
        out += [(j["world"], rbo.rec_path(rdir, j), d) for j in js if j["driver"] == d]
    return out


def producer_order(dataset_dir: Path, episode_ids: Sequence[int]) -> dict[int, list[tuple[int, str]]]:
    """Per episode the producing decisions in play order: (cycle, producer) of `producer_command` by (cycle, seq)."""
    from ..eval.events import store

    con = store.connect()
    con.execute("SET threads = 1")
    store.attach_views(con, str(dataset_dir))
    ids = ",".join(str(int(e)) for e in episode_ids)
    rows = con.execute(f"SELECT episode_id, cycle, producer FROM producer_command WHERE episode_id IN ({ids}) "
                       "ORDER BY episode_id, cycle, seq").fetchall()
    out: dict[int, list[tuple[int, str]]] = {int(e): [] for e in episode_ids}
    for e, c, p in rows:
        out[int(e)].append((int(c), str(p)))
    return out


def placed(dataset_dir: Path, episode_ids: Sequence[int]) -> dict[int, dict[tuple[int, str, int], int]]:
    """Per episode the replenishment units placed per (cycle, owner, product)."""
    from ..eval.events import store

    con = store.connect()
    con.execute("SET threads = 1")
    store.attach_views(con, str(dataset_dir))
    ids = ",".join(str(int(e)) for e in episode_ids)
    rows = con.execute("SELECT episode_id, cycle, owner, product, sum(quantity) FROM order_placed WHERE kind = "
                       f"'replenishment' AND episode_id IN ({ids}) GROUP BY ALL").fetchall()
    out: dict[int, dict[tuple[int, str, int], int]] = {int(e): {} for e in episode_ids}
    for e, c, o, p, q in rows:
        out[int(e)][(int(c), str(o), int(p))] = int(q)
    return out


def keys_for(records: Sequence[tuple[Any, Any]], order: Sequence[tuple[int, str]]) -> list[tuple[int, str, int]]:
    """(cycle, producer, input product) of every masked input row, in `embed`'s order."""
    if len(records) != len(order):
        raise ValueError(f"{len(records)} producer records against {len(order)} producing decisions")
    out = []
    for (f, y), (c, p) in zip(records, order):
        for j in np.flatnonzero(np.asarray(y["mask"]) > 0):
            out.append((c, p, int(f["inputs"][j])))
    return out


def alignment(records: Sequence[tuple[Any, Any]], order: Sequence[tuple[int, str]],
              units: Mapping[tuple[int, str, int], int], maxr: Sequence[float], teacher: bool) -> dict[str, Any]:
    """The alignment's checks on one episode: every placed (owner, product) listed by its aligned records; on a
    teacher-driven episode the share of labelled input rows whose units equal the units placed."""
    listed = {(p, int(x)) for (f, _), (_c, p) in zip(records, order) for x in f["inputs"]}
    stray = sorted({(o, pr) for (_c, o, pr) in units} - listed)
    eq = n = 0
    if teacher:
        for i, ((f, y), (c, p)) in enumerate(zip(records, order)):
            for j in np.flatnonzero(np.asarray(y["mask"]) > 0):
                lab = int(round(float(np.expm1(y["replenish_u"][j])) * float(maxr[i])))
                n += 1
                eq += int(lab == units.get((c, p, int(f["inputs"][j])), 0))
    return {"stray": [list(s) for s in stray[:5]], "n_stray": len(stray), "label_rows": n, "label_equal": eq}


# --- 2-3. rows ---


def train_tags(files: Sequence[tuple[str, Path, str]], n_of: Mapping[str, Mapping[str, int]],
               held: set[str]) -> list[tuple[str, str]]:
    """(world, driver) of every record in s2's producer training sample, by `rb_dagger.aggregate`'s stride over the
    job-order index (the rollouts' own record counts; no file loaded)."""
    per = [(w, d, int(n_of[str(p)]["producer"])) for w, p, d in files if w not in held]
    pick = set(dg.stride(sum(n for _, _, n in per), dg.SAMPLE["producer"]))
    out, at = [], 0
    for w, d, n in per:
        for _ in range(n):
            if at in pick:
                out.append((w, d))
            at += 1
    return out


def cell_of(world: str, driver: str) -> str:
    return "V/v_s2" if driver == "v_s2" else f"{rbo.family_of(world)}/{driver}"


def mu_of(u: np.ndarray) -> np.ndarray:
    """The played fraction of `max_replenish` for a head output u (the decode's clamp to [0, U_MAX])."""
    from . import rb_student as st

    return np.expm1(np.clip(u, 0.0, st.U_MAX))


def eta_of_u(u: np.ndarray) -> np.ndarray:
    """E's eta = log(expm1(u)) with u clamped so eta stays in M1's [-20, 8] (and u at most the head's edge)."""
    from . import rb_student as st

    lo = math.log1p(math.exp(ETA_MIN))
    hi = min(st.U_MAX, math.log1p(math.exp(ETA_MAX)))
    return np.log(np.expm1(np.clip(u, lo, hi)))


def m1_loss(y: np.ndarray, eta: np.ndarray) -> float:
    return float((np.exp(eta) - y * eta).mean())


def m1_constant(y: np.ndarray) -> float:
    m = max(float(y.mean()), 1e-12)
    return float((m - y * math.log(m)).mean())


def e_stats(e: Mapping[str, np.ndarray], u_e: np.ndarray) -> dict[str, Any]:
    """Arm E on one cell, in M1's form (its training loss) against the cell's constant."""
    y, mr = e["y"], e["maxr"]
    if not len(y):
        return {"rows": 0}
    eta = eta_of_u(u_e)
    loss, const = m1_loss(y, eta), m1_constant(y)
    q = mu_of(u_e)
    thin = len(y) < THIN
    return {"loss": loss, "constant_loss": const, "loss_ratio": loss / const if const > 0 else None,
            "tracks": None if thin else bool(const > 0 and loss <= (1 - LINE) * const),
            "loss_form": "M1's (Poisson deviance up to a constant) on y with eta = log(expm1(u)); constant = mean",
            "asked_over_labels": float((q * mr).sum() / max(1e-9, (y * mr).sum())),
            "auc_ask": rbo._auc(u_e, y > 0)}


def poisson_form(e: Mapping[str, np.ndarray], mus: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Every arm's played mean in M1's form against the cell's constant (one form across arms; reported)."""
    y = e["y"]
    const = m1_constant(y)
    out = {}
    for k, mu in mus.items():
        loss = m1_loss(y, np.log(np.maximum(mu, math.exp(ETA_MIN))))
        out[k] = {"loss": loss, "loss_ratio": loss / const if const > 0 else None}
    return out


def cell_table(e: Mapping[str, np.ndarray], u_e: np.ndarray, models: Mapping[str, Any]) -> dict[str, Any]:
    """59.1's statistics (as run, M1, M2; `rb_dagger_offline.cell_stats`) + arm E + every arm in M1's form."""
    out = rbo.cell_stats(e, models)
    if not out.get("rows"):
        return out
    out["e"] = e_stats(e, u_e)
    out["m1_form"] = poisson_form(e, played_mus(e, u_e, models))
    return out


def played_mus(e: Mapping[str, np.ndarray], u_e: np.ndarray, models: Mapping[str, Any]) -> dict[str, np.ndarray]:
    x = e["x"]
    w1, b1 = models["m1"]
    wl, bl = models["m2_logit"]
    ws, bs = models["m2_size"]
    p = 1 / (1 + np.exp(-np.clip(x @ wl + bl, -40, 40)))
    return {"as_run": mu_of(e["u_run"]), "m1": np.exp(np.clip(x @ w1 + b1, ETA_MIN, ETA_MAX)),
            "m2": p * np.exp(np.clip(x @ ws + bs, ETA_MIN, ETA_MAX)), "e": mu_of(u_e)}


def e_u(sp: Any, records: Sequence[tuple[Any, Any]], batch: int = 512) -> np.ndarray:
    """Arm E's u per masked input row, in `rb_dagger_offline.embed`'s order."""
    import torch

    from . import rb_student_v2 as v2

    us = []
    with torch.no_grad():
        for i in range(0, len(records), batch):
            chunk = records[i:i + batch]
            _g, u = v2.student_heads_batch(sp, [f for f, _ in chunk])
            if not u.shape[0]:
                continue
            mask = np.concatenate([y["mask"] for _, y in chunk]) > 0
            us.append(u.numpy()[mask])
    return np.concatenate(us) if us else np.zeros(0, np.float32)


def write_rows(path: Path, rows: Mapping[str, np.ndarray]) -> str:
    """The input rows as Parquet (through a CSV DuckDB reads; floats at 9 significant digits, float32 exact)."""
    import duckdb

    csv = path.with_suffix(".csv")
    cols = ("cell", "episode_id", "producer", "product", "cycle", "y", "mu_as_run", "mu_m1", "mu_m2", "mu_e")
    with csv.open("w") as fh:
        fh.write(",".join(cols) + "\n")
        for i in range(len(rows["y"])):
            fh.write(",".join([str(rows["cell"][i]), str(int(rows["episode_id"][i])), str(rows["producer"][i]),
                               str(int(rows["product"][i])), str(int(rows["cycle"][i]))]
                              + [f"{float(rows[c][i]):.9g}" for c in cols[5:]]) + "\n")
    con = duckdb.connect()
    con.execute("SET threads = 1")
    con.execute(f"COPY (SELECT * FROM read_csv('{csv}', header = true, columns = {{'cell': 'VARCHAR', "
                "'episode_id': 'UBIGINT', 'producer': 'VARCHAR', 'product': 'INTEGER', 'cycle': 'INTEGER', "
                "'y': 'DOUBLE', 'mu_as_run': 'DOUBLE', 'mu_m1': 'DOUBLE', 'mu_m2': 'DOUBLE', 'mu_e': 'DOUBLE'}) "
                f"ORDER BY cell, episode_id, producer, product, cycle) TO '{path}' (FORMAT parquet, COMPRESSION zstd)")
    csv.unlink()
    return _sha(path)


def window_rows(path: Path) -> dict[str, dict[str, Any]]:
    """Row 2 per cell and k: every arm's loss ratio against the cell's constant (`WINDOW_SQL`)."""
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads = 1")
    out: dict[str, dict[str, Any]] = {}
    for k in WINDOWS:
        cur = con.execute(WINDOW_SQL, {"k": k, "path": str(path)})
        cols = [d[0] for d in cur.description]
        for r in cur.fetchall():
            d = dict(zip(cols, r))
            const = float(d["constant_loss"])
            out.setdefault(d["cell"], {})[str(k)] = {
                "windows": int(d["windows"]), "constant_loss": const,
                **{a: {"loss": float(d[a]), "loss_ratio": float(d[a]) / const if const > 0 else None,
                       "tracks": bool(const > 0 and float(d[a]) <= (1 - LINE) * const)}
                   for a in ("as_run", "m1", "m2", "e")}}
    return out


# --- 4. arm E ---


def poisson_inputs(u: Any, yu: Any, mask: Any) -> Any:
    """M1's loss through the head's log form: y = expm1(label u), eta = log(expm1(u)) (u clamped as `eta_of_u`)."""
    import torch

    from . import rb_student as st

    lo = math.log1p(math.exp(ETA_MIN))
    hi = min(st.U_MAX, math.log1p(math.exp(ETA_MAX)))
    eta = torch.log(torch.expm1(u.clamp(lo, hi)))
    return ((torch.exp(eta) - torch.expm1(yu) * eta) * mask).sum()


def e_trunk_max(sp: Any, fs: Sequence[dict[str, Any]]) -> float:
    """`rb_student.trunk_max` over the v2 trunk."""
    import torch

    from . import rb_student_v2 as v2

    if not fs:
        return 0.0
    with torch.no_grad():
        h, pooled, _seg, _ = v2.student_trunk_batch(sp, fs)
    return float(max([pooled.abs().max()] + [v.abs().max() for v in h.values() if v.numel()]))


def fit_e(sp: Any, so: Any, train: Mapping[str, list], held: Mapping[str, list], seed: int = 0) -> dict:
    """`rb_dagger.fit_student` (copied, `COPIED`) with the v2 student's losses, the replenish loss M1's
    (`poisson_inputs`) and the v2 trunk's divergence probe; the schedule, the stops and the played epoch unchanged."""
    import torch

    from . import rb_imitation as ri
    from . import rb_student_v2 as v2

    def losses(b: Mapping[str, list]) -> dict[str, Any]:
        return v2.student_losses(sp, so, b, poisson_inputs)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = list(sp.parameters()) + list(so.parameters())
    opt = torch.optim.Adam(params, lr=ri.FIT["lr"])
    batch = ri.FIT["batch"]
    kinds = ("producer", "orderer")
    n = max(len(train[k]) for k in kinds)
    steps = max(1, n // batch)

    def evaluate() -> dict[str, float]:
        tot: dict[str, float] = {}
        m = max(len(held[k]) for k in kinds)
        hs = max(1, m // batch)
        with torch.no_grad():
            for s_ in range(hs):
                b = {k: held[k][s_ * len(held[k]) // hs:(s_ + 1) * len(held[k]) // hs] for k in kinds}
                for k, v in losses(b).items():
                    tot[k] = tot.get(k, 0.0) + float(v) / hs
        return tot

    def score(h: Sequence[Mapping[str, float]], e: int) -> float:
        return sum(h[e][k] / h[0][k] if h[0][k] > 0 else 1.0 for k in h[0]) / len(h[0])

    curve, heldc, offsets, states, lrs = [], [], [], [], []
    stop, ep, planned = None, 0, dg.EPOCHS["first"]
    probe_fs = [f for f, _ in (held["producer"] or train["producer"])[:dg.TRUNK_PROBE]]
    h0 = e_trunk_max(sp, probe_fs)
    trunk = [h0]
    t0 = time.perf_counter()
    while ep < planned:
        lrs.append(ri.epoch_lr(ep, dg.EPOCHS["max"]))
        for grp in opt.param_groups:
            grp["lr"] = lrs[-1]
        idx = {k: rng.permutation(len(train[k])) for k in kinds}
        tot: dict[str, float] = {}
        probe: list = []
        for s_ in range(steps):
            b = {k: [train[k][int(i)] for i in idx[k][s_ * len(idx[k]) // steps:(s_ + 1) * len(idx[k]) // steps]]
                 for k in kinds}
            ri._SLOT_PROBE = probe
            try:
                ls = losses(b)
            finally:
                ri._SLOT_PROBE = None
            loss = sum(ls.values())
            if not getattr(loss, "requires_grad", False):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, ri.FIT["clip"])
            opt.step()
            for k, v in ls.items():
                tot[k] = tot.get(k, 0.0) + float(v.detach()) / steps
        curve.append(tot)
        offsets.append(ri.slot_stats(probe)[0])
        states.append({"producer": {k: v.detach().clone() for k, v in sp.state_dict().items()},
                       "orderer": {k: v.detach().clone() for k, v in so.state_dict().items()}})
        stop = ri.diverged(curve, offsets)
        trunk.append(e_trunk_max(sp, probe_fs))
        if stop is None and h0 > 0 and trunk[-1] > dg.TRUNK_STOP * h0:
            stop = {"epoch": len(curve), "trunk": True, "max_h": trunk[-1], "max_h_start": h0}
        if stop is not None:
            break
        heldc.append(evaluate())
        ep += 1
        if ep == planned and planned < dg.EPOCHS["max"] and len(heldc) >= 2 and \
                score(heldc, -2) - score(heldc, -1) > dg.EPOCHS["fall"] * score(heldc, -2):
            planned = min(dg.EPOCHS["max"], planned + dg.EPOCHS["more"])
    pick = ri.played_epoch(heldc) if heldc and stop is None else len(states) - 1
    sp.load_state_dict(states[pick]["producer"])
    so.load_state_dict(states[pick]["orderer"])
    still = (stop is None and len(heldc) >= 2 and len(heldc) == dg.EPOCHS["max"]
             and score(heldc, -2) - score(heldc, -1) > dg.EPOCHS["fall"] * score(heldc, -2))
    return {"epochs": len(curve), "played_epoch": pick + 1, "curve": curve, "heldout_curve": heldc, "epoch_lr": lrs,
            "slot_offset_median": offsets, "diverged": stop, "still_falling_at_max": still, "trunk_max_h": trunk,
            "steps_per_epoch": steps, "decisions": {k: len(train[k]) for k in kinds},
            "heldout_decisions": {k: len(held[k]) for k in kinds}, "seconds": round(time.perf_counter() - t0, 1)}


def round0_blocks(files: Sequence[tuple[str, Path, str]], pblocks: Sequence[str], oblocks: Sequence[str]
                  ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Every round-0 record's feature blocks, concatenated per block (`choose_copies` reads only these rows; one file
    at a time, so round 0 is never held whole)."""
    import gc

    acc: dict[str, dict[str, list]] = {"producer": {k: [] for k in pblocks}, "orderer": {k: [] for k in oblocks}}
    for _w, p, d in files:
        if d not in ("base", "teacher"):
            continue
        rec = dg.load_records(p)
        for kind in ("producer", "orderer"):
            for f, _ in rec[kind]:
                for k in acc[kind]:
                    if k in f and isinstance(f[k], np.ndarray) and f[k].ndim == 2 and f[k].shape[0]:
                        acc[kind][k].append(f[k])
        del rec
        gc.collect()
    cat = {kind: {k: np.concatenate(v, 0) for k, v in b.items() if v} for kind, b in acc.items()}
    return cat["producer"], cat["orderer"]


def start_check(sp: Any, so: Any, held: Mapping[str, list], batch: int = 512) -> dict[str, Any]:
    """Ruling 60's start check on held-out records: gates and u equal the base stack's (old head, u = log1p(fraction)),
    the orderer's logits equal on the first `ORDERER_CHECK` orderer records (the tests' tolerances)."""
    import torch

    from . import rb_student as st
    from . import rb_student_v2 as v2

    from . import rb_imitation as ri

    pm, om = ri.load_models(str(dg.base_models_path()))
    sp1, so1 = st.from_base(pm, om)
    gd = ud = od = 0.0
    fs = [f for f, _ in held["producer"]]
    with torch.no_grad():
        for i in range(0, len(fs), batch):
            ch = fs[i:i + batch]
            g2, u2 = v2.student_heads_batch(sp, ch)
            h, pooled, seg, _ = st.student_trunk_batch(sp1, ch)
            g1 = sp1.gates(pooled)
            gd = max(gd, float((g2 - g1).abs().max()) if g1.numel() else 0.0)
            if h["input"].shape[0]:
                frac = torch.sigmoid(sp1.replenish(torch.cat([h["input"], pooled[seg["input"]]], 1))).squeeze(-1)
                ud = max(ud, float((u2 - torch.log1p(frac)).abs().max()))
        for f, _ in held["orderer"][:ORDERER_CHECK]:
            for a, b in zip(so(v2.with_copies(f, so.copies)), so1(f)):
                od = max(od, float((a - b).abs().max()) if a.numel() else 0.0)
    ok = gd <= 1e-5 and ud <= 1e-6 and od <= 5e-5
    return {"equal": ok, "gates_max_diff": gd, "u_max_diff": ud, "orderer_max_diff": od,
            "producer_records": len(fs), "orderer_records": min(ORDERER_CHECK, len(held["orderer"])),
            "tolerances": {"gates": 1e-5, "u": 1e-6, "orderer": 5e-5}}


# --- 5. the closed loop ---


def _linear_u_class() -> Any:
    from torch import nn

    class LinearU(nn.Module):
        """s2's replenish head replaced by a linear readout of its trunk input (M1: u = log1p(exp(eta)); M2: u =
        log1p(p x exp(eta_size)))."""

        def __init__(self, models: Mapping[str, Any], kind: str) -> None:
            super().__init__()
            self.models, self.kind = models, kind

        def forward(self, x: Any) -> Any:
            return _linear_u(self.models, self.kind, x)

    return LinearU


def _linear_u(models: Mapping[str, Any], kind: str, x: Any) -> Any:
    import torch

    xn = x.detach().numpy()
    w1, b1 = models["m1"]
    if kind == "m1":
        mu = np.exp(np.clip(xn @ w1 + b1, ETA_MIN, ETA_MAX))
    else:
        wl, bl = models["m2_logit"]
        ws, bs = models["m2_size"]
        p = 1 / (1 + np.exp(-np.clip(xn @ wl + bl, -40, 40)))
        mu = p * np.exp(np.clip(xn @ ws + bs, ETA_MIN, ETA_MAX))
    return torch.from_numpy(np.log1p(mu).astype(np.float32)).unsqueeze(-1)


def loop_policies(arm: str, models: Mapping[str, Any] | None, e_path: str | None) -> tuple[Any, Any, Any]:
    from ..env.producer_turns import default_accept_policy
    from . import rb_student as st
    from . import rb_student_v2 as v2

    if arm == "base":
        return dg.base_stack()
    if arm == "e":
        sp, so = v2.load(e_path)
        return v2.policies(sp, so)
    sp, so = dg.load_student(str(rbo.models_path("s2")))
    if arm in ("s2_m1", "s2_m2"):
        sp.replenish_log = _linear_u_class()(models or {}, arm[3:])
        return st.policies(sp, so)
    bp, _bo, _ = dg.base_stack()
    spp, spo, _ = st.policies(sp, so)

    def c(env: Any, agent: str) -> Any:  # (c): s2's gates, the base stack's replenish quantities (EXP-0164 part 1)
        a, b = spp(env, agent), bp(env, agent)
        g = env.spec_.num_inputs
        a[:g] = b[:g]
        return a

    return c, spo, default_accept_policy


def play_loop(args: tuple[dict, str, str, str | None]) -> dict[str, Any]:
    """One closed-loop episode, recorded; its event tables written to the work directory."""
    import torch

    from ..env.producer_turns import default_fund_policy
    from ..eval.events import rb_record as rr
    from ..eval.events import record as erec
    from ..eval.rb_teacher_grid import _env_for
    from ..eval.runner import run_episode

    job, arm, out, e_path = args
    torch.set_num_threads(1)
    models = load_linear(Path(out) / "models" / "m1_m2.npz") if arm in ("s2_m1", "s2_m2") else None
    p, o, a = loop_policies(arm, models, e_path)
    envs: list[Any] = []
    t0 = time.perf_counter()
    with rr.recorded(envs):
        env = _env_for(job)
        run_episode(env, p, o, seed=int(job["episode"]), action_seed=None, fund_policy=default_fund_policy,
                    accept_policy=a)
    secs = time.perf_counter() - t0
    st_ = env.episode_stats
    key = f"loop:{arm}|{job['world']}|{job['episode']}"
    eid = erec.episode_id(LOOP_DATASET, key)
    work = Path(out) / "loop_work" / str(eid)
    rr.write_job(work, eid, rr.job_tables(envs[0], dataset=LOOP_DATASET, job_key=key, arm=f"loop:{arm}",
                                          world=job["world"], world_seed=int(job["entry"]["world_seed"]),
                                          seed=int(job["episode"]), horizon=int(job["horizon"]), seconds=secs))
    pl, fu = st_.get("consumer_orders_placed"), st_.get("consumer_orders_full")
    return {"arm": arm, "world": job["world"], "episode": int(job["episode"]),
            "units": float(sum(st_["consumer_fulfilled_units"].values())), "dead": bool(st_["dead"]),
            "full_share": round(fu / pl, 4) if pl else None, "seconds": round(secs, 3), "es_episode_id": str(eid),
            "es_work": str(work)}


def save_linear(path: Path, models: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{f"{k}_w": np.asarray(v[0]) for k, v in models.items()},
             **{f"{k}_b": np.asarray(v[1]) for k, v in models.items()})
    return _sha(path)


def load_linear(path: Path) -> dict[str, Any]:
    d = np.load(path)
    return {k: (d[f"{k}_w"], float(d[f"{k}_b"])) for k in ("m1", "m2_logit", "m2_size")}


def closed_loop(out: Path, e_path: str, workers: int, horizon: int) -> tuple[list[dict], list[str]]:
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from ..eval.events import rb_record as rr

    vjs = rbo.v_jobs(horizon)
    args = [(j, arm, str(out), e_path) for j in vjs for arm in LOOP_ARMS]
    if workers <= 1:
        rows = [play_loop(a) for a in args]
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            rows = list(ex.map(play_loop, args))
    segs = rr.Segments(out / "loop", LOOP_DATASET)
    segs.close([(int(r["es_episode_id"]), Path(r["es_work"])) for r in rows])
    problems = []
    if horizon == dg.HORIZON:
        mon = {(r["world"], int(r["episode"])): float(r["units"])
               for r in map(json.loads, (EXP / "monitor" / "base.jsonl").read_text().splitlines())}
        for r in rows:
            if r["arm"] == "base" and mon.get((r["world"], r["episode"])) != r["units"]:
                problems.append(f"loop: the base stack's units on {r['world']} {r['units']} != EXP-0164's "
                                f"{mon.get((r['world'], r['episode']))}")
    return rows, problems


def loop_reading(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    base = {(r["world"], r["episode"]): r["units"] for r in rows if r["arm"] == "base"}
    per = {}
    for r in rows:
        b = base.get((r["world"], r["episode"]))
        per.setdefault(r["arm"], {})[r["world"]] = {"units": r["units"], "full_share": r["full_share"],
                                                     "dead": r["dead"],
                                                     "vs_base": r["units"] / b - 1 if b else None}
    e = per.get("e", {})
    ok = bool(e) and len(e) == len(base) and all(v["vs_base"] is not None and v["vs_base"] >= -CLOSE
                                                 for v in e.values())
    teacher = {}
    if EXP0160_ROWS.exists():
        want = set(base)
        for line in EXP0160_ROWS.read_text().splitlines():
            r = json.loads(line)
            if r.get("arm") == "rb_teacher" and (r.get("world"), int(r.get("episode", -1))) in want:
                teacher[r["world"]] = float(r["units"])
    return {"arms": per, "close": CLOSE, "e_within": ok,
            "next_fit": "v2_m1_end_to_end" if ok else "to_director",
            "present_teacher_exp0160": teacher or None}


# --- the reading ---


def reading(insample: Mapping[str, Any], held: Mapping[str, Any], windows: Mapping[str, Any]) -> dict[str, Any]:
    """Module docstring: the pre-stated reading."""
    def thin(c: str) -> bool:
        return (held.get(c) or {}).get("rows", 0) < THIN or (insample.get(c) or {}).get("rows", 0) < THIN

    if any(thin(c) for c in READ_CELLS):
        return {"label": "undefined", "reason": "a reading cell is thin or missing", "cells": list(READ_CELLS)}
    m1_in = [bool(insample[c]["m1"]["tracks"]) for c in READ_CELLS]
    m1_out = [bool(held[c]["m1"]["tracks"]) for c in READ_CELLS]
    e1 = [bool(windows[c]["1"]["e"]["tracks"]) for c in READ_CELLS]
    e4 = [bool(windows[c]["4"]["e"]["tracks"]) for c in READ_CELLS]
    if all(m1_in) and not all(m1_out):
        label = "gap"
    elif all(e1):
        label = "trunk"
    elif all(e4):
        label = "timing"
    else:
        label = "plan"
    return {"label": label, "cells": list(READ_CELLS), "line": LINE,
            "m1_in_sample_tracks": dict(zip(READ_CELLS, m1_in)), "m1_held_out_tracks": dict(zip(READ_CELLS, m1_out)),
            "e_k1_tracks": dict(zip(READ_CELLS, e1)), "e_k4_tracks": dict(zip(READ_CELLS, e4))}


# --- the run ---


def reproduction(table: Mapping[str, Any], models: Mapping[str, Any]) -> list[str]:
    """M1 / M2 refitted equal to 59.1's (biases and every held-out cell's loss and constant, relative 1e-6)."""
    ref = json.loads((OFF / "offline.json").read_text())
    out = []
    for k, v in ref["models"].items():
        got = {"m1_bias": models["m1"][1], "m2_logit_bias": models["m2_logit"][1], "m2_size_bias": models["m2_size"][1]}[k]
        if not rbo._close(float(got), float(v)):
            out.append(f"59.1 reproduction: {k} {got} != {v}")
    for cell, d in ref["table"].items():
        if cell == "train":
            continue
        for arm in ("as_run", "m1", "m2"):
            for f in ("loss", "constant_loss"):
                a, b = (table.get(cell) or {}).get(arm, {}).get(f), d.get(arm, {}).get(f)
                if a is None or b is None or not rbo._close(float(a), float(b)):
                    out.append(f"59.1 reproduction: {cell} {arm} {f} {a} != {b}")
    return out


def run(out: Path, root: Path, dataset_dir: Path, workers: int, n: int | None, horizon: int, dry: bool,
        source_commit: str = "0" * 40, loop_horizon: int | None = None) -> int:
    import gc

    import torch

    from ..eval.events import rb_record as rr
    from . import rb_imitation as ri
    from . import rb_student_v2 as v2

    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    stamps, mem = {"start": time.time()}, {}
    rdir = root / "records"
    problems = [] if dry else input_problems(root, dataset_dir)
    problems += copied_problems() + v2.copied_problems()
    doc: dict[str, Any] = {"format": FORMAT, "dry_run": dry, "source_commit": source_commit}

    def stop(ps: list[str]) -> int:
        doc.update({"status": "stopped", "problems": ps, "peak_rss_bytes": mem,
                    "seconds": {k: round(v - stamps["start"], 1) for k, v in stamps.items()}})
        (out / "offline2.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
        print(json.dumps({"status": "stopped", "problems": ps[:5]}))
        return 4

    if problems:
        return stop(problems)
    stamps["inputs"] = time.time()
    js, vjs = rbo.regen_jobs(n, horizon), rbo.v_jobs(horizon)
    rolls = {r["job_id"]: r for r in map(json.loads, (root / "rollouts.jsonl").read_text().splitlines()) if r}
    files = labelled_files(js, rdir)
    n_of = {str(rbo.rec_path(rdir, j)): rolls[j["job_id"]]["row"]["records"] for j in js + vjs}
    held_w = dg.heldout_worlds([{"world": j["world"]} for j in js])
    # 4a. the start: copies chosen on every round-0 record, one file at a time
    pm, om = ri.load_models(str(dg.base_models_path()))
    from . import rb_student as st

    sp1, so1 = st.from_base(pm, om)
    pb, ob = round0_blocks(files, list(sp1.norm.blocks), list(so1.norm.blocks))
    esp, eso, copies = v2.from_base(pm, om, [pb], [ob])
    del pb, ob, sp1, so1
    gc.collect()
    mem["round0_blocks"] = peak_rss()
    stamps["start_built"] = time.time()
    # s2's aggregate, as the run drew it, with every sampled record's rollout
    s2_files = [(w, p) for w, p, _ in files]
    train, hold, counts = dg.aggregate(s2_files, held_w)
    fit2 = json.loads((EXP / "fits" / "s2.json").read_text())
    if not dry and json.loads(json.dumps(counts)) != fit2["counts"]:
        return stop([f"s2 aggregate counts {counts} != recorded {fit2['counts']}"])
    tags = train_tags(files, n_of, held_w)
    if len(tags) != len(train["producer"]):
        return stop([f"{len(tags)} training tags against {len(train['producer'])} sampled records"])
    mem["s2_aggregate"] = peak_rss()
    stamps["aggregated"] = time.time()
    sc = start_check(esp, eso, hold)
    if not sc["equal"]:
        doc["start_check"] = sc
        return stop([f"arm E's start differs from the base stack: {sc}"])
    stamps["start_checked"] = time.time()
    # 2. s2's embedding of its training sample; M1 / M2 refitted (59.1's fits), saved
    sp2, _ = dg.load_student(str(rbo.models_path("s2")))
    sp2.eval()
    tmaxr = rbo.train_maxr(s2_files, len(train["producer"]))
    tr_e = rbo.embed(sp2, train["producer"], tmaxr)
    w1, b1 = rbo.fit_m1(tr_e["x"], tr_e["y"])
    pos = tr_e["y"] > 0
    wl, bl = rbo.fit_logit(tr_e["x"], pos.astype(np.float32))
    ws, bs = rbo.fit_m1(tr_e["x"][pos], tr_e["y"][pos])
    models = {"m1": (w1, b1), "m2_logit": (wl, bl), "m2_size": (ws, bs)}
    lin_sha = save_linear(out / "models" / "m1_m2.npz", models)
    row_tags = np.repeat(np.arange(len(tags)), [int((np.asarray(y["mask"]) > 0).sum()) for _, y in train["producer"]])
    del pos
    gc.collect()
    mem["m1_m2"] = peak_rss()
    stamps["m1_m2"] = time.time()
    # 4b. arm E fitted on s2's training sample, saved
    fr = fit_e(esp, eso, train, hold)
    esp.eval()
    eso.eval()
    e_path = out / "models" / "e.pt"
    e_sha = v2.save(e_path, esp, eso)
    mem["fit_e"] = peak_rss()
    stamps["fit_e"] = time.time()
    # row 1: in sample by cell
    u_tr = e_u(esp, train["producer"])
    insample: dict[str, Any] = {}
    cells = np.array([cell_of(*tags[i]) for i in row_tags]) if len(row_tags) else np.zeros(0, str)
    for c in sorted(set(cells.tolist())):
        m = cells == c
        sub = {k: v[m] for k, v in tr_e.items()}
        insample[c] = cell_table(sub, u_tr[m], models)
    del tr_e, u_tr, cells, train
    gc.collect()
    stamps["row1"] = time.time()
    # held-out cells and V with series keys from the event record
    held_jobs = [j for j in js if j["world"] in held_w] + list(vjs)
    eids = {j["job_id"]: int(rolls[j["job_id"]]["es_episode_id"]) for j in held_jobs}
    order = producer_order(dataset_dir, list(eids.values()))
    units = placed(dataset_dir, list(eids.values()))
    align: dict[str, Any] = {"stray": 0, "label_rows": 0, "label_equal": 0, "episodes": len(held_jobs)}
    by_cell: dict[str, dict[str, list]] = {}
    for j in held_jobs:
        p = rbo.rec_path(rdir, j)
        rec = dg.load_records(p)["producer"]
        mr = np.load(p.with_suffix("").with_suffix(".maxr.npy")).tolist()
        eid = eids[j["job_id"]]
        try:
            ks = keys_for(rec, order[eid])
        except ValueError as exc:
            return stop([f"alignment of {j['job_id']}: {exc}"])
        a = alignment(rec, order[eid], units[eid], mr, j["driver"] == "teacher")
        align["stray"] += a["n_stray"]
        align["label_rows"] += a["label_rows"]
        align["label_equal"] += a["label_equal"]
        c = by_cell.setdefault(cell_of(j["world"], j["driver"]), {"rec": [], "maxr": [], "keys": [], "eid": []})
        c["rec"] += rec
        c["maxr"] += mr
        c["keys"] += ks
        c["eid"] += [eid] * len(ks)
    align["label_equal_share"] = align["label_equal"] / align["label_rows"] if align["label_rows"] else None
    if align["stray"]:
        return stop([f"alignment: {align['stray']} placed (owner, product) pairs not listed by their records"])
    heldt: dict[str, Any] = {}
    cols: dict[str, list] = {k: [] for k in ("cell", "episode_id", "producer", "product", "cycle", "y", "mu_as_run",
                                             "mu_m1", "mu_m2", "mu_e")}
    for c, d in sorted(by_cell.items()):
        e = rbo.embed(sp2, d["rec"], d["maxr"])
        ue = e_u(esp, d["rec"])
        if len(ue) != len(e["y"]) or len(d["keys"]) != len(e["y"]):
            return stop([f"{c}: {len(e['y'])} rows, {len(ue)} E outputs, {len(d['keys'])} keys"])
        heldt[c] = cell_table(e, ue, models)
        mus = played_mus(e, ue, models)
        cols["cell"] += [c] * len(e["y"])
        cols["episode_id"] += d["eid"]
        cols["cycle"] += [k[0] for k in d["keys"]]
        cols["producer"] += [k[1] for k in d["keys"]]
        cols["product"] += [k[2] for k in d["keys"]]
        cols["y"] += e["y"].tolist()
        for a_ in ("as_run", "m1", "m2", "e"):
            cols[f"mu_{a_}"] += mus[a_].tolist()
    del by_cell
    gc.collect()
    rows_sha = write_rows(out / "ask_rows.parquet", {k: np.asarray(v) for k, v in cols.items()})
    windows = window_rows(out / "ask_rows.parquet")
    mem["rows"] = peak_rss()
    stamps["row2"] = time.time()
    rep = [] if dry else reproduction(heldt, models)
    # 5. the closed loop
    loop_rows, lp = closed_loop(out, str(e_path), workers, loop_horizon or horizon)
    stamps["loop"] = time.time()
    problems = rep + lp
    doc.update({"start_check": sc, "copies": copies, "fit_e": fr, "alignment": align, "in_sample": insample,
                "held_out": heldt, "windows": windows, "loop": {"rows": loop_rows, **loop_reading(loop_rows)},
                "models": {"m1_m2_npz_sha256": lin_sha, "e_pt_sha256": e_sha,
                           "m1_bias": b1, "m2_logit_bias": bl, "m2_size_bias": bs},
                "ask_rows_parquet_sha256": rows_sha, "peak_rss_bytes": mem | {"end": peak_rss()},
                "seconds": {k: round(v - stamps["start"], 1) for k, v in stamps.items()}})
    if problems:
        return stop(problems)
    doc["reading"] = reading(insample, heldt, windows)
    doc["status"] = "valid"
    (out / "offline2.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({"status": "valid", "reading": doc["reading"]["label"], "next_fit": doc["loop"]["next_fit"]}))
    return 0


def size_plan(type_: str = "ccx23", fit_ratio: float = FIT_RATIO) -> dict[str, Any]:
    """Arithmetic on measured seconds (module constants): round 0 + s2's aggregate, two embedding passes and the start
    check (one pass each), E's fit at s2's fit x the measured v2 / v1 ratio per epoch, the closed loop over the workers;
    setup and staging as 59.1's resume measured them."""
    w = TYPES[type_]
    loop = [LOOP_EPISODE_S] * (3 * len(LOOP_ARMS))
    serial = AGGREGATE_S + 3 * EMBED_S + FIT_S * fit_ratio
    work = serial + max(sum(loop) / w, max(loop))
    est = (work + SETUP_S) * w / 3600
    ok = STOP_FACTOR * est <= ALLOWANCE
    return {"run": ok, "type": type_, "workers": w, "fit_ratio": round(fit_ratio, 3), "serial_s": round(serial),
            "loop_cpu_s": round(sum(loop)), "work_s": round(work), "estimate_vcpu_h": round(est, 3),
            "guard_vcpu_h": round(STOP_FACTOR * est, 2), "stop_s": int(STOP_FACTOR * work), "allowance": ALLOWANCE}


def document() -> dict[str, Any]:
    inputs = {n: _sha(OFF / n) for n in ("offline.json", "records_manifest.json", "dataset_manifest.json",
                                         "rollouts.jsonl")}
    inputs |= {f"run/{n}": _sha(EXP / n) for n in ("fits/s0.json", "fits/s2.json", "models/s0.pt", "models/s1.pt",
                                                   "models/s2.pt", "monitor/base.jsonl", "timing.json")}
    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    return {"format": "rb-prereg-dagger-offline2-v1", "driver": DRIVER, "ruling": "rebuild ruling 62 (the director)",
            "method": __doc__, "reading_rule": reading.__doc__, "line": LINE, "thin": THIN, "windows": list(WINDOWS),
            "read_cells": list(READ_CELLS), "close": CLOSE, "loop_arms": list(LOOP_ARMS), "eta": [ETA_MIN, ETA_MAX],
            "orderer_check": ORDERER_CHECK, "inputs": inputs, "offline_59_1_prereg": rbo.PREREG_SHA256,
            "exp0164_prereg": dg.PREREG_SHA256, "allowance_vcpu_h": ALLOWANCE, "setup_s": SETUP_S,
            "stop_factor": STOP_FACTOR, "measured": {"aggregate_s": AGGREGATE_S, "embed_s": EMBED_S, "fit_s": FIT_S, "fit_ratio": FIT_RATIO,
                                                     "loop_episode_s": LOOP_EPISODE_S},
            "x86": True, "copied": COPIED, "source_sha256": hashlib.sha256(body.encode()).hexdigest()}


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
    ap.add_argument("--mode", choices=("size", "run", "freeze"), required=True)
    ap.add_argument("--out-dir", default="/var/tmp/rb-dagger-offline2")
    ap.add_argument("--records", default=str(RECORDS), help="59.1's run directory (records/, rollouts.jsonl)")
    ap.add_argument("--dataset-dir", default=str(DATASET_DIR))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx23", choices=tuple(TYPES))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds", type=int, help="dry run: the first n training worlds")
    ap.add_argument("--horizon", type=int, default=dg.HORIZON)
    ap.add_argument("--loop-horizon", type=int, help="dry run: the closed loop's horizon")
    ap.add_argument("--source-commit", default="0" * 40)
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def exit_(code: int, err: str = "") -> int:
        tmp = out / f"{a.mode}.exit.tmp"
        tmp.write_text(json.dumps({"format": FORMAT + "-exit", "exit_code": code, "error": err, "host": platform.node(),
                                   "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        tmp.replace(out / f"{a.mode}.exit")
        return code

    try:
        if not a.dry_run and (a.worlds is not None or a.horizon != dg.HORIZON or a.loop_horizon is not None):
            raise ValueError("a filter needs --dry-run")
        if not a.dry_run and platform.machine() not in ("x86_64", "AMD64"):
            raise ValueError("a real run needs an x86 host")
        if not a.dry_run and prereg_problems():
            raise ValueError("; ".join(prereg_problems()))
        if a.mode == "size":
            plan = size_plan(a.type)
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            return exit_(0 if plan["run"] else 3)
        if not a.dry_run and len(a.source_commit) != 40:
            raise ValueError("a real run needs a 40-hex --source-commit")
        return exit_(run(out, Path(a.records), Path(a.dataset_dir), a.workers, a.worlds, a.horizon, a.dry_run,
                         a.source_commit, a.loop_horizon))
    except ValueError as exc:
        print(f"[rb_dagger_offline2] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
