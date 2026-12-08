"""Measurement 59.2 (rebuild ruling 62): why the replenish head is flat on held-out loaded worlds. 59.1 read `family`
(neither the driver nor the split); three causes stay open, each with its own response: `trunk` (s2's frozen trunk and a
linear readout of it), `timing` (the need is learnt, the cycle of the teacher's batch is not), `plan` (the ask is not a
function of what a producer sees), and `gap` (a fit tracks in sample by cell and not held out). Offline on 59.1's kept
records (no regeneration); nothing pinned is edited: 59.1's driver (`rb_dagger_offline`, pre-registration d1c57f5f) and
EXP-0164's (`rb_dagger`) run by import; `rb_dagger.fit_student` and `rb_student_v2.from_base` copied for arm E with a
drift guard (`COPIED`).

0. **Inputs, checked before anything is read (a miss stops, exit 4):** 59.1's records against its
   `records_manifest.json`, its event dataset against its `dataset_manifest.json`, its `rollouts.jsonl` by SHA-256,
   EXP-0164's models against their fit records.
1. **The labels as a driver table** (`label_decision`, events-first rule): every producer record of every regenerated
   rollout and V state is one producing decision in play order, so record i of an episode is row i of
   `producer_command` ordered by (cycle, seq). One row per producing decision: the driver's action (the recorded
   command: 3 toggles, the replenish units keyed by input product), the label's (the teacher's toggles, its u and its
   units round(expm1(u) x `max_replenish`) keyed by input product), `acted_by` (`teacher` when `rb_dagger.mix_draw` <
   the round's beta, else the driving model: `base`, `s0`, `s1`, `s2`). Written as a **sibling dataset**
   (`LABELS_DATASET`, the same `episode_id`s; `EXP-0164-regen` is never modified) with its own manifest, verified.
   **Checks (a miss stops):** the record counts per episode equal the decision counts; on every record of every driver
   the record's input products equal, in order, the recipe inputs of row i's producer (from the stored world:
   `domain/producer_view._input_products`); on every teacher-acted decision the recorded command is the label decoded
   (decode gates a toggle off when its investment is running or unconfigured, scales replenish units down to headroom):
   no toggle on in the command and off in the label, no input unit above the label's, and the units equal the label's
   on at least `UNITS_EQUAL_LINE` (0.99) of these decisions (the rest scaled down, each counted).
2. **M1 and M2** refitted on s2's frozen trunk exactly as 59.1 (`rb_dagger_offline.fit_m1` / `fit_logit` on s2's
   training sample) and **checked against 59.1 right away** (biases and every held-out cell's loss and constant,
   relative 1e-6; a miss stops before arm E's fit); saved (`models/m1_m2.npz`).
3. **In-sample rows by cell (row 1):** s2's training sample (`rb_dagger.aggregate`, as the run drew it) split by family
   x driver (the stride's job-order index gives each sampled record its rollout), each cell against its own best
   constant, for the head as run, M1, M2 and arm E.
4. **Window rows (row 2):** on every held-out cell and V, per series (episode x producer x input product),
   non-overlapping windows of k = 1, 2, 4, 8 cycles ((cycle - 1) // k), the window's label and prediction **means**
   (k = 1 is the row itself, so the loss keeps the form the line was set on); **a partial window (a series' end or a gap)
   weighs the same as a full one.** Every arm's loss in M1's form (mean(mu - y log mu), mu floored at exp(-20) as M1's
   clamp) against the cell's best constant (the mean of the window means) decides; the Poisson deviance ratio is
   reported beside it, never deciding. The rows are a query (`WINDOW_SQL`) joining the predictions (`ask_rows.parquet`,
   keyed) with the labels (`label_decision`, unnested by input product); every prediction row must find its label and
   the joined label must equal the embedded one.
5. **Arm E, the next run's student as it would be fitted:** ruling 60's v2 student from the base stack, its copies
   chosen on every round-0 record **of the training worlds** (the held-out worlds never seen, as stage 1's normaliser
   under M1 / M2 never saw them; round 0 read twice, counting then filling preallocated float32 blocks; the copies'
   robust scales one block at a time), **the start checked as an equality** before any fit (gates and u on every
   held-out producer record, the orderer on the first `ORDERER_CHECK` held-out orderer records, ruling 60's
   tolerances). The replenish loss is M1's on y = q / `max_replenish` as a **deviance** (mu - y eta - (y - y log y), >= 0,
   M1's gradient) through the head's log form eta = log(expm1(u)), **continued linearly (slope 1 in eta) beyond u's
   clamp** (eta in M1's [-20, 8], u at most the head's edge), so a row below the floor keeps M1's eta-gradient (mu - y);
   the share of rows beyond the clamp is reported at the start and at the played epoch. The trunk free, the gates and
   the orderer as run; s2's training sample; `rb_dagger.fit_student`'s schedule (4 epochs, +2 while the held-out score
   falls by more than 1%, at most 8; the played epoch by the held-out curve). Rows 1 and 2; saved (`models/e.pt`).
6. **The closed loop (ruling 59's check; not a reading, it decides the next fit's form):** on the swap's three V-12 calm
   world-episodes, events recorded (dataset `LOOP_DATASET`, finished with its manifest, verified, one replay per arm
   exact), arms the base stack, (c) s2's gates and orderer with the base stack's replenish quantities, s2 with M1's
   head, s2 with M2's head (probability x size), E. The base stack's units must equal EXP-0164's monitor rows (else
   exit 4).

**Named residual:** the identity check passes two producers with identical recipe inputs swapped within a cycle (their
records' inputs equal either one's); the teacher-acted check catches such a swap only where their commands differ.

**Named deviations:** the present teacher's units beside the closed loop come from EXP-0160's read rows (EXP-0164
recorded no teacher monitor rows); window rows are left out on the training cells (the strided training sample holds no
whole series).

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
LABELS_DATASET = "EXP-0164-labels"  # the sibling dataset of `label_decision` rows (same episode ids)
LABEL_SEGMENT_JOBS = 32
LINE = rbo.LINE  # 0.30: tracks when the loss ratio is at most 0.70
THIN = rbo.THIN
WINDOWS = (1, 2, 4, 8)
READ_CELLS = ("ws_loaded/base", "ws_loaded/teacher")
CLOSE = 0.03  # the closed loop: E within 3% of the base stack's units on every world
ETA_MIN, ETA_MAX = -20.0, 8.0  # M1's clamp (rb_dagger_offline.fit_m1)
ORDERER_CHECK = 5000
LOOP_DATASET = "EXP-0164-loop"
LOOP_ARMS = ("base", "c", "s2_m1", "s2_m2", "e")
# sizing (measured): 59.1's checks phase loaded 1,162 records files (round 0 once, s0's aggregate and s2's aggregate twice
# each) and refitted s0 for one epoch in 514.5 s: a file load at most 514.5 / 1,162 s (LOAD_S); this run's loads are
# counted (`loads`); 59.1's measurement phase is one embedding pass (train + held + V) with M1 / M2's fits (EMBED_S);
# s2's fit x E's measured ratio; EXP-0164's monitor price + 59.1's recording cost per closed-loop episode; 59.1 resume's
# worker life minus its job (setup + staging)
LOAD_S = 514.5 / 1162
EMBED_S = 42.7
EMBED_PASSES = 5  # s2 on the producer sample, s2 on the held-out cells, E's start check, s2 again and E for row 1 (E on
# the held-out cells rides in the last)
FIT_S = 466.3
FIT_RATIO = 1.192  # E's fit seconds over s2's form's (rb_dagger.fit_student), same 2-world sample, 2 epochs, best of 2 each
# (notes/off2-scripts/fit_ratio.py on the research VM, 2026-12-08: v1 9.67 / 8.75 s, E 10.74 / 10.42 s)
LOOP_EPISODE_S = 13.174836935000002 + rbo.RECORD_S
SETUP_S = 214
STOP_FACTOR = 1.5
TYPES = {"ccx23": 4, "ccx33": 8}
MEMORY_GB = {"ccx23": 16.0, "ccx33": 32.0}
MEMORY_USE = 0.85  # a machine is chosen only when the estimated peak is at most this share of its memory (GiB)
# memory (notes/off2-scripts/mem_probe.py on the research VM, 2026-12-08; 59.1's method, on fractions): resident bytes
# with the models loaded; round 0's two-pass blocks and copies per round-0 record (6 + 6 files: 9,187 B, 12 + 12 files:
# 8,807 B; the larger taken); a held records list against 59.1's 18.3 / 7.7 KB per producer / orderer record (3 and 6
# files per driver: x1.159 and x1.129; the larger taken); s2's embedding with M1 / M2's fits per masked input row
# (4 teacher files, 12,800 rows: 4,031 B)
MEM = {"base": 243941376.0, "round0_per_record": 9187.14, "producer_record": 18.3e3 * 1.159,
       "orderer_record": 7.7e3 * 1.159, "train_row": 4030.72}
S2_COUNTS = {"producer_train": 300000, "producer_held": 43200, "orderer_train": 300000, "orderer_held": 89441}  # fits/s2
ROUND0_RECORDS = 177600 + 421431  # fits/s0.json: the training worlds' round-0 records, producer + orderer
TRAIN_ROWS = 687182  # 59.1's training cell: masked input rows of s2's training sample
FILES = {"jobs": 335, "s2": 332, "round0": 166, "held": 36, "v": 3}  # rollouts (incl. V), s2's files, round 0's, held, V
ALLOWANCE = 4.0  # rebuild ruling 62, from stage 3
COPIED = {"rb_dagger.fit_student": "60fc018ad5caf2304d21f40a2ea8a97923d67220f4fc9a5e0e0a5905564ad349",
          "rb_student_v2.from_base": "a27599647ff49e53a8fb829a3b01b7eb427c1ffedbfa28f5a9f9057693b0e09e"}
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_dagger_offline2_v1.json"
PREREG_SHA256 = "d0c244a61b1633a36ed8576ae409182f0c98dd37dd99f6708165d73e5bafcb2d"

WINDOW_SQL = """
WITH lab AS (
    SELECT episode_id, cycle, agent AS producer, k::INTEGER AS product,
           exp((label_action::JSON -> 'replenish_u' ->> k)::DOUBLE) - 1 AS y
    FROM read_parquet($labels), unnest(json_keys(label_action::JSON -> 'replenish_u')) AS t(k)
    WHERE role = 'producer'
),
r AS (
    SELECT a.*, lab.y FROM read_parquet($rows) a
    JOIN lab USING (episode_id, cycle, producer, product)
),
w AS (
    SELECT cell, episode_id, producer, product, (cycle - 1) // $k AS win,
           avg(y) AS y, avg(mu_as_run) AS as_run, avg(mu_m1) AS m1, avg(mu_m2) AS m2, avg(mu_e) AS e
    FROM r
    GROUP BY cell, episode_id, producer, product, (cycle - 1) // $k
),
c AS (SELECT cell, avg(y) AS m FROM w GROUP BY cell),
d AS (
    SELECT w.*, c.m,
           CASE WHEN w.y > 0 THEN w.y * ln(w.y) ELSE 0 END AS ylogy
    FROM w JOIN c USING (cell)
)
SELECT cell, count(*) AS windows, any_value(m) AS constant_mean,
       avg(m - y * ln(greatest(m, exp(-20)))) AS constant_loss,
       avg(as_run - y * ln(greatest(as_run, exp(-20)))) AS as_run,
       avg(m1 - y * ln(greatest(m1, exp(-20)))) AS m1,
       avg(m2 - y * ln(greatest(m2, exp(-20)))) AS m2,
       avg(e - y * ln(greatest(e, exp(-20)))) AS e,
       avg(2 * (ylogy - y * ln(greatest(m, exp(-20))) - y + m)) AS constant_deviance,
       avg(2 * (ylogy - y * ln(greatest(as_run, exp(-20))) - y + as_run)) AS dev_as_run,
       avg(2 * (ylogy - y * ln(greatest(m1, exp(-20))) - y + m1)) AS dev_m1,
       avg(2 * (ylogy - y * ln(greatest(m2, exp(-20))) - y + m2)) AS dev_m2,
       avg(2 * (ylogy - y * ln(greatest(e, exp(-20))) - y + e)) AS dev_e
FROM d
GROUP BY cell
ORDER BY cell
"""

JOIN_CHECK_SQL = """
WITH lab AS (
    SELECT episode_id, cycle, agent AS producer, k::INTEGER AS product,
           exp((label_action::JSON -> 'replenish_u' ->> k)::DOUBLE) - 1 AS y
    FROM read_parquet($labels), unnest(json_keys(label_action::JSON -> 'replenish_u')) AS t(k)
    WHERE role = 'producer'
),
keys AS (SELECT count(*) AS lab_rows, count(DISTINCT (episode_id, cycle, producer, product)) AS lab_keys FROM lab),
j AS (
    SELECT count(*) AS joined, max(abs(lab.y - a.y_check) / greatest(1.0, abs(a.y_check))) AS max_rel_diff
    FROM read_parquet($rows) a JOIN lab USING (episode_id, cycle, producer, product)
)
SELECT (SELECT count(*) FROM read_parquet($rows)) AS rows, j.joined, j.max_rel_diff, keys.lab_rows, keys.lab_keys
FROM j, keys
"""


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _src_sha(obj: Any) -> str:
    return hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()


def copied_problems() -> list[str]:
    from . import rb_student_v2 as v2

    objs = {"rb_dagger.fit_student": dg.fit_student, "rb_student_v2.from_base": v2.from_base}
    return [f"{n} changed since it was copied ({h[:12]} -> {_src_sha(objs[n])[:12]})"
            for n, h in COPIED.items() if _src_sha(objs[n]) != h]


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


# --- 1. the labels as a driver table ---


def labelled_files(js: Sequence[Mapping[str, Any]], rdir: Path) -> list[tuple[str, Path, str]]:
    """(world, records path, driver) in s2's aggregation order (`rb_dagger_offline.files_of`)."""
    out = []
    for d in ("base", "teacher", "r1", "r2"):
        out += [(j["world"], rbo.rec_path(rdir, j), d) for j in js if j["driver"] == d]
    return out


def _connect(dataset_dir: Path) -> Any:
    from ..eval.events import store

    con = store.connect()
    con.execute("SET threads = 1")
    store.attach_views(con, str(dataset_dir))
    return con


def commands(dataset_dir: Path, episode_ids: Sequence[int]) -> dict[int, list[tuple]]:
    """Per episode the producing decisions in play order: (cycle, seq, producer, 3 toggles, replenish units by product)
    of `producer_command` by (cycle, seq)."""
    con = _connect(dataset_dir)
    ids = ",".join(str(int(e)) for e in episode_ids)
    rows = con.execute("SELECT episode_id, cycle, seq, producer, do_restoration, do_upgrade, do_inventory_expansion, "
                       f"replenishments FROM producer_command WHERE episode_id IN ({ids}) "
                       "ORDER BY episode_id, cycle, seq").fetchall()
    out: dict[int, list[tuple]] = {int(e): [] for e in episode_ids}
    for e, c, s, p, t0, t1, t2, rep in rows:
        units = {int(g): int(q) for g, q in json.loads(rep or "[]")}
        out[int(e)].append((int(c), int(s), str(p), (bool(t0), bool(t1), bool(t2)), units))
    return out


def recipe_inputs(dataset_dir: Path, episode_ids: Sequence[int]) -> dict[int, dict[str, list[int]]]:
    """Per episode, each producer's input products from its stored world (`producer_view._input_products`)."""
    from ..domain import producer_view as pv
    from ..eval.events.world import config_from_json

    con = _connect(dataset_dir)
    ids = ",".join(str(int(e)) for e in episode_ids)
    rows = con.execute("SELECT e.episode_id, w.config FROM episodes e JOIN world_config w USING (config_digest) "
                       f"WHERE e.episode_id IN ({ids})").fetchall()
    out: dict[int, dict[str, list[int]]] = {}
    cache: dict[str, dict[str, list[int]]] = {}
    for e, text in rows:
        if text not in cache:
            cfg = config_from_json(text)
            sheets = {s.product: s for s in cfg.process_sheets}
            cache[text] = {p.id: [int(x) for x in pv._input_products(p, sheets)] for p in cfg.producer_configs}
        out[int(e)] = cache[text]
    return out


def driver_tag(job: Mapping[str, Any]) -> str:
    return Path(str(job["models"])).stem if job.get("models") else "base"


UNITS_EQUAL_LINE = 0.99  # teacher-acted decisions whose label units equal the recorded command's, at least this share


def label_rows(job: Mapping[str, Any], records: Sequence[tuple[Any, Any]], maxr: Sequence[float],
               cmds: Sequence[tuple], inputs: Mapping[str, list[int]]) -> tuple[list[dict], dict[str, int]]:
    """One `label_decision` row per producing decision, and the episode's identity checks. The recorded command is
    the decoded action (`env/decode.decode_producing`): decode gates a toggle off when its investment is running or
    unconfigured, and scales the replenish units down to the producer's headroom (largest remainder); so on a
    teacher-acted decision a toggle on in the label and off in the command is `toggle_gated`, units at or below the
    label's on every input with a smaller total are `units_scaled` (both explained), anything else a miss."""
    keys = ("count", "inputs", "teacher_acted", "toggle_gated", "toggle_miss", "units_equal", "units_scaled",
            "units_miss")
    miss = {k: 0 for k in keys}
    if len(records) != len(cmds):
        return [], miss | {"count": 1}
    beta, tag = float(job["beta"]), driver_tag(job)
    rows = []
    for i, ((f, y), (c, s, pid, tog, units)) in enumerate(zip(records, cmds)):
        if [int(x) for x in f["inputs"]] != inputs.get(pid):
            miss["inputs"] += 1
        m = np.flatnonzero(np.asarray(y["mask"]) > 0)
        u = {str(int(f["inputs"][j])): float(y["replenish_u"][j]) for j in m}
        lu = {g: int(round(float(np.expm1(v)) * float(maxr[i]))) for g, v in u.items()}
        ltog = [bool(t > 0.5) for t in np.asarray(y["toggles"]).tolist()]
        acted = "teacher" if dg.mix_draw(dict(job), f"prod_{pid}", c) < beta else tag
        if acted == "teacher":
            miss["teacher_acted"] += 1
            if any(ct and not lt for lt, ct in zip(ltog, tog)):
                miss["toggle_miss"] += 1
            elif tuple(ltog) != tuple(tog):
                miss["toggle_gated"] += 1
            cu = {str(g): q for g, q in units.items()}
            if any(g not in lu for g in cu):
                miss["units_miss"] += 1
            elif all(cu.get(g, 0) == q for g, q in lu.items()):
                miss["units_equal"] += 1
            elif all(cu.get(g, 0) <= q for g, q in lu.items()) and sum(cu.values()) < sum(lu.values()):
                miss["units_scaled"] += 1
            else:
                miss["units_miss"] += 1
        rows.append({"cycle": c, "seq": s, "agent": pid, "role": "producer",
                     "driver_action": json.dumps({"toggles": list(tog), "replenish_units":
                                                  {str(g): q for g, q in sorted(units.items())}}, sort_keys=True),
                     "label_action": json.dumps({"toggles": ltog, "replenish_u": u, "replenish_units": lu},
                                                sort_keys=True),
                     "acted_by": acted})
    return rows, miss


def label_pass(jobs: Sequence[Mapping[str, Any]], rolls: Mapping[str, Mapping[str, Any]], rdir: Path,
               dataset_dir: Path, out: Path, source_commit: str) -> tuple[list[str], dict[str, Any]]:
    """Every rollout's `label_decision` rows into the sibling dataset `<out>/labels` (segments of
    `LABEL_SEGMENT_JOBS` jobs, the driver tables' Parquet layout), its manifest written and verified; the checks."""
    import gc

    from ..eval.events import driver_tables, store

    eids = [int(rolls[j["job_id"]]["es_episode_id"]) for j in jobs]
    cmds = commands(dataset_dir, eids)
    inputs = recipe_inputs(dataset_dir, eids)
    con = store.connect()
    dest = out / "labels"
    tot = {"count": 0, "inputs": 0, "teacher_acted": 0, "toggle_gated": 0, "toggle_miss": 0, "units_equal": 0,
           "units_scaled": 0, "units_miss": 0, "rows": 0}
    seg = 0
    for start in range(0, len(jobs), LABEL_SEGMENT_JOBS):
        work = out / "labels_work" / f"seg_{seg:04d}"
        work.mkdir(parents=True, exist_ok=True)
        w = store.SegmentWriter(work)
        for j, eid in zip(jobs[start:start + LABEL_SEGMENT_JOBS], eids[start:start + LABEL_SEGMENT_JOBS]):
            p = rbo.rec_path(rdir, j)
            rec = dg.load_records(p)["producer"]
            mr = np.load(p.with_suffix("").with_suffix(".maxr.npy")).tolist()
            rows, miss = label_rows(j, rec, mr, cmds[eid], inputs.get(eid, {}))
            for k, v in miss.items():
                tot[k] += v
            tot["rows"] += len(rows)
            driver_tables.write(w, eid, {"label_decision": rows})
            del rec, rows
        w.close()
        driver_tables.convert(work, dest, con, seg)
        for f in work.glob("*"):
            f.unlink()
        work.rmdir()
        seg += 1
        gc.collect()
    man = driver_tables.build_manifest(con, dest, source_commit=source_commit, name=LABELS_DATASET)
    (out / "labels_manifest.json").write_text(store.manifest_text(man))
    problems = [f"labels dataset: {x}" for x in store.verify(con, dest, man)]
    for k in ("count", "inputs", "toggle_miss", "units_miss"):
        if tot[k]:
            problems.append(f"label pass: {tot[k]} {k} (line: 0)")
    share = tot["units_equal"] / tot["teacher_acted"] if tot["teacher_acted"] else None
    if share is not None and share < UNITS_EQUAL_LINE:
        problems.append(f"label pass: teacher-acted units equal on {share:.4f} of decisions (line {UNITS_EQUAL_LINE})")
    return problems, tot | {"episodes": len(jobs), "units_equal_share": share,
                            "manifest_sha256": store.manifest_sha256(man)}


def keys_for(records: Sequence[tuple[Any, Any]], cmds: Sequence[tuple]) -> list[tuple[int, str, int]]:
    """(cycle, producer, input product) of every masked input row, in `embed`'s order."""
    if len(records) != len(cmds):
        raise ValueError(f"{len(records)} producer records against {len(cmds)} producing decisions")
    out = []
    for (f, y), cmd in zip(records, cmds):
        for j in np.flatnonzero(np.asarray(y["mask"]) > 0):
            out.append((cmd[0], cmd[2], int(f["inputs"][j])))
    return out


# --- 3-4. rows ---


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


def train_producer_sample(files: Sequence[tuple[str, Path, str]], n_of: Mapping[str, Mapping[str, int]],
                          held: set[str]) -> list:
    """s2's producer training sample alone, as `rb_dagger.aggregate` draws it (the same stride over the job-order index
    of the training files' producer records), one file at a time and no orderer record kept."""
    tot = sum(int(n_of[str(p)]["producer"]) for w, p, _d in files if w not in held)
    pick = set(dg.stride(tot, dg.SAMPLE["producer"]))
    out, at = [], 0
    for w, p, _d in files:
        if w in held:
            continue
        for x in dg.load_records(p)["producer"]:
            if at in pick:
                out.append(x)
            at += 1
    return out


def cell_of(world: str, driver: str) -> str:
    return "V/v_s2" if driver == "v_s2" else f"{rbo.family_of(world)}/{driver}"


def mu_of(u: np.ndarray) -> np.ndarray:
    """The played fraction of `max_replenish` for a head output u (the decode's clamp to [0, U_MAX])."""
    from . import rb_student as st

    return np.expm1(np.clip(u, 0.0, st.U_MAX))


def _u_bounds() -> tuple[float, float]:
    from . import rb_student as st

    return math.log1p(math.exp(ETA_MIN)), min(st.U_MAX, math.log1p(math.exp(ETA_MAX)))


def eta_of_u(u: np.ndarray) -> np.ndarray:
    """E's eta for the reading: log(expm1(u)) with u clamped so eta stays in M1's [-20, 8] (u at most the head's edge)."""
    lo, hi = _u_bounds()
    return np.log(np.expm1(np.clip(u, lo, hi)))


def m1_loss(y: np.ndarray, eta: np.ndarray) -> float:
    return float((np.exp(eta) - y * eta).mean())


def m1_constant(y: np.ndarray) -> float:
    m = max(float(y.mean()), 1e-12)
    return float((m - y * math.log(m)).mean())


def e_stats(e: Mapping[str, np.ndarray], u_e: np.ndarray) -> dict[str, Any]:
    """Arm E on one cell, in M1's form against the cell's constant."""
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


def played_mus(e: Mapping[str, np.ndarray], u_e: np.ndarray | None, models: Mapping[str, Any]) -> dict[str, np.ndarray]:
    x = e["x"]
    w1, b1 = models["m1"]
    wl, bl = models["m2_logit"]
    ws, bs = models["m2_size"]
    p = 1 / (1 + np.exp(-np.clip(x @ wl + bl, -40, 40)))
    out = {"as_run": mu_of(e["u_run"]), "m1": np.exp(np.clip(x @ w1 + b1, ETA_MIN, ETA_MAX)),
           "m2": p * np.exp(np.clip(x @ ws + bs, ETA_MIN, ETA_MAX))}
    if u_e is not None:
        out["e"] = mu_of(u_e)
    return out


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


def clamp_share(u: np.ndarray, y: np.ndarray | None = None) -> Any:
    """The share of rows beyond u's clamp; with labels, split by y = 0 and y > 0."""
    lo, hi = _u_bounds()
    out = ((u < lo) | (u > hi))
    share = (lambda m: float(out[m].mean()) if m.any() else None)
    if y is None:
        return float(out.mean()) if len(u) else 0.0
    return {"all": share(np.ones(len(u), bool)), "y0": share(y == 0), "ypos": share(y > 0),
            "rows": int(len(u)), "y0_rows": int((y == 0).sum()), "ypos_rows": int((y > 0).sum())}


def labels_of(records: Sequence[tuple[Any, Any]]) -> np.ndarray:
    """y = expm1(label u) per masked input row, in `embed`'s order."""
    ys = [np.expm1(np.asarray(y["replenish_u"], np.float64)[np.asarray(y["mask"]) > 0]) for _, y in records]
    return np.concatenate(ys) if ys else np.zeros(0)


ROW_COLS = ("cell", "episode_id", "producer", "product", "cycle", "y_check", "mu_as_run", "mu_m1", "mu_m2", "mu_e")


def write_rows(path: Path, rows: Mapping[str, np.ndarray]) -> str:
    """The prediction rows as Parquet (through a CSV DuckDB reads; floats at 17 significant digits, exact); `y_check`
    is the embedded label, used only to check the join with `label_decision`. The key columns stay Python values (an
    episode id above 2^63 does not survive a numpy array)."""
    import duckdb

    csv = path.with_suffix(".csv")
    with csv.open("w") as fh:
        fh.write(",".join(ROW_COLS) + "\n")
        for i in range(len(rows["y_check"])):
            fh.write(",".join([str(rows["cell"][i]), str(int(rows["episode_id"][i])), str(rows["producer"][i]),
                               str(int(rows["product"][i])), str(int(rows["cycle"][i]))]
                              + [f"{float(rows[c][i]):.17g}" for c in ROW_COLS[5:]]) + "\n")
    con = duckdb.connect()
    con.execute("SET threads = 1")
    types = {"cell": "VARCHAR", "episode_id": "UBIGINT", "producer": "VARCHAR", "product": "INTEGER", "cycle": "INTEGER"}
    cols = ", ".join(f"'{c}': '{types.get(c, 'DOUBLE')}'" for c in ROW_COLS)
    con.execute(f"COPY (SELECT * FROM read_csv('{csv}', header = true, columns = {{{cols}}}) "
                f"ORDER BY cell, episode_id, producer, product, cycle) TO '{path}' (FORMAT parquet, COMPRESSION zstd)")
    csv.unlink()
    return _sha(path)


def _labels_glob(labels_dir: Path) -> str:
    return str(labels_dir / "label_decision" / "*.parquet")


def join_check(rows: Path, labels_dir: Path) -> dict[str, Any]:
    """Every prediction row joins exactly one label (an inner join counted against the rows, and the label rows'
    keys unique: a duplicated key fails), and the joined label equals the embedded one."""
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads = 1")
    n, j, d, lr, lk = con.execute(JOIN_CHECK_SQL, {"rows": str(rows), "labels": _labels_glob(labels_dir)}).fetchone()
    ok = int(j) == int(n) and int(lr) == int(lk) and d is not None and float(d) <= 1e-6
    return {"rows": int(n), "joined": int(j), "label_rows": int(lr), "label_keys": int(lk),
            "max_rel_diff": float(d) if d is not None else None, "ok": bool(ok)}


def window_rows(rows: Path, labels_dir: Path) -> dict[str, dict[str, Any]]:
    """Row 2 per cell and k: every arm's loss ratio against the cell's constant (`WINDOW_SQL`), M1's form deciding,
    the Poisson deviance ratio beside it."""
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads = 1")
    out: dict[str, dict[str, Any]] = {}
    for k in WINDOWS:
        cur = con.execute(WINDOW_SQL, {"k": k, "rows": str(rows), "labels": _labels_glob(labels_dir)})
        cols = [d[0] for d in cur.description]
        for r in cur.fetchall():
            d = dict(zip(cols, r))
            const, cdev = float(d["constant_loss"]), float(d["constant_deviance"])
            out.setdefault(d["cell"], {})[str(k)] = {
                "windows": int(d["windows"]), "constant_loss": const, "constant_deviance": cdev,
                **{a: {"loss": float(d[a]), "loss_ratio": float(d[a]) / const if const > 0 else None,
                       "tracks": bool(const > 0 and float(d[a]) <= (1 - LINE) * const),
                       "deviance_ratio": float(d[f"dev_{a}"]) / cdev if cdev > 0 else None}
                   for a in ("as_run", "m1", "m2", "e")}}
    return out


# --- 5. arm E ---


def poisson_inputs(u: Any, yu: Any, mask: Any) -> Any:
    """M1's loss as a deviance through the head's log form: y = expm1(label u); eta = log(expm1(u)) within u's clamp,
    continued with slope 1 beyond it (a row below the floor keeps M1's eta-gradient mu - y); loss = mu - y eta - (y -
    y log y) >= 0 (its saturated term), summed over the masked rows."""
    import torch

    lo, hi = _u_bounds()
    uc = u.clamp(lo, hi)
    eta = torch.log(torch.expm1(uc)) + (u - uc)
    y = torch.expm1(yu)
    sat = torch.where(y > 0, y - y * torch.log(y.clamp_min(1e-30)), torch.zeros_like(y))
    return ((torch.exp(eta) - y * eta - sat) * mask).sum()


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
    """`rb_dagger.fit_student` (copied, `COPIED`) with the v2 student's losses, the replenish loss M1's deviance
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
    """Every round-0 record's feature blocks as one preallocated float32 array per block and kind: a counting pass,
    then a filling pass (one file at a time; no per-record object is kept)."""
    import gc

    r0 = [p for _w, p, d in files if d in ("base", "teacher")]
    want = {"producer": list(pblocks), "orderer": list(oblocks)}
    shape: dict[str, dict[str, list[int]]] = {k: {} for k in want}

    def blocks(kind: str, f: Mapping[str, Any]) -> Any:
        for k in want[kind]:
            a = f.get(k)
            if isinstance(a, np.ndarray) and a.ndim == 2 and a.shape[0]:
                yield k, a

    for p in r0:
        rec = dg.load_records(p)
        for kind in want:
            for f, _ in rec[kind]:
                for k, a in blocks(kind, f):
                    s = shape[kind].setdefault(k, [0, a.shape[1]])
                    s[0] += a.shape[0]
        del rec
        gc.collect()
    out = {kind: {k: np.empty((n, w), np.float32) for k, (n, w) in shape[kind].items()} for kind in want}
    at = {kind: {k: 0 for k in shape[kind]} for kind in want}
    for p in r0:
        rec = dg.load_records(p)
        for kind in want:
            for f, _ in rec[kind]:
                for k, a in blocks(kind, f):
                    out[kind][k][at[kind][k]:at[kind][k] + a.shape[0]] = a
                    at[kind][k] += a.shape[0]
        del rec
        gc.collect()
    return out["producer"], out["orderer"]


def copies_by_block(norm: Any, blocks: dict[str, np.ndarray]) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """`rb_student_v2.choose_copies` one block at a time (its float64 transform of one block alive at once); each
    block's array freed after it is read."""
    import gc

    from . import rb_student_v2 as v2

    copies: dict[str, list[int]] = {}
    stats: dict[str, Any] = {}
    for k in list(blocks):
        c, s = v2.choose_copies(norm, [{k: blocks[k]}])
        copies |= c
        stats |= s
        del blocks[k]
        gc.collect()
    return copies, stats


def e_start(pm: Any, om: Any, files: Sequence[tuple[str, Path, str]]) -> tuple[Any, Any, dict[str, Any]]:
    """`rb_student_v2.from_base` (copied, `COPIED`) with the copies chosen block by block on round 0's blocks; `files`
    are the training worlds' only (the run passes none of the held-out worlds, on which the reading is read)."""
    import gc

    import torch

    from . import rb_student as st
    from . import rb_student_v2 as v2

    sp1, so1 = st.from_base(pm, om)
    pb, ob = round0_blocks(files, list(sp1.norm.blocks), list(so1.norm.blocks))
    mem = {"round0_blocks": peak_rss(), "round0_bytes": int(sum(a.nbytes for a in pb.values())
                                                             + sum(a.nbytes for a in ob.values()))}
    pc, pstats = copies_by_block(sp1.norm, pb)
    oc, ostats = copies_by_block(so1.norm, ob)
    del pb, ob
    gc.collect()
    sp = v2.StudentV2Producer(pm.hidden, pm.rounds, pc)
    if sp1.turn is not None:
        sp.add_turn_heads(**sp1.turn.config())
    state = v2._state_with_copies(sp1, pc, pstats)
    state["replenish_delta.weight"] = torch.zeros_like(sp.replenish_delta.weight)
    state["replenish_delta.bias"] = torch.zeros_like(sp.replenish_delta.bias)
    sp.load_state_dict(state)
    so = v2.StudentV2Orderer(om.hidden, len(om.upd), oc)
    so.load_state_dict(v2._state_with_copies(so1, oc, ostats))
    rec = {"producer": {"copies": pc, **({"stats": pstats} if pstats else {})},
           "orderer": {"copies": oc, **({"stats": ostats} if ostats else {})}}
    return sp, so, rec | {"memory": mem | {"copies": peak_rss()}}


def start_check(sp: Any, so: Any, held: Mapping[str, list], batch: int = 512) -> dict[str, Any]:
    """Ruling 60's start check on held-out records: gates and u equal the base stack's (old head, u = log1p(fraction)),
    the orderer's logits equal on the first `ORDERER_CHECK` orderer records (the tests' tolerances)."""
    import torch

    from . import rb_imitation as ri
    from . import rb_student as st
    from . import rb_student_v2 as v2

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


# --- 6. the closed loop ---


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


def closed_loop(out: Path, e_path: str, workers: int, horizon: int, source_commit: str
                ) -> tuple[list[dict], list[str], dict[str, Any]]:
    """Every arm on the three worlds, recorded; the dataset finished (manifest), verified, one replay per arm exact;
    the base stack's units against EXP-0164's monitor rows."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from ..eval.events import rb_record as rr
    from ..eval.events import replay, store

    vjs = rbo.v_jobs(horizon)
    args = [(j, arm, str(out), e_path) for j in vjs for arm in LOOP_ARMS]
    if workers <= 1:
        rows = [play_loop(a) for a in args]
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            rows = list(ex.map(play_loop, args))
    segs = rr.Segments(out / "loop", LOOP_DATASET)
    segs.close([(int(r["es_episode_id"]), Path(r["es_work"])) for r in rows])
    man = segs.finish(source_commit)
    con = store.connect()
    data = out / "loop" / "dataset"
    problems = [f"loop dataset: {x}" for x in store.verify(con, data, man)]
    store.attach_views(con, str(data))
    replays = []
    for arm in LOOP_ARMS:
        r = next(x for x in rows if x["arm"] == arm)
        eid = int(r["es_episode_id"])
        tables = replay.load_tables(con, eid)
        replayed, row = replay.replay_episode(tables)
        bad = replay.compare_rows({t: store.read_table(con, t, eid) for t in replay.ev.TABLES}, replayed)
        diff = replay.compare_episode_row(tables["episodes"][0]["row"], row)
        replays.append({"arm": arm, "world": r["world"], "exact": not bad and not diff})
        if bad or diff:
            problems.append(f"loop replay of {arm} on {r['world']} differs")
    if horizon == dg.HORIZON:
        mon = {(r["world"], int(r["episode"])): float(r["units"])
               for r in map(json.loads, (EXP / "monitor" / "base.jsonl").read_text().splitlines())}
        for r in rows:
            if r["arm"] == "base" and mon.get((r["world"], r["episode"])) != r["units"]:
                problems.append(f"loop: the base stack's units on {r['world']} {r['units']} != EXP-0164's "
                                f"{mon.get((r['world'], r['episode']))}")
    return rows, problems, {"manifest_sha256": store.manifest_sha256(man), "replays": replays,
                            "episodes": len(rows)}


def loop_reading(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    base = {(r["world"], r["episode"]): r["units"] for r in rows if r["arm"] == "base"}
    per: dict[str, dict[str, Any]] = {}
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
            "e_k1_tracks": dict(zip(READ_CELLS, e1)), "e_k4_tracks": dict(zip(READ_CELLS, e4)),
            "deviance_ratio_reported": {c: {k: windows[c][k]["e"]["deviance_ratio"] for k in windows[c]}
                                        for c in READ_CELLS}}


# --- the run ---


def reproduction(table: Mapping[str, Any], models: Mapping[str, Any]) -> list[str]:
    """M1 / M2 refitted equal to 59.1's (biases and every held-out cell's loss and constant, relative 1e-6)."""
    ref = json.loads((OFF / "offline.json").read_text())
    out = []
    got = {"m1_bias": models["m1"][1], "m2_logit_bias": models["m2_logit"][1], "m2_size_bias": models["m2_size"][1]}
    for k, v in ref["models"].items():
        if not rbo._close(float(got[k]), float(v)):
            out.append(f"59.1 reproduction: {k} {got[k]} != {v}")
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

    from . import rb_imitation as ri

    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    stamps, mem = {"start": time.time()}, {}
    rdir = root / "records"
    problems = [] if dry else input_problems(root, dataset_dir)
    problems += copied_problems()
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
    # 1. the labels as a driver table (every rollout and V state), the identity checks
    lp, labels = label_pass(list(js) + list(vjs), rolls, rdir, dataset_dir, out, source_commit)
    doc["labels"] = labels
    mem["labels"] = peak_rss()
    stamps["labels"] = time.time()
    if lp:
        return stop(lp)
    # 5a. arm E's start: copies on round 0, block by block
    pm, om = ri.load_models(str(dg.base_models_path()))
    esp, eso, copies = e_start(pm, om, [f for f in files if f[0] not in held_w])
    mem |= copies.pop("memory")
    stamps["start_built"] = time.time()
    # 2. s2's producer training sample (as `aggregate` draws it), s2's embedding, M1 / M2 refitted and saved
    s2_files = [(w, p) for w, p, _ in files]
    train_p = train_producer_sample(files, n_of, held_w)
    tags = train_tags(files, n_of, held_w)
    if len(tags) != len(train_p):
        return stop([f"{len(tags)} training tags against {len(train_p)} sampled records"])
    sp2, _ = dg.load_student(str(rbo.models_path("s2")))
    sp2.eval()
    tmaxr = rbo.train_maxr(s2_files, len(train_p))
    tr_e = rbo.embed(sp2, train_p, tmaxr)
    w1, b1 = rbo.fit_m1(tr_e["x"], tr_e["y"])
    pos = tr_e["y"] > 0
    wl, bl = rbo.fit_logit(tr_e["x"], pos.astype(np.float32))
    ws, bs = rbo.fit_m1(tr_e["x"][pos], tr_e["y"][pos])
    models = {"m1": (w1, b1), "m2_logit": (wl, bl), "m2_size": (ws, bs)}
    lin_sha = save_linear(out / "models" / "m1_m2.npz", models)
    del pos, tr_e, train_p
    gc.collect()
    mem["producer_sample"] = peak_rss()
    stamps["m1_m2"] = time.time()
    held_jobs = [j for j in js if j["world"] in held_w] + list(vjs)
    eids = {j["job_id"]: int(rolls[j["job_id"]]["es_episode_id"]) for j in held_jobs}
    cmds = commands(dataset_dir, list(eids.values()))
    by_cell: dict[str, dict[str, list]] = {}
    for j in held_jobs:
        c = by_cell.setdefault(cell_of(j["world"], j["driver"]), {"jobs": [], "keys": [], "eid": []})
        c["jobs"].append(j)

    def cell_records(c: str, keys: bool = False) -> tuple[list, list]:
        recs, mr = [], []
        for j in by_cell[c]["jobs"]:
            p = rbo.rec_path(rdir, j)
            r = dg.load_records(p)["producer"]
            if keys:
                ks = keys_for(r, cmds[eids[j["job_id"]]])
                by_cell[c]["keys"] += ks
                by_cell[c]["eid"] += [eids[j["job_id"]]] * len(ks)
            recs += r
            mr += np.load(p.with_suffix("").with_suffix(".maxr.npy")).tolist()
        return recs, mr

    heldt: dict[str, Any] = {}
    held_e: dict[str, dict[str, np.ndarray]] = {}
    for c in sorted(by_cell):
        recs, mr = cell_records(c, keys=True)
        held_e[c] = rbo.embed(sp2, recs, mr)
        heldt[c] = rbo.cell_stats(held_e[c], models)
        del recs
    rep = [] if dry else reproduction(heldt, models)
    stamps["reproduced"] = time.time()
    if rep:
        return stop(rep)
    gc.collect()
    # 5b. s2's aggregate, as the run drew it; arm E's start check; E fitted, saved
    train, hold, counts = dg.aggregate(s2_files, held_w)
    fit2 = json.loads((EXP / "fits" / "s2.json").read_text())
    if not dry and json.loads(json.dumps(counts)) != fit2["counts"]:
        return stop([f"s2 aggregate counts {counts} != recorded {fit2['counts']}"])
    if len(train["producer"]) != len(tags):
        return stop([f"s2's aggregate sampled {len(train['producer'])} producer records, the producer sample {len(tags)}"])
    stamps["aggregated"] = time.time()
    sc = start_check(esp, eso, hold)
    doc["start_check"] = sc
    if not sc["equal"]:
        return stop([f"arm E's start differs from the base stack: {sc}"])
    stamps["start_checked"] = time.time()
    clamp = {"start": clamp_share(e_u(esp, train["producer"][:20000]), labels_of(train["producer"][:20000]))}
    fr = fit_e(esp, eso, train, hold)
    esp.eval()
    eso.eval()
    e_path = out / "models" / "e.pt"
    e_sha = v2_save(e_path, esp, eso)
    mem["aggregate_and_fit"] = peak_rss()
    stamps["fit_e"] = time.time()
    # row 1: in sample by cell (the orderer and held-out records freed first)
    train_p = train["producer"]
    del train, hold
    gc.collect()
    tr_e = rbo.embed(sp2, train_p, tmaxr)
    u_tr = e_u(esp, train_p)
    clamp["played_epoch"] = clamp_share(u_tr, tr_e["y"])
    row_tags = np.repeat(np.arange(len(tags)), [int((np.asarray(y["mask"]) > 0).sum()) for _, y in train_p])
    cells = np.array([cell_of(*tags[i]) for i in row_tags]) if len(row_tags) else np.zeros(0, str)
    insample: dict[str, Any] = {}
    for c in sorted(set(cells.tolist())):
        m = cells == c
        sub = {k: v[m] for k, v in tr_e.items()}
        insample[c] = cell_table(sub, u_tr[m], models)
    mem["row1"] = peak_rss()
    del tr_e, u_tr, cells, train_p
    gc.collect()
    stamps["row1"] = time.time()
    # row 2: the held-out cells and V with E, the prediction rows keyed by series
    cols: dict[str, list] = {k: [] for k in ROW_COLS}
    for c in sorted(by_cell):
        recs, _mr = cell_records(c)
        ue = e_u(esp, recs)
        e = held_e[c]
        if len(ue) != len(e["y"]) or len(by_cell[c]["keys"]) != len(e["y"]):
            return stop([f"{c}: {len(e['y'])} rows, {len(ue)} E outputs, {len(by_cell[c]['keys'])} keys"])
        heldt[c] = cell_table(e, ue, models)
        mus = played_mus(e, ue, models)
        cols["cell"] += [c] * len(e["y"])
        cols["episode_id"] += by_cell[c]["eid"]
        cols["cycle"] += [k[0] for k in by_cell[c]["keys"]]
        cols["producer"] += [k[1] for k in by_cell[c]["keys"]]
        cols["product"] += [k[2] for k in by_cell[c]["keys"]]
        cols["y_check"] += e["y"].tolist()
        for a_ in ("as_run", "m1", "m2", "e"):
            cols[f"mu_{a_}"] += mus[a_].tolist()
        del recs
    del held_e, by_cell
    gc.collect()
    rows_path = out / "ask_rows.parquet"
    rows_sha = write_rows(rows_path, {k: (v if k in ROW_COLS[:5] else np.asarray(v)) for k, v in cols.items()})
    jc = join_check(rows_path, out / "labels")
    if not jc["ok"]:
        return stop([f"the prediction rows do not join their labels: {jc}"])
    windows = window_rows(rows_path, out / "labels")
    mem["rows"] = peak_rss()
    stamps["row2"] = time.time()
    # 6. the closed loop
    loop_rows, lp2, loop_data = closed_loop(out, str(e_path), workers, loop_horizon or horizon, source_commit)
    stamps["loop"] = time.time()
    doc.update({"copies": copies, "fit_e": fr, "clamp_share": clamp, "in_sample": insample,
                "held_out": heldt, "join_check": jc, "windows": windows,
                "loop": {"rows": loop_rows, "dataset": loop_data, **loop_reading(loop_rows)},
                "models": {"m1_m2_npz_sha256": lin_sha, "e_pt_sha256": e_sha,
                           "m1_bias": b1, "m2_logit_bias": bl, "m2_size_bias": bs},
                "ask_rows_parquet_sha256": rows_sha, "peak_rss_bytes": mem | {"end": peak_rss()},
                "seconds": {k: round(v - stamps["start"], 1) for k, v in stamps.items()}})
    if lp2:
        return stop(lp2)
    doc["reading"] = reading(insample, heldt, windows)
    doc["status"] = "valid"
    (out / "offline2.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({"status": "valid", "reading": doc["reading"]["label"], "next_fit": doc["loop"]["next_fit"]}))
    return 0


def v2_save(path: Path, sp: Any, so: Any) -> str:
    from . import rb_student_v2 as v2

    path.parent.mkdir(parents=True, exist_ok=True)
    return v2.save(path, sp, so)


def cell_table(e: Mapping[str, np.ndarray], u_e: np.ndarray, models: Mapping[str, Any]) -> dict[str, Any]:
    """59.1's statistics (as run, M1, M2; `rb_dagger_offline.cell_stats`) + arm E + every arm in M1's form."""
    out = rbo.cell_stats(e, models)
    if not out.get("rows"):
        return out
    out["e"] = e_stats(e, u_e)
    out["m1_form"] = poisson_form(e, played_mus(e, u_e, models))
    return out


def memory_estimate() -> dict[str, Any]:
    """The run's peak resident memory per step, bytes, from the measured costs (`MEM`): round 0's pass; the producer
    sample with s2's embedding (M1 / M2 and the 59.1 check); s2's whole aggregate through E's fit; row 1 (the training
    producer records with s2's embedding, the orderer records and the held-out records freed)."""
    b, c = MEM["base"], S2_COUNTS
    steps = {"round0": b + MEM["round0_per_record"] * ROUND0_RECORDS,
             "producer_sample": b + MEM["producer_record"] * c["producer_train"] + MEM["train_row"] * TRAIN_ROWS,
             "aggregate_and_fit": b + MEM["producer_record"] * (c["producer_train"] + c["producer_held"])
             + MEM["orderer_record"] * (c["orderer_train"] + c["orderer_held"]),
             "row1": b + MEM["producer_record"] * c["producer_train"] + MEM["train_row"] * TRAIN_ROWS}
    return {f"{k}_bytes": int(v) for k, v in steps.items()} | {"peak_bytes": int(max(steps.values()))}


def loads() -> int:
    """Records-file loads: the label pass (every rollout), round 0 twice, the producer sample (s2's training files),
    s2's aggregate (twice), the held-out and V files twice."""
    f = FILES
    return f["jobs"] + 2 * f["round0"] + (f["s2"] - f["held"]) + 2 * f["s2"] + 2 * (f["held"] + f["v"])


def size_plan(type_: str = "ccx23", fit_ratio: float = FIT_RATIO) -> dict[str, Any]:
    """Arithmetic on measured seconds (module constants): the file loads, the embedding passes, E's fit at s2's fit x
    the measured ratio, the closed loop over the workers; setup and staging as 59.1's resume measured them; the
    machine's memory against the measured estimate."""
    w = TYPES[type_]
    loop = [LOOP_EPISODE_S] * (3 * len(LOOP_ARMS))
    serial = loads() * LOAD_S + EMBED_PASSES * EMBED_S + FIT_S * fit_ratio
    work = serial + max(sum(loop) / w, max(loop))
    est = (work + SETUP_S) * w / 3600
    mem = memory_estimate()
    fits = mem["peak_bytes"] <= MEMORY_USE * MEMORY_GB[type_] * 2 ** 30
    ok = STOP_FACTOR * est <= ALLOWANCE and fits
    return {"run": ok, "type": type_, "workers": w, "fit_ratio": round(fit_ratio, 3), "loads": loads(),
            "serial_s": round(serial), "loop_cpu_s": round(sum(loop)), "work_s": round(work),
            "estimate_vcpu_h": round(est, 3), "guard_vcpu_h": round(STOP_FACTOR * est, 2),
            "stop_s": int(STOP_FACTOR * work), "allowance": ALLOWANCE,
            "memory": mem | {"machine_gib": MEMORY_GB[type_], "use_line": MEMORY_USE, "fits": fits}}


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
            "orderer_check": ORDERER_CHECK, "labels_dataset": LABELS_DATASET, "loop_dataset": LOOP_DATASET,
            "deviations": ["the present teacher's units beside the closed loop come from EXP-0160's read rows: EXP-0164 "
                           "recorded no teacher monitor rows",
                           "window rows are left out on the training cells: the strided training sample holds no whole "
                           "series",
                           "a partial window (a series' end or a gap) weighs the same as a full one",
                           "the Poisson deviance ratio is reported beside the deciding M1-form ratio, never deciding"],
            "residuals": ["the identity check passes two producers with identical recipe inputs swapped within a cycle; "
                          "the teacher-acted check catches such a swap only where their commands differ"],
            "inputs": inputs, "offline_59_1_prereg": rbo.PREREG_SHA256,
            "exp0164_prereg": dg.PREREG_SHA256, "allowance_vcpu_h": ALLOWANCE, "setup_s": SETUP_S,
            "stop_factor": STOP_FACTOR, "measured": {"load_s": LOAD_S, "embed_s": EMBED_S, "embed_passes": EMBED_PASSES,
                                                     "fit_s": FIT_S, "fit_ratio": FIT_RATIO, "files": FILES,
                                                     "loop_episode_s": LOOP_EPISODE_S, "memory": MEM},
            "memory_use_line": MEMORY_USE, "x86": True, "copied": COPIED,
            "source_sha256": hashlib.sha256(body.encode()).hexdigest()}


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
