"""EXP-0169's level probe (rebuild ruling 67; DIAGNOSTICS 65): a recorded gate episode replayed from its recorded
decisions (no policy played again) with measurements attached at every producing decision, before its command is
applied:

1. the student's level L-hat and decoded asks through the play path (`rb_dagger_level.policies`' features) and through
   the records' path (`record_job`'s features, `rb_nets.index_arrays`), each feature block compared column by column;
   the play path's action decoded with the live view against the recorded command (state fidelity), and with no
   headroom (the policy's own asks before decode fits them into the inventory headroom, ADR-0025);
2. (`--labeller`) the q:level labeller's level L of the same state from a fresh solve;
3. per input row, the student's normalised input columns at the normaliser's clip.

Ruling 67's additions (the director, after measurement 1): two diagnostic arms played on the gate's four worlds (never
candidate policies), each form with only its inventory-expansion bit replaced: `swap` = the labeller's bit on the
same state, `reactive` = 1 when this producer's own wanted asks were cut by its inventory headroom in the previous
cycle; and offline on round 0's held-out records (`offline`): the gate head's probabilities on each toggle's labels
(mean and share at 0.5 on the positives, AUC), the level per held-out world, the clip shares on the training records.

The replayed record must equal the recorded one (`replay.compare_rows`), else the probe is invalid: the measurements
only read the state. Rows go to a `level_probe` sibling table (a driver table, beside the episode dataset)."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import rb_dagger_level as L

FORMAT = "rb-level-probe-v1"


def _job_for(world: str, episode: int) -> dict[str, Any]:
    from ..eval import rb_teacher_read as tr

    js = [j for j in L.gate_jobs(tr.combination()) if j["world"] == world and int(j["episode"]) == int(episode)]
    if len(js) != 1:
        raise ValueError(f"no single gate job for {world}|{episode}")
    return js[0]


def _same(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """Feature blocks (2-d arrays) and columns that differ between two student-format views."""
    out = []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if not (isinstance(x, np.ndarray) and isinstance(y, np.ndarray)):
            continue
        if x.shape != y.shape:
            out.append(f"{k}: shape {x.shape} vs {y.shape}")
        elif x.ndim == 2 and x.shape[0]:
            cols = np.flatnonzero(np.any(np.abs(x.astype(np.float64) - y.astype(np.float64)) > 1e-9, axis=0))
            out += [f"{k}[{c}]" for c in cols]
        elif not np.array_equal(x, y):
            out.append(k)
    return out


def probe_episode(con: Any, episode_id: int, models: str, labeller: bool = False) -> dict[str, Any]:
    """Replay one recorded gate episode of a level student with the measurements; returns rows and checks."""
    import torch

    from ..domain.producing_agent import ProducingAgentCommand, TurnDecision
    from ..domain.ordering_agent import OrderingAgentCommand, SubOrder
    from ..env.decode import decode_producing
    from ..eval.events import rb_record as rr
    from ..eval.events import replay as rp
    from ..eval.events import store
    from . import rb_nets as rn
    from . import rb_student as st
    from . import rb_student_v2 as v2

    torch.set_num_threads(1)
    tables = rp.load_tables(con, int(episode_id))
    ep = tables["episodes"][0]
    job = _job_for(ep["world"], int(ep["episode_seed"]))
    sp, so = L.load_level(models)
    play, _o, _a = L.policies(sp, so)
    envs: list[Any] = []
    with rr.recorded(envs):
        env = L.env_for(job)
        env.reset(seed=int(job["episode"]))
    sysm = env.system
    spec = env.spec_
    teacher = None
    if labeller:
        patched = L._Patched()
        patched.__enter__()
        from ..eval import rb_teacher_read as tr

        teacher = L.make_labeller(tr.combination())
    cmds, prios = rp._by_cycle(tables["producer_command"]), rp._by_cycle(tables["funding_priority"])
    orders, turn_rows = rp._by_cycle(tables["ordering_command"]), rp._by_cycle(tables["turn_decision"])
    rows: list[dict[str, Any]] = []
    feat_diff: dict[str, int] = defaultdict(int)
    fidelity = {"decisions": 0, "command_equal": 0, "first_miss": None}
    log = []
    try:
        for c in range(1, int(ep["cycles"]) + 1):
            by_p = {r["producer"]: r for r in cmds[c]}
            for pid in rp._acting_order(cmds[c], "producer", list(sysm.producing_agents)):
                agent = f"prod_{pid}"
                view = sysm.producer_entity_view(pid)
                f_rec = st.producer_features(env, pid, view)
                f_play = L._strip_copies(v2.producer_features(env, pid, view, sp), sp.copies)
                for d in _same(f_rec, f_play):
                    feat_diff[d] += 1
                f_idx = rn.index_arrays(f_rec, rn.PRODUCER_EDGES)
                with torch.no_grad():
                    _g1, raw_p, p, m = L.heads_batch(sp, [f_play])
                    _g2, raw_r, _p2, _m2 = L.heads_batch(sp, [f_idx])
                    lev_p = sp.level_over_m(raw_p).numpy().astype(np.float64) * m if raw_p.shape[0] else np.zeros(0)
                    lev_r = sp.level_over_m(raw_r).numpy().astype(np.float64) * m if raw_r.shape[0] else np.zeros(0)
                act = play(env, agent)
                pview = sysm.producing_agents[pid].view()
                got = decode_producing(spec, np.asarray(act), pview)
                wide = decode_producing(spec, np.asarray(act), _wide(pview))
                r = by_p[pid]
                rec = {int(k): int(v) for k, v in json.loads(r["replenishments"])}
                same = (got.replenishments == rec and got.do_restoration == r["do_restoration"]
                        and got.do_upgrade == r["do_upgrade"]
                        and got.do_inventory_expansion == r["do_inventory_expansion"])
                fidelity["decisions"] += 1
                fidelity["command_equal"] += int(same)
                if not same and fidelity["first_miss"] is None:
                    fidelity["first_miss"] = {"cycle": c, "producer": pid, "played": rec,
                                              "recomputed": got.replenishments}
                clip = _clip_rows(sp, f_play)
                for k, gp in enumerate(f_rec["inputs"]):
                    if gp not in spec.input_index:
                        continue
                    lab = L.level_of(teacher, env, pid, gp) if teacher is not None else None
                    rows.append({"episode_id": int(episode_id), "cycle": c, "producer": pid, "input": int(gp),
                                 "position": float(p[k]), "m": float(m[k]), "level_hat": float(lev_p[k]),
                                 "level_hat_records": float(lev_r[k]),
                                 "ask_wide": int(wide.replenishments.get(gp, 0)),
                                 "ask_decoded": int(got.replenishments.get(gp, 0)), "ask_played": int(rec.get(gp, 0)),
                                 "headroom": int(pview.headroom), "level_labeller": lab,
                                 "clip_cols": json.dumps(clip[k])})
                sysm.producing_agent_action(pid, ProducingAgentCommand(
                    r["do_restoration"], r["do_upgrade"], r["do_inventory_expansion"], rec))
            if env.producer_turns:
                scores: dict[str, dict[int, float]] = defaultdict(dict)
                for r in prios[c]:
                    scores[r["producer"]][int(r["slot"])] = float(r["score"])
                for pid in rp._acting_order(prios[c], "producer", list(sysm.producing_agents)):
                    sysm.set_funding_priorities(pid, [scores[pid][i] for i in range(len(scores[pid]))])
            sysm.start_ordering()
            per_agent: dict[str, dict[str, list[Any]]] = defaultdict(dict)
            for r in orders[c]:
                per_agent[r["agent"]].setdefault(r["order_id"], []).append(
                    SubOrder(r["producer"], int(r["quantity"]), int(r["tokens"])))
            for aid in rp._acting_order(orders[c], "agent", list(sysm.ordering_agents)):
                sysm.ordering_agent_action(aid, OrderingAgentCommand(per_agent.get(aid, {})))
            if env.producer_turns:
                decided = {r["producer"]: r for r in turn_rows[c]}
                for pid in rp._acting_order(turn_rows[c], "producer", list(sysm.producing_agents)):
                    d = decided[pid]
                    sysm.set_producer_turn(pid, TurnDecision(tuple(d["accept"]), tuple(d["bid_priority"]),
                                                             tuple(d["reservation_priority"]),
                                                             tuple(d["pending_priority"])))
            log.append(sysm.complete_cycle().events)
    finally:
        if labeller:
            patched.__exit__()
    problems = rp.compare_rows({t: store.read_table(con, t, int(episode_id)) for t in rp.ev.TABLES},
                               store.events_by_table(log))
    return {"rows": rows, "fidelity": fidelity, "feature_diff": dict(feat_diff),
            "replay_problems": {k: v for k, v in problems.items() if v}, "world": ep["world"], "arm": ep["arm"]}


ARMS = ("own", "swap", "reactive")  # `own` = the student unchanged: its units must equal its recorded gate row


def play_arm(args: tuple[dict, str, str, str]) -> dict[str, Any]:
    """One gate world-episode with a form's student, its expansion bit replaced (`ARMS`), recorded; returns the row,
    the bit's counts and the work directory of its tables."""
    import torch

    from ..env.decode import decode_producing
    from ..env.producer_turns import default_fund_policy
    from ..env.spaces import ACTION_LOGIT_BOUND as B
    from ..eval import rb_teacher_grid as gr
    from ..eval import rb_teacher_read as tr
    from ..eval.events import rb_record as rr
    from ..eval.events import record as erec
    from ..eval.runner import run_episode
    from . import rb_student as st

    job, models, arm, out = args
    if arm not in ARMS:
        raise ValueError(arm)
    torch.set_num_threads(1)
    envs: list[Any] = []
    form = Path(models).stem
    key = f"arm_{arm}:{form}|{L._key(job)}"
    counts = {"decisions": 0, "bit_on": 0, "placed": 0, "student_bit_on": 0, "other_components_differ": 0}
    with rr.recorded(envs), L._Patched():
        env = L.env_for(job)
        sp, so = L.load_level(models)
        prod, order, accept = L.policies(sp, so, st.EdgeCount(), st.ClipCount())
        teacher = L.make_labeller(tr.combination()) if arm == "swap" else None
        cut: dict[str, bool] = {}

        def p(e: Any, agent: str) -> Any:
            pid = e._role[agent][1]
            act = np.asarray(prod(e, agent), dtype=np.float32).copy()
            own = act.copy()
            g_n = e.spec_.num_inputs
            counts["student_bit_on"] += int(act[g_n + 2] > 0)
            if arm == "own":
                on = bool(act[g_n + 2] > 0)
            elif arm == "swap":
                on = bool(np.asarray(teacher.producing(e, agent))[g_n + 2] > 0)
            else:
                on = cut.get(pid, False)
            act[g_n + 2] = B if on else -B
            counts["other_components_differ"] += int(any(i != g_n + 2 for i in np.flatnonzero(act != own)))
            view = e.system.producing_agents[pid].view()
            wide = decode_producing(e.spec_, np.asarray(act), _wide(view))
            cut[pid] = sum(wide.replenishments.values()) > max(0, int(view.headroom))
            got = decode_producing(e.spec_, np.asarray(act), view)
            counts["decisions"] += 1
            counts["bit_on"] += int(on)
            counts["placed"] += int(got.do_inventory_expansion)
            return act

        probe, capacity = tr.Probe(), gr.CapacityProbe()
        capacity.attach(env)
        t0 = time.perf_counter()
        run_episode(env, probe.producing(p), probe.ordering(order), seed=int(job["episode"]), action_seed=None,
                    fund_policy=default_fund_policy, accept_policy=accept)
        stats = env.episode_stats
        u = stats["consumer_fulfilled_units"]
        row = tr._row(job | {"job_id": key, "kind": "arm", "arm": f"{arm}:{form}", "family": job.get("family",
                                                                                                    "ws_loaded")},
                      stats, float(sum(u.values()) if isinstance(u, dict) else u), time.perf_counter() - t0, probe,
                      capacity)
    eid = erec.episode_id(ARMS_DATASET, key)
    work = Path(out) / "event_work" / str(eid)
    rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=ARMS_DATASET, job_key=key, arm=f"{arm}:{form}",
                                          world=job["world"], world_seed=int((job.get("entry") or {}).get(
                                              "world_seed", 0)), seed=int(job["episode"]),
                                          horizon=int(job["horizon"]), seconds=float(row.get("seconds") or 0.0)))
    return dict(row) | {"play_key": key, "arm_counts": counts, "es_episode_id": str(eid), "es_work": str(work),
                        "world": job["world"], "form": form, "probe_arm": arm}


ARMS_DATASET = "EXP-0169-arms"


def _wide(view: Any) -> Any:
    from dataclasses import replace

    return replace(view, headroom=10**9)


def _clip_rows(sp: Any, f: Mapping[str, Any]) -> list[list[int]]:
    """Per input row the input-block columns (copies included) strictly beyond the normaliser's clip."""
    import torch

    from . import rb_student_v2 as v2

    norm = sp.norm
    x = v2.with_copies(f, sp.copies).get("input")
    if x is None or not x.shape[0] or norm.clip is None:
        return [[] for _ in range(0 if x is None else x.shape[0])]
    z = ((torch.from_numpy(norm.transform("input", x)) - norm.c_input) / norm.s_input).numpy()
    return [np.flatnonzero(np.abs(z[i]) > norm.clip).tolist() for i in range(z.shape[0])]


def _auc(score: np.ndarray, y: np.ndarray) -> float | None:
    pos, neg = score[y > 0.5], score[y <= 0.5]
    if not len(pos) or not len(neg):
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):  # average ranks over ties
        mk = allv == v
        ranks[mk] = ranks[mk].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def record_files(records_dir: Path) -> list[tuple[str, Path, str]]:
    """(world, path, driver) of round 0's record files (`rb_dagger_level._rec_path`'s names)."""
    out = []
    for p in sorted(Path(records_dir).glob("level_r0_b*_*.pkl.gz")):
        name = p.name[: -len(".pkl.gz")]
        beta, rest = name[len("level_r0_b"):].split("_", 1)
        world = rest.rsplit("_", 1)[0]
        out.append((world, p, "teacher" if float(beta) >= 1.0 else "base"))
    return out


def offline(records_dir: Path, models_dir: Path, play_rows: Sequence[Mapping[str, Any]] = (),
            batch: int = 512, max_files: int | None = None) -> dict[str, Any]:
    """Ruling 67's offline readings on round 0's records: the gate head on each toggle's labels (held-out, by driver),
    the level per held-out world and driver (series-mean slope, share returned above one m, mean label level in units),
    and per input column the share beyond the normaliser's clip on the training records, beside the play decisions'."""
    import torch

    from . import rb_dagger as dg
    from . import rb_dagger_offline as rbo
    from . import rb_student_v2 as v2

    torch.set_num_threads(1)
    files = record_files(records_dir)
    held = dg.heldout_worlds([{"world": w} for w, _p, _d in files])
    if max_files:  # dry run: a few held-out and training files
        files = [x for x in files if x[0] in held][:max_files] + [x for x in files if x[0] not in held][:max_files]
    res: dict[str, Any] = {"held_out_worlds": sorted(held), "files": len(files), "forms": {}}
    for form in L.FORMS:
        sp, _so = L.load_level(str(Path(models_dir) / f"s0{form}.pt"))
        sp.eval()
        gates: dict[str, list] = defaultdict(list)
        lev: dict[str, list] = defaultdict(list)
        hit, rows_n = None, 0
        for w, path, drv in files:
            recs = dg.load_records(path)["producer"]
            if w not in held:  # training records: the clip share only
                for f, _y in recs:
                    x = v2.with_copies(f, sp.copies).get("input")
                    if x is None or not x.shape[0]:
                        continue
                    z = ((torch.from_numpy(sp.norm.transform("input", x)) - sp.norm.c_input) / sp.norm.s_input).numpy()
                    h = (np.abs(z) > sp.norm.clip).sum(0)
                    hit = h if hit is None else hit + h
                    rows_n += x.shape[0]
                continue
            with torch.no_grad():
                for i in range(0, len(recs), batch):
                    ch = recs[i:i + batch]
                    g, raw, _p, m = L.heads_batch(sp, [f for f, _ in ch])
                    gates[drv].append((torch.sigmoid(g).numpy(), np.stack([y["toggles"] for _, y in ch])))
                    if raw.shape[0]:
                        mask = np.concatenate([y["mask"] for _, y in ch]) > 0
                        mu = sp.level_over_m(raw).numpy()[mask]
                        yy = np.concatenate([y["level"] for _, y in ch])[mask]
                        ser = [f"{path.name}|{y.get('pid')}|{int(f['inputs'][k])}" for f, y in ch
                               for k in np.flatnonzero(np.asarray(y["mask"]) > 0)]
                        lev[f"{w}/{drv}"].append((mu, yy, m[mask], np.array(ser)))
        gate_rep = {}
        for drv, parts in gates.items():
            pr = np.concatenate([a for a, _ in parts])
            yt = np.concatenate([b for _, b in parts])
            gate_rep[drv] = {kind: {"positives": int((yt[:, k] > 0.5).sum()), "rows": int(len(yt)),
                                    "mean_p_positive": float(pr[yt[:, k] > 0.5, k].mean()) if (yt[:, k] > 0.5).any()
                                    else None,
                                    "share_p_ge_half_positive": float((pr[yt[:, k] > 0.5, k] >= 0.5).mean())
                                    if (yt[:, k] > 0.5).any() else None,
                                    "mean_p_negative": float(pr[yt[:, k] <= 0.5, k].mean()),
                                    "auc": _auc(pr[:, k], yt[:, k])}
                             for k, kind in enumerate(("restoration", "upgrade", "inventory_expansion"))}
        world_rep = {}
        for cell, parts in sorted(lev.items()):
            mu = np.concatenate([a for a, *_ in parts]).astype(np.float64)
            yy = np.concatenate([b for _, b, *_ in parts]).astype(np.float64)
            mm = np.concatenate([c for *_, c, _ in parts]).astype(np.float64)
            ser = np.concatenate([d for *_, d in parts])
            keys, inv = np.unique(ser, return_inverse=True)
            cnt = np.bincount(inv)
            sy, sm = np.bincount(inv, yy) / cnt, np.bincount(inv, mu) / cnt
            big = yy > 1.0
            world_rep[cell] = {"family": rbo.family_of(cell.split("/")[0]), "rows": int(len(yy)),
                               "series": int(len(keys)),
                               "series_mean_slope": float(np.polyfit(sy, sm, 1)[0]) if len(keys) > 2 and sy.std() > 0
                               else None,
                               "returned_above_one_m": float(mu[big].sum() / yy[big].sum()) if big.any() else None,
                               "mean_label_units": float((yy * mm).mean()), "mean_level_hat_units":
                                   float((mu * mm).mean())}
        clip_train = (hit / max(1, rows_n)).round(6).tolist() if hit is not None else []
        res["forms"][form] = {"gate_head": gate_rep, "level_by_world": world_rep,
                              "clip_share_train": {"rows": rows_n, "by_column": clip_train}}
    if play_rows:
        by: dict[str, Counter] = defaultdict(Counter)
        n: Counter = Counter()
        for r in play_rows:
            k = f"{r['world']}|{r['arm']}"
            n[k] += 1
            for c in json.loads(r["clip_cols"]):
                by[k][c] += 1
        res["clip_share_play"] = {k: {"rows": n[k], "by_column": {str(c): round(v / n[k], 6) for c, v in
                                                                   sorted(by[k].items())}} for k in sorted(n)}
    return res


def _probe_job(args: tuple[str, int, str, bool, str]) -> dict[str, Any]:
    from ..eval.events import store

    dataset, eid, models, labeller, out = args
    con = store.connect()
    con.execute("SET threads = 1; SET memory_limit = '400MB'")
    store.attach_views(con, dataset)
    t0 = time.perf_counter()
    r = probe_episode(con, int(eid), models, labeller)
    path = Path(out) / "probe" / f"level_probe_{eid}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for row in r["rows"]:
            fh.write(json.dumps(row) + "\n")
    return {"episode_id": str(eid), "world": r["world"], "arm": r["arm"], "seconds": round(time.perf_counter() - t0, 1),
            "fidelity": r["fidelity"], "feature_diff": r["feature_diff"], "replay_problems": r["replay_problems"],
            "rows": len(r["rows"]), "path": str(path)}


def write_probe_table(out: Path, source_commit: str) -> dict[str, Any]:
    """The probe rows as the sibling table `level_probe` (one Parquet file, keyed by the gate episodes' ids) with its
    manifest (each file's SHA-256, bytes, rows)."""
    import duckdb

    from ..eval.events import store

    dest = out / "level_probe_dataset" / "level_probe" / "seg_0000.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET threads = 1")
    src = str(out / "probe" / "level_probe_*.jsonl")
    con.execute(f"COPY (SELECT * FROM read_json_auto('{src}') ORDER BY episode_id, cycle, producer, input) TO "
                f"'{dest}' (FORMAT parquet, COMPRESSION zstd)")
    sha, size = store.file_sha256(con, dest)
    rows = con.execute(f"SELECT count(*) FROM read_parquet('{dest}')").fetchone()[0]
    man = {"format": "level-probe-manifest-v1", "dataset": "EXP-0169-level-probe", "keys": "EXP-0169-level episode ids",
           "source_commit": source_commit, "files": [{"path": "level_probe/seg_0000.parquet", "sha256": sha,
                                                      "bytes": size, "rows": int(rows)}]}
    (out / "level_probe_manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    return man


def run(dataset: str, models_dir: str, records_dir: str, plays_dir: str, out: Path, workers: int, source_commit: str,
        horizon: int | None = None, worlds: Sequence[str] | None = None) -> dict[str, Any]:
    """Ruling 67's reads on one machine: the two arms on the gate's four worlds (both forms), the probe with the
    labeller on the recorded gate episodes of `calm-007` and `calm-082`, the offline readings; datasets closed."""
    from concurrent.futures import ProcessPoolExecutor

    from ..eval import rb_teacher_read as tr
    from ..eval.events import rb_record as rr
    from ..eval.events import store

    out.mkdir(parents=True, exist_ok=True)
    jobs = L.gate_jobs(tr.combination(), horizon or L.HORIZON)
    if worlds:
        jobs = [j for j in jobs if any(j["world"].endswith(w) for w in worlds)]
    con = store.connect()
    store.attach_views(con, dataset)
    eps = [(e, w, a) for e, w, a in con.execute("SELECT episode_id, world, arm FROM episodes").fetchall()
           if a in ("s0A", "s0B") and (w.endswith("calm-007") or w.endswith("calm-082"))]
    arm_args = [(j, str(Path(models_dir) / f"s0{f}.pt"), a, str(out)) for a in ARMS for f in L.FORMS for j in jobs]
    probe_args = [(dataset, int(e), str(Path(models_dir) / f"{a}.pt"), True, str(out)) for e, w, a in eps]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fa = [ex.submit(play_arm, x) for x in arm_args]
        fp = [ex.submit(_probe_job, x) for x in probe_args] if horizon is None else []
        fo = ex.submit(offline_job, records_dir, models_dir, str(out)) if records_dir else None
        arms = [f.result() for f in fa]
        probes = [f.result() for f in fp]
        off = fo.result() if fo is not None else None
    with open(out / "arm_rows.jsonl", "w") as fh:
        for r in arms:
            fh.write(json.dumps(r, default=str) + "\n")
    segs = rr.Segments(out, ARMS_DATASET)
    segs.close([(int(r["es_episode_id"]), Path(r["es_work"])) for r in arms])
    segs.finish(source_commit)
    probe_man = write_probe_table(out, source_commit) if probes else None
    doc = {"format": FORMAT, "source_commit": source_commit, "seconds": round(time.perf_counter() - t0, 1),
           "arms": arm_reading(arms, plays_dir), "probe": probes, "probe_manifest": probe_man, "offline": off}
    (out / "reading.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    return doc


def _ep(world: str, arms: Sequence[Mapping[str, Any]]) -> int:
    return int(next(r["episode"] for r in arms if r["world"] == world))


def offline_job(records_dir: str, models_dir: str, out: str) -> dict[str, Any]:
    return offline(Path(records_dir), Path(models_dir))


def arm_reading(arms: Sequence[Mapping[str, Any]], plays_dir: str) -> dict[str, Any]:
    """Each arm's units per world against the base stack's gate rows (EXP-0169's `plays/base_gate.jsonl` and
    `base_v12.jsonl`, keyed by world and episode) and the director's line: every world at 0.97 of the base stack or
    more."""
    base: dict[str, float] = {}
    for name in ("base_v12.jsonl", "base_gate.jsonl"):
        p = Path(plays_dir) / name
        if p.exists():
            for line in p.read_text().splitlines():
                r = json.loads(line)
                base[f"{r['world']}|{int(r['episode'])}"] = float(r["units"])
    out: dict[str, Any] = {}
    for r in arms:
        k = r["probe_arm"] + ":" + r["form"]
        b = base.get(f"{r['world']}|{int(r['episode'])}")
        cell = out.setdefault(k, {"worlds": {}, "counts": Counter()})
        cell["worlds"][r["world"]] = {"units": r["units"], "base_units": b, "ratio": (r["units"] / b) if b else None,
                                      "dead": r["dead"], "bit_on": r["arm_counts"]["bit_on"],
                                      "placed": r["arm_counts"]["placed"]}
        cell["counts"].update(r["arm_counts"])
    gate: dict[str, float] = {}
    for form in L.FORMS:
        p = Path(plays_dir) / f"gate_s0{form}.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                r = json.loads(line)
                gate[f"s0{form}|{r['world']}|{int(r['episode'])}"] = float(r["units"])
    for k, cell in out.items():
        if k.startswith("own:"):
            cell["neutral"] = all(gate.get(f"{k.split(':')[1]}|{w}|{_ep(w, arms)}") == v["units"]
                                  for w, v in cell["worlds"].items())
    for cell in out.values():
        rs = [v["ratio"] for v in cell["worlds"].values()]
        cell["all_at_0_97"] = bool(rs) and all(x is not None and x >= L.GATE_LINE for x in rs)
        cell["counts"] = dict(cell["counts"])
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--records-dir", default="")
    ap.add_argument("--plays-dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--horizon", type=int, default=None, help="dry run: shorter plays, no probe")
    ap.add_argument("--worlds", default="", help="dry run: world suffixes")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    try:
        doc = run(a.dataset, a.models_dir, a.records_dir, a.plays_dir, out, a.workers, a.source_commit, a.horizon,
                  [w for w in a.worlds.split(",") if w] or None)
        code = 0 if all(not p["replay_problems"] and p["fidelity"]["command_equal"] == p["fidelity"]["decisions"]
                        for p in doc["probe"]) else 2
    except Exception:
        import traceback

        (out / "run.err").write_text(traceback.format_exc())
        code = 1
    (out / "run.exit").write_text(json.dumps({"exit_code": code, "time": time.time()}) + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
