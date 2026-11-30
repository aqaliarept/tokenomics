"""The prototype slice (add-event-store task 0.2): play a few episodes of a hand-written stack with the event record
off and on, write the on-run to JSON lines, convert to Parquet with DuckDB, replay each episode from the Parquet
decisions, and run `analyses/fund_accounting.sql` against `eval/fund_trace.FundObserver`. Local files only.

    cd tokenomics && PYTHONPATH=. ../.venv/bin/python -m tokenomics.eval.events.slice --out /var/tmp/event-proto
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...domain import events as ev
from ...env import TokenomicsAECEnv
from ..baselines import PRODUCING_BASELINES
from ..fund_rule_trace import RuleFundObserver
from ..rotation_routers import ordering_round_robin
from ..runner import run_episode
from . import record, replay, store

FUND_SQL = Path(__file__).with_name("analyses") / "fund_accounting.sql"
PARITY_FIELDS = ("budget", "asked", "granted", "stage2", "extra", "unmet", "unspent")
RULE_FIELDS = ("budget", "asked", "granted", "stage2", "extra")  # the cells a fund rule leaves valid


@dataclass(frozen=True)
class Case:
    world_seed: int
    regime: str  # calm / shocked
    seed: int
    turns: bool
    ttl: int | None = None
    fund_rule: str | None = None

    @property
    def name(self) -> str:
        ttl = "" if self.ttl is None else f"-ttl{self.ttl}"
        rule = "" if self.fund_rule is None else f"-{self.fund_rule}"
        return f"w{self.world_seed}-{self.regime}-s{self.seed}{ttl}{rule}-{'turns' if self.turns else 'auction'}"


DEFAULT_CASES = tuple(Case(w, r, 1, t) for t in (False, True) for w, r in ((3, "calm"), (4, "shocked")))


def _best_of(n: int, fn: Any) -> tuple[Any, float]:
    """The last result and the fastest wall time of n identical runs (timing noise on a shared VM)."""
    best, out = float("inf"), None
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


def fund_parity(con: Any, observed: dict[int, dict[str, Any]], rules: dict[int, str | None] | None = None
                ) -> dict[str, Any]:
    """SQL cells against the observers' sums; every (episode, role, field) must be equal. `observed[eid]` is a
    `RuleFundObserver`'s base sums plus its rule sums (`fr`); budget, asked, granted, stage2 and extra are compared on
    every episode, unmet and unspent (the base cells a fund rule supersedes) only on today's rule."""
    rows = con.execute(FUND_SQL.read_text()).fetchall()
    sql = {(int(e), role): dict(zip(PARITY_FIELDS, vals)) for e, role, *vals in rows}
    cells, mismatches = 0, []
    for eid, sums in observed.items():
        today = (rules or {}).get(eid) in (None, "cutoff")
        fields = PARITY_FIELDS if today else RULE_FIELDS
        for role, vals in (("ALL", sums["global"]), *sums["by_role"].items()):
            got = sql.get((eid, role), {f: 0 for f in PARITY_FIELDS})
            for f in fields:
                cells += 1
                if float(got[f]) != float(vals[f]):
                    mismatches.append({"episode": eid, "role": role, "field": f, "sql": float(got[f]),
                                       "observer": float(vals[f])})
    return {"cells": cells, "mismatches": mismatches, "equal": not mismatches}


def observed_sums(obs: RuleFundObserver) -> dict[str, Any]:
    """The observer's cells as one dict per scope: the base recorder's budget / asked / granted / unmet / unspent, with
    the rule recorder's own values over them (it supersedes the base cells under a fund rule) and its stage2 / extra."""
    base, rule = obs.sums(), obs.rule_sums()
    keys = ("budget", "asked", "granted", "stage2", "extra")
    return {"global": {**base["global"], **{k: rule["global"][k] for k in keys}},
            "by_role": {r: {**base["by_role"][r], **{k: rule["by_role"][r][k] for k in keys}}
                        for r in base["by_role"]}}


def run_slice(out: Path, cases: tuple[Case, ...] = DEFAULT_CASES, horizon: int = 100, repeats: int = 3,
              log: Any = print, dataset: str = "slice") -> dict[str, Any]:
    out = Path(out)
    seg, pq = out / "segment", out / "parquet"
    writer = store.SegmentWriter(seg)
    report: dict[str, Any] = {"dataset": dataset, "horizon": horizon, "episodes": [], "engine": store.ENGINE_VERSION,
                              "host_arch": record.host_arch()}
    configs: dict[int, Any] = {}
    observed: dict[int, dict[str, Any]] = {}
    rules: dict[int, str | None] = {}
    eids = [record.episode_id(dataset, c.name) for c in cases]
    assert len(set(eids)) == len(eids), "two cases share a job key"
    for eid, case in zip(eids, cases):
        cfg = record.world_config(case.world_seed, regime=case.regime, ttl=case.ttl, fund_rule=case.fund_rule)
        configs[eid] = cfg
        off, t_off = _best_of(repeats, lambda: record.play(cfg, case.seed, horizon=horizon, record=False,
                                                            producer_turns=case.turns))
        on, t_on = _best_of(repeats, lambda: record.play(cfg, case.seed, horizon=horizon, record=True,
                                                          producer_turns=case.turns))
        identical = record.stats_json(off.stats) == record.stats_json(on.stats)
        meta = dict(arm=record.ARM_TURNS if case.turns else record.ARM_AUCTION, world=f"sparse_wide-12-{case.regime}",
                    world_seed=case.world_seed, seed=case.seed, horizon=horizon, producer_turns=case.turns,
                    job_key=case.name, dataset=dataset)
        record.write_episode(writer, eid, record.episode_tables(cfg, on, **meta))
        # the fund observer's cells on a recording run (observer and record coexist; the run is deterministic)
        obs = RuleFundObserver(case.fund_rule)
        env = TokenomicsAECEnv(config=cfg, horizon=horizon, producer_turns=case.turns)
        env.record_events = True
        obs.attach(env)
        watched_stats = run_episode(env, PRODUCING_BASELINES["entity_planner"], ordering_round_robin, seed=case.seed)
        observed[eid] = observed_sums(obs)
        rules[eid] = case.fund_rule
        report["episodes"].append({
            "episode_id": eid, "case": case.name, "cycles": on.stats["cycles"], "dead": bool(on.stats["dead"]),
            "seconds_off": t_off, "seconds_on": t_on, "overhead": t_on / t_off - 1.0,
            "row_identical_on_vs_off": identical,
            "row_identical_observed_vs_off": record.stats_json(watched_stats) == record.stats_json(off.stats),
            "events": sum(len(c) for c in on.env.event_log),
            "fund_observer_problems": obs.problems, "fund_identity_misses": obs.identity,
        })
        log(f"{case.name}: off {t_off:.3f}s on {t_on:.3f}s identical={identical}")
    writer.close()
    t0 = time.perf_counter()
    con = store.connect()
    stats = store.convert(seg, pq, con)
    report["convert_seconds"] = time.perf_counter() - t0
    n = len(cases)
    jl = writer.bytes()
    report["tables"] = {t: {"rows": s["rows"], "parquet_bytes": s["bytes"], "jsonl_gz_bytes": jl.get(t, 0),
                            "parquet_bytes_per_episode": s["bytes"] / n, "jsonl_gz_bytes_per_episode": jl.get(t, 0) / n}
                        for t, s in stats.items()}
    report["totals"] = {"parquet_bytes_per_episode": sum(s["bytes"] for s in stats.values()) / n,
                        "jsonl_gz_bytes_per_episode": sum(jl.values()) / n}
    store.attach_views(con, pq)
    t0 = time.perf_counter()
    report["fund_parity"] = fund_parity(con, observed, rules)
    report["fund_sql_seconds"] = time.perf_counter() - t0
    report["replay"] = []
    for eid, case in zip(eids, cases):
        tables = replay.load_tables(con, eid)
        t0 = time.perf_counter()
        replayed, row = replay.replay_episode(tables)
        secs = time.perf_counter() - t0
        recorded = {t: store.read_table(con, t, eid) for t in ev.TABLES}
        problems = replay.compare_rows(recorded, replayed)
        row_diff = replay.compare_episode_row(tables["episodes"][0]["row"], row)
        report["replay"].append({"episode_id": eid, "case": case.name, "exact": not problems and not row_diff,
                                 "table_problems": problems, "row_differences": row_diff, "seconds": secs})
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    rep = run_slice(args.out, horizon=args.horizon, repeats=args.repeats)
    (args.out / "report.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    print(json.dumps({k: rep[k] for k in ("fund_parity", "totals", "convert_seconds")}, indent=1)[:2000])
    for r in rep["replay"]:
        print(r["case"], "replay exact" if r["exact"] else f"replay DIFFERS {r['table_problems']} {r['row_differences']}")


if __name__ == "__main__":
    main()
