"""The use-factor read (rebuild ruling 58; EXP-0167): the user's refinement of the receipts signal, both readings
(`domain/budget_used.py`: `asked` A, `need` B, `burnt` C), against plain `spend_receipts` on the training worlds, before V is
played under the final rule. On EXP-0165's frame (`rb_fund_signal_read.jobs`: T at 12, 83 world-episodes; R's four
members, the present teacher, the stage-B teacher; `headroom`; the same seeds and draw keys).

- **Plays:** every world-episode and stack under A, B and C (the world says `spend_receipts`; the env's system
  builders are swapped for the job to `budget_used.build_used_system`; every row records the class and signal its
  system ran under, read at reset). **References:** EXP-0165's `spend_receipts` and `spend_cutoff` rows, by hash.
  **Neutrality:** a pinned sample (the first world-episode of each family x regime cell and of T-hard, every stack)
  is replayed under plain `spend_receipts` and must equal its EXP-0165 row (units, death, r_end, held); every variant
  row's world, seeds and digests are its reference's (same jobs).
- **Reading, per stack and cell** (family x regime, T-hard, all T; R = the best member per world-episode under each
  signal), each variant against plain receipts: units paired per world, 3 SE -> `gains` / `level` / `loses`; deaths
  (a death under the variant where receipts survives is named); working capacity at the end, the full-order share and
  the worst fill as variant / receipts ratios.
- **Fund tables** (EXP-0165's, per stack and signal), led by the share of the fund never spent, total and by tier;
  for the named risk: restoration asks granted nothing, the restoration accept delay, the raw tier's working capacity
  at the end; **for every signal** the burnt share of the budget per producer and cycle (by tier) and the input units
  funded and not accepted (C's named risk); the receipts column of the new fields comes from the neutrality sample
  only, the cut-off column has none (EXP-0165's rows lack them).
- **Reported:** the stage-B teacher against the present teacher on T-hard under each signal; the use factor at the
  end by tier.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from . import rb_fund_signal_read as fsr

DRIVER = "tokenomics.eval.rb_used_signal_read"
FORMAT = "rb-used-signal-read-v1"
REPO = fsr.REPO
HORIZON = fsr.HORIZON
RECEIPTS = "spend_receipts"
CUTOFF = "spend_cutoff"
VARIANTS = ("asked", "need", "burnt")  # budget_used.USED_SIGNALS (kept literal: the pre-registration names them)
SIGNALS = (*VARIANTS, RECEIPTS)
FLOOR_SE = 3.0
EXP0165_ROWS = ("experiments/EXP-0165-rb-fund-signal/artifacts/read/rows.jsonl",
                "c8508a5caa2d97bb0b7d83ac0146a063d25b0b391004a807d7fa6c6d29c856b1")
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_used_signal_v1.json"
PREREG_SHA256 = "933c160fb3283cab02a775775d4ceebd8a4c04e026ce45812da476755ee15631"  # frozen for rebuild ruling 58 as amended (A, B, C; allowance 6; EXP-0167)
ALLOWANCE = 6.0  # ruling 58 as amended: the director, 6 vCPU-h from the reserve with A, B and C
SETUP_S = 145
STOP_FACTOR = 1.5
TYPES = {"ccx23": 4, "ccx33": 8}
NEUTRAL_FIELDS = fsr.NEUTRAL_FIELDS
TIERS = ("raw", "intermediate", "final")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _key(x: Mapping[str, Any]) -> str:
    return f"{x['world']}|{x['episode']}"


# --- jobs ---


def neutral_keys(templates: Sequence[Mapping[str, Any]]) -> list[str]:
    """The neutrality sample: the first world-episode (list order) of each family x regime cell and of T-hard."""
    hard, first = fsr.t_hard(), {}
    for j in templates:
        first.setdefault(f"{j['family']}/{j['regime']}", _key(j))
        if j["world"] in hard:
            first.setdefault("T-hard", _key(j))
    return sorted(set(first.values()))


def jobs(horizon: int = HORIZON, n12: int | None = None) -> list[dict]:
    """Per world-episode and stack: the job under A and under B; the neutrality sample under plain receipts."""
    templates = [j for j in fsr.jobs(horizon, n12, 0) if j["mechanism"] == RECEIPTS]
    sample = set(neutral_keys(templates))
    out = []
    for j in templates:
        base = {k: v for k, v in j.items() if k != "job_id"}
        for v in VARIANTS:
            out.append(base | {"signal": v, "job_id": f"{v}|{j['arm']}|{_key(j)}"})
        if _key(j) in sample:
            out.append(base | {"signal": RECEIPTS, "job_id": f"{RECEIPTS}|{j['arm']}|{_key(j)}"})
    return out


def class_of(job: Mapping[str, Any]) -> str:
    return fsr.class_of(job)


# --- the play ---


class UseProbe(fsr.FundProbe):
    """EXP-0165's fund probe plus, per cycle, the restoration asks and those granted nothing; the tokens each producer's
    own orders burn between one fund step and the next (C's accounting, `budget_used.burnt_by_buyer`), paired with that
    cycle's budget; and the funded input orders, for the units funded and never accepted."""

    def __init__(self) -> None:
        super().__init__()
        self.restoration = {"asks": 0, "unfunded": 0}
        self.burnt: list[dict[str, Any]] = []  # per cycle and producer: tier, budget, burnt
        self._held: list = []
        self._budget: dict[Any, int] = {}
        self._funded_inputs: dict[Any, Any] = {}
        self._roles: dict[Any, str] = {}

    def _close(self) -> None:
        from ..domain.budget_used import burnt_by_buyer

        if not self._budget:
            return
        got = burnt_by_buyer(self._held)
        for pid, b in self._budget.items():
            self.burnt.append({"role": self._roles.get(pid), "budget": int(b), "burnt": int(got.get(pid, 0))})
        self._budget, self._held = {}, []

    def attach_system(self, sysm: Any) -> None:
        from ..domain.budget_used import own_orders
        from ..domain.requests import InvestmentType
        from .fund_trace import producer_roles

        super().attach_system(sysm)
        self._roles = producer_roles(sysm)
        inner = sysm.start_ordering

        def start_ordering() -> Any:
            self._close()  # the previous cycle's burn, now that its production has run
            out = inner()
            for oid, tok in (sysm.last_budget_grants or {}).items():
                od = sysm.orders.get(oid)
                req = getattr(od, "investment_request", None) if od is not None else None
                if req is not None and req.type == InvestmentType.RESTORATION:
                    self.restoration["asks"] += 1
                    self.restoration["unfunded"] += tok == 0
                if od is not None and tok > 0 and od.kind() == "replenishment":
                    self._funded_inputs.setdefault(oid, od)
            self._budget = dict(sysm.producer_budgets())
            self._held = own_orders(sysm.orders)
            return out

        sysm.start_ordering = start_ordering

    def burn_cells(self) -> dict[str, Any]:
        """The burnt share of the budget (total, by tier) and the input units funded and never accepted (orders still
        open at the episode's end count as not accepted)."""
        self._close()
        tb = sum(r["budget"] for r in self.burnt)
        return {"budget": tb, "burnt": sum(r["burnt"] for r in self.burnt),
                "by_tier": {t: {"budget": sum(r["budget"] for r in self.burnt if r["role"] == t),
                                "burnt": sum(r["burnt"] for r in self.burnt if r["role"] == t)} for t in TIERS},
                "inputs_funded_units": sum(int(o.quantity) for o in self._funded_inputs.values()),
                "inputs_funded_not_accepted": sum(int(o.quantity) - int(o.accepted_qty)
                                                  for o in self._funded_inputs.values())}


def tiers_at_end(sysm: Any) -> dict[str, Any]:
    """Working capacity (current / max, summed) and the mean use factor at the end, per tier."""
    from .fund_trace import producer_roles

    roles = producer_roles(sysm)
    out: dict[str, Any] = {}
    for t in TIERS:
        ps = [p for pid, p in sysm.producing_agents.items() if roles.get(pid) == t]
        cur = sum(int(v) for p in ps for v in p.capacities.values())
        mx = sum(int(v) for p in ps for v in p.max_capacities.values())
        use = [float(sysm.use_factor(pid)) for pid in sysm.producing_agents if roles.get(pid) == t] \
            if hasattr(sysm, "use_factor") else []
        out[t] = {"cap_end": cur, "cap_max_end": mx, "use_end": fmean(use) if use else None}
    return out


def play(job: dict) -> dict[str, Any]:
    """`rb_teacher_grid.play` on an env under plain receipts or a use signal (the system builders swapped for the job,
    restored in a `finally`), the probe attached and the system's class checked at reset."""
    from ..domain import budget_used as bu
    from ..domain import market_system as ms
    from ..env import aec_env
    from ..train import rb_imitation as ri
    from . import rb_teacher_grid as gr
    from .gate_cli import pin_blas

    pin_blas()
    probe, box = UseProbe(), {}
    sig = job["signal"]

    def env_for(j: Mapping[str, Any]) -> Any:
        env = ri.make_env(fsr._Mech(ri._entry(j), RECEIPTS, j.get("bound"), j.get("slots")), j["episode"],
                          j["replicate"], j["horizon"])
        orig = env.reset

        def reset(*a: Any, **k: Any) -> Any:
            out = orig(*a, **k)
            sysm = env.system
            got = getattr(sysm, "used_signal", None) if isinstance(sysm, bu.UsedReceiptsSystem) else RECEIPTS
            if sysm.fund_mechanism != RECEIPTS or got != sig:
                raise RuntimeError(f"{job['job_id']}: the system runs {sysm.fund_mechanism} / {got}, the job wants {sig}")
            box["in_force"] = got
            probe.attach_system(sysm)
            return out

        env.reset = reset
        box["env"] = env
        return env

    saved = (gr._env_for, ms.build_market_system, aec_env.build_system)
    gr._env_for = env_for
    if sig in VARIANTS:
        ms.build_market_system = lambda config, consumers=None, **kw: bu.build_used_system(  # type: ignore[assignment]
            config, sig, consumers, market=True, **kw)
        aec_env.build_system = lambda config, consumers=None, **kw: bu.build_used_system(  # type: ignore[assignment]
            config, sig, consumers, **kw)
    try:
        row = gr.play(job)
    finally:
        gr._env_for, ms.build_market_system, aec_env.build_system = saved
    env = box["env"]
    st = env.episode_stats
    placed, full = st.get("consumer_orders_placed"), st.get("consumer_orders_full")
    fills = [float(v) for v in (st.get("consumer_fill_rate") or {}).values() if v is not None]
    return row | {"job_id": job["job_id"], "signal": sig, "signal_in_force": box.get("in_force"),
                  "mechanism": RECEIPTS, "stack": job["stack"], "t_hard": job["world"] in fsr.t_hard(),
                  "full_share": (full / placed) if placed else None, "worst_fill": min(fills) if fills else None,
                  "fund": probe.cells(int(job["horizon"])), "restoration": dict(probe.restoration),
                  "burn": probe.burn_cells(),
                  "tiers": tiers_at_end(env.system)}


# --- the reading ---


def references(root: Path = REPO) -> dict[tuple[str, str, str], Mapping[str, Any]]:
    """(signal, arm, world|episode) -> EXP-0165's row (both signals)."""
    out = {}
    for line in (root / EXP0165_ROWS[0]).read_text().splitlines():
        r = json.loads(line)
        if int(r["size"]) == 12:
            out[(r["mechanism"], r["arm"], _key(r))] = r
    return out


def against_receipts(rec: Mapping[str, Mapping[str, Any]], var: Mapping[str, Mapping[str, Any]],
                     keys: Sequence[str]) -> dict[str, Any]:
    """`rb_fund_signal_read.paired_signal` with the variant in the receipts place and receipts in the cut-off place:
    d = variant - receipts; its fields renamed to say so."""
    p = fsr.paired_signal(rec, var, keys)
    return {"world_episodes": p["world_episodes"], "d": p["d"], "se": p["se"], "label": p["label"],
            "deaths": {"variant": p["deaths"]["receipts"], "receipts": p["deaths"]["cutoff"],
                       "dead_under_variant_only": p["deaths"]["dead_under_receipts_only"]},
            "ratio_variant_over_receipts": p["ratio_receipts_over_cutoff"]}


def fund_table(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """EXP-0165's table, led by the share of the fund never spent (total and by tier), plus the named risk."""
    t = fsr.fund_table(rows)
    if not t:
        return {}
    unspent = {"total": round(sum(t["unspent_by_tier"].values()), 4), **t["unspent_by_tier"]}
    risk: dict[str, Any] = {}
    rest = [r["restoration"] for r in rows if "restoration" in r]
    if rest:
        risk["restoration_asks"] = sum(x["asks"] for x in rest)
        risk["restoration_asks_unfunded"] = sum(x["unfunded"] for x in rest)
    delays: dict[str, int] = {}
    for r in rows:
        for k, v in ((r.get("reported") or {}).get("restoration_accept_delay") or {}).items():
            if isinstance(v, (int, float)):
                delays[k] = delays.get(k, 0) + int(v)
    risk["restoration_accept_delay"] = delays
    burn = [r["burn"] for r in rows if "burn" in r]
    if burn:
        tb = sum(b["budget"] for b in burn) or 1
        risk["burnt_share"] = {"total": sum(b["burnt"] for b in burn) / tb,
                               **{t: (sum(b["by_tier"][t]["burnt"] for b in burn)
                                      / (sum(b["by_tier"][t]["budget"] for b in burn) or 1)) for t in TIERS}}
        risk["inputs_funded_units"] = sum(b["inputs_funded_units"] for b in burn)
        risk["inputs_funded_not_accepted"] = sum(b["inputs_funded_not_accepted"] for b in burn)
    raw = [r["tiers"]["raw"] for r in rows if "tiers" in r]
    if raw:
        risk["raw_cap_end_over_max"] = sum(x["cap_end"] for x in raw) / max(1, sum(x["cap_max_end"] for x in raw))
        risk["use_end_by_tier"] = {tr: (fmean(u) if (u := [r["tiers"][tr]["use_end"] for r in rows if "tiers" in r
                                                           and r["tiers"][tr]["use_end"] is not None]) else None)
                                   for tr in TIERS}
    return {"unspent_share": unspent, **{k: v for k, v in t.items() if k != "unspent_by_tier"}, "risk": risk,
            "world_episodes": len(rows)}


def reading(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], check_neutral: bool = True,
            root: Path = REPO) -> dict[str, Any]:
    planned = {j["job_id"]: j for j in plan}
    seen: dict[str, Mapping[str, Any]] = {}
    invalid: list[str] = []
    for r in rows:
        if r["job_id"] in planned:
            if r["job_id"] in seen:
                invalid.append(f"doubled row {r['job_id']}")
            seen[r["job_id"]] = r
    missing = sorted(set(planned) - set(seen))
    if missing:
        invalid.append(f"{len(missing)} planned jobs without a row, e.g. {missing[0]}")
    for r in seen.values():
        if r.get("signal_in_force") != r["signal"]:
            invalid.append(f"{r['job_id']}: ran under {r.get('signal_in_force')!r}")
    neutral: dict[str, Any] = {"checked": check_neutral, "rows": 0, "differences": []}
    refs: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    if check_neutral:
        if _sha(root / EXP0165_ROWS[0]) != EXP0165_ROWS[1]:
            invalid.append("EXP-0165's rows are not the pinned ones")
        refs = dict(references(root))
        for r in seen.values():
            if r["signal"] != RECEIPTS:
                continue
            e = refs.get((RECEIPTS, r["arm"], _key(r)))
            neutral["rows"] += 1
            diff = ["no recorded row"] if e is None else [f for f in NEUTRAL_FIELDS if r.get(f) != e.get(f)]
            if diff:
                neutral["differences"].append(f"{r['job_id']}: {diff}")
        invalid += neutral["differences"]
        for r in seen.values():
            if r["signal"] in VARIANTS and (RECEIPTS, r["arm"], _key(r)) not in refs:
                invalid.append(f"{r['job_id']}: no EXP-0165 receipts row")
    else:  # a dry run off horizon 100: the run's own receipts plays are the references
        refs = {(RECEIPTS, r["arm"], _key(r)): r for r in seen.values() if r["signal"] == RECEIPTS}
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid,
                           "neutrality": neutral}
    if invalid:
        return doc
    played = {_key(j) for j in plan}
    sig_rows: dict[str, list[Mapping[str, Any]]] = {
        v: [r for r in seen.values() if r["signal"] == v] for v in VARIANTS}
    sig_rows[RECEIPTS] = [r for (s, _a, k), r in refs.items() if s == RECEIPTS and k in played]
    sig_rows[CUTOFF] = [r for (s, _a, k), r in refs.items() if s == CUTOFF and k in played]

    def by_stack(rs: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Mapping[str, Any]]]:
        out: dict[str, dict[str, Mapping[str, Any]]] = {"present": {}, "stage_b": {}}
        mem: dict[str, list[Mapping[str, Any]]] = {}
        for r in rs:
            if r["stack"] == "member":
                mem.setdefault(_key(r), []).append(r)
            else:
                out[r["stack"]][_key(r)] = r
        out["R"] = {k: fsr._r_of(v) for k, v in mem.items()}
        return out

    stacks = {s: by_stack(rs) for s, rs in sig_rows.items()}
    hard = fsr.t_hard()
    cells: dict[str, Any] = {}
    for v in VARIANTS:
        cells[v] = {}
        for stack in ("R", "present", "stage_b"):
            rec, var = stacks[RECEIPTS][stack], stacks[v][stack]
            groups: dict[str, list[str]] = {}
            for k, r in var.items():
                groups.setdefault(f"{r['family']}/{r['regime']}", []).append(k)
                if r["world"] in hard:
                    groups.setdefault("T-hard", []).append(k)
            groups["all T"] = list(var)
            cells[v][stack] = {g: against_receipts(rec, var, sorted(ks)) for g, ks in sorted(groups.items())}
    fund: dict[str, Any] = {}
    for s, rs in sig_rows.items():
        for stack, pred in (("members", lambda r: r["stack"] == "member"), ("present", lambda r: r["stack"] == "present"),
                            ("stage_b", lambda r: r["stack"] == "stage_b")):
            sel = [r for r in rs if pred(r)]
            if sel:
                fund[f"{stack}/{s}"] = fund_table(sel)
        sample = [r for r in seen.values() if r["signal"] == RECEIPTS] if s == RECEIPTS else []
        for stack, pred in (("members", lambda r: r["stack"] == "member"), ("present", lambda r: r["stack"] == "present"),
                            ("stage_b", lambda r: r["stack"] == "stage_b")):
            sel = [r for r in sample if pred(r)]
            if sel:
                fund[f"{stack}/{s}/neutrality_sample"] = fund_table(sel)
                fund[f"{stack}/{s}/neutrality_sample"]["note"] = "the replayed sample (the new risk fields' receipts column)"
    b_vs_p = {}
    for s in (*VARIANTS, RECEIPTS, CUTOFF):
        b, p = stacks[s]["stage_b"], stacks[s]["present"]
        ks = sorted(k for k in b if k in p and b[k]["world"] in hard)
        d = [float(b[k]["units"]) - float(p[k]["units"]) for k in ks]
        b_vs_p[s] = {"world_episodes": len(d), "d": fmean(d) if d else None,
                     "se": stdev(d) / len(d) ** 0.5 if len(d) >= 2 else None, "ahead": sum(x > 0 for x in d)}
    return doc | {"cells": cells, "fund_tables": fund, "stage_b_vs_present_t_hard": b_vs_p,
                  "note": "each use signal against plain spend_receipts (EXP-0165's rows); diagnostic for the user's "
                          "choice of the fund signal (rebuild ruling 58)"}


# --- size, pre-registration, run ---


def prices(root: Path = REPO) -> dict[str, float]:
    """DIAGNOSTICS 61: each class at its largest recorded wall x 1.5, from EXP-0165's rows (83 world-episodes per class
    and signal at 12)."""
    acc: dict[str, list[float]] = {}
    for line in (root / EXP0165_ROWS[0]).read_text().splitlines():
        r = json.loads(line)
        if int(r["size"]) == 12 and r.get("seconds") is not None:
            acc.setdefault(f"12/{r['stack']}", []).append(float(r["seconds"]))
    return {k: round(STOP_FACTOR * max(v), 3) for k, v in sorted(acc.items())}


def job_prices(root: Path = REPO) -> dict[str, float]:
    """PRICING (a named deviation from DIAGNOSTICS 61): each job at its own EXP-0165 `spend_receipts` play's recorded
    wall x 1.5 (the same world-episode and stack; only the signal differs), keyed `arm|world|episode`."""
    out = {}
    for line in (root / EXP0165_ROWS[0]).read_text().splitlines():
        r = json.loads(line)
        if int(r["size"]) == 12 and r["mechanism"] == RECEIPTS and r.get("seconds") is not None:
            out[f"{r['arm']}|{_key(r)}"] = round(STOP_FACTOR * float(r["seconds"]), 3)
    return out


PRICING = ("a named deviation from DIAGNOSTICS 61, agreed by the superviser and the director: each job (A, B and C "
           "alike, and the receipts sample) at its own EXP-0165 spend_receipts twin's recorded wall x 1.5 (every job's "
           "exact twin was timed on the same world-episode and stack, so the class tail DIAGNOSTICS 61 guards against "
           "is not the risk; its class max x 1.5 would price 7.37 / guard 11.06 against a measured ~1.9 vCPU-h of CPU)")


def size_plan(js: Sequence[Mapping[str, Any]], type_: str = "ccx23", pr: Mapping[str, float] | None = None
              ) -> dict[str, Any]:
    """`pr` = per-job prices (`job_prices`) by `arm|world|episode`."""
    pr = dict(pr if pr is not None else job_prices())
    missing = sorted({f"{j['arm']}|{_key(j)}" for j in js} - set(pr))
    if missing:
        return {"run": False, "reason": f"no price for {missing[:3]}"}
    w = TYPES[type_]
    cost = [pr[f"{j['arm']}|{_key(j)}"] for j in js]
    cpu = sum(cost)
    longest = max(cost)
    work = max(cpu / w, longest)
    est = (work + SETUP_S) * w / 3600
    ok = STOP_FACTOR * est <= ALLOWANCE
    return {"run": ok, "reason": None if ok else f"1.5 x estimate {STOP_FACTOR * est:.2f} > allowance {ALLOWANCE}",
            "type": type_, "workers": w, "pricing": PRICING, "jobs": len(js), "cpu_s": round(cpu),
            "estimate_vcpu_h": round(est, 3), "guard_vcpu_h": round(STOP_FACTOR * est, 2),
            "stop_s": int(STOP_FACTOR * work), "allowance": ALLOWANCE}


def code_fingerprints() -> dict[str, str]:
    from ..domain import budget_first, budget_used

    def src(fns: Sequence[Any]) -> str:
        return hashlib.sha256("".join(inspect.getsource(f) for f in fns).encode()).hexdigest()

    return {"budget_first": _sha(Path(budget_first.__file__)), "budget_used": _sha(Path(budget_used.__file__)),
            "fund_signal_read": _sha(Path(fsr.__file__)),
            "this": src([neutral_keys, jobs, class_of, UseProbe, tiers_at_end, play, references, against_receipts,
                         fund_table, reading, prices, job_prices, size_plan, _pool])}


def document(root: Path = REPO) -> dict[str, Any]:
    from ..domain.budget_first import RECEIPTS_ALPHA, RECEIPTS_FLOOR

    templates = [j for j in fsr.jobs(HORIZON, None, 0) if j["mechanism"] == RECEIPTS]
    return {"format": "rb-prereg-used-signal-v1", "driver": DRIVER, "ruling": "rebuild ruling 58 (the user, 2026-12-08)",
            "signals": {"asked": "used_t = 1 with any ask in t, else 0", "need": "used_t = min(1, summed funding "
                        "targets of the asks in t / budget), an untargeted ask weighed as spread_budget weighs it; 0 "
                        "with no ask", "use_factor": "u <- 0.5 u + 0.5 used_t from 1, unchanged where the budget is 0",
                        "share": "0.10 / N + 0.90 r u / sum r u, the equal split while the sum is 0",
                        "burnt": "used_t = min(1, tokens of the producer's own orders burnt in t / its budget in t); 0 "
                                 "with nothing burnt",
                        "burnt_accounting": "a token counts in the cycle it is burnt (its sub-order clears an auction, "
                                            "Order.sub_accepted), whatever cycle granted it: an order funded in t whose "
                                            "bid clears in t + 1 counts in t + 1 against t + 1's budget (hence the cap "
                                            "at 1); measured on the orders held at each fund step, from that step to "
                                            "the next (burning happens only in production, between them)",
                        "floor": str(RECEIPTS_FLOOR), "average": str(RECEIPTS_ALPHA),
                        "source": "domain/budget_used.py beside domain/budget_first.py; no new constant"},
            "frame": "EXP-0165's (rb_fund_signal_read.jobs at 12)", "worlds_12": [e.id for e in fsr.worlds_12()],
            "t_hard": sorted(fsr.t_hard()),
            "stacks": {"members": list(fsr.MEMBERS_12), "present": fsr.PRESENT, "stage_b": fsr.STAGE_B},
            "references": {"exp0165_rows": {"path": EXP0165_ROWS[0], "sha256": EXP0165_ROWS[1]},
                           "rb_prereg_fund_signal_v1": fsr.PREREG_SHA256},
            "neutrality": {"sample": neutral_keys(templates), "fields": list(NEUTRAL_FIELDS),
                           "rule": "every stack replayed under plain spend_receipts on the sample equals its EXP-0165 "
                                   "row"},
            "reading": {"floor_se": FLOOR_SE, "paired": "per world (its episode), variant - receipts in units",
                        "labels": "gains / level / loses; undefined below 2 worlds",
                        "beside": "deaths (named), working capacity at the end, full-order share, worst fill as "
                                  "variant / receipts", "R": "the best member per world-episode under each signal",
                        "cells": "family x regime, T-hard, all T"},
            "fund_tables": "EXP-0165's, led by the share of the fund never spent (total, by tier); risk: restoration "
                           "asks granted nothing, the restoration accept delay, the raw tier's working capacity at the "
                           "end, the use factor at the end by tier",
            "reported": "stage B against the present teacher on T-hard under each signal",
            "prediction_not_a_clause": "C may carry a risk A and B do not (the director, ruling 58 as amended): a "
                                       "producer whose funded bids are displaced on price burns nothing, is cut, and "
                                       "bids lower still (DIAGNOSTICS 64's loop in another form). Read in the "
                                       "starvation counts: input units granted nothing, world-episodes with "
                                       "intermediates under 5% of the fund, and for C input units funded and not "
                                       "accepted",
            "burnt_share": "recorded for every signal played (A, B, C and the receipts neutrality sample) per producer "
                           "and cycle; EXP-0165's receipts and cut-off rows lack it: the receipts column comes from the "
                           "30-job neutrality sample, the cut-off column has none",
            "allowance_vcpu_h": ALLOWANCE, "allowance_note": "ruling 58 as amended: the director's 6 vCPU-h from the reserve with all three "
            "variants; runs when the guard (1.5 x the estimate) <= 6",
            "size_rule": "runs when 1.5 x the estimate <= the allowance; " + PRICING,
            "class_prices_diagnostics_61": prices(root), "horizon": HORIZON, "x86": True, "code_fingerprints": code_fingerprints()}


def prereg_problems(root: Path = REPO) -> list[str]:
    if not PREREG_SHA256:
        return [f"{PREREG.name} is not pinned"]
    raw = PREREG.read_bytes()
    out = [] if hashlib.sha256(raw).hexdigest() == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc, want = json.loads(raw), document(root)
    return out + [f"{PREREG.name}: {k} differs from the code" for k in sorted(set(doc) | set(want))
                  if doc.get(k) != want.get(k)]


def freeze() -> str:
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def _pool(js: Sequence[dict], workers: int, rows_path: Path) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    done = {r["job_id"] for r in fsr._read(rows_path)}
    todo = [j for j in js if j["job_id"] not in done]
    with rows_path.open("a") as fh:
        if workers <= 1:
            for j in todo:
                fh.write(json.dumps(play(j), sort_keys=True, default=str) + "\n")
                fh.flush()
            return
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            for f in as_completed([ex.submit(play, j) for j in todo]):
                fh.write(json.dumps(f.result(), sort_keys=True, default=str) + "\n")
                fh.flush()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds-12", type=int)
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--type", default="ccx23", choices=tuple(TYPES))
    ap.add_argument("--sizes")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    out = Path(a.out_dir) if a.out_dir else None

    def exit_(code: int, err: str = "") -> int:
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            tmp = out / f"{a.mode}.exit.tmp"
            tmp.write_text(json.dumps({"format": FORMAT + "-exit", "exit_code": code, "error": err,
                                       "host": platform.node(),
                                       "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
            tmp.replace(out / f"{a.mode}.exit")
        return code

    try:
        if out is None:
            raise ValueError("--out-dir is required")
        out.mkdir(parents=True, exist_ok=True)
        stale = out / f"{a.mode}.exit"
        if stale.exists():
            stale.unlink()
        if a.mode == "recompute":
            rj = json.loads((out / "run.json").read_text())
            old = json.loads((out / "reading.json").read_text())
            new = reading(fsr._read(out / "rows.jsonl"), rj["plan"], rj["pins"]["horizon"] == HORIZON) | (
                {"note_dry": old["note_dry"]} if "note_dry" in old else {})
            same = json.dumps(new, sort_keys=True, default=str) == json.dumps(old, sort_keys=True, default=str)
            print("MATCH" if same else "MISMATCH")
            return exit_(0 if same else 2)
        if not a.dry_run:
            problems = prereg_problems() + fsr.prereg_problems()
            if a.worlds_12 is not None or a.horizon != HORIZON:
                problems.append("a filter needs --dry-run")
            if a.mode == "run" and (not a.source_commit or len(a.source_commit) != 40):
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append("a real run needs an x86 host")
            if problems:
                raise ValueError("; ".join(problems))
        js = jobs(a.horizon, a.worlds_12)
        if a.dry_run and a.horizon != HORIZON:  # off horizon 100 every job also plays under plain receipts
            have = {j["job_id"] for j in js}
            for j in list(js):
                if j["signal"] in VARIANTS:
                    rid = f"{RECEIPTS}|{j['arm']}|{_key(j)}"
                    if rid not in have:
                        have.add(rid)
                        js.append(j | {"signal": RECEIPTS, "job_id": rid})
        if a.mode == "size":
            plan = size_plan(js, a.type) | {"prereg_sha256": PREREG_SHA256, "dry_run": a.dry_run}
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps({k: v for k, v in plan.items() if k != "prices"}))
            return exit_(0 if plan["run"] else 3)
        workers = a.workers
        pins = {"prereg_sha256": PREREG_SHA256, "source_commit": a.source_commit, "dry_run": a.dry_run,
                "horizon": a.horizon, "filters": {"worlds_12": a.worlds_12}, "host_arch": platform.machine()}
        if not a.dry_run:
            if not a.sizes:
                raise ValueError("a real run needs --sizes")
            sz = json.loads(Path(a.sizes).read_text())
            again = size_plan(js, sz["type"]) | {"prereg_sha256": PREREG_SHA256, "dry_run": False}
            if sz != again or not sz["run"]:
                raise ValueError(f"{a.sizes}: not this pre-registration's size, or run: false")
            workers = int(sz["workers"])
            pins |= {"sizes_sha256": _sha(Path(a.sizes))}
        plan = [{k: j[k] for k in ("job_id", "arm", "stack", "signal", "size", "world", "episode", "family",
                                   "regime")} for j in js]
        rjp = out / "run.json"
        if rjp.exists() and json.loads(rjp.read_text())["pins"] != pins:
            raise ValueError(f"{out} holds a run with other pins; refusing to resume")
        rjp.write_text(json.dumps({"format": FORMAT, "pins": pins, "plan": plan}, indent=1, sort_keys=True) + "\n")
        _pool(js, workers, out / "rows.jsonl")
        rd = reading(fsr._read(out / "rows.jsonl"), plan, a.horizon == HORIZON) | (
            {"note_dry": "dry run: not a reading"} if a.dry_run else {})
        (out / "reading.json").write_text(json.dumps(rd, indent=1, sort_keys=True, default=str) + "\n")
        print(json.dumps({"status": rd["status"], "invalid": rd["invalid"][:5]}))
        return exit_(0 if rd["status"] == "valid" else 2)
    except ValueError as exc:
        print(f"[rb_used_signal_read] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
