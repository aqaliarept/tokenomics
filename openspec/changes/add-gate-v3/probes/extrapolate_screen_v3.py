"""Extrapolate the v3 pilot (task 6.1) and the v3 screen's two waves (task 7.1) from measured
timings under the registry's fund rule (add-gate-v3 R1 / R4, task 14.2).

Builds the real job lists with the driver's own functions (`gate_cli.build_jobs` over the Drafts
registry v3's development gate worlds, roster-only, no reserves), prices each job from the timing
file of the registry's rule, and simulates the spawn pool: jobs go to N workers in submission
order (`build_jobs` order: world, episode, member; `gate_cli._execute` submits them so), each idle
worker taking the next job. Run from `/srv/research/tokenomics/tokenomics`:

    ../.venv/bin/python ../openspec/changes/add-gate-v3/probes/extrapolate_screen_v3.py \\
        [--timings probes/timing_screen_v3_spend_cutoff.jsonl] > out.json

Price model (14.2): every development gate world is timed by `timing_screen_v3.py --worlds gate
--members classes` on the worker type that runs the pilot and the screen, under the screen's own
load (one job per vCPU), so a timing is a worker-second and no machine factor applies. A job is
priced at its own world's measurement of the member's class (`class_members`), the first
registered episode standing for every episode of the world (`upper`: every member of the world
at its slowest measured class). A timing line of another rule, or a world or class without a
measurement, is refused, never priced from a neighbour.

The 5.2 version of this script (today's rule, local timings x 0.646, cell maxima, v2 worlds from
EXP-0047's mix) is at commit a4d8f09f; its outputs `extrapolate_screen_v3{,.central}.json` stay
as the 5.2 record and are superseded.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRAFTS = HERE.parent / "drafts"
TIMINGS = HERE / "timing_screen_v3.jsonl"  # 5.2's lines, today's rule

WORKER_START = 3.5  # s per worker per pool (m4 sizing.md §EXP-0057, local; a bound on a worker)
PARENT = 60.0  # s of parent work per run (pins, registry replay, outputs)
SHAPES = {"ccx53": 32, "ccx43": 16, "ccx33": 8}  # Hetzner dedicated x86, workers = vCPU
SETUP_MIN = 4.0  # worker life outside the driver: create, install, staging, pull, delete
STOP_FACTOR = 1.5  # stop = 1.5 x estimate, counted from job start (sizing.md revision)
PLANNERS = ("entity_planner", "entity_planner_buyahead_k4", "entity_planner_buyahead_k5_rf5",
            "entity_planner_buyahead_k5_rf5_ex")  # + k5_rf5x (add-gate-v3 R10 ruling 1)
WHOLE = {"round_robin", "random_whole", "makeable_weighted_whole"}
V2_42_EPISODES = (1, 3)  # 14.3, the director's variant: every 42-producer v2 world at its first n episodes


def load_timings(path: Path, rule: str | None, partial: str | None = None) -> dict[tuple[str, str], float]:
    """(world, member) -> seconds at horizon 100, from lines of `rule` and `partial` only (fund mechanism and
    partial-delivery rule; a line without the key reads as None: 5.2's lines are today's rules, 14.2's are
    all-or-nothing). A file holding any line of another rule pair is refused whole: an estimate never mixes in
    another rule's seconds. Failed and tagged lines are skipped; the first measurement of a (world, member)
    counts."""
    out: dict[tuple[str, str], float] = {}
    for n, line in enumerate(path.read_text().splitlines(), 1):
        d = json.loads(line)
        got = d.get("fund_mechanism")
        if got != rule:
            raise ValueError(f"{path}:{n}: a line under fund mechanism {got!r}; this estimate is "
                             f"for {rule!r} and refuses mixed-rule input")
        if d.get("partial_delivery") != partial:
            raise ValueError(f"{path}:{n}: a line under partial delivery {d.get('partial_delivery')!r}; this "
                             f"estimate is for {partial!r} and refuses mixed-rule input")
        if d["horizon"] == 100 and not d["tag"] and d["failure"] is None:
            out.setdefault((d["world"], d["member"]), d["seconds"])
    return out


def class_members(producing: str, ordering: str) -> tuple[str, ...]:
    """The timed members a roster member is priced at (the max over them): the three planning
    producers by router class (whole: round_robin / makeable_weighted_whole; splitting:
    proportional / makeable_split), noop at even_split, random at random, every other producer at
    proportional (`timing_screen_v3.CLASS_MEMBERS`)."""
    if producing in PLANNERS:
        routers = (("round_robin", "makeable_weighted_whole") if ordering in WHOLE
                   else ("proportional", "makeable_split"))
        return tuple(f"{producing}/{o}" for o in routers)
    if producing == "noop":
        return ("noop/even_split",)
    if producing == "random":
        return ("random/random",)
    return (f"{producing}/proportional",)


def price(world: str, producing: str, ordering: str, t: Mapping[tuple[str, str], float],
          model: str) -> float:
    """Worker-seconds of one job on `world`."""
    measured = {m: s for (w, m), s in t.items() if w == world}
    if not measured:
        raise ValueError(f"no timings for world {world}")
    if model == "upper":
        return max(measured.values())
    want = class_members(producing, ordering)
    missing = [m for m in want if m not in measured]
    if missing:
        raise ValueError(f"{world}: no timing for class member(s) {missing}")
    return max(measured[m] for m in want)


def simulate(costs: list[float], workers: int) -> tuple[float, float]:
    """(pool wall s, longest job s) for costs in submission order."""
    free = [WORKER_START] * workers
    for c in costs:
        i = min(range(workers), key=free.__getitem__)
        free[i] += c
    return max(free), max(costs)


def wave_costs(segments: Iterable, t: Mapping, model: str, shocked_region_episodes: int | None,
               v2_42_episodes: int | None = None) -> tuple[list[float], dict[str, float]]:
    """Worker-s of every job of one wave (its segments submitted to one pool, in order)."""
    from tokenomics.eval.gate_cli import build_jobs
    from tokenomics.eval.registry import REGION_FAMILIES

    costs: list[float] = []
    by_family: dict[str, float] = defaultdict(float)
    for worlds, roster in segments:
        mem = {m.id: m for m in roster.members}
        for e in worlds:
            eps = (shocked_region_episodes if e.family in REGION_FAMILIES
                   and e.regime == "shocked" else None)
            if v2_42_episodes is not None and e.family == "sparse_wide" and e.size == 42:
                eps = v2_42_episodes  # the director's variant (14.3): 42-producer v2 worlds at fewer episodes
            for j in build_jobs([e], roster, None, episodes_per_world=eps):
                m = mem[j["subject"]]
                c = price(e.id, m.producing, m.ordering, t, model)
                costs.append(c)
                by_family[e.family] += c
    return costs, dict(by_family)


def size_run(waves: list, t: Mapping, model: str, red1: int | None, v2_42: int | None = None) -> dict:
    per_wave = [wave_costs(segments, t, model, red1, v2_42) for segments in waves]
    out: dict = {"compute_vcpu_h": sum(sum(c) for c, _ in per_wave) / 3600,
                 "jobs": sum(len(c) for c, _ in per_wave),
                 "by_family_vcpu_h": {}, "shapes": {}}
    for _, bf in per_wave:
        for f, v in bf.items():
            out["by_family_vcpu_h"][f] = out["by_family_vcpu_h"].get(f, 0.0) + v / 3600
    for shape, n in SHAPES.items():
        walls, longest = [], 0.0
        for costs, _ in per_wave:
            w, lj = simulate(costs, n)
            walls.append(w)
            longest = max(longest, lj)
        wall = sum(walls) + PARENT
        estimate = n * wall / 3600  # from job start
        out["shapes"][shape] = {
            "vcpu": n, "driver_wall_min": wall / 60, "wave_walls_min": [w / 60 for w in walls],
            "longest_job_s": longest,
            "busy": sum(sum(c) for c, _ in per_wave) / (n * sum(walls)),
            "estimate_vcpu_h": estimate, "stop_vcpu_h": STOP_FACTOR * estimate,
            "stop_wall_min": STOP_FACTOR * wall / 60,
            "billed_with_setup_vcpu_h": n * (wall + 60 * SETUP_MIN) / 3600,
        }
    return out


def by_size(args: argparse.Namespace) -> int:
    """R9 ruling 17: the screen in two waves by size on a registry with guard worlds. Wave 1 = the whole draft roster
    on every 12-producer development world (gate and guard); wave 2 = W2 on every 42-producer one, every episode,
    reserves not counted. W2 is modelled as D3 did plus both k5_rf5 and (R10 ruling 4) both k5_rf5x selection members when the draft has
    them (`roster.WAVE2_ALWAYS_R10`, as `gate_cli.plan_v3`):
    base = (i) every entity_planner member + both k5_rf5 members + the two modelled wave-1 winners; k5all = (ii) base +
    every k5_rf5 member (the director's 15.4 variant); upper = every planning producer x every router + the same. Gate worlds are priced from `--timings` (a class probe of the registry's gate
    worlds), guard worlds from `--guard-timings` (sparse_wide lines only)."""
    from tokenomics.eval.registry import DEVELOPMENT, SPARSE_WIDE, load_registry
    from tokenomics.eval.roster import (WAVE2_ALWAYS_R10, Roster, RosterMember, contract_for, is_stochastic,
                                        load_roster)

    reg = load_registry(args.registry)
    rule, partial = reg.fund_mechanism, reg.partial_delivery
    t = dict(load_timings(Path(args.timings), rule, partial))
    guard = load_timings(Path(args.guard_timings), rule, partial)
    t.update({k: v for k, v in guard.items() if k[0].split("-")[1] == SPARSE_WIDE})
    played = list(reg.played_worlds(DEVELOPMENT))
    small = min(e.size for e in played)
    draft = load_roster(DRAFTS / "roster_v3_draft.json")
    always = tuple(m for m in WAVE2_ALWAYS_R10 if m in set(draft.member_ids))  # R10 ruling 4, as gate_cli.plan_v3
    extra = tuple(RosterMember(p, o, contract_for(p, o), is_stochastic(p, o))
                  for p, o in (("stock_aware", "round_robin"), ("stock_aware", "random")))
    w2 = {"base": Roster(name="w2-base", replicates=draft.replicates, members=tuple(
              m for m in draft.members if m.producing == "entity_planner" or m.id in always) + extra),
          # the director's variant (ii), 15.4: every k5_rf5 member (all 11 orderers) always in, on top of (i)
          "k5all": Roster(name="w2-k5all", replicates=draft.replicates, members=tuple(
              m for m in draft.members if m.producing in ("entity_planner", "entity_planner_buyahead_k5_rf5")
              or m.id in always) + extra),
          "upper": Roster(name="w2-upper", replicates=draft.replicates, members=tuple(
              m for m in draft.members if m.producing in PLANNERS) + extra)}
    if args.wave2_extra:  # R9 ruling 18: W2 = (i) + the pinned list; the modelled winners stay
        listed = set(json.loads(Path(args.wave2_extra).read_text())["members"])
        w2["extra"] = Roster(name="w2-extra", replicates=draft.replicates, members=tuple(
            m for m in draft.members if m.producing == "entity_planner" or m.id in always
            or m.id in listed) + tuple(x for x in extra if x.id not in listed))
    if args.wave2_extra:  # R10 ruling 9: W2 = wave-1 winners (modelled as above) + every k5_rf5x member + both k5_rf5
        # selection members + the pinned list (line 0.99); entity_planner members only through those
        listed = set(json.loads(Path(args.wave2_extra).read_text())["members"])
        w2["r9"] = Roster(name="w2-r9", replicates=draft.replicates, members=tuple(
            m for m in draft.members if m.producing == "entity_planner_buyahead_k5_rf5_ex"
            or m.id in always[:2] or m.id in listed) + tuple(x for x in extra if x.id not in listed))
    wave1 = [e for e in played if e.size == small]
    wave2 = [e for e in played if e.size != small]
    out: dict = {"plan": "by-size (R9 ruling 17)", "registry": reg.version, "rule": rule, "partial_delivery": partial,
                 "timings": args.timings, "guard_timings": args.guard_timings, "setup_min": SETUP_MIN,
                 "stop_factor": STOP_FACTOR, "runs": {}}
    for name, roster in w2.items():
        waves = [[(wave1, draft)], [(wave2, roster)]]
        res = {model: size_run(waves, t, model, None) for model in ("class", "upper")}
        res["per_wave"] = {f"wave{i + 1}": {model: size_run([wv], t, model, None) for model in ("class", "upper")}
                           for i, wv in enumerate(waves)}  # each wave priced alone (15.4 report)
        res["waves"] = [[{"worlds": len(w), "gate": sum(e.status == "gate" for e in w),
                          "guard": sum(e.status == "guard" for e in w), "roster": r.name, "members": len(r.members),
                          "runs_per_world_episode": sum(r.replicates_for(m) for m in r.members),
                          "world_episodes": sum(len(e.episode_seeds) for e in w)} for w, r in segments]
                        for segments in waves]
        out["runs"][f"by-size-w2{name}"] = res
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    from tokenomics.eval.registry import DEVELOPMENT, load_registry
    from tokenomics.eval.roster import Roster, RosterMember, contract_for, is_stochastic, load_roster

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--registry", default=str(DRAFTS / "worlds_v3_draft.json"))
    ap.add_argument("--timings", help="default: the probe's file for the registry's rules")
    ap.add_argument("--delivery", choices=("registry", "all_or_nothing"), default="registry",
                    help="14.3: estimate under the registry's partial-delivery rule, or all-or-nothing")
    ap.add_argument("--plan", choices=("d3", "by-size"), default="d3",
                    help="by-size: R9 ruling 17 (wave 1 = every 12-producer world, wave 2 = every 42-producer one)")
    ap.add_argument("--guard-timings", help="by-size: the guard (sparse_wide) worlds' class timings, e.g. the re-time's")
    ap.add_argument("--wave2-extra", help="by-size: a list file of eval/wave2_extra.py; adds variant `extra` = (i) + "
                                          "its members (R9 ruling 18)")
    args = ap.parse_args(argv)
    if args.plan == "by-size":
        return by_size(args)
    reg = load_registry(args.registry)
    rule = reg.fund_mechanism
    partial = reg.partial_delivery if args.delivery == "registry" else None
    if args.timings:
        path = Path(args.timings)
    elif rule is None and reg.partial_delivery is None:
        path = TIMINGS
    elif reg.partial_delivery is None:
        path = HERE / f"timing_screen_v3_{rule}.jsonl"
    else:
        path = HERE / f"timing_screen_v3_{rule or 'cutoff'}_{partial or 'all_or_nothing'}.jsonl"
    t = load_timings(path, rule, partial)
    gate = list(reg.gate_worlds(DEVELOPMENT))
    pilot = load_roster(DRAFTS / "roster_v3_pilot_ep.json")
    draft = load_roster(DRAFTS / "roster_v3_draft.json")
    extra = tuple(RosterMember(p, o, contract_for(p, o), is_stochastic(p, o))
                  for p, o in (("stock_aware", "round_robin"), ("stock_aware", "random")))
    w2 = {  # D3: W2 = wave-1 winners U entity_planner x every router; the winners are modelled
        "base": Roster(name="w2-base", replicates=draft.replicates, members=tuple(
            m for m in draft.members if m.producing == "entity_planner") + extra),
        "upper": Roster(name="w2-upper", replicates=draft.replicates, members=tuple(
            m for m in draft.members if m.producing in PLANNERS) + extra),
    }
    wave1 = [e for e in gate if e.family != "ws_wide"]
    wide = [e for e in gate if e.family == "ws_wide"]
    out: dict = {"rule": rule, "partial_delivery": partial, "timings": str(path), "timed_cells": len(t),
                 "setup_min": SETUP_MIN, "stop_factor": STOP_FACTOR, "runs": {}}
    runs = {"pilot": ([[(gate, pilot)]], None, None)}
    for name, roster in w2.items():
        runs[f"screen-w2{name}"] = ([[(wave1, draft)], [(wide, roster)]], None, None)
        runs[f"screen-red1-w2{name}"] = ([[(wave1, draft)], [(wide, roster)]], 5, None)
        for n in V2_42_EPISODES:  # the director's variant (14.3): 42-producer v2 worlds at n episodes each
            runs[f"screen-red1-v2x42e{n}-w2{name}"] = ([[(wave1, draft)], [(wide, roster)]], 5, n)
    for name, (waves, red1, v2_42) in runs.items():
        res = {model: size_run(waves, t, model, red1, v2_42) for model in ("class", "upper")}
        res["waves"] = [[{"worlds": len(w), "roster": r.name, "members": len(r.members),
                          "runs_per_world_episode": sum(r.replicates_for(m) for m in r.members)}
                         for w, r in segments] for segments in waves]
        res["shocked_region_episodes"] = red1
        res["v2_42_episodes"] = v2_42
        out["runs"][name] = res
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
