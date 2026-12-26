"""Ruling 82 task 2: the gate revision's screen size from measured seconds (no build). Scratch arithmetic."""
from __future__ import annotations

import collections
import glob
import json
import statistics as st

E = "/srv/research/tokenomics/experiments/"
REG = "/srv/research/tokenomics/tokenomics/tokenomics/eval/registry/"
P = "entity_planner_buyahead_"


def short(m: str) -> str:
    return m.replace(P, "")


# --- measured seconds, old rules (EXP-0153, ccx53, 32 jobs at once, spend_cutoff + by_part) ---
sec = collections.defaultdict(list)  # (family, size, member) -> [s]
for f in glob.glob(E + "EXP-0153-gate-v3-prescreen-r10/artifacts/*.jsonl"):
    for line in open(f):
        r = json.loads(line)
        if "seconds" in r and "member" in r:
            sec[(r["family"], r["size"], short(r["member"]))].append(r["seconds"])
CELLS = [("ws_loaded", 12), ("sparse_wide", 12), ("ws_loaded", 42), ("ws_wide", 42), ("sparse_wide", 42)]


def old_s(member: str, fam: str, size: int) -> tuple[float, str]:
    v = sec.get((fam, size, member))
    if v:
        return st.mean(v), "own"
    prod = member.split("/")[0]
    pv = [st.mean(x) for (f, s, m), x in sec.items() if f == fam and s == size and m.split("/")[0] == prod]
    if pv:
        return st.median(pv), "producer median"
    raise KeyError(member, fam, size)


# --- the rule factor: the same member on the same world, first episode, new rules (EXP-0166, events recorded) over
# old (EXP-0153). 12: k5_rf5x x {makeable_split, MWW} on the four dev ws_loaded-12 shocked worlds; 42: dev-ws_loaded-42-shocked-00.
RULE = {12: [5.7 / 4.3, 4.7 / 3.5, 3.1 / 2.5, 5.2 / 2.4, 5.1 / 3.5, 3.6 / 2.9, 2.8 / 2.2, 3.9 / 2.2],
        42: [19.7 / 17.2, 15.2 / 13.9, 17.2 / 14.5]}
RF = {s: st.median(v) for s, v in RULE.items()}
LOAD = 1.0  # the model with EXP-0153 seconds reproduces EXP-0154's plan at 84.6 min against 82 measured (calibration 1.03); no overrun factor

# --- worlds: world-episodes per split x status x family x size ---
reg = json.load(open(REG + "worlds_v3.json"))["entries"]
WE = collections.Counter()
for w in reg:
    if w["status"] in ("gate", "guard"):
        WE[(w["split"], w["status"], w["family"], w["size"])] += len(w["episode_seeds"])

# --- rosters ---
H36 = [(short(m["producing"]) + "/" + m["ordering"], 5 if m.get("random") else 1)
       for m in json.load(open(REG + "roster_v3.json"))["members"]]
NOCAP = "k5_rf5_ex_nocap"
U = [(f"{NOCAP}/{o}", 5 if o in ("random",) else 1) for o in
     ("blend_0.5", "even_split", "even_split_rotating", "makeable_split", "obs_price", "proportional", "random",
      "round_robin", "shock_reactive")] + [(f"{NOCAP}/mww_keyed", 5), ("k5_rf5_ex/mww_keyed", 5)]


def member_s(m: str, fam: str, size: int) -> float:
    prod, orde = m.split("/")
    base = m.replace("_nocap", "")  # nocap priced as its capped twin (EXP-0166: nocap 0.85-1.0 x capped)
    if orde == "mww_keyed":
        base = base.replace("mww_keyed", "makeable_weighted_whole")
    s, _ = old_s(base, fam, size)
    return s * RF[size] * LOAD


# --- the stage-B planner, per episode (seconds), two bases ---
# (a) round B/C per-solve seconds (s3-driven states): 16 dense cycles + 84 later, + the play (k5_rf5x x MWW at new rules)
BC = {("ws_loaded", "calm"): (2.30, 2.19, 13.0), ("ws_loaded", "shocked"): (1.96, 1.41, 15.5),
      ("ws_wide", "calm"): (35.78, 6.01, 31.8), ("ws_wide", "shocked"): (44.46, 4.72, 34.0)}
PL_BC = {k: 16 * d + 84 * l + p for k, (d, l, p) in BC.items()}
# (b) its own plays at 42 (EXP-0166 run42, every cycle solved; ccx23)
PL_OWN = {("ws_loaded", "calm"): (113.2 + 433.1) / 2, ("ws_loaded", "shocked"): (694.8 + 629.6 + 595.8) / 3,
          ("ws_wide", "calm"): (1043.6 + 1576.0) / 2, ("ws_wide", "shocked"): (2693.3 + 2948.4) / 2}
PL12 = 21.1  # EXP-0166 invest:utilg on V-12 + dev ws_loaded-12 (20.5 / 21.7); q:level 20.7 (EXP-0168)


def planner_s(fam: str, size: int, regime: str, basis: str) -> float:
    if size == 12:
        return PL12 * LOAD
    f = "ws_loaded" if fam == "sparse_wide" else fam  # sparse_wide unmeasured: priced as ws_loaded
    return (PL_BC if basis == "bc" else PL_OWN)[(f, regime)] * LOAD


def we_by_regime(split: str, status: str, fam: str, size: int) -> dict[str, int]:
    out = collections.Counter()
    for w in reg:
        if (w["split"], w["status"], w["family"], w["size"]) == (split, status, fam, size):
            out[w["regime"]] += len(w["episode_seeds"])
    return out


def cost(members: list[tuple[str, int]], split: str, planner: str | None = None) -> dict:
    per = collections.defaultdict(float)  # (member, size) -> CPU-s
    longest = 0.0
    for (sp, status, fam, size), n in WE.items():
        if sp != split:
            continue
        for m, r in members:
            per[(m, size)] += n * r * member_s(m, fam, size)
        if planner:
            for reg_, k in we_by_regime(sp, status, fam, size).items():
                s = planner_s(fam, size, reg_, planner)
                per[("stage_b_planner", size)] += k * s
                longest = max(longest, s)
    return {"per": per, "longest": longest}


def billed(cpu_s: float, longest: float, w: int = 32, setup: float = 240.0) -> tuple[float, float]:
    wall = max(cpu_s / w, longest) + 60.0
    est = w * wall / 3600.0
    return est, est + w * setup / 3600.0


if __name__ == "__main__":
    print("rule factor", RF, "load", LOAD)
    print("planner 42 per episode, B/C:", {k: round(v) for k, v in PL_BC.items()}, "own:", PL_OWN)
    print("world-episodes", dict(WE))
    out = {}
    for name, mem, pl in [("i", H36 + U, None), ("ii_bc", H36 + U, "bc"), ("ii_own", H36 + U, "own")]:
        for split in ("development", "sealed"):
            c = cost(mem, split, pl)
            tot = {s: sum(v for (m, z), v in c["per"].items() if z == s) for s in (12, 42)}
            for s in (12, 42):
                e, b = billed(tot[s], c["longest"] if s == 42 else 0.0)
                out[(name, split, s)] = (tot[s] / 3600, e, b)
                print(name, split, s, "compute", round(tot[s] / 3600, 2), "estimate", round(e, 2), "billed", round(b, 2),
                      "stop", round(1.5 * e, 2))
            e, b = billed(tot[12] + tot[42], c["longest"])
            print(name, split, "both", "compute", round((tot[12] + tot[42]) / 3600, 2), "est", round(e, 2),
                  "billed", round(b, 2), "stop", round(1.5 * e, 2), "longest", round(c["longest"]))
    # per member x size, development and sealed (CPU vCPU-h), roster (ii) own basis
    print("\nper member (vCPU-h compute): dev12 dev42 sealed12 sealed42 | runs/we")
    d = cost(H36 + U, "development", "own")["per"]
    s_ = cost(H36 + U, "sealed", "own")["per"]
    for m, r in H36 + U + [("stage_b_planner", 1)]:
        print(f"{m:45s} {d[(m,12)]/3600:6.3f} {d[(m,42)]/3600:6.3f} {s_[(m,12)]/3600:6.3f} {s_[(m,42)]/3600:6.3f} | R{r}")
    db = cost(H36 + U, "development", "bc")["per"]
    sb = cost(H36 + U, "sealed", "bc")["per"]
    print("planner B/C basis:", round(db[("stage_b_planner", 12)] / 3600, 3), round(db[("stage_b_planner", 42)] / 3600, 3),
          round(sb[("stage_b_planner", 12)] / 3600, 3), round(sb[("stage_b_planner", 42)] / 3600, 3))
    # pricing basis per member: own or producer median
    srcs = collections.Counter(old_s(m.replace("_nocap", "").replace("mww_keyed", "makeable_weighted_whole"), f, z)[1]
                               for m, _ in H36 + U for f, z in CELLS)
    print("pricing sources", srcs)


# --- ruling 83 addendum: the stage-B planner as a reference, apart (not in the roster), on the report's development
# worlds only (stand-in: v3's frozen development gate + guard worlds, one play per world-episode) ---
LONGEST_OWN = {("ws_loaded", "calm"): 433.1, ("ws_loaded", "shocked"): 694.8, ("ws_wide", "calm"): 1576.0,
               ("ws_wide", "shocked"): 2948.4}  # EXP-0166's longest own play per class at 42
LONGEST_12 = 25.0  # the longest planner play at 12 (EXP-0166 / EXP-0169)


def planner_reference(basis: str, sizes: tuple[int, ...], w: int) -> dict:
    cpu = longest = 0.0
    n = 0
    for e in reg:
        if e["split"] != "development" or e["status"] not in ("gate", "guard") or e["size"] not in sizes:
            continue
        s = planner_s(e["family"], e["size"], e["regime"], basis)
        k = len(e["episode_seeds"])
        cpu, n = cpu + s * k, n + k
        if e["size"] == 12:
            longest = max(longest, LONGEST_12)
        else:
            f = "ws_loaded" if e["family"] == "sparse_wide" else e["family"]
            longest = max(longest, LONGEST_OWN[(f, e["regime"])] if basis == "own" else s)
    wall = max(cpu / w, longest) + 60.0
    est = w * wall / 3600.0
    return {"world_episodes": n, "compute": cpu / 3600, "wall_min": wall / 60, "estimate": est, "stop": 1.5 * est,
            "billed": est + w * 240.0 / 3600}


if __name__ == "__main__":
    print("\nplanner reference (development gate + guard, v3 stand-in)")
    for basis in ("own", "bc"):
        for sizes in ((12,), (42,), (12, 42)):
            for w in (32, 8):
                r = planner_reference(basis, sizes, w)
                print(basis, sizes, f"W{w}", {k: round(v, 2) for k, v in r.items()})


# --- ruling 83 second addendum (the director's asks) ---
def cost_variant(members: list[tuple[str, int]], split: str, sizes: tuple[int, ...], shocked_eps: int | None = None,
                 r_stoch: int = 5) -> float:
    """CPU-s of roster `members` on `split`'s gate + guard worlds at `sizes`; shocked worlds at their first
    `shocked_eps` episodes; stochastic members at `r_stoch` replicates."""
    cpu = 0.0
    for e in reg:
        if e["split"] != split or e["status"] not in ("gate", "guard") or e["size"] not in sizes:
            continue
        n = len(e["episode_seeds"])
        if shocked_eps and e["regime"] == "shocked":
            n = min(n, shocked_eps)
        for m, r in members:
            cpu += n * (r_stoch if r > 1 else 1) * member_s(m, e["family"], e["size"])
    return cpu


SEL = [("k5_rf5_ex/makeable_split", 1), ("k5_rf5_ex/makeable_weighted_whole", 2), ("random/makeable_split", 1)]
SEL_SEEDS = 3


def reselect(split: str) -> tuple[float, float, int]:
    """The pre-screen's three selection members re-played under the new rules on every hard-family gate and reserve
    world of `split` (staged, R10 ruling 8): upper = all three members read (a world still kept), lower = the first
    member only (a world dropped after it)."""
    up = lo = 0.0
    k = 0
    for e in reg:
        if e["split"] != split or e["family"] == "sparse_wide" or e["status"] not in ("gate", "reserve"):
            continue
        k += 1
        for i, (m, r) in enumerate(SEL):
            s = SEL_SEEDS * r * old_s(m, e["family"], e["size"])[0] * RF[e["size"]]
            up += s
            lo += s if i == 0 else 0.0
    return up, lo, k


if __name__ == "__main__":
    print("\nsecond addendum (vCPU-h compute)")
    U3 = [("k5_rf5_ex_nocap/makeable_split", 1), ("k5_rf5_ex_nocap/mww_keyed", 5), ("k5_rf5_ex/mww_keyed", 5)]
    for name, mem, kw in [("plan", H36 + U, {}), ("R2", H36 + U, {"r_stoch": 2}), ("shocked5", H36 + U, {"shocked_eps": 5}),
                          ("shocked7", H36 + U, {"shocked_eps": 7}), ("U3", H36 + U3, {}),
                          ("all: R2+shocked5+U3", H36 + U3, {"r_stoch": 2, "shocked_eps": 5})]:
        d12, d42 = (cost_variant(mem, "development", (z,), **kw) / 3600 for z in (12, 42))
        s12, s42 = (cost_variant(mem, "sealed", (z,), **kw) / 3600 for z in (12, 42))
        print(f"{name:22s} dev12 {d12:6.2f} dev42 {d42:6.2f} sealed12 {s12:6.2f} sealed42 {s42:7.2f}")
    for split in ("development", "sealed"):
        up, lo, k = reselect(split)
        print("reselect", split, "worlds", k, "upper", round(up / 3600, 2), "lower", round(lo / 3600, 2))


# --- the planner reference, cut (the director, after ruling 83): 12 = every development world as in 9.2 (gate + guard;
# gate only reported), 42 = development gate worlds only, one (the first) episode per world, no guard worlds ---
def lpt(jobs: list[float], w: int) -> float:
    """Makespan of longest-first scheduling on `w` workers."""
    import heapq

    free = [0.0] * w
    for s in sorted(jobs, reverse=True):
        t = heapq.heappop(free)
        heapq.heappush(free, t + s)
    return max(free)


def planner_cut_jobs(basis: str, size: int, gate_only: bool) -> list[float]:
    out: list[float] = []
    for e in reg:
        if e["split"] != "development" or e["size"] != size:
            continue
        if e["status"] != "gate" and (gate_only or e["status"] != "guard"):
            continue
        n = 1 if size == 42 else len(e["episode_seeds"])
        out += [planner_s(e["family"], size, e["regime"], basis)] * n
    return out


if __name__ == "__main__":
    print("\nplanner reference, cut")
    for basis in ("own", "bc"):
        parts = {"12 gate+guard": planner_cut_jobs(basis, 12, False), "12 gate": planner_cut_jobs(basis, 12, True),
                 "42 gate, 1 ep": planner_cut_jobs(basis, 42, True)}
        parts["12 gate+guard + 42"] = parts["12 gate+guard"] + parts["42 gate, 1 ep"]
        parts["12 gate + 42"] = parts["12 gate"] + parts["42 gate, 1 ep"]
        for name, jobs in parts.items():
            for w in (4, 8):
                wall = lpt(jobs, w) + 60.0
                est = w * wall / 3600
                print(basis, f"{name:20s}", "plays", len(jobs), "compute", round(sum(jobs) / 3600, 2), f"W{w}",
                      "wall min", round(wall / 60), "estimate", round(est, 2), "stop", round(1.5 * est, 2),
                      "billed", round(est + w * 240 / 3600, 2))
