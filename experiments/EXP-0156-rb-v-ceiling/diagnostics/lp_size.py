"""LP sizes of the ceiling chain per world (EXP-0156 attempt 1, diagnostic (b)): build every bound's program without
solving. A world with a trace from the run uses it; otherwise the episode is played with the observer (no solve)."""
from __future__ import annotations
import sys, time, json, resource
from pathlib import Path
from tokenomics.eval import plan_ceiling as pc
from tokenomics.eval import plan_ceiling_read as r

ART = Path("../experiments/EXP-0156-rb-v-ceiling/artifacts")
MEMBER = "entity_planner_buyahead_k5_rf5_ex/makeable_split"


def play(job: dict):
    from tokenomics.env import TokenomicsAECEnv
    from tokenomics.eval import gate_cli as g
    from tokenomics.eval.joint_stack import joint_stack_env
    from tokenomics.eval.registry import with_world_rules
    from tokenomics.eval.runner import run_episode
    from tokenomics.eval.task_archive import REPRODUCERS

    gen = job["generator"]
    cfg = with_world_rules(REPRODUCERS[gen["generator"]](job["world_seed"], **gen.get("params", {})),
                           job.get("fund_mechanism"), job.get("partial_delivery"))
    env = (joint_stack_env(cfg, 100) if job["contract"] == g.JOINT_STACK else TokenomicsAECEnv(config=cfg, horizon=100))
    obs = pc.PlanObserver()
    obs.attach(env)
    prod, order = g._policies(job)
    run_episode(env, prod, order, seed=job["episode"], action_seed=job["action_seed"])
    return obs.world, obs.play()


def main(worlds: list[str]) -> None:
    r._init(100)
    entries = r._entries(ART / "v_select/valid_worlds.json", [12, 42])
    js = {j["world"]: j for j in r.jobs(entries) if j["subject"] == MEMBER}
    for w in worlds:
        trace = ART / "ceiling/traces" / f"{w}__{MEMBER.replace('/', '__')}.json.gz"
        t0 = time.perf_counter()
        if trace.exists():
            world, pl = r.load_trace(trace)
            src = "trace"
        else:
            world, pl = play(js[w])
            src = "played"
        tp = time.perf_counter() - t0
        sizes = {}
        for b in pc.BOUNDS:
            t1 = time.perf_counter()
            lp, cons = pc.build(world, pl, b)
            sizes[b] = {"rows": len(lp.ub_rhs) + len(lp.eq_rhs), "cols": len(lp.cost), "nnz": len(lp.ub) + len(lp.eq),
                        "build_s": round(time.perf_counter() - t1, 2)}
            del lp
        print(json.dumps({"world": w, "family": js[w]["family"], "size": js[w]["size"], "regime": js[w]["regime"],
                          "source": src, "load_or_play_s": round(tp, 1), "bounds": sizes,
                          "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
