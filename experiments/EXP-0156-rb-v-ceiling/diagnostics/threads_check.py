from __future__ import annotations
import sys, time, threading, json
from pathlib import Path
import scipy.optimize as so
from tokenomics.eval import plan_ceiling as pc
from tokenomics.eval.plan_ceiling_read import load_trace
pinned = sys.argv[3] == "pinned"
if pinned:  # HiGHS threads pinned to 1: scipy passes unknown linprog options to HiGHS verbatim
    import warnings
    warnings.simplefilter("ignore")
    _lp = so.linprog
    so.linprog = lambda *a, **k: _lp(*a, **{**k, "options": {**(k.get("options") or {}), "threads": 1}})
peak = [0]
stop = False
def poll() -> None:
    while not stop:
        n = int([l for l in open("/proc/self/status") if l.startswith("Threads:")][0].split()[1])
        peak[0] = max(peak[0], n)
        time.sleep(0.02)
t = threading.Thread(target=poll, daemon=True); t.start()
world, play = load_trace(Path(sys.argv[1]))
t0 = time.perf_counter()
c = pc.chain(world, play)
el = time.perf_counter() - t0
stop = True
rss = int([l for l in open("/proc/self/status") if l.startswith("VmHWM:")][0].split()[1]) // 1024
print(json.dumps({"tag": sys.argv[2], "pinned": pinned, "seconds": round(el, 2),
                  "peak_threads_incl_poller": peak[0], "rss_mb": rss,
                  "bounds": {b: r.value for b, r in c.bounds.items()}}))
