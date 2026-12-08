"""NOT A READING: measurement 59.2's memory per step on fractions of 59.1's records (59.1's method, mem_probe2.py), for
`rb_dagger_offline2.MEM`. One step per process (the peak is a process maximum):
  base            resident bytes after the imports and the models the run loads (base stack, s2)
  round0 N        round 0's two-pass float32 blocks over the first N base + N teacher round-0 files: rise per record
  aggregate N     `rb_dagger.aggregate` over N training files of each driver (all held, below the sample): rise per record
  embed N         s2's embedding of N producer records (x float32 160 wide) with M1's fit: rise per masked input row
Usage: python mem_probe.py STEP [N]"""
from __future__ import annotations

import gc
import json
import resource
import sys
from pathlib import Path

from tokenomics.train import rb_dagger as dg
from tokenomics.train import rb_dagger_offline as rbo
from tokenomics.train import rb_dagger_offline2 as o2


def rss() -> int:
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


def peak() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


step, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
import torch  # noqa: E402

from tokenomics.train import rb_imitation as ri  # noqa: E402
from tokenomics.train import rb_student as st  # noqa: E402

torch.set_num_threads(1)
pm, om = ri.load_models(str(dg.base_models_path()))
sp2, _ = dg.load_student(str(rbo.models_path("s2")))
sp1, so1 = st.from_base(pm, om)
gc.collect()
before, p0 = rss(), peak()
rdir = o2.RECORDS / "records"
js = rbo.regen_jobs()
files = o2.labelled_files(js, rdir)
out: dict = {"step": step, "n": n, "rss_before": before, "peak_before": p0}
if step == "round0":
    pick = [f for f in files if f[2] == "base"][:n] + [f for f in files if f[2] == "teacher"][:n]
    recs = sum(len(dg.load_records(p)[k]) for _w, p, _d in pick for k in ("producer", "orderer"))
    gc.collect()
    before, p0 = rss(), peak()
    pb, ob = o2.round0_blocks(pick, list(sp1.norm.blocks), list(so1.norm.blocks))
    pc, ps = o2.copies_by_block(sp1.norm, pb)
    oc, os_ = o2.copies_by_block(so1.norm, ob)
    out |= {"records": recs, "rise": peak() - max(before, p0), "per_record": (peak() - before) / recs}
elif step == "aggregate":
    pick = []
    for d in ("base", "teacher", "r1", "r2"):
        pick += [(w, p) for w, p, dd in files if dd == d][:n]
    held = {w for w, _ in pick}  # every file held: nothing thinned, every record kept
    train, hold, counts = dg.aggregate(pick, held)
    npr, nor = counts["held"]["producer"], counts["held"]["orderer"]
    rise = peak() - before
    out |= {"producer": npr, "orderer": nor, "rise": rise,
            "per_record_at_59_1_ratio": rise / (npr * o2.MEM["producer_record"] + nor * o2.MEM["orderer_record"]),
            "note": "1.0 = 59.1's measured 18.3 / 7.7 KB per producer / orderer record"}
elif step == "embed":
    pick = [(w, p) for w, p, d in files if d == "teacher"][:n]
    recs, mr = [], []
    for _w, p in pick:
        recs += dg.load_records(p)["producer"]
        mr += __import__("numpy").load(p.with_suffix("").with_suffix(".maxr.npy")).tolist()
    gc.collect()
    before, p0 = rss(), peak()
    e = rbo.embed(sp2, recs, mr)
    w, b = rbo.fit_m1(e["x"], e["y"])
    pos = e["y"] > 0
    wl, bl = rbo.fit_logit(e["x"], pos.astype("float32"))
    ws, bs = rbo.fit_m1(e["x"][pos], e["y"][pos])
    rows = len(e["y"])
    out |= {"rows": rows, "rise": peak() - max(before, p0), "per_row": (peak() - max(before, p0)) / rows}
print(json.dumps(out))
