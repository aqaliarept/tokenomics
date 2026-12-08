"""Measure arm E's fit seconds per epoch over rb_dagger.fit_student's (s2's v1 student) on the same 2-world sample."""
import json, time
from pathlib import Path
import torch
from tokenomics.train import rb_dagger as dg, rb_dagger_offline as rbo, rb_dagger_offline2 as o2, rb_imitation as ri, rb_student as st, rb_student_v2 as v2
torch.set_num_threads(1)
root = o2.RECORDS; rdir = root / "records"
js = rbo.regen_jobs(2)
files = o2.labelled_files(js, rdir)
held = dg.heldout_worlds([{"world": j["world"]} for j in js])
train, hold, _ = dg.aggregate([(w, p) for w, p, _ in files], held)
dg.EPOCHS.update({"first": 2, "max": 2})
pm, om = ri.load_models(str(dg.base_models_path()))
out = {}
for rep in range(2):
    sp, so = dg.load_student(str(rbo.models_path("s2")))
    t = time.perf_counter(); dg.fit_student(sp, so, train, hold); out.setdefault("v1", []).append(time.perf_counter() - t)
    sp1, so1 = st.from_base(pm, om)
    pb, ob = o2.round0_blocks(files, list(sp1.norm.blocks), list(so1.norm.blocks))
    esp, eso, _ = v2.from_base(pm, om, [pb], [ob])
    t = time.perf_counter(); o2.fit_e(esp, eso, train, hold); out.setdefault("e", []).append(time.perf_counter() - t)
print(json.dumps({k: [round(x, 2) for x in v] for k, v in out.items()} | {"ratio": min(out["e"]) / min(out["v1"])}))
# output on the research VM, 2026-12-08: {"v1": [9.67, 8.75], "e": [10.74, 10.42], "ratio": 1.1917158728921708}
