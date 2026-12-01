"""Director's own read of EXP-0152's rows (2026-12-01): the forced-expansion arm against k5_rf5 per world and cell."""
import csv, json, collections, statistics as st, sys
from pathlib import Path
here = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(here.parent / "artifacts/run/episodes.csv")))
def arm(s): return "forced" if s.split("/")[0] != "entity_planner_buyahead_k5_rf5" else "as_is"
def rt(s): return "split" if s.endswith("makeable_split") else "mww"
subj = sorted({r["subject"] for r in rows}); print(len(rows), subj)
W = collections.defaultdict(lambda: collections.defaultdict(list))  # world -> (arm, router) -> rows
for r in rows: W[r["world"]][(arm(r["subject"]), rt(r["subject"]))].append(r)
def m(rs, k): return st.mean(float(r[k]) for r in rs)
def fill(rs): return sum(float(r["fulfilled_units"]) for r in rs) / sum(float(r["ordered_units"]) for r in rs)
def full(rs): return sum(int(r["orders_full"]) for r in rs) / sum(int(r["orders_placed"]) for r in rs)
BAND = {"calm": 0.93, "shocked": 0.88}
probe = {}
p = here.parent.parent / "EXP-0151-gate-v3-screen/artifacts/membership_probe.jsonl"
for l in open(p):
    d = json.loads(l)
    if d["member"] == "random/makeable_split": probe[d["world"]] = d
cells = collections.defaultdict(list)
print(f"{'world':28} {'as_is':>7} {'forced':>7} {'gain':>6} | fill a→f      | full a→f    | r_end a→f   | hold a→f     | band | rnd ep0 / forced ep0")
for w in sorted(W):
    c = W[w]; reg = "shocked" if "shocked" in w else "calm"
    best = {}
    for a in ("as_is", "forced"):
        best[a] = max(("split", "mww"), key=lambda r: m(c[(a, r)], "units"))
    a, f = c[("as_is", best["as_is"])], c[("forced", best["forced"])]
    bf = {x: max(fill(c[(x, "split")]), fill(c[(x, "mww")])) for x in ("as_is", "forced")}
    inband = {x: 0.50 <= bf[x] < BAND[reg] for x in bf}
    rnd = ""
    if w in probe:
        ep0 = min(r["episode"] for r in c[("forced", "split")])
        fs = [float(r["units"]) for r in c[("forced", "split")] if r["episode"] == str(probe[w]["episode"])]
        rnd = f"{probe[w]['units']:.0f} / {fs[0]:.0f} ({probe[w]['units']/fs[0]:.3f})" if fs else "ep?"
    g = m(f, "units") / m(a, "units") - 1
    fam = w.split("-")[1] + "-" + w.split("-")[2] + "-" + reg
    cells[fam].append((m(a, "units"), m(f, "units"), m(a, "r_end"), m(f, "r_end"), m(a, "holding_units_per_cycle"), m(f, "holding_units_per_cycle"), bf["as_is"], bf["forced"], inband["as_is"], inband["forced"], full(a), full(f)))
    print(f"{w.replace('dev-',''):28} {m(a,'units'):7.0f} {m(f,'units'):7.0f} {g:+6.1%} | {bf['as_is']:.3f}→{bf['forced']:.3f} | {full(a):.2f}→{full(f):.2f} | {m(a,'r_end'):.2f}→{m(f,'r_end'):.2f} | {m(a,'holding_units_per_cycle'):5.0f}→{m(f,'holding_units_per_cycle'):5.0f} | {'in' if inband['as_is'] else 'out'}→{'in' if inband['forced'] else ('above' if bf['forced']>=BAND[reg] else 'below')} | {rnd}")
print()
print(f"{'cell':24} n  gain(pooled)  r_end a→f    hold×   fill a→f      in-band a→f  full a→f")
for k in sorted(cells):
    v = cells[k]; n = len(v)
    print(f"{k:24} {n:2d}  {sum(x[1] for x in v)/sum(x[0] for x in v)-1:+7.1%}     {st.mean(x[2] for x in v):.3f}→{st.mean(x[3] for x in v):.3f}  {sum(x[5] for x in v)/sum(x[4] for x in v):4.1f}   {st.mean(x[6] for x in v):.3f}→{st.mean(x[7] for x in v):.3f}   {sum(x[8] for x in v)}→{sum(x[9] for x in v)} of {n}     {st.mean(x[10] for x in v):.2f}→{st.mean(x[11] for x in v):.2f}")
