"""How much of the suite would 'tests that depend on the changed files' select? Import graph by ast."""
import ast, re, subprocess, sys, collections, statistics as st
from pathlib import Path
R = Path('/srv/research/tokenomics'); PKG = R / 'tokenomics' / 'tokenomics'; T = R / 'tokenomics' / 'tests'
S = R / sys.argv[1]
# durations and counts per test file from the worker's per-file logs
dur, cnt = {}, {}
for f in S.glob('test_*.log'):
    txt = f.read_text(errors='ignore')
    m = re.search(r'(\d+) passed.*? in ([\d.]+)s', txt)
    if m: cnt[f.stem] = int(m.group(1)); dur[f.stem] = float(m.group(2))
print('test files with a log:', len(dur), 'tests:', sum(cnt.values()), 'CPU-s:', round(sum(dur.values())), 'slowest:', sorted(dur.items(), key=lambda kv: -kv[1])[:6])
def mod_of(p: Path) -> str:
    rel = p.relative_to(PKG.parent).with_suffix('')
    parts = list(rel.parts)
    if parts[-1] == '__init__': parts = parts[:-1]
    return '.'.join(parts)
mods = {mod_of(p): p for p in PKG.rglob('*.py')}
def imports(path: Path, me: str | None) -> set[str]:
    out = set()
    try: tree = ast.parse(path.read_text())
    except SyntaxError: return out
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names: out.add(a.name)
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ''
            if n.level and me:
                pk = me.split('.')
                if not path.name == '__init__.py': pk = pk[:-1]
                pk = pk[:len(pk) - (n.level - 1)]
                base = '.'.join(pk + ([n.module] if n.module else []))
            out.add(base)
            for a in n.names: out.add(base + '.' + a.name)
    res = set()
    for i in out:
        while i:
            if i in mods: res.add(i); break
            i = i.rpartition('.')[0]
    return res
graph = {m: imports(p, m) for m, p in mods.items()}
def closure(start: set[str]) -> set[str]:
    seen, todo = set(), list(start)
    while todo:
        m = todo.pop()
        if m in seen: continue
        seen.add(m); todo.extend(graph.get(m, ()))
    return seen
tdeps = {t.stem: closure(imports(t, None)) for t in T.glob('test_*.py')}
print('test files:', len(tdeps), 'median modules a test file depends on:', st.median(len(v) for v in tdeps.values()), 'of', len(mods))
# how many test files depend on each layer's core modules
for m in ('tokenomics.domain.system', 'tokenomics.eval.baselines', 'tokenomics.env.aec_env', 'tokenomics.eval.gate_cli', 'tokenomics.train.m6_gnn', 'tokenomics.eval.prescreen', 'tokenomics.eval.plan_ceiling'):
    sel = [t for t, d in tdeps.items() if m in d]
    print(f'  change {m:34} -> {len(sel):3d} test files, {sum(cnt.get(t,0) for t in sel):5d} tests, {sum(dur.get(t,0) for t in sel):6.0f} CPU-s')
# replay the last code commits
log = subprocess.run(['git', '-C', str(R), 'log', '--no-merges', '-80', '--format=%h', '--', 'tokenomics/tokenomics', 'tokenomics/tests'], capture_output=True, text=True).stdout.split()
rows = []
tot_d, tot_c = sum(dur.values()), sum(cnt.values())
for h in log:
    files = subprocess.run(['git', '-C', str(R), 'show', '--name-only', '--format=', h, '--', 'tokenomics'], capture_output=True, text=True).stdout.split()
    ch_mods = {mod_of(R / f) for f in files if f.startswith('tokenomics/tokenomics/') and f.endswith('.py') and (R / f).exists()}
    ch_tests = {Path(f).stem for f in files if f.startswith('tokenomics/tests/test_')}
    nonpy = [f for f in files if f.startswith('tokenomics/tokenomics/') and not f.endswith('.py')]
    sel = {t for t, d in tdeps.items() if d & ch_mods} | (ch_tests & set(tdeps))
    rows.append((h, len(ch_mods), len(sel), sum(dur.get(t, 0) for t in sel) / tot_d, sum(cnt.get(t, 0) for t in sel) / tot_c, len(nonpy)))
sh = sorted(r[3] for r in rows)
print(f'last {len(rows)} code commits: share of suite CPU-s selected: median {st.median(sh):.2f}, mean {st.mean(sh):.2f}, <10%: {sum(s<0.10 for s in sh)}, <25%: {sum(s<0.25 for s in sh)}, >75%: {sum(s>0.75 for s in sh)}; commits touching non-.py package data: {sum(r[5]>0 for r in rows)}')
for r in rows[:12]: print('  ', r[0], 'modules', r[1], 'test files', r[2], f'cpu {r[3]:.2f} tests {r[4]:.2f}', 'nonpy' if r[5] else '')
# would it have caught today's failure?
print('test_buyahead depends on eval.baselines:', 'tokenomics.eval.baselines' in tdeps.get('test_buyahead', set()))
