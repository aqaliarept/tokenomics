import re, sys, pathlib
d = pathlib.Path(sys.argv[1])
tot = {"passed": 0, "skipped": 0, "deselected": 0, "failed": 0, "error": 0, "errors": 0}
bad = []
for f in sorted(d.glob("test_*.log")):
    last = [l for l in f.read_text().splitlines() if l.strip()][-1:]
    line = last[0] if last else ""
    got = dict((k, int(n)) for n, k in re.findall(r"(\d+) (passed|skipped|deselected|failed|errors?)", line))
    for k, v in got.items():
        tot[k] += v
    if got.get("failed") or got.get("error") or got.get("errors") or "passed" not in got and "skipped" not in got:
        bad.append((f.name, line))
print(tot); print("files", len(list(d.glob("test_*.log"))))
for b in bad: print("BAD", b)
