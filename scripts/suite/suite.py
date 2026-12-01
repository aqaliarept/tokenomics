"""Affected-test selection with a committed ledger (add-affected-test-selection design.md D2-D4).

Per test file a digest of its inputs (D2): its own file and every conftest.py above it; the transitive closure of the
package modules it imports (by `ast`: imports, relative imports, `importlib.import_module("…")` and module names in
string literals such as `-m tokenomics.…` command lines); package data files (a data file is an input of every module
whose source names its base name; a data file nobody names, of every module under its nearest package directory);
repository files outside the package named by a path literal (`experiments/…`, `openspec/…`, `scripts/…`, or the
name of an experiment / change directory): the file, or every tracked file under a named directory; the environment
(Python minor version, machine architecture, `pyproject.toml`, the lock file). The digest is the SHA-256 of the sorted
(path, git blob id) pairs plus the environment; a file that differs from the index or is untracked is hashed from
disk as git would. The rule errs towards more inputs.

Ledger (D3): `tokenomics/tests/suite_ledger.json`, per test file the digest that last passed, the commit, counts,
seconds, host architecture and date. A test file is green when its digest equals its ledger digest; the ledger is
complete when every test file is green.

Modes (D4): `affected [--since REV] [--why FILE]`, `run [--only-fast S] [--workers N]`, `check`, `full`.
Usage: python scripts/suite/suite.py <mode> [options]
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

REPO_DIRS = ("experiments", "openspec", "scripts")  # repository roots outside the package a test may name
DATA_SUFFIXES = (".json", ".sql", ".csv", ".jsonl", ".txt", ".yaml", ".yml", ".toml", ".gz", ".npz", ".pt")
ENV_FILES = ("tokenomics/pyproject.toml", "uv.lock", "tokenomics/uv.lock", "pyproject.toml")
LEDGER_FORMAT = "suite-ledger-v1"


@dataclass
class Repo:
    """Where things are: the repository root, the package directory (whose parent is on the import path) and the
    tests directory; the ledger file."""

    root: Path
    pkg: Path
    tests: Path
    ledger: Path
    python: str = sys.executable
    _tracked: dict[str, str] | None = field(default=None, repr=False)
    _dirty: set[str] | None = field(default=None, repr=False)

    @classmethod
    def default(cls) -> "Repo":
        root = Path(__file__).resolve().parents[2]
        py = root / ".venv" / "bin" / "python"
        return cls(root, root / "tokenomics" / "tokenomics", root / "tokenomics" / "tests",
                   root / "tokenomics" / "tests" / "suite_ledger.json", str(py) if py.exists() else sys.executable)

    def git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True,
                              check=True).stdout

    def tracked(self) -> dict[str, str]:
        """path -> index blob id of every tracked file."""
        if self._tracked is None:
            self._tracked = {}
            for line in self.git("ls-files", "-s", "-z").split("\0"):
                if line:
                    meta, path = line.split("\t", 1)
                    self._tracked[path] = meta.split()[1]
        return self._tracked

    def dirty(self) -> set[str]:
        """Tracked files that differ on disk from the index, and untracked files (hashed from disk)."""
        if self._dirty is None:
            out = self.git("status", "--porcelain", "-z", "--untracked-files=all")
            self._dirty = {e[3:] for e in out.split("\0") if len(e) > 3}
        return self._dirty

    def rel(self, p: Path) -> str:
        return p.resolve().relative_to(self.root.resolve()).as_posix()


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def current_blob(repo: Repo, path: str) -> str | None:
    """The git blob id of `path` as it is now: the index's when clean, else hashed from disk (None when absent)."""
    if path in repo.dirty() or path not in repo.tracked():
        f = repo.root / path
        return blob_id(f.read_bytes()) if f.is_file() else None
    return repo.tracked()[path]


# --- the import graph (D2.2) ---


def module_name(repo: Repo, p: Path) -> str:
    parts = list(p.resolve().relative_to(repo.pkg.parent.resolve()).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def package_modules(repo: Repo) -> dict[str, Path]:
    return {module_name(repo, p): p for p in sorted(repo.pkg.rglob("*.py"))}


def _strings(tree: ast.AST) -> list[str]:
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def imports_of(path: Path, me: str | None, mods: dict[str, Path]) -> set[str]:
    """Package modules `path` imports: imports, relative imports, import_module literals, module names in strings."""
    try:
        tree = ast.parse(path.read_text())
    except (SyntaxError, UnicodeDecodeError):
        return set()
    names: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level and me:
                pk = me.split(".")
                if path.name != "__init__.py":
                    pk = pk[:-1]
                pk = pk[:len(pk) - (n.level - 1)]
                base = ".".join(pk + ([n.module] if n.module else []))
            names.add(base)
            names.update(f"{base}.{a.name}" for a in n.names)
    for s in _strings(tree):  # import_module("x"), "-m x" command lines, ["-m", "x"]: any module name in a string
        for tok in re.split(r"[\s:,]+", s):
            if tok in mods:
                names.add(tok)
    out = set()
    for name in names:
        while name:
            if name in mods:
                out.add(name)
                break
            name = name.rpartition(".")[0]
    return out


def closure(start: set[str], graph: dict[str, set[str]]) -> set[str]:
    seen: set[str] = set()
    todo = list(start)
    while todo:
        m = todo.pop()
        if m not in seen:
            seen.add(m)
            todo.extend(graph.get(m, ()))
    return seen


# --- data and repository files (D2.3, D2.4) ---


def data_inputs(repo: Repo, mods: dict[str, Path]) -> dict[str, set[str]]:
    """module -> package data files (repo paths) it depends on."""
    pkg_rel = repo.rel(repo.pkg)
    data = [p for p in repo.tracked() if p.startswith(pkg_rel + "/") and not p.endswith(".py")
            and Path(p).suffix in DATA_SUFFIXES]
    data += [p for p in repo.dirty() if p.startswith(pkg_rel + "/") and not p.endswith(".py")
             and Path(p).suffix in DATA_SUFFIXES and p not in data]
    src = {m: p.read_text(errors="ignore") for m, p in mods.items()}
    out: dict[str, set[str]] = {m: set() for m in mods}
    for d in data:
        named = [m for m, text in src.items() if Path(d).name in text]
        if not named:  # nobody names it: every module under its nearest package directory
            pdir = (repo.root / d).parent
            while not (pdir / "__init__.py").exists() and pdir != repo.pkg.parent:
                pdir = pdir.parent
            named = [m for m, p in mods.items() if pdir in p.resolve().parents or p.resolve().parent == pdir]
        for m in named:
            out[m].add(d)
    return out


def repo_inputs(repo: Repo, path: Path) -> set[str]:
    """Tracked repository files outside the package that `path` names by a path literal: a file, or every file under
    a named directory; also the name of a directory one level under `experiments/` or `openspec/changes/`."""
    try:
        strings = _strings(ast.parse(path.read_text()))
    except (SyntaxError, UnicodeDecodeError):
        return set()
    files = list(repo.tracked()) + [p for p in repo.dirty() if p not in repo.tracked()]
    tops = {f.split("/")[1] for f in files if f.startswith("experiments/") and f.count("/") >= 2}
    tops |= {f.split("/")[2] for f in files if f.startswith("openspec/changes/") and f.count("/") >= 3}
    out: set[str] = set()
    for s in strings:
        for m in re.finditer(r"((?:experiments|openspec|scripts)/[^\s'\"]*)", s):
            lit = m.group(1).rstrip("/")
            out.update(f for f in files if f == lit or f.startswith(lit + "/"))
        if s in tops:
            out.update(f for f in files if f.startswith(f"experiments/{s}/") or f.startswith(f"openspec/changes/{s}/"))
    return out


def env_string(repo: Repo) -> str:
    v = sys.version_info
    blobs = [f"{f}={current_blob(repo, f)}" for f in ENV_FILES if (repo.root / f).exists()]
    return f"python {v.major}.{v.minor}; arch {platform.machine()}; " + "; ".join(blobs)


# --- inputs and digests ---


@dataclass
class Graph:
    mods: dict[str, Path]
    graph: dict[str, set[str]]
    data: dict[str, set[str]]
    repo_named: dict[str, set[str]]


def build_graph(repo: Repo) -> Graph:
    mods = package_modules(repo)
    graph = {m: imports_of(p, m, mods) for m, p in mods.items()}
    return Graph(mods, graph, data_inputs(repo, mods), {m: repo_inputs(repo, p) for m, p in mods.items()})


def test_files(repo: Repo) -> list[Path]:
    return sorted(repo.tests.rglob("test_*.py"))


def inputs(repo: Repo, g: Graph, test: Path) -> set[str]:
    """Every repo path a test file depends on (D2.1-4)."""
    out = {repo.rel(test)}
    d = test.resolve().parent
    while True:  # every conftest.py above it, up to the repository root
        c = d / "conftest.py"
        if c.exists():
            out.add(repo.rel(c))
        if d == repo.root.resolve() or d == d.parent:
            break
        d = d.parent
    mods = closure(imports_of(test, None, g.mods), g.graph)
    for m in mods:
        out.add(repo.rel(g.mods[m]))
        out.update(g.data[m])
        out.update(g.repo_named[m])
    out.update(repo_inputs(repo, test))
    return out


def digest(repo: Repo, paths: set[str], env: str, blob: Callable[[str], str | None]) -> str:
    pairs = sorted((p, blob(p) or "-") for p in paths)
    return hashlib.sha256((json.dumps(pairs) + "\n" + env).encode()).hexdigest()


def digests(repo: Repo, g: Graph | None = None) -> dict[str, tuple[str, set[str]]]:
    """test file (repo path) -> (digest now, its inputs)."""
    g = g or build_graph(repo)
    env = env_string(repo)
    out = {}
    for t in test_files(repo):
        ins = inputs(repo, g, t)
        out[repo.rel(t)] = (digest(repo, ins, env, lambda p: current_blob(repo, p)), ins)
    return out


def blobs_at(repo: Repo, rev: str) -> dict[str, str]:
    out = {}
    for line in repo.git("ls-tree", "-r", "-z", rev).split("\0"):
        if line:
            meta, path = line.split("\t", 1)
            out[path] = meta.split()[2]
    return out


# --- the ledger ---


def load_ledger(repo: Repo) -> dict:
    if repo.ledger.exists():
        return json.loads(repo.ledger.read_text())
    return {"format": LEDGER_FORMAT, "files": {}}


def save_ledger(repo: Repo, doc: dict) -> None:
    tmp = repo.ledger.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    tmp.replace(repo.ledger)


def not_green(repo: Repo, now: dict[str, tuple[str, set[str]]]) -> list[str]:
    led = load_ledger(repo)["files"]
    return sorted(t for t, (d, _) in now.items() if led.get(t, {}).get("digest") != d)


def affected_since(repo: Repo, rev: str, now: dict[str, tuple[str, set[str]]]) -> list[str]:
    """Test files any of whose inputs (as the tree has them now) differ between `rev` and the tree now."""
    old = blobs_at(repo, rev)
    return sorted(t for t, (_, ins) in now.items() if any(old.get(p) != current_blob(repo, p) for p in ins))


def why(repo: Repo, test: str, now: dict[str, tuple[str, set[str]]]) -> list[str]:
    """The inputs of `test` that differ from the commit its ledger entry records (or every input without one)."""
    entry = load_ledger(repo)["files"].get(test)
    if not entry:
        return ["(no ledger entry)"]
    old = blobs_at(repo, entry["commit"])
    out = [p for p in sorted(now[test][1]) if old.get(p) != current_blob(repo, p)]
    if entry.get("env") and entry["env"] != env_string(repo):
        out.append("(environment)")
    return out or ["(inputs as at the ledger's commit; the input set itself changed)"]


# --- running ---


def play(repo: Repo, tests: list[str], workers: int, log: Callable[[str], None] = print) -> dict[str, dict]:
    """Each test file in its own pytest process, longest recorded first, `workers` side by side."""
    led = load_ledger(repo)["files"]
    order = sorted(tests, key=lambda t: -led.get(t, {}).get("seconds", 60.0))
    cwd = repo.tests.parent
    base = Path(os.environ.get("SUITE_BASETEMP", "/var/tmp/suite-pt"))

    def one(t: str) -> tuple[str, dict]:
        t0 = time.time()
        p = subprocess.run([repo.python, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                            f"--basetemp={base / Path(t).stem}", str(repo.root / t)], cwd=cwd,
                           capture_output=True, text=True, env=os.environ | {"OMP_NUM_THREADS": "1"})
        tail = (p.stdout.strip().splitlines() or [""])[-1]
        n = {k: int(v) for k, v in zip(("passed", "failed", "skipped", "deselected"),
                                       [_count(tail, w) for w in ("passed", "failed", "skipped", "deselected")])}
        return t, {"rc": p.returncode, **n, "seconds": round(time.time() - t0, 2), "tail": tail}

    out = {}
    with ThreadPoolExecutor(max(1, workers)) as ex:
        for t, r in ex.map(one, order):
            out[t] = r
            log(f"[suite] {t}: rc {r['rc']} {r['tail']}")
    return out


def _count(tail: str, word: str) -> int:
    m = re.search(rf"(\d+) {word}", tail)
    return int(m.group(1)) if m else 0


def record(repo: Repo, results: dict[str, dict], now: dict[str, tuple[str, set[str]]]) -> None:
    """Write the ledger entries of the files that passed (rc 0, or 5 = nothing collected)."""
    doc = load_ledger(repo)
    head = repo.git("rev-parse", "HEAD").strip()
    dirty = bool(repo.dirty())
    env = env_string(repo)
    for t, r in results.items():
        if r["rc"] in (0, 5):
            doc["files"][t] = {"digest": now[t][0], "commit": head, "dirty": dirty, "passed": r["passed"],
                               "skipped": r["skipped"], "deselected": r["deselected"], "seconds": r["seconds"],
                               "arch": platform.machine(), "env": env,
                               "date": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    save_ledger(repo, doc)


def main(argv: list[str] | None = None, repo: Repo | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("mode", choices=("affected", "run", "check", "full"))
    ap.add_argument("--since", help="affected: compare the inputs with this revision instead of the ledger")
    ap.add_argument("--why", help="affected: name the changed inputs of this test file")
    ap.add_argument("--only-fast", type=float, help="run: only files whose recorded seconds are at most this")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)
    repo = repo or Repo.default()
    now = digests(repo)
    led = load_ledger(repo)["files"]
    if a.mode == "affected":
        if a.why:
            key = a.why if a.why in now else next((t for t in now if Path(t).name == Path(a.why).name), a.why)
            print("\n".join(why(repo, key, now)))
            return 0
        sel = affected_since(repo, a.since, now) if a.since else not_green(repo, now)
        for t in sel:
            print(f"{t}\t{led.get(t, {}).get('seconds', '?')}")
        print(f"[suite] {len(sel)} of {len(now)} test files, "
              f"{sum(led.get(t, {}).get('seconds', 0.0) for t in sel):.0f} recorded CPU-s", file=sys.stderr)
        return 0
    if a.mode == "check":
        sel = not_green(repo, now)
        if sel:
            print("\n".join(sel))
            print(f"[suite] ledger not complete at HEAD: {len(sel)} test file(s) to play", file=sys.stderr)
            return 2
        print("[suite] ledger complete at HEAD", file=sys.stderr)
        return 0
    if a.mode == "run":
        sel = not_green(repo, now)
        if a.only_fast is not None:
            sel = [t for t in sel if led.get(t, {}).get("seconds", float("inf")) <= a.only_fast]
        res = play(repo, sel, a.workers)
        record(repo, res, now)
        bad = [t for t, r in res.items() if r["rc"] not in (0, 5)]
        print(f"[suite] played {len(res)}, failed {len(bad)}: {bad}", file=sys.stderr)
        return 0 if not bad else 1
    green_before = set(now) - set(not_green(repo, now))
    res = play(repo, sorted(now), a.workers)
    record(repo, res, now)
    bad = [t for t, r in res.items() if r["rc"] not in (0, 5)]
    misses = sorted(set(bad) & green_before)
    print(f"[suite] full: played {len(res)}, failed {len(bad)}: {bad}", file=sys.stderr)
    if misses:
        print(f"[suite] SELECTION MISS (green by the ledger, failing now): {misses}", file=sys.stderr)
        return 3
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
