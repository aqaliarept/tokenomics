"""Affected-test selection with a committed ledger (add-affected-test-selection design.md D2-D4).

Per test file a digest of its inputs (D2): its own file and every conftest.py above it; the transitive closure of the
package modules it imports (by `ast`: imports, relative imports, `importlib.import_module("…")` and module names in
string literals such as `-m tokenomics.…` command lines); package data files (a data file is an input of every module
whose source names its base name; a data file nobody names, of every module under its nearest package directory);
repository files outside the package named by a path literal (`experiments/…`, `openspec/…`, `scripts/…`, or the
name of an experiment / change directory): the file, or every tracked file under a named directory; the environment
(Python minor version, machine architecture, `pyproject.toml`, the lock file). The digest is the SHA-256 of the sorted
(path, git blob id) pairs plus the environment; a tracked file that differs from the index is hashed from disk as git
would. Untracked files never enter a named directory's or package's inputs (DIAGNOSTICS 55: untracked data on one
machine made its verdict differ from a clean checkout's); a file named by its own path, a test file or an imported
module, is hashed from disk when untracked. A string that is a piece of a `Path(...) / "x" / "y"` chain names only
what the chain names, never a whole experiment or change directory by its bare name (DIAGNOSTICS 55: a RESULT commit
voided test files that read one subdirectory). The rule errs towards more inputs.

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
    _filtered: dict[str, str] | None = field(default=None, repr=False)

    @classmethod
    def default(cls) -> "Repo":
        root = Path(os.environ.get("SUITE_ROOT") or Path(__file__).resolve().parents[2])
        py = Path(os.environ.get("SUITE_PYTHON") or root / ".venv" / "bin" / "python")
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
        """Tracked files that differ on disk from the index (hashed from disk). Untracked files are not listed: they
        never enter a named directory's or the package's data inputs (DIAGNOSTICS 55)."""
        if self._dirty is None:
            fields = self.git("status", "--porcelain", "-z", "--untracked-files=no").split("\0")
            self._dirty = set()
            i = 0
            while i < len(fields):
                e = fields[i]
                i += 1
                if len(e) > 3:
                    self._dirty.add(e[3:])
                    if e[0] in "RC" or e[1] in "RC":  # a rename / copy entry: the next field is its source path
                        if i < len(fields) and fields[i]:
                            self._dirty.add(fields[i])
                        i += 1
        return self._dirty

    def filtered_blobs(self) -> dict[str, str]:
        """Dirty and untracked files hashed as git would store them (clean filters applied), one batch."""
        if self._filtered is None:
            paths = sorted(p for p in self.dirty() if (self.root / p).is_file())
            out = subprocess.run(["git", "-C", str(self.root), "hash-object", "--stdin-paths"], input="\n".join(paths),
                                 capture_output=True, text=True, check=True).stdout.split() if paths else []
            self._filtered = dict(zip(paths, out))
        return self._filtered

    def files(self) -> set[str]:
        return set(self.tracked()) | {p for p in self.dirty() if (self.root / p).is_file()}

    def dirs(self) -> set[str]:
        out: set[str] = set()
        for f in self.files():
            parts = f.split("/")[:-1]
            out.update("/".join(parts[:k]) for k in range(1, len(parts) + 1))
        return out

    def rel(self, p: Path) -> str:
        return p.resolve().relative_to(self.root.resolve()).as_posix()


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def current_blob(repo: Repo, path: str) -> str | None:
    """The git blob id of `path` as it is now: the index's when clean, else hashed from disk through git's clean
    filters (`git hash-object --path`), as `git add` would store it: an LFS file whose content is on disk on one
    machine and a pointer on another hashes to the same pointer blob on both (None when absent)."""
    if path in repo.dirty() or path not in repo.tracked():
        f = repo.root / path
        if not f.is_file():
            return None
        return repo.filtered_blobs().get(path) or blob_id(f.read_bytes())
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
    """Modules imported transitively; importing a module runs every parent package's `__init__` first, so each
    parent package (and what it imports) is in the closure too."""
    seen: set[str] = set()
    todo = list(start)
    while todo:
        m = todo.pop()
        if m not in seen:
            seen.add(m)
            todo.extend(graph.get(m, ()))
            parent = m.rpartition(".")[0]
            while parent:
                if parent in graph:
                    todo.append(parent)
                parent = parent.rpartition(".")[0]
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


NEVER_WHOLE = ("tokenomics", "tokenomics/tokenomics", "tokenomics/tests")  # imports and D2.3 cover these


def _path_chains(tree: ast.AST) -> list[str]:
    """`a / "x" / "y"` chains: their string pieces joined with "/" (outermost chains only)."""
    inner = {id(n.left) for n in ast.walk(tree) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div)}
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and id(n) not in inner:
            parts, cur = [], n
            while isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Div):
                if isinstance(cur.right, ast.Constant) and isinstance(cur.right.value, str):
                    parts.append(cur.right.value)
                cur = cur.left
            if isinstance(cur, ast.Constant) and isinstance(cur.value, str):
                parts.append(cur.value)
            if parts:
                out.append("/".join(reversed(parts)))
    return out


ARCHIVE = "archive"  # openspec's archive directory under `openspec/changes/`: a container, never a change name


def repo_inputs(repo: Repo, path: Path) -> set[str]:
    """Repository files `path` names (D2.4, review fix 5): any string, or `Path(...) / "x" / "y"` chain, equal (after
    `./` / `../` pieces) to a tracked file or directory, or ending in one: the file, or every file under the
    directory; also an experiment / change directory named by its bare name. The package's own roots are left to the
    import graph."""
    try:
        tree = ast.parse(path.read_text())
    except (SyntaxError, UnicodeDecodeError):
        return set()
    files, dirs = repo.files(), repo.dirs() - set(NEVER_WHOLE)
    tops = {f.split("/")[1] for f in files if f.startswith("experiments/") and f.count("/") >= 2}
    # a change directory by its bare name: `openspec/changes/<name>/`, and an archived one one level deeper,
    # `openspec/changes/archive/<date-name>/` (DIAGNOSTICS 69, follow-up 2026-12-26: `archive` itself is never a change
    # name, else a bare "archive" string, e.g. the provenance key of `eval/bounded_rollout_orderer.py:88`, made the whole
    # archive tree an input of every test importing that module, ~170 files re-run by every archive)
    changes = {f.split("/")[2] for f in files if f.startswith("openspec/changes/") and f.count("/") >= 3} - {ARCHIVE}
    archived = {f.split("/")[3] for f in files if f.startswith(f"openspec/changes/{ARCHIVE}/") and f.count("/") >= 4}
    tops |= changes | archived
    out: set[str] = set()
    chains = _path_chains(tree)
    pieces = {x for c in chains for x in c.split("/")}  # a chain's pieces name only what the chain names
    for s in _strings(tree) + chains:
        parts = [x for x in s.strip().split("/") if x not in ("", ".", "..")]
        for k in range(len(parts)):  # the literal or any tail of it that is a tracked path
            cand = "/".join(parts[k:])
            if cand in files:
                out.add(cand)
                break
            if cand in dirs and "/" in cand:  # a top-level directory alone ("experiments") is a chain's piece
                out.update(f for f in files if f.startswith(cand + "/"))
                break
        if s in tops and s not in pieces:
            out.update(f for f in files if f.startswith(f"experiments/{s}/") or f.startswith(f"openspec/changes/{s}/")
                       or f.startswith(f"openspec/changes/{ARCHIVE}/{s}/"))
    return out


def tests_data_inputs(repo: Repo) -> dict[str, set[str]]:
    """Review fix 1, D2.3 applied to the tests directory: a data file under it is an input of every test file that
    names its base name; one nobody names, of every test file under its directory."""
    tests_rel = repo.rel(repo.tests)
    data = sorted(p for p in repo.files() if p.startswith(tests_rel + "/") and not p.endswith(".py")
                  and Path(p).name != repo.ledger.name)
    tfiles = {repo.rel(t): t.read_text(errors="ignore") for t in test_files(repo)}
    out: dict[str, set[str]] = {t: set() for t in tfiles}
    for d in data:
        named = [t for t, text in tfiles.items() if Path(d).name in text]
        if not named:
            ddir = str(Path(d).parent)
            named = [t for t in tfiles if t.startswith(ddir + "/")]
        for t in named:
            out[t].add(d)
    return out


LOCK = "tokenomics/requirements.lock"  # the one lock the VM and the workers install from (scripts/env/install.sh)
_PY_CACHE: dict[str, str] = {}


def python_minor(python: str) -> str:
    """The Python minor version of the interpreter the suite runs with (review fix 6)."""
    if python not in _PY_CACHE:
        p = subprocess.run([python, "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
                           capture_output=True, text=True, check=True)
        _PY_CACHE[python] = p.stdout.strip()
    return _PY_CACHE[python]


def lock_pins(repo: Repo) -> list[str]:
    """`name==version` of every pin in the lock: the project's dependency closure as the lock resolves it (the
    director's ruling on the venv: not what happens to be installed, so an extra tool on a machine changes nothing)."""
    f = repo.root / LOCK
    if not f.exists():
        return []
    return sorted(ln.split("#")[0].strip() for ln in f.read_text().splitlines()
                  if "==" in ln.split("#")[0] and not ln.lstrip().startswith("#"))


def env_string(repo: Repo) -> str:
    """Python minor, architecture and the lock's pins (or, without a lock, the dependency files' blob ids)."""
    pins = lock_pins(repo)
    deps = ";".join(pins) if pins else "; ".join(f"{f}={current_blob(repo, f)}" for f in ENV_FILES
                                                  if (repo.root / f).exists())
    return f"python {python_minor(repo.python)}; arch {platform.machine()}; {deps}"


# --- inputs and digests ---


@dataclass
class Graph:
    mods: dict[str, Path]
    graph: dict[str, set[str]]
    data: dict[str, set[str]]
    repo_named: dict[str, set[str]]
    test_data: dict[str, set[str]]


def build_graph(repo: Repo) -> Graph:
    mods = package_modules(repo)
    graph = {m: imports_of(p, m, mods) for m, p in mods.items()}
    return Graph(mods, graph, data_inputs(repo, mods), {m: repo_inputs(repo, p) for m, p in mods.items()},
                 tests_data_inputs(repo))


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
    out.update(g.test_data.get(repo.rel(test), ()))
    out.update(f for f in (LOCK, *ENV_FILES) if (repo.root / f).exists())  # so `--since` sees a lock change too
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


LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"


def is_lfs_pointer(repo: Repo, path: str) -> bool:
    """True when `path` is held on this machine as a git-lfs pointer, not its content."""
    f = repo.root / path
    try:
        with f.open("rb") as fh:
            return f.is_file() and f.stat().st_size < 1024 and fh.read(len(LFS_POINTER)) == LFS_POINTER
    except OSError:
        return False


def needs_content(repo: Repo, tests: list[str], now: dict[str, tuple[str, set[str]]]) -> dict[str, list[str]]:
    """Test files one of whose inputs is held here as an LFS pointer (the director's ruling for 1.3, design.md D5): a
    local run never plays them; they go to the worker set. test file -> its pointer inputs."""
    out = {}
    for t in tests:
        ptr = sorted(p for p in now[t][1] if is_lfs_pointer(repo, p))
        if ptr:
            out[t] = ptr
    return out


def lfs_tracked(repo: Repo, paths: set[str]) -> set[str]:
    """The paths among `paths` that git stores through the LFS filter (`.gitattributes`)."""
    if not paths:
        return set()
    out = subprocess.run(["git", "-C", str(repo.root), "check-attr", "filter", "--stdin"], input="\n".join(sorted(paths)),
                         capture_output=True, text=True, check=True).stdout
    return {ln.split(": filter: ")[0] for ln in out.splitlines() if ln.endswith(": filter: lfs")}


def lfs_inputs(repo: Repo, tests: list[str], now: dict[str, tuple[str, set[str]]]) -> set[str]:
    """The LFS files that are inputs of `tests`: what a worker must hold as content to play them (1.3 review 1)."""
    return lfs_tracked(repo, set().union(*(now[t][1] for t in tests)) if tests else set())


def merge_ledger(repo: Repo, other: dict, now: dict[str, tuple[str, set[str]]]) -> dict:
    """Merge a ledger written elsewhere into this one (1.3 review nit): per test file keep the entry whose digest is the
    present one (when both are, the later date); an entry neither side holds green stays as it was here."""
    mine = load_ledger(repo)
    for t, e in other.get("files", {}).items():
        cur = mine["files"].get(t)
        d = now.get(t, ("", set()))[0]
        if cur is None or (e.get("digest") == d and (cur.get("digest") != d or e.get("date", "") > cur.get("date", ""))):
            mine["files"][t] = e
    return mine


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
    if out:
        return out
    moved = moved_data_inputs(repo, test, entry["commit"])
    return moved or ["(inputs as at the ledger's commit; the input set itself changed)"]


def data_inputs_at(repo: Repo, rev: str, mods: dict[str, Path]) -> dict[str, set[str]]:
    """`data_inputs` as the tree at `rev` had it: the package data files tracked at `rev` and today's modules' texts at
    `rev` (a module absent there names nothing), under the same naming rule (DIAGNOSTICS 69)."""
    pkg_rel = repo.rel(repo.pkg)
    tree = blobs_at(repo, rev)
    data = [p for p in tree if p.startswith(pkg_rel + "/") and Path(p).suffix in DATA_SUFFIXES and not p.endswith(".py")]
    rels = {m: repo.rel(p) for m, p in mods.items()}
    want = [r for r in rels.values() if r in tree]
    texts: dict[str, str] = {}
    if want:
        proc = subprocess.run(["git", "-C", str(repo.root), "cat-file", "--batch"], capture_output=True, check=True,
                              input="".join(f"{rev}:{r}\n" for r in want).encode())
        buf, i = proc.stdout, 0
        for r in want:
            nl = buf.index(b"\n", i)
            size = int(buf[i:nl].split()[2])
            texts[r] = buf[nl + 1:nl + 1 + size].decode(errors="ignore")
            i = nl + 1 + size + 1
    src = {m: texts.get(r, "") for m, r in rels.items()}
    out: dict[str, set[str]] = {m: set() for m in mods}
    for d in data:
        named = [m for m, text in src.items() if Path(d).name in text]
        if not named:
            pdir = (repo.root / d).parent
            while not (pdir / "__init__.py").exists() and pdir != repo.pkg.parent:
                pdir = pdir.parent
            named = [m for m, p in mods.items() if pdir in p.resolve().parents or p.resolve().parent == pdir]
        for m in named:
            out[m].add(d)
    return out


def moved_data_inputs(repo: Repo, test: str, rev: str) -> list[str]:
    """The package data files that joined or left `test`'s inputs since `rev` with no blob changed: a data file's
    owner changed (a module began or stopped naming it; DIAGNOSTICS 69). Today's import closure, both ownerships."""
    g = build_graph(repo)
    mods = closure(imports_of(repo.root / test, None, g.mods), g.graph)
    at = data_inputs_at(repo, rev, g.mods)
    now_d = set().union(*(g.data[m] for m in mods)) if mods else set()
    old_d = set().union(*(at[m] for m in mods)) if mods else set()
    return ([f"data input left (now owned elsewhere): {p}" for p in sorted(old_d - now_d)] +
            [f"data input joined: {p}" for p in sorted(now_d - old_d)])


# --- running ---


def play(repo: Repo, tests: list[str], workers: int, log: Callable[[str], None] = print) -> dict[str, dict]:
    """Each test file in its own pytest process, longest recorded first, `workers` side by side."""
    led = load_ledger(repo)["files"]
    order = sorted(tests, key=lambda t: -led.get(t, {}).get("seconds", 60.0))
    cwd = repo.tests.parent
    base = Path(os.environ.get("SUITE_BASETEMP", "/var/tmp/suite-pt"))
    base.mkdir(parents=True, exist_ok=True)  # pytest's --basetemp needs its parent (first ledger run: every tmp_path)

    def one(t: str) -> tuple[str, dict]:
        t0 = time.time()
        p = subprocess.run([repo.python, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                            f"--basetemp={base / Path(t).stem}", str(repo.root / t)], cwd=cwd,
                           capture_output=True, text=True, env=os.environ | {"OMP_NUM_THREADS": "1"})
        logdir = os.environ.get("SUITE_LOGDIR")
        if logdir:  # every file's whole pytest output, as the worker suite keeps it
            Path(logdir).mkdir(parents=True, exist_ok=True)
            (Path(logdir) / f"{Path(t).stem}.log").write_text(p.stdout + p.stderr)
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


def cpu_model() -> str:
    """The host's CPU model, recorded on each ledger entry as a fact (the director's ruling: never in the digest)."""
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.lower().startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def greenable(r: dict, prev: dict | None) -> bool:
    """A played file may turn green when it passed (rc 0, or 5 = nothing collected), did not skip every test it
    collected, and skipped no more than at its last `full` run (review fix 3)."""
    if r["rc"] not in (0, 5):
        return False
    if r["skipped"] and not r["passed"]:
        return False
    full = (prev or {}).get("full_skipped")
    return full is None or r["skipped"] <= full


def record(repo: Repo, results: dict[str, dict], now: dict[str, tuple[str, set[str]]], full: bool = False) -> list[str]:
    """Write the ledger entries of the files that may turn green; returns the files that passed but may not."""
    doc = load_ledger(repo)
    head = repo.git("rev-parse", "HEAD").strip()
    dirty = bool(repo.dirty())
    env = env_string(repo)
    refused = []
    for t, r in results.items():
        prev = doc["files"].get(t)
        if r["rc"] in (0, 5) and not greenable(r, None if full else prev):
            refused.append(t)
            continue
        if r["rc"] in (0, 5):
            last_full = r["skipped"] if full else (prev or {}).get("full_skipped")
            doc["files"][t] = {"full_skipped": last_full} if last_full is not None else {}
            doc["files"][t] |= {"digest": now[t][0], "commit": head, "dirty": dirty, "passed": r["passed"],
                               "skipped": r["skipped"], "deselected": r["deselected"], "seconds": r["seconds"],
                               "arch": platform.machine(), "cpu": cpu_model(),
                               "server_type": os.environ.get("SUITE_SERVER_TYPE", "local"), "env": env,
                               "date": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    save_ledger(repo, doc)
    return refused


def main(argv: list[str] | None = None, repo: Repo | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("mode", choices=("affected", "run", "check", "full", "lfs-inputs", "merge"))
    ap.add_argument("--of", choices=("run", "full"), default="run", help="lfs-inputs: of the affected set or of all")
    ap.add_argument("--ledger", help="merge: a ledger file written on another machine")
    ap.add_argument("--since", help="affected: compare the inputs with this revision instead of the ledger")
    ap.add_argument("--why", help="affected: name the changed inputs of this test file")
    ap.add_argument("--only-fast", type=float, help="run: only files whose recorded seconds are at most this")
    ap.add_argument("--workers", type=int, default=1, help="side-by-side pytest processes (1 on the VM, D5)")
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
        held = needs_content(repo, sel, now)
        for t in sel:
            print(f"{t}\t{led.get(t, {}).get('seconds', '?')}" + ("\tneeds_content" if t in held else ""))
        print(f"[suite] {len(sel)} of {len(now)} test files, "
              f"{sum(led.get(t, {}).get('seconds', 0.0) for t in sel):.0f} recorded CPU-s", file=sys.stderr)
        return 0
    if a.mode == "lfs-inputs":
        tests = not_green(repo, now) if a.of == "run" else sorted(now)
        print("\n".join(sorted(lfs_inputs(repo, tests, now))))
        return 0
    if a.mode == "merge":
        save_ledger(repo, merge_ledger(repo, json.loads(Path(a.ledger).read_text()), now))
        print(f"[suite] merged {a.ledger}", file=sys.stderr)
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
        held = needs_content(repo, sel, now)  # never played here: their inputs are LFS pointers on this machine
        res = play(repo, [t for t in sel if t not in held], a.workers)
        refused = record(repo, res, now)
        bad = [t for t, r in res.items() if r["rc"] not in (0, 5)] + refused
        print(f"[suite] played {len(res)}, failed {len(bad)} (incl. not greened: skipped all or more than at the "
              f"last full run {refused}): {bad}", file=sys.stderr)
        for t, ptr in held.items():
            print(f"needs_content\t{t}\t{','.join(ptr[:3])}{' …' if len(ptr) > 3 else ''}")
        if held:
            print(f"[suite] {len(held)} file(s) need LFS content (needs_content): the worker set", file=sys.stderr)
        return 0 if not bad and not held else (1 if bad else 4)
    green_before = set(now) - set(not_green(repo, now))
    res = play(repo, sorted(now), a.workers)
    refused = record(repo, res, now, full=True)
    if refused:
        print(f"[suite] full: not greened (every collected test skipped): {refused}", file=sys.stderr)
    bad = [t for t, r in res.items() if r["rc"] not in (0, 5)]
    misses = sorted(set(bad) & green_before)
    print(f"[suite] full: played {len(res)}, failed {len(bad)}: {bad}", file=sys.stderr)
    if misses:
        print(f"[suite] SELECTION MISS (green by the ledger, failing now): {misses}", file=sys.stderr)
        return 3
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
