"""add-gate-v4 step 0: which source a frozen pre-registration hashes, recorded while every pin check runs.

Every `prereg_problems()` (and `code_fingerprints()`) in the package is called once with `inspect.getsource`,
`Path.read_bytes` / `read_text` and `open` instrumented; each hashed object (module, qualified name) and each file
read is recorded against the module whose check read it. Read-only: nothing is written but the report.
Run from tokenomics/: OMP_NUM_THREADS=1 ../.venv/bin/python ../openspec/changes/add-gate-v4/notes/pin_probe.py OUT.json
"""
from __future__ import annotations

import builtins
import collections
import importlib
import inspect
import json
import pathlib
import sys
import time
import traceback

PKG = pathlib.Path(__file__).resolve().parents[4] / "tokenomics" / "tokenomics"
CUR: list[str] = ["?"]
SEEN: dict[str, set] = collections.defaultdict(set)

_getsource, _rb, _rt, _open = inspect.getsource, pathlib.Path.read_bytes, pathlib.Path.read_text, builtins.open


def _name(obj: object) -> str:
    mod = getattr(obj, "__module__", None) or getattr(inspect.getmodule(obj), "__name__", "?")
    if inspect.ismodule(obj):
        return f"{obj.__name__} (whole module)"
    return f"{mod}.{getattr(obj, '__qualname__', getattr(obj, '__name__', repr(obj)))}"


def getsource(obj: object) -> str:
    SEEN[CUR[0]].add(("src", _name(obj)))
    return _getsource(obj)


def _file(p: object) -> None:
    s = str(p)
    if "/tokenomics/" in s and (s.endswith(".py") or s.endswith(".sql") or s.endswith(".json")):
        SEEN[CUR[0]].add(("file", s.split("/tokenomics/tokenomics/")[-1]))


def read_bytes(self: pathlib.Path) -> bytes:
    _file(self)
    return _rb(self)


def read_text(self: pathlib.Path, *a: object, **k: object) -> str:
    _file(self)
    return _rt(self, *a, **k)


def open_(f: object, mode: str = "r", *a: object, **k: object):  # type: ignore[no-untyped-def]
    if "r" in mode and isinstance(f, (str, pathlib.Path)):
        _file(f)
    return _open(f, mode, *a, **k)


inspect.getsource = getsource  # type: ignore[assignment]
pathlib.Path.read_bytes = read_bytes  # type: ignore[assignment]
pathlib.Path.read_text = read_text  # type: ignore[assignment]
builtins.open = open_  # type: ignore[assignment]

if __name__ == "__main__":
    sys.path.insert(0, str(PKG.parent))
    mods = sorted({".".join(("tokenomics", *p.relative_to(PKG).with_suffix("").parts)) for p in PKG.rglob("*.py")
                   if "def prereg_problems" in _rt(p) or "def code_fingerprints" in _rt(p)})
    status = {}
    for m in mods:
        CUR[0] = m
        t = time.time()
        try:
            mod = importlib.import_module(m)
            out = []
            for fn in ("prereg_problems", "code_fingerprints"):
                f = getattr(mod, fn, None)
                if f is None:
                    continue
                if any(p.default is inspect._empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                       for p in inspect.signature(f).parameters.values()):
                    out.append(f"{fn}: needs arguments, not called")
                    continue
                r = f()
                if fn == "prereg_problems":
                    out.append(f"prereg_problems: {len(r)} problem(s)" + (f" {r[:2]}" if r else ""))
            status[m] = {"ok": out, "seconds": round(time.time() - t, 1)}
        except BaseException as e:  # noqa: BLE001 - a module's failure is recorded, the probe goes on
            status[m] = {"error": f"{type(e).__name__}: {str(e)[:200]}",
                         "where": traceback.format_exc().splitlines()[-3:]}
        print(m, status[m], flush=True)
    rep = {"status": status, "seen": {k: sorted(map(list, v)) for k, v in SEEN.items()}}
    _open(sys.argv[1], "w").write(json.dumps(rep, indent=1))
