"""The affected-test selector (add-affected-test-selection task 1.1, design.md D2-D4) on a synthetic git tree."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("suite", Path(__file__).resolve().parents[1] / "suite.py")
S = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
sys.modules["suite"] = S
spec.loader.exec_module(S)  # type: ignore[union-attr]

FILES = {
    "tokenomics/pyproject.toml": "[project]\nname = 'tokenomics'\n",
    "tokenomics/tokenomics/__init__.py": "",
    "tokenomics/tokenomics/a.py": "from . import b\n",
    "tokenomics/tokenomics/b.py": "import tokenomics.c\nX = 1\n",
    "tokenomics/tokenomics/c.py": "NAME = 'table.json'\n",
    "tokenomics/tokenomics/table.json": "{}\n",
    "tokenomics/tokenomics/sub/__init__.py": "",
    "tokenomics/tokenomics/sub/d.py": "Y = 2\n",
    "tokenomics/tokenomics/uses.py": "import json\nimport pytest\n",
    "tokenomics/tokenomics/sub/unnamed.sql": "select 1;\n",
    "tokenomics/tokenomics/e.py": "import importlib\nM = importlib.import_module('tokenomics.sub.d')\n",
    "tokenomics/tests/conftest.py": "",
    "tokenomics/tests/test_a.py": "from tokenomics import a\n",
    "tokenomics/tests/test_d.py": "from tokenomics.sub import d\n",
    "tokenomics/tests/test_e.py": "import tokenomics.e\n",
    "tokenomics/tests/test_cli.py": "CMD = ['python', '-m', 'tokenomics.sub.d']\n",
    "tokenomics/tests/test_exp.py": "P = 'experiments/EXP-0001-x/artifacts/f.json'\n",
    "tokenomics/tests/test_dir.py": "from pathlib import Path\nP = Path('..') / 'experiments' / 'EXP-0002-y'\n",
    "tokenomics/tokenomics/sub2/__init__.py": "from . import heavy\n",
    "tokenomics/tokenomics/sub2/heavy.py": "H = 1\n",
    "tokenomics/tokenomics/sub2/leaf.py": "L = 1\n",
    "tokenomics/tests/test_leaf.py": "from tokenomics.sub2 import leaf\n",
    "tokenomics/tests/test_golden.py": "G = 'golden.json'\n",
    "tokenomics/tests/data/golden.json": "{}\n",
    "tokenomics/tests/fixtures/loose.json": "{}\n",
    "tokenomics/tests/fixtures/test_fx.py": "X = 1\n",
    "tokenomics/tests/test_glossary.py": "from pathlib import Path\nG = Path(__file__).parents[2] / 'GLOSSARY.md'\nD = Path('x') / 'docs' / 'adr'\n",
    "GLOSSARY.md": "g\n",
    "docs/adr/0001.md": "a\n",
    "experiments/EXP-0001-x/artifacts/f.json": "1\n",
    "experiments/EXP-0002-y/RESULT.md": "r\n",
}


def _git(root: Path, *a: str) -> None:
    subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    for rel, text in FILES.items():
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(tmp_path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "base")
    return tmp_path


def repo(root: Path) -> "S.Repo":
    return S.Repo(root, root / "tokenomics" / "tokenomics", root / "tokenomics" / "tests",
                  root / "tokenomics" / "tests" / "suite_ledger.json")


def green_all(root: Path) -> None:
    """A ledger holding every test file green at the present tree."""
    r = repo(root)
    now = S.digests(r)
    S.record(r, {t: {"rc": 0, "passed": 1, "skipped": 0, "deselected": 0, "seconds": 1.0} for t in now}, now)
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "ledger")


def affected(root: Path) -> set[str]:
    r = repo(root)
    return {Path(t).stem for t in S.not_green(r, S.digests(r))}


def edit(root: Path, rel: str, text: str, commit: bool = True) -> None:
    (root / rel).write_text(text)
    if commit:
        _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-am", "edit")


def test_a_complete_ledger_checks(tree: Path) -> None:
    green_all(tree)
    assert affected(tree) == set() and S.main(["check"], repo(tree)) == 0


def test_an_import_chain_and_a_relative_import(tree: Path) -> None:
    """test_a -> a (relative `from . import b`) -> b (`import tokenomics.c`) -> c: an edit of c reaches test_a only."""
    green_all(tree)
    edit(tree, "tokenomics/tokenomics/c.py", "NAME = 'table.json'\nZ = 3\n")
    assert affected(tree) == {"test_a"}
    assert S.main(["check"], repo(tree)) == 2


def test_import_module_and_a_dash_m_command_line(tree: Path) -> None:
    green_all(tree)
    edit(tree, "tokenomics/tokenomics/sub/d.py", "Y = 3\n")
    assert affected(tree) == {"test_d", "test_e", "test_cli"}


def test_a_named_data_file_and_an_unnamed_one(tree: Path) -> None:
    """table.json is named by c (-> test_a); unnamed.sql belongs to every module under sub/ (-> d's tests)."""
    green_all(tree)
    edit(tree, "tokenomics/tokenomics/table.json", '{"a": 1}\n')
    assert affected(tree) == {"test_a"}
    green_all(tree)
    edit(tree, "tokenomics/tokenomics/sub/unnamed.sql", "select 2;\n")
    assert affected(tree) == {"test_d", "test_e", "test_cli"}


def test_repository_path_literals(tree: Path) -> None:
    """A file path literal, and a directory named by its experiment name (every tracked file under it)."""
    green_all(tree)
    edit(tree, "experiments/EXP-0001-x/artifacts/f.json", "2\n")
    assert affected(tree) == {"test_exp"}
    green_all(tree)
    edit(tree, "experiments/EXP-0002-y/RESULT.md", "s\n")
    assert affected(tree) == {"test_dir"}


def test_an_uncommitted_edit_and_a_new_file_count(tree: Path) -> None:
    green_all(tree)
    edit(tree, "tokenomics/tokenomics/b.py", "import tokenomics.c\nX = 2\n", commit=False)
    assert affected(tree) == {"test_a"}
    (tree / "tokenomics/tests/test_new.py").write_text("import tokenomics.c\n")
    assert "test_new" in affected(tree)


def test_the_environment_and_a_conftest(tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    green_all(tree)
    monkeypatch.setattr(S.platform, "machine", lambda: "aarch64-other")
    assert affected(tree) == {Path(t).stem for t in FILES if "/tests/" in t and Path(t).name.startswith("test_")}
    monkeypatch.undo()
    edit(tree, "tokenomics/tests/conftest.py", "X = 1\n")
    assert affected(tree) == {Path(t).stem for t in FILES if "/tests/" in t and Path(t).name.startswith("test_")}


def test_since_and_why(tree: Path) -> None:
    green_all(tree)
    base = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    edit(tree, "tokenomics/tokenomics/c.py", "NAME = 'table.json'\nZ = 4\n")
    r = repo(tree)
    now = S.digests(r)
    assert {Path(t).stem for t in S.affected_since(r, base, now)} == {"test_a"}
    assert S.why(r, "tokenomics/tests/test_a.py", now) == ["tokenomics/tokenomics/c.py"]


def test_run_plays_only_the_affected_files_and_writes_the_ledger(tree: Path) -> None:
    """`run` with a real pytest: an affected passing file becomes green; a failing one stays out of the ledger."""
    for t in ("test_a", "test_d"):
        p = tree / f"tokenomics/tests/{t}.py"
        p.write_text(p.read_text() + "\ndef test_ok():\n    assert True\n")
    green_all(tree)
    (tree / "tokenomics/tests/test_d.py").write_text("from tokenomics.sub import d\n\ndef test_bad():\n    assert False\n")
    p = tree / "tokenomics/tests/test_a.py"
    p.write_text(p.read_text() + "\ndef test_ok2():\n    assert True\n")  # affected and passing
    p = tree / "tokenomics/tests/test_a.py"  # a tmp_path test under a basetemp parent that does not exist yet
    r = repo(tree)
    env = {"PYTHONPATH": str(tree / "tokenomics"), "SUITE_BASETEMP": str(tree.parent / "fresh" / "pt")}
    p.write_text(p.read_text() + "\ndef test_tmp(tmp_path):\n    assert tmp_path.exists()\n")
    import os
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        assert S.main(["run", "--workers", "1"], r) == 1
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k)
            else:
                os.environ[k] = v
    led = json.loads(r.ledger.read_text())["files"]
    assert affected(tree) == {"test_d"} and led["tokenomics/tests/test_a.py"]["passed"] == 3


def test_review_1_test_owned_data_files(tree: Path) -> None:
    """A data file under the tests directory: named -> the naming test file; unnamed -> every test file under its
    directory."""
    green_all(tree)
    edit(tree, "tokenomics/tests/data/golden.json", '{"a": 1}\n')
    assert affected(tree) == {"test_golden"}
    green_all(tree)
    edit(tree, "tokenomics/tests/fixtures/loose.json", '{"b": 2}\n')
    assert affected(tree) == {"test_fx"}


def test_review_2_a_parent_packages_init_and_its_imports(tree: Path) -> None:
    """Importing tokenomics.sub2.leaf runs sub2/__init__.py, which imports heavy: an edit of heavy reaches test_leaf."""
    green_all(tree)
    edit(tree, "tokenomics/tokenomics/sub2/heavy.py", "H = 2\n")
    assert affected(tree) == {"test_leaf"}


def test_review_3_versions_and_vacuous_passes(tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Installed versions are inputs; a file that skipped all it collected, or more than at its last full run, is
    never greened."""
    green_all(tree)
    monkeypatch.setitem(S._PY_CACHE, repo(tree).python, "3.99")
    assert affected(tree) == {Path(t).stem for t in FILES if "/tests/" in t and Path(t).name.startswith("test_")}
    monkeypatch.undo()
    assert not S.greenable({"rc": 0, "passed": 0, "skipped": 3}, None)
    assert S.greenable({"rc": 0, "passed": 2, "skipped": 1}, {"full_skipped": 1})
    assert not S.greenable({"rc": 0, "passed": 2, "skipped": 2}, {"full_skipped": 1})
    r = repo(tree)
    now = S.digests(r)
    t = "tokenomics/tests/test_a.py"
    assert S.record(r, {t: {"rc": 0, "passed": 0, "skipped": 4, "deselected": 0, "seconds": 1.0}}, now) == [t]


def test_review_4_run_defaults_to_one_worker() -> None:
    import argparse  # noqa: F401
    src = (Path(__file__).resolve().parents[1] / "suite.py").read_text()
    assert '"--workers", type=int, default=1' in src


def test_review_5_any_tracked_path_and_path_chains(tree: Path) -> None:
    """A string naming GLOSSARY.md (through a Path chain), and a chain naming docs/adr (every file under it)."""
    green_all(tree)
    edit(tree, "GLOSSARY.md", "h\n")
    assert affected(tree) == {"test_glossary"}
    green_all(tree)
    edit(tree, "docs/adr/0001.md", "b\n")
    assert affected(tree) == {"test_glossary"}


def test_review_7_a_rename_entry_is_parsed(tree: Path) -> None:
    green_all(tree)
    _git(tree, "mv", "experiments/EXP-0002-y/RESULT.md", "experiments/EXP-0002-y/RESULT2.md")
    r = repo(tree)
    assert {"experiments/EXP-0002-y/RESULT2.md", "experiments/EXP-0002-y/RESULT.md"} <= r.dirty()
    assert all(not p.startswith(("R ", " R")) for p in r.dirty())


def test_the_environment_is_the_lock_not_what_is_installed(tree: Path) -> None:
    """The director's venv ruling: the environment holds the lock's pins (plus Python minor and arch); a pin change
    turns every file red, a package installed beside the lock changes nothing."""
    (tree / "tokenomics/requirements.lock").write_text("numpy==2.5.5  # via x\ntorch==2.15.0+cpu\n")
    _git(tree, "add", "-A")
    green_all(tree)
    r = repo(tree)
    assert "numpy==2.5.5;torch==2.15.0+cpu" in S.env_string(r)
    assert affected(tree) == set()  # whatever else this interpreter has installed
    base = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    edit(tree, "tokenomics/requirements.lock", "numpy==2.5.6  # via x\ntorch==2.15.0+cpu\n")
    every = {Path(t).stem for t in FILES if "/tests/" in t and Path(t).name.startswith("test_")}
    assert affected(tree) == every
    r = repo(tree)
    assert {Path(t).stem for t in S.affected_since(r, base, S.digests(r))} == every  # --since sees the lock too


def test_a_stat_dirty_filtered_file_hashes_to_its_committed_blob(tree: Path) -> None:
    """A file under a clean filter (as LFS) whose disk content is the smudged form and whose index stat is stale: it
    hashes through the filter to the committed blob, so the digest equals a machine where the file is clean."""
    _git(tree, "config", "filter.up.clean", "tr a-z A-Z")
    _git(tree, "config", "filter.up.smudge", "cat")
    (tree / ".gitattributes").write_text("experiments/EXP-0001-x/artifacts/*.json filter=up\n")
    edit(tree, "experiments/EXP-0001-x/artifacts/f.json", "big content\n", commit=False)
    _git(tree, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(tree, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "filtered")
    green_all(tree)
    f = tree / "experiments/EXP-0001-x/artifacts/f.json"
    f.write_text("big content\n")  # same content, new stat
    import os
    os.utime(f, (1, 1))
    r = repo(tree)
    committed = r.tracked()["experiments/EXP-0001-x/artifacts/f.json"]
    assert S.current_blob(r, "experiments/EXP-0001-x/artifacts/f.json") == committed
    assert affected(tree) == set()


def test_a_local_run_never_plays_a_file_whose_input_is_an_lfs_pointer(tree: Path) -> None:
    """The director's 1.3 ruling: a test file whose input is held here as an LFS pointer is listed under
    needs_content and not played; `run` exits 4 (the worker set), `check` stays digest-only."""
    green_all(tree)
    pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\nsize 10\n"
    edit(tree, "experiments/EXP-0001-x/artifacts/f.json", pointer)
    r = repo(tree)
    now = S.digests(r)
    held = S.needs_content(r, S.not_green(r, now), now)
    assert list(held) == ["tokenomics/tests/test_exp.py"]
    assert S.main(["run", "--workers", "1"], r) == 4
    assert S.main(["check"], r) == 2  # still not green: digest-only, it was not played


def test_each_ledger_entry_records_the_cpu_model_outside_the_digest(tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The director's ruling: the host's CPU model is a recorded fact on each entry, never part of the digest."""
    green_all(tree)
    r = repo(tree)
    led = json.loads(r.ledger.read_text())["files"]
    assert all(v["cpu"] for v in led.values())
    monkeypatch.setattr(S, "cpu_model", lambda: "Another CPU")
    assert affected(tree) == set()
