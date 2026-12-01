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
    "tokenomics/tokenomics/sub/unnamed.sql": "select 1;\n",
    "tokenomics/tokenomics/e.py": "import importlib\nM = importlib.import_module('tokenomics.sub.d')\n",
    "tokenomics/tests/conftest.py": "",
    "tokenomics/tests/test_a.py": "from tokenomics import a\n",
    "tokenomics/tests/test_d.py": "from tokenomics.sub import d\n",
    "tokenomics/tests/test_e.py": "import tokenomics.e\n",
    "tokenomics/tests/test_cli.py": "CMD = ['python', '-m', 'tokenomics.sub.d']\n",
    "tokenomics/tests/test_exp.py": "P = 'experiments/EXP-0001-x/artifacts/f.json'\n",
    "tokenomics/tests/test_dir.py": "from pathlib import Path\nP = Path('..') / 'experiments' / 'EXP-0002-y'\n",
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
    assert affected(tree) == {Path(t).stem for t in FILES if "/tests/test_" in t}
    monkeypatch.undo()
    edit(tree, "tokenomics/tests/conftest.py", "X = 1\n")
    assert affected(tree) == {Path(t).stem for t in FILES if "/tests/test_" in t}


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
    r = repo(tree)
    env = {"PYTHONPATH": str(tree / "tokenomics")}
    import os
    old = os.environ.get("PYTHONPATH")
    os.environ.update(env)
    try:
        assert S.main(["run", "--workers", "1"], r) == 1
    finally:
        if old is None:
            os.environ.pop("PYTHONPATH")
        else:
            os.environ["PYTHONPATH"] = old
    led = json.loads(r.ledger.read_text())["files"]
    assert affected(tree) == {"test_d"} and led["tokenomics/tests/test_a.py"]["passed"] == 2
