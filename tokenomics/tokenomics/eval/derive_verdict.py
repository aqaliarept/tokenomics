"""add-run-down-tie-reference 2.1 (D4): a recorded verdict derived again under another side-effect parameter file
from its recorded rows, no play: a gate report (`spec.json` + `episodes.csv` + `reference.csv`, as `gate --mode
recompute` reads them) or a development read by reuse (`rows.jsonl` against EXP-0190's member rows, as
`eval/buffer_check.read_report`). The other file must be the recorded one but for `run_down_reference` (v4.1 = v4 +
the field, the same `screened_on`), and the recorded parameters must reproduce the recorded verdict first. Written
into a directory of its own: `verdict.json` (the derived verdict) and `derived.json` (the source and file hashes, the
verdict, and per cell the run-down ratio under both files; every other clause value is checked unchanged).

    python -m tokenomics.eval.derive_verdict --kind report|read --source DIR --params P --out-dir D"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

FORMAT = "derived-verdict-v1"
ONLY_FIELD = "run_down_reference"
RUN_DOWN_KEYS = ("run_down_ratio", "reference_run_down", "reference_projected", "projected_ratio", "passed",
                 "run_down_passed")


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _params_differ_only_by_field(recorded: Mapping[str, Any], other: Mapping[str, Any]) -> list[str]:
    a = {k: v for k, v in recorded.items() if k not in ("content_hash", "name")}
    b = {k: v for k, v in other.items() if k not in ("content_hash", "name", ONLY_FIELD)}
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def report_verdicts(src: Path, other: Path) -> tuple[Any, Any, dict[str, Any]]:
    """A gate report's verdict rebuilt as its recompute does, under its own parameters and under `other`."""
    from . import gate_cli as g
    from .gate import compute_report, params_from_dict
    from .roster import roster_from_dict

    rec = g.recompute_details(src)
    if rec.status != "valid" or not rec.ok:
        raise ValueError(f"{src}: the recorded verdict does not recompute (status {rec.status}, ok {rec.ok})")
    spec = json.loads((src / "spec.json").read_text())
    pins = spec["pins"]
    od = json.loads(Path(other).read_text())
    diff = _params_differ_only_by_field(spec["side_effect_params"], od)
    if diff:
        raise ValueError(f"{other} differs from {src}'s parameters beyond {ONLY_FIELD}: {diff}")
    params = params_from_dict(od)
    roster = roster_from_dict(spec["roster"])
    rows = g.read_rows(src / "episodes.csv") + g.read_rows(src / g.REFERENCE_FILE)
    grid = pins["grid"]
    report = compute_report(rows, roster, params, pins["registry_version"], guard_worlds=g.grid_guards(grid),
                            world_family=g.grid_families(grid) if params.per_family else None,
                            overlap_worlds=pins.get("overlap_worlds", ()))
    return rec.report, report, {"kind": "report", "spec_sha256": _sha(src / "spec.json"),
                                "episodes_sha256": _sha(src / "episodes.csv")}


def read_verdicts(src: Path, other: Path) -> tuple[Any, Any, dict[str, Any]]:
    """A development read by reuse's verdict under the v4 file (equal to its recorded `verdict.json` but for `kind`)
    and under `other`."""
    from . import buffer_check as B
    from .gate import PARAMS_V4

    rows = [json.loads(x) for x in (src / "rows.jsonl").read_text().splitlines() if x.strip()]
    pins = json.loads((src / "plan.json").read_text())["pins"]
    diff = _params_differ_only_by_field(json.loads(Path(PARAMS_V4).read_text()), json.loads(Path(other).read_text()))
    if diff:
        raise ValueError(f"{other} differs from the v4 parameters beyond {ONLY_FIELD}: {diff}")
    base = B.read_report(rows, pins["sizes"])
    recorded = json.loads((src / B.VERDICT_FILE).read_text())
    if json.loads(B.verdict_text(base)) != recorded:
        raise ValueError(f"{src}: the recorded verdict does not rebuild under the v4 parameters")
    return base, B.read_report(rows, pins["sizes"], params=Path(other)), {
        "kind": "read", "rows_sha256": _sha(src / "rows.jsonl"), "plan_sha256": _sha(src / "plan.json")}


def _cells(report: Any) -> dict[str, dict[str, Any]]:
    out = {}
    for kind, cells in (("gate", report.regimes), ("guard", report.guards or ())):
        for c in cells:
            out[f"{kind}_{c.size}_{c.regime}"] = json.loads(json.dumps(c.__dict__, default=list))
    return out


def derive(kind: str, src: Path, other: Path, out: Path) -> dict[str, Any]:
    """Both verdicts, the per-cell run-down ratios, and the check that nothing but the run-down guard moved."""
    base, new, meta = (report_verdicts if kind == "report" else read_verdicts)(Path(src), Path(other))
    cb, cn = _cells(base), _cells(new)
    moved = []
    for k in cb:
        for f, v in cb[k].items():
            if f not in RUN_DOWN_KEYS and cn[k].get(f) != v:
                moved.append(f"{k}.{f}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict.json").write_text(new.to_json())
    doc = {"format": FORMAT, "source": str(src), "params": {"name": json.loads(Path(other).read_text())["name"],
                                                            "sha256": _sha(Path(other))},
           **meta, "overall": {"recorded": base.overall, "derived": new.overall},
           "failing_clauses": {"recorded": list(base.failing_clauses), "derived": list(new.failing_clauses)},
           "run_down_ratio": {k: {"recorded": cb[k].get("run_down_ratio"), "derived": cn[k].get("run_down_ratio")}
                              for k in sorted(cb)},
           "other_values_moved": moved}
    (out / "derived.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tokenomics.eval.derive_verdict", allow_abbrev=False)
    ap.add_argument("--kind", choices=("report", "read"), required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    doc = derive(a.kind, Path(a.source), Path(a.params), Path(a.out_dir))
    print(f"[derive] {a.source}: {doc['overall']} failing {doc['failing_clauses']['derived']}; moved "
          f"{doc['other_values_moved'] or 'none'}")
    for k, v in doc["run_down_ratio"].items():
        print(f"  {k}: run-down {v['recorded']} -> {v['derived']}")
    return 0 if not doc["other_values_moved"] else 2


if __name__ == "__main__":
    sys.exit(main())
