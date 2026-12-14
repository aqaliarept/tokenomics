"""add-gate-v4 3.2 (the preview): its side-effect parameter file = **v3 + working_capacity, preview only, never a
frozen v4 file**: gate v3's packaged file with the v4 run-down measure (`run_down_measure = working_capacity`,
ADR-0077) added and the name marked. The preview is a dry report: no v4 file exists before the screen (step 4) writes
one; X / Y and the margins are v3's (X / Y monitored only).

    python make_params.py OUT"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tokenomics.eval import gate as G
from tokenomics.eval.registry import REGISTRY_V3


def main(out: str) -> None:
    d = json.loads((REGISTRY_V3.parent / "side_effect_params_v3.json").read_text())
    d.pop("content_hash")
    d["name"] = "side-effect-params-v3-working-capacity-preview-only"
    d[G.RUN_DOWN_MEASURE_FIELD] = G.WORKING_CAPACITY
    d["content_hash"] = G.content_hash(d)
    Path(out).write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
    p = G.load_side_effect_params(out)
    print(p.version, p.run_down_measure, p.name)


if __name__ == "__main__":
    main(sys.argv[1])
