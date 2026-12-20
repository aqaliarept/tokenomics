"""Hindsight-baseline and verdict arithmetic of the measurement gate (design D6,
add-measurement-gate-harness; gate-harness "Hindsight-baseline arithmetic", "Gate report contents",
"Verdict is reproducible from rows"; agent-acceptance margin, no-losing-world, zero-death and
side-effect clauses).

Rows first, arithmetic pure: the driver (task 8.1) writes one `EpisodeRow` per (world, episode,
subject, replicate); everything the verdict says is a pure function of those rows plus the frozen
roster, side-effect parameters and registry version. The CSV round-trip is exact (floats are
written with `repr`), so `--mode recompute` rebuilds a report equal to the recorded one.

Decisions this module fixes (ARCHITECTURE.md §7.2):
- Only candidate episodes are judged. Roster rows feed the hindsight baseline and nothing else;
  a baseline's death or starvation is not a gate failure.
- Thresholds are inclusive: a ratio, `r_end` or fill rate exactly at its bar passes.
- Margins are judged per (economy size, regime): "train small, play large" requires every margin
  at each size, so a 12-producer surplus cannot hide a 42-producer shortfall. Every gate size
  (`roster.GATE_SIZES`, 12 and 42) must have both a calm and a shocked group; a group with no
  gating world FAILS its margin (no evidence is not a pass), so a report missing a size rejects.
- The input is the gate set only. A row at any other size (e.g. the 1000+ producer "future scale
  target", which agent-acceptance says SHALL NOT gate) is refused, not silently judged: such
  observations are reported outside this verdict.
- A zero-baseline world has no finite ratio. It is excluded from every clause (margins,
  no-losing-world, death and side-effect checks) and listed in the verdict as a non-gating
  observation; screening (8.2) should already have replaced it.
- Run-down with `r_start` or `r_end` None (unmeasurable) fails closed; `r_start == 0` passes
  arithmetically (`r_end >= X * 0`). A consumer whose fill rate is None ordered nothing and is not
  judged by starvation (side-effect-guards "Consumer that ordered nothing").
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from statistics import fmean, median
from typing import Collection, Iterable, Mapping, Sequence

from ..domain.shocks import shock_model_from_dict
from .resilience import ResilienceParams, ResilienceRow, resilience_rows
from .roster import GATE_SIZES, Roster, check_screened_on, content_hash, name_version_tag
from .seeding import replicate_mean

CALM = "calm"
SHOCKED = "shocked"
REGIMES = (CALM, SHOCKED)

# Acceptance bars (openspec/specs/agent-acceptance). X and Y are NOT here: they are frozen
# calibration outputs (design D4) and arrive through `SideEffectParams`.
CALM_MARGIN = 1.05
SHOCKED_MARGIN = 1.10
MARGINS = {CALM: CALM_MARGIN, SHOCKED: SHOCKED_MARGIN}
NO_LOSING_FLOOR = 1.0

CANDIDATE = "candidate"  # subject id of candidate rows; every other subject is a roster member id
# Shock-free twin rows (add-shocks-i-drift D10) carry subject `twin:<subject>`; only the candidate
# has twins. They pair with the candidate's rows and never enter the baseline or verdict arithmetic.
TWIN_PREFIX = "twin:"
TWIN = TWIN_PREFIX + CANDIDATE
# `env/shock_schedule.shock_digest(())`: sha256 of the canonical JSON "[]" of an empty schedule.
# Rows of a CSV written before shock digests existed (v1 reports, e.g. EXP-0045) read as this.
EMPTY_SHOCK_DIGEST = hashlib.sha256(b"[]").hexdigest()

# Clause names, in report order.
CALM_CLAUSE = "calm_margin"
SHOCKED_CLAUSE = "shocked_margin"
NO_LOSING_CLAUSE = "no_losing_world"
ZERO_DEATH_CLAUSE = "zero_death"
RUN_DOWN_CLAUSE = "run_down"
STARVATION_CLAUSE = "starvation"
CLAUSES = (
    CALM_CLAUSE, SHOCKED_CLAUSE, NO_LOSING_CLAUSE, ZERO_DEATH_CLAUSE, RUN_DOWN_CLAUSE,
    STARVATION_CLAUSE,
)
MARGIN_CLAUSE = {CALM: CALM_CLAUSE, SHOCKED: SHOCKED_CLAUSE}
# add-gate-v3 R8 (task 14.5): orders delivered in full are a guard. A clause of v3+ parameter sets only (the file's
# `full_orders_margin`, Z); v1 / v2 reports carry no such clause. Z = 0.95, fixed by the director after EXP-0148.
FULL_ORDERS_CLAUSE = "full_orders"
FULL_ORDERS_MARGIN = 0.95
# add-gate-v3 R9 (task 15.1): guard worlds (the v2 `sparse_wide` worlds of a v3 registry) are judged by no regression,
# per size and regime: the candidate's units are at least G times the hindsight baseline's. A clause of v3+ parameter
# sets that carry `no_regression_margin`; G = 0.98, fixed after EXP-0149 (R9 ruling 14), written in every v3 file.
NO_REGRESSION_CLAUSE = "no_regression"
NO_REGRESSION_MARGIN = 0.98  # fixed by the director on 2026-12-01 after EXP-0149 (R9 ruling 14)
# A guard cell decides on the equal-weight mean of its world ratios (as the units clause's `regime_ratio`); the
# pooled ratio Σ candidate units / Σ hindsight-baseline units is reported beside it, never deciding (R9 ruling 12).
NO_REGRESSION_AGGREGATIONS = ("world_mean", "pooled_units")
GUARD = "guard"  # the registry status of a guard world (`registry.GUARD`)
# add-gate-v3 R11 (ADR-0072): run-down and starvation as paired guards. With `run_down_margin` and `worst_fill_margin`
# in a v3 parameter file, the clauses `run_down_ratio` / `worst_fill_ratio` decide (per world-episode the candidate's
# statistic over the hindsight-baseline member's, capped at 1; mean over a world's episodes; equal-weight mean over a
# cell's gating worlds, gate and guard cells apart; at least the margin), and X / Y are monitored, never deciding.
RUN_DOWN_RATIO_CLAUSE = "run_down_ratio"
WORST_FILL_RATIO_CLAUSE = "worst_fill_ratio"
PAIRED_GUARD_MARGIN = 0.95  # both margins, fixed by the director (R11 ruling 1); never derived from rows
PAIRED_FIELDS = ("run_down_margin", "worst_fill_margin")
# add-gate-v4 D5 (ADR-0077): the run-down guard's statistic. A parameter file with `run_down_measure = working_capacity`
# (with the paired guards only) reads the subject's working capacity at the end (the sum over producers of current
# capacity, replicate mean) over the hindsight-baseline member's, capped at 1, margin and cell rule as R11; the working
# capacity projected `PROJECTION_CYCLES` past the end under restoration alone is reported beside it, never deciding
# (rebuild ruling 48). A file without the field reads r_end / r_start, as v3 decides.
RUN_DOWN_MEASURE_FIELD = "run_down_measure"
# add-run-down-tie-reference D2 / D3 (ADR-0079, the user, 2026-12-20): a parameter file with `run_down_reference =
# least_tied` (with the paired guards and a run-down measure) reads the paired run-down guard against the member with
# the least run-down statistic among the members tied at the hindsight baseline (ties to the smallest id; a tied
# member whose statistic is unmeasurable is passed over; none measurable = the present reference), the projection on
# the same member. `full_orders` and `worst_fill_ratio` keep `reference_member`. A file without the field decides as
# before, byte-identical.
RUN_DOWN_REFERENCE_FIELD = "run_down_reference"
LEAST_TIED = "least_tied"
RUN_DOWN_REFERENCES = (LEAST_TIED,)
# add-gate-v4 D9 (ADR-0078): a set's warm-up W. Under it every unit measure reads the consumer orders placed after cycle
# W (`after_warmup`); death, the run-down guard and resilience read the whole episode; the start is reported only.
WARMUP_FIELD = "warmup_cycles"
WARMUP_CYCLES = 30  # set v4's W (D9, ruling 9's table)
START_STRONG, START_RISE = 0.95, 0.02  # the start block's flag: a subject filling >= 0.95 after W still rising > 0.02
WORKING_CAPACITY = "working_capacity"
RUN_DOWN_MEASURES = (WORKING_CAPACITY,)
PROJECTION_CYCLES = 20

ACCEPT = "accept"
REJECT = "reject"

# Monitored side-effect metrics (design D3): reported per world, never gate.
MONITORED = (
    "inversion_rate",
    "min_capacity_ratio",
    "min_spare_fraction",
    "investment_rejection_rate",
    "consumer_rejection_rate",
    "holding_units",
    "holding_units_per_cycle",
)


class ZeroBaselineWorld(ValueError):
    """A world's hindsight baseline is 0, so it has no finite ratio (agent-acceptance "Gate worlds
    have a non-zero hindsight baseline")."""


class DigestMismatch(ValueError):
    """Two subjects saw different demand or different shocks on the same (world, episode), or a
    twin's demand differs from its shocked episode's (gate-harness "Identical demand across
    observation contracts", "Shock digest mismatch", "Twin shares the demand")."""


def is_twin(subject: str) -> bool:
    return subject.startswith(TWIN_PREFIX)


# --- side-effect parameters ---


def _check_xy(v: object, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        raise ValueError(f"side-effect parameter {what} must be finite and >= 0, got {v!r}")
    return float(v)


# From parameter version 3, X and Y are recorded per gate family (add-gate-v3 D4); a family whose
# run-down or fill values hold fewer distinct values than this is flagged `small_sample`.
FAMILY_PARAMS_VERSION = 3
SMALL_SAMPLE_DISTINCT = 20


@dataclass(frozen=True)
class SideEffectParams:
    """Frozen X (run-down factor) and Y (starvation floor) with the version of the parameter file
    they came from (design D4; frozen by 8.2/10.1, never hard-coded here).

    v1 / v2 files carry one scalar X and Y for every world. From v3 (add-gate-v3 D4) `families`
    holds (family, X, Y) per gate family and `x` / `y` are None: a world is checked against its
    family's values (`values_for`)."""

    x: float | None
    y: float | None
    version: str
    name: str = ""
    # The registry draft hash a v2+ screen recorded (add-shocks-i-drift D8/D10); None on v1.
    screened_on: str | None = None
    families: tuple[tuple[str, float, float], ...] | None = None
    # add-gate-v3 R8: the full-order margin Z (v3+ files carry it; None = no `full_orders` clause, v1 / v2)
    full_orders_margin: float | None = None
    # add-gate-v3 R9: the no-regression margin G on guard worlds (None = no `no_regression` clause)
    no_regression_margin: float | None = None
    # add-gate-v3 R11: the paired guards' margins (both or neither; None = X / Y decide, as before)
    run_down_margin: float | None = None
    worst_fill_margin: float | None = None
    # add-gate-v4 D5 (ADR-0077): the run-down guard's statistic (None = r_end / r_start, as v3)
    run_down_measure: str | None = None
    # add-gate-v4 D9 (ADR-0078): the warm-up W (None = every unit measure on the whole episode, as before)
    warmup_cycles: int | None = None
    # add-run-down-tie-reference D3 (ADR-0079): the run-down guard's reference among tied members (None = as before)
    run_down_reference: str | None = None

    @property
    def paired(self) -> bool:
        """True when the paired guards decide (R11): the file carries both margins."""
        return self.run_down_margin is not None

    def __post_init__(self) -> None:
        tag = name_version_tag(self.name)
        if (self.run_down_margin is None) != (self.worst_fill_margin is None):
            raise ValueError("run_down_margin and worst_fill_margin come together (add-gate-v3 R11)")
        if self.run_down_measure is not None:
            if self.run_down_measure not in RUN_DOWN_MEASURES:
                raise ValueError(f"run_down_measure {self.run_down_measure!r} is none of {RUN_DOWN_MEASURES}")
            if self.run_down_margin is None:
                raise ValueError("run_down_measure belongs to parameters with the paired guards (add-gate-v4 D5)")
        if self.run_down_reference is not None:
            if self.run_down_reference not in RUN_DOWN_REFERENCES:
                raise ValueError(f"run_down_reference {self.run_down_reference!r} is none of {RUN_DOWN_REFERENCES}")
            if self.run_down_margin is None or self.run_down_measure is None:
                raise ValueError("run_down_reference belongs to parameters with the paired guards and a run-down "
                                 "measure (add-run-down-tie-reference D3)")
        if self.warmup_cycles is not None:
            if self.families is None:
                raise ValueError("warmup_cycles belongs to per-family (v3+) side-effect parameters (add-gate-v4 D9)")
            w = self.warmup_cycles
            if isinstance(w, bool) or not isinstance(w, int) or w < 1:
                raise ValueError(f"warmup_cycles must be an int >= 1, got {w!r}")
        for m in PAIRED_FIELDS:
            v = getattr(self, m)
            if v is not None:
                if self.families is None:
                    raise ValueError(f"{m} belongs to per-family (v3+) side-effect parameters")
                v = _check_xy(v, m)
                if not 0 < v <= 1:
                    raise ValueError(f"{m} must be in (0, 1], got {v!r}")
                object.__setattr__(self, m, v)
        if self.full_orders_margin is not None:
            if self.families is None:
                raise ValueError("a full-order margin belongs to per-family (v3+) side-effect parameters")
            z = _check_xy(self.full_orders_margin, "full_orders_margin")
            if not 0 < z <= 1:
                raise ValueError(f"full_orders_margin must be in (0, 1], got {z!r}")
            object.__setattr__(self, "full_orders_margin", z)
        if self.no_regression_margin is not None:
            if self.families is None:
                raise ValueError("a no-regression margin belongs to per-family (v3+) side-effect parameters")
            g = _check_xy(self.no_regression_margin, "no_regression_margin")
            if not 0 < g <= 1:
                raise ValueError(f"no_regression_margin must be in (0, 1], got {g!r}")
            object.__setattr__(self, "no_regression_margin", g)
        if self.families is None:
            for name in ("x", "y"):
                object.__setattr__(self, name, _check_xy(getattr(self, name), name))
        else:
            if tag < FAMILY_PARAMS_VERSION:
                raise ValueError(f"side-effect parameters {self.name!r} (v{tag}): per-family "
                                 f"values exist from v{FAMILY_PARAMS_VERSION} on")
            if self.x is not None or self.y is not None:
                raise ValueError("per-family side-effect parameters carry no scalar X / Y")
            fams = tuple(sorted((str(f), _check_xy(x, f"{f}.x"), _check_xy(y, f"{f}.y"))
                                for f, x, y in self.families))
            if not fams or len({f for f, _, _ in fams}) != len(fams):
                raise ValueError(f"per-family side-effect parameters need distinct families, got "
                                 f"{[f for f, _, _ in fams]}")
            object.__setattr__(self, "families", fams)
        if tag >= FAMILY_PARAMS_VERSION and self.families is None:
            raise ValueError(f"side-effect parameters {self.name!r} (v{tag}) record X / Y per "
                             "family")
        if not self.version:
            raise ValueError("side-effect parameters need a version")
        # Parameters exist only as a screen's output, so a v2+ name and `screened_on` go
        # together (add-shocks-i-drift D10); a v1 (or unnamed) set never records one.
        tag = name_version_tag(self.name)
        if (tag >= 2) != (self.screened_on is not None):
            raise ValueError(f"side-effect parameters {self.name!r} (v{tag}): screened_on is "
                             f"recorded exactly from v2 on, got {self.screened_on!r}")
        if self.screened_on is not None:
            check_screened_on(self.screened_on, f"side-effect parameters {self.name!r}")

    @property
    def per_family(self) -> bool:
        return self.families is not None

    def values_for(self, family: str | None) -> tuple[float, float]:
        """(X, Y) for a world of `family`: the scalar pair of a v1 / v2 file whatever the family;
        the family's pair from v3, refused when the file has none for it."""
        if self.families is None:
            return self.x, self.y  # type: ignore[return-value]
        for f, x, y in self.families:
            if f == family:
                return x, y
        raise ValueError(f"side-effect parameters {self.name!r} ({self.version[:12]}) record no "
                         f"X / Y for family {family!r}; they have {[f for f, _, _ in self.families]}")

    def missing_families(self, families: Iterable[str]) -> list[str]:
        """The families in `families` this v3+ file has no values for (always [] for v1 / v2)."""
        if self.families is None:
            return []
        have = {f for f, _, _ in self.families}
        return sorted(set(families) - have)


# Side-effect parameter files (design D4; v1 frozen by EXP-0044 attempt 2, v2 by EXP-0047 and
# the default since add-shocks-i-drift task 10.1, D8). Same versioning as roster/registry: the
# version is a sha256 content hash over every field but the hash, re-checked on load, so a report
# naming the version names exactly its X and Y.
PARAMS_V1 = Path(__file__).parent / "registry" / "side_effect_params_v1.json"
PARAMS_V2 = Path(__file__).parent / "registry" / "side_effect_params_v2.json"
PARAMS_V3 = Path(__file__).parent / "registry" / "side_effect_params_v3.json"  # add-gate-v3 9.1; never a default (D8)
PARAMS_V4 = Path(__file__).parent / "registry" / "side_effect_params_v4.json"  # add-gate-v4 9.3 (EXP-0189); never a default
DEFAULT_PARAMS = PARAMS_V2


PARAMS_FIELDS = {"name", "x", "y", "q", "rule", "method", "evidence"}
# v3+ (add-gate-v3 D4): `families` = {family: {x, y, evidence}} replaces the scalar x / y.
PARAMS_FIELDS_V3 = {"name", "families", "q", "rule", "method", "evidence", "full_orders_margin",
                    "no_regression_margin"}
FAMILY_FIELDS = {"x", "y", "evidence"}
FAMILY_EVIDENCE_FIELDS = {"episodes", "run_down_values", "fill_values", "rows_digest",
                          "bests_digest", "run_down_distinct", "fill_distinct", "x_is_minimum",
                          "y_is_minimum", "small_sample"}
SCREENED_ON = "screened_on"


def side_effect_params_payload(
    x: float, y: float, q: float, *, name: str = "side-effect-params", rule: str = "",
    method: str = "", evidence: Mapping[str, object] | None = None,
    screened_on: str | None = None,
) -> dict:
    """The file payload (no hash). `q`, `rule`, `method` (the quantile method) and `evidence`
    (episode counts + digest of the calibration rows) record how X and Y were obtained (D4).
    `screened_on` (v2+ only, add-shocks-i-drift D10) is the registry draft hash of the screen
    that wrote the file; omitted when None, so v1 files are unchanged."""
    return {"name": name, "x": float(x), "y": float(y), "q": float(q), "rule": rule,
            "method": method, "evidence": dict(evidence or {})} | (
        {} if screened_on is None else {SCREENED_ON: screened_on})


def side_effect_params_json(x: float, y: float, q: float, **kw: object) -> str:
    d = side_effect_params_payload(x, y, q, **kw)  # type: ignore[arg-type]
    d["content_hash"] = content_hash(d)
    return json.dumps(d, indent=2, sort_keys=True) + "\n"


def side_effect_params_payload_v3(
    families: Mapping[str, Mapping[str, object]], q: float, *, name: str, rule: str = "",
    method: str = "", evidence: Mapping[str, object] | None = None, screened_on: str,
    full_orders_margin: float = FULL_ORDERS_MARGIN, no_regression_margin: float = NO_REGRESSION_MARGIN,
    run_down_margin: float | None = None, worst_fill_margin: float | None = None,
    run_down_measure: str | None = None, warmup_cycles: int | None = None, run_down_reference: str | None = None,
) -> dict:
    """The v3+ file payload (no hash, add-gate-v3 D4): `families` = {family: {x, y, evidence}},
    each family's evidence holding its value and distinct-value counts, whether each quantile is
    the minimum, and `small_sample`. With the paired guards' margins (R11; both or neither) the file carries them, and
    with a run-down measure (add-gate-v4 D5; paired guards only) the measure; left out when None."""
    if (run_down_margin is None) != (worst_fill_margin is None):
        raise ValueError("run_down_margin and worst_fill_margin come together (add-gate-v3 R11)")
    if run_down_measure is not None and (run_down_measure not in RUN_DOWN_MEASURES or run_down_margin is None):
        raise ValueError(f"run_down_measure {run_down_measure!r}: one of {RUN_DOWN_MEASURES}, with the paired guards")
    if run_down_reference is not None and (run_down_reference not in RUN_DOWN_REFERENCES or run_down_margin is None
                                           or run_down_measure is None):
        raise ValueError(f"run_down_reference {run_down_reference!r}: one of {RUN_DOWN_REFERENCES}, with the paired "
                         "guards and a run-down measure")
    return {"name": name, "q": float(q), "rule": rule, "method": method,
            "evidence": dict(evidence or {}), SCREENED_ON: screened_on,
            "full_orders_margin": float(full_orders_margin),
            "no_regression_margin": float(no_regression_margin),
            **({} if run_down_margin is None else {"run_down_margin": float(run_down_margin),
                                                    "worst_fill_margin": float(worst_fill_margin)}),  # type: ignore[arg-type]
            **({} if run_down_measure is None else {RUN_DOWN_MEASURE_FIELD: str(run_down_measure)}),
            **({} if warmup_cycles is None else {WARMUP_FIELD: int(warmup_cycles)}),  # add-gate-v4 D9; out when None
            **({} if run_down_reference is None else {RUN_DOWN_REFERENCE_FIELD: str(run_down_reference)}),
            "families": {f: {"x": float(v["x"]), "y": float(v["y"]),  # type: ignore[arg-type]
                             "evidence": dict(v["evidence"])}  # type: ignore[call-overload]
                         for f, v in sorted(families.items())}}


def side_effect_params_json_v3(families: Mapping[str, Mapping[str, object]], q: float,
                               **kw: object) -> str:
    d = side_effect_params_payload_v3(families, q, **kw)  # type: ignore[arg-type]
    d["content_hash"] = content_hash(d)
    return json.dumps(d, indent=2, sort_keys=True) + "\n"


def _families_from_dict(name: str, fams: object) -> tuple[tuple[str, float, float], ...]:
    """The (family, X, Y) of a v3+ file, refusing malformed entries and an evidence block whose
    `small_sample` flag does not follow from its distinct counts."""
    if not isinstance(fams, dict) or not fams:
        raise ValueError(f"side-effect parameter file {name!r}: families must be a non-empty object")
    out = []
    for f, v in sorted(fams.items()):
        if not isinstance(v, dict) or set(v) != FAMILY_FIELDS:
            raise ValueError(f"side-effect parameter file {name!r}: family {f} fields "
                             f"{sorted(v) if isinstance(v, dict) else v!r} != {sorted(FAMILY_FIELDS)}")
        ev = v["evidence"]
        if not isinstance(ev, dict) or set(ev) != FAMILY_EVIDENCE_FIELDS:
            raise ValueError(f"side-effect parameter file {name!r}: family {f} evidence fields "
                             f"{sorted(ev) if isinstance(ev, dict) else ev!r} != "
                             f"{sorted(FAMILY_EVIDENCE_FIELDS)}")
        small = min(ev["run_down_distinct"], ev["fill_distinct"]) < SMALL_SAMPLE_DISTINCT
        if ev["small_sample"] is not small:
            raise ValueError(f"side-effect parameter file {name!r}: family {f} small_sample "
                             f"{ev['small_sample']!r} disagrees with its distinct counts")
        out.append((f, v["x"], v["y"]))
    return tuple(out)


def params_from_dict(d: Mapping[str, object]) -> SideEffectParams:
    """Parse a parameter file, refusing a recorded hash that does not match its contents."""
    d = dict(d)
    recorded = d.pop("content_hash", None)
    if recorded is None:
        raise ValueError("side-effect parameter file records no content_hash; it has no version")
    tag = name_version_tag(str(d.get("name", "")))
    # v2+ parameter files are only ever written by a screen, so they always carry screened_on;
    # v1 files never do (add-shocks-i-drift D10). v3+ files carry X / Y per family (D4).
    want = ((PARAMS_FIELDS_V3 if tag >= FAMILY_PARAMS_VERSION else PARAMS_FIELDS)
            | ({SCREENED_ON} if tag >= 2 else set())
            | ({WARMUP_FIELD} if tag >= FAMILY_PARAMS_VERSION and WARMUP_FIELD in d else set())  # add-gate-v4 D9
            | ({RUN_DOWN_REFERENCE_FIELD} if tag >= FAMILY_PARAMS_VERSION and RUN_DOWN_REFERENCE_FIELD in d
               else set()))  # add-run-down-tie-reference D3 (its own checks: SideEffectParams)
    if tag >= FAMILY_PARAMS_VERSION and set(d) == want | set(PAIRED_FIELDS):
        want = want | set(PAIRED_FIELDS)  # add-gate-v3 R11: the paired guards' margins, both or neither
    elif tag >= FAMILY_PARAMS_VERSION and set(d) == want | set(PAIRED_FIELDS) | {RUN_DOWN_MEASURE_FIELD}:
        want = want | set(PAIRED_FIELDS) | {RUN_DOWN_MEASURE_FIELD}  # add-gate-v4 D5: the measure, paired only
    if set(d) != want:
        raise ValueError(f"side-effect parameter file {d.get('name')!r} fields {sorted(d)} != "
                         f"{sorted(want)}")
    if content_hash(d) != recorded:
        raise ValueError(f"side-effect parameter hash {content_hash(d)} != recorded {recorded}: "
                         "edited without a new version")
    if tag >= FAMILY_PARAMS_VERSION:
        return SideEffectParams(x=None, y=None, version=str(recorded), name=str(d["name"]),
                                screened_on=d.get(SCREENED_ON),  # type: ignore[arg-type]
                                families=_families_from_dict(str(d["name"]), d["families"]),
                                full_orders_margin=d["full_orders_margin"],  # type: ignore[arg-type]
                                no_regression_margin=d["no_regression_margin"],  # type: ignore[arg-type]
                                run_down_margin=d.get("run_down_margin"),  # type: ignore[arg-type]
                                worst_fill_margin=d.get("worst_fill_margin"),  # type: ignore[arg-type]
                                run_down_measure=d.get(RUN_DOWN_MEASURE_FIELD),  # type: ignore[arg-type]
                                warmup_cycles=d.get(WARMUP_FIELD),  # type: ignore[arg-type]
                                run_down_reference=d.get(RUN_DOWN_REFERENCE_FIELD))  # type: ignore[arg-type]
    return SideEffectParams(x=d["x"], y=d["y"], version=str(recorded),  # type: ignore[arg-type]
                            name=str(d["name"]), screened_on=d.get(SCREENED_ON))  # type: ignore[arg-type]


def load_side_effect_params(path: str | Path = DEFAULT_PARAMS) -> SideEffectParams:
    return params_from_dict(json.loads(Path(path).read_text()))


# --- rows ---

FillRates = tuple[tuple[str, float | None], ...]


def _opt_float(v: float | None, what: str) -> float | None:
    """None stays None (the env's "no denominator"); anything else must be a finite number. The
    env never emits NaN or inf (side_effects.py: zero denominators give None), so a non-finite
    value is corrupt data. It is refused on ingestion: a NaN compares False with every bar, so a
    `<` check would silently pass it, and NaN/inf would also leak into the report JSON."""
    if v is None:
        return None
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"{what} is not finite: {v!r}")
    return f


@dataclass(frozen=True)
class EpisodeRow:
    """One subject's run of one episode (design D6). `subject` is `CANDIDATE` or a roster member id
    (`roster.member_id`); `replicate` is 0 for a deterministic subject. `units` is
    `consumer_completed_units`, the primary metric. `regime` and `size` are the world's registry
    fields, carried on every row so the CSV alone determines the margin groups.

    Side-effect fields mirror `env/side_effects.py`; `consumer_fill_rate` is stored as sorted
    (consumer, rate) pairs so the row is hashable and its serialization deterministic."""

    world: str
    size: int
    regime: str
    episode: int
    subject: str
    replicate: int
    units: float
    dead: bool
    demand_digest: str
    r_start: float | None
    r_end: float | None
    consumer_fill_rate: FillRates
    inversion_rate: float | None = None
    min_capacity_ratio: float | None = None
    min_spare_fraction: float | None = None
    investment_rejection_rate: float | None = None
    consumer_rejection_rate: float | None = None
    holding_units: float | None = None
    holding_units_per_cycle: float | None = None
    # consumer units ordered / fulfilled over the played-cycle cohort, summed over consumers
    # (env `consumer_ordered_units` / `consumer_fulfilled_units`): the headroom fill rate (D10)
    ordered_units: float | None = None
    fulfilled_units: float | None = None
    # shock schedule of the episode (env `shock_digest` / `shock_events`); paired like demand
    shock_digest: str = EMPTY_SHOCK_DIGEST
    shock_events: int = 0
    # Resilience inputs, recorded on candidate and twin rows only (None on roster rows and on
    # rows of CSVs that predate them): the schedule as its canonical compact JSON (the exact text
    # `shock_digest` hashes) and the per-played-cycle `consumer_fulfilled_units_trace`.
    shock_schedule: str | None = None
    fulfilled_trace: tuple[int, ...] | None = None
    # Consumer orders of the played-cycle cohort (add-gate-v3 14.4, design R8; env `PARTIAL_STATS`, written by the env
    # under partial delivery only, ADR-0069): placed, resolved delivered in full, resolved partly delivered, and the
    # units of those parts. All four or none: None on rows of worlds without the rule and of CSVs that predate them,
    # whose columns are then left out (`ORDER_COLUMNS`), so v1 / v2 files stay byte-identical.
    orders_placed: int | None = None
    orders_full: int | None = None
    orders_partial: int | None = None
    partial_units: int | None = None
    # add-gate-v4 D5 (ADR-0077): the producers' summed current capacity at the end of the episode and that sum
    # projected `PROJECTION_CYCLES` past the end under restoration alone. Both or none: written only on rows of a set
    # that records the later world rule values (v4), whose columns are otherwise left out (`WORKING_COLUMNS`).
    working_end: int | None = None
    working_projected: int | None = None
    # add-gate-v4 D9 (ADR-0078; `eval/warmup.py`): the warm-up W the cells were counted for, then the consumer units
    # ordered and delivered (delivered parts counting, ADR-0069), the orders placed, delivered in full and partly
    # delivered, the partly delivered ones' units and the per-consumer fill, all of the orders placed after cycle W;
    # the units ordered and delivered of the start (cycles 1 to W) and of cycles W - 14 to W. All or none: written
    # only on rows of a set with a warm-up (`AFTER_COLUMNS`), so every earlier file stays byte-identical.
    warmup_cycles: int | None = None
    aw_ordered_units: int | None = None
    aw_units: int | None = None
    aw_orders_placed: int | None = None
    aw_orders_full: int | None = None
    aw_orders_partial: int | None = None
    aw_partial_units: int | None = None
    aw_fill_rate: FillRates | None = None
    start_ordered_units: int | None = None
    start_units: int | None = None
    pre_ordered_units: int | None = None
    pre_units: int | None = None
    # add-gate-v4 ruling 17 (`eval/warmup.py` `BLOCKS`): the units ordered and delivered of the orders placed in cycles
    # 31-50, 51-75 and 76-100, reported (the rising flag, `block_fills`). All or none, only beside the after-W cells:
    # written only on rows that carry them (`BLOCK_COLUMNS`), so every earlier file stays byte-identical.
    b31_50_ordered: int | None = None
    b31_50_units: int | None = None
    b51_75_ordered: int | None = None
    b51_75_units: int | None = None
    b76_100_ordered: int | None = None
    b76_100_units: int | None = None

    def __post_init__(self) -> None:
        if self.regime not in REGIMES:
            raise ValueError(f"row {self.world}/{self.episode}: unknown regime {self.regime!r}")
        if not isinstance(self.dead, bool):
            raise ValueError(f"row {self.world}/{self.episode}: dead must be a bool")
        if self.replicate < 0:
            raise ValueError(f"row {self.world}/{self.episode}: negative replicate")
        units = float(self.units)
        if not math.isfinite(units) or units < 0:
            raise ValueError(f"row {self.world}/{self.episode}/{self.subject}: units {self.units!r}")
        object.__setattr__(self, "units", units)
        where = f"row {self.world}/{self.episode}/{self.subject}/{self.replicate}"
        if isinstance(self.shock_events, bool) or not isinstance(self.shock_events, int) \
                or self.shock_events < 0:
            raise ValueError(f"{where}: shock_events must be an int >= 0, got {self.shock_events!r}")
        if self.shock_schedule is not None:
            got = hashlib.sha256(self.shock_schedule.encode("utf-8")).hexdigest()
            if got != self.shock_digest:
                raise ValueError(f"{where}: recorded shock schedule hashes to {got}, "
                                 f"row says {self.shock_digest}")
            if len(json.loads(self.shock_schedule)) != self.shock_events:
                raise ValueError(f"{where}: recorded shock schedule does not hold "
                                 f"{self.shock_events} events")
        if self.fulfilled_trace is not None:
            trace = tuple(self.fulfilled_trace)
            if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in trace):
                raise ValueError(f"{where}: fulfilled trace must hold ints >= 0")
            object.__setattr__(self, "fulfilled_trace", trace)
        counts = [getattr(self, c) for c in ORDER_COLUMNS]
        if any(v is not None for v in counts):
            if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in counts):
                raise ValueError(f"{where}: order counts must all be ints >= 0, got {counts!r}")
            if self.orders_full + self.orders_partial > self.orders_placed:  # type: ignore[operator]
                raise ValueError(f"{where}: orders in full {self.orders_full} + partly delivered "
                                 f"{self.orders_partial} > placed {self.orders_placed}")
        working = [getattr(self, c) for c in WORKING_COLUMNS]
        if any(v is not None for v in working) and any(
                v is None or isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in working):
            raise ValueError(f"{where}: working capacity cells must both be ints >= 0, got {working!r}")
        after = [getattr(self, c) for c in AFTER_COLUMNS]
        if any(v is not None for v in after):
            ints = [getattr(self, c) for c in AFTER_COLUMNS if c != "aw_fill_rate"]
            if self.aw_fill_rate is None or any(
                    v is None or isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in ints):
                raise ValueError(f"{where}: after-warm-up cells must all be ints >= 0 with a fill rate, got {after!r}")
            if self.aw_units > self.aw_ordered_units or self.start_units > self.start_ordered_units:  # type: ignore
                raise ValueError(f"{where}: more units delivered than ordered in the after-warm-up cells")
            ar = self.aw_fill_rate.items() if isinstance(self.aw_fill_rate, Mapping) else self.aw_fill_rate
            object.__setattr__(self, "aw_fill_rate", tuple(sorted(
                (str(c), _opt_float(v, f"{where} after-warm-up fill rate of {c}")) for c, v in ar)))
        blocks = [getattr(self, c) for c in BLOCK_COLUMNS]
        if any(v is not None for v in blocks):
            if self.warmup_cycles is None or any(
                    v is None or isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in blocks):
                raise ValueError(f"{where}: block cells must all be ints >= 0, beside the after-warm-up cells; got "
                                 f"{blocks!r}")
            if any(u > o for o, u in zip(blocks[0::2], blocks[1::2])):
                raise ValueError(f"{where}: more units delivered than ordered in a block cell")
        for name in ("r_start", "r_end", *MONITORED, "ordered_units", "fulfilled_units"):
            object.__setattr__(self, name, _opt_float(getattr(self, name), f"{where} {name}"))
        rates = self.consumer_fill_rate
        if isinstance(rates, Mapping):
            rates = rates.items()
        object.__setattr__(
            self, "consumer_fill_rate",
            tuple(sorted(
                (str(c), _opt_float(v, f"{where} fill rate of {c}")) for c, v in rates
            )),
        )

    @property
    def fill_rates(self) -> dict[str, float | None]:
        return dict(self.consumer_fill_rate)


def row_from_stats(
    world: str, size: int, regime: str, episode: int, subject: str, replicate: int,
    stats: Mapping[str, object], *, shock_schedule: str | None = None,
) -> EpisodeRow:
    """Build a row from a finished episode's `episode_stats` (keys of env/aec_env.py and
    env/side_effects.py), so the stats → row mapping lives next to the arithmetic that reads it.
    Passing the episode's canonical `shock_schedule` JSON records the resilience inputs (the
    schedule and the fulfilled-units trace); the driver does so for candidate and twin rows."""
    detail = shock_schedule is not None
    return EpisodeRow(
        world=world, size=size, regime=regime, episode=episode, subject=subject,
        replicate=replicate,
        units=stats["consumer_completed_units"],  # type: ignore[arg-type]
        dead=bool(stats["dead"]),
        demand_digest=str(stats["demand_digest"]),
        r_start=stats["r_start"],  # type: ignore[arg-type]
        r_end=stats["r_end"],  # type: ignore[arg-type]
        consumer_fill_rate=stats["consumer_fill_rate"],  # type: ignore[arg-type]
        **{k: stats[k] for k in MONITORED},  # type: ignore[arg-type]
        ordered_units=sum(stats["consumer_ordered_units"].values()),  # type: ignore[union-attr]
        fulfilled_units=sum(stats["consumer_fulfilled_units"].values()),  # type: ignore[union-attr]
        shock_digest=str(stats["shock_digest"]),
        shock_events=stats["shock_events"],  # type: ignore[arg-type]
        shock_schedule=shock_schedule,
        fulfilled_trace=(tuple(stats["consumer_fulfilled_units_trace"])  # type: ignore[arg-type]
                         if detail else None),
    )


# The order counts (add-gate-v3 14.4), written after `CSV_COLUMNS` only when a row carries them; their env keys.
ORDER_COLUMNS = ("orders_placed", "orders_full", "orders_partial", "partial_units")
ORDER_STATS = dict(zip(ORDER_COLUMNS, ("consumer_orders_placed", "consumer_orders_full", "consumer_orders_partial",
                                       "consumer_partial_units")))
# The working capacity cells (add-gate-v4 D5), written after the order counts only when a row carries them.
WORKING_COLUMNS = ("working_end", "working_projected")
# The after-warm-up cells (add-gate-v4 D9), written after the working capacity cells only when a row carries them.
AFTER_COLUMNS = ("warmup_cycles", "aw_ordered_units", "aw_units", "aw_orders_placed", "aw_orders_full",
                 "aw_orders_partial", "aw_partial_units", "aw_fill_rate", "start_ordered_units", "start_units",
                 "pre_ordered_units", "pre_units")
# The block cells (add-gate-v4 ruling 17), written after the after-warm-up cells only when a row carries them.
BLOCK_COLUMNS = ("b31_50_ordered", "b31_50_units", "b51_75_ordered", "b51_75_units", "b76_100_ordered",
                 "b76_100_units")
# CSV columns, in file order (the `episodes.csv` header of task 8.1), without the optional order counts, working
# capacity, after-warm-up and block cells.
CSV_COLUMNS = tuple(f.name for f in fields(EpisodeRow)
                    if f.name not in ORDER_COLUMNS + WORKING_COLUMNS + AFTER_COLUMNS + BLOCK_COLUMNS)
_INT_COLUMNS = ("size", "episode", "replicate", "shock_events", *ORDER_COLUMNS, *WORKING_COLUMNS,
                *(c for c in AFTER_COLUMNS if c != "aw_fill_rate"), *BLOCK_COLUMNS)
_STR_COLUMNS = ("world", "regime", "subject", "demand_digest", "shock_digest")
# Columns added by add-shocks-i-drift 5.2. A CSV written before them (a v1 report such as
# EXP-0045) lacks all four and reads as rows without shocks; a CSV with only some is refused.
SHOCK_COLUMNS = ("shock_digest", "shock_events", "shock_schedule", "fulfilled_trace")


def _cell(name: str, v: object) -> str:
    """Exact text of one value: `repr` for floats (shortest round-trip form), "" for None, JSON
    (which also writes floats with repr) for the fill-rate pairs."""
    if name in ("consumer_fill_rate", "aw_fill_rate") and v is not None:
        return json.dumps(dict(v), sort_keys=True)  # type: ignore[call-overload]
    if name == "fulfilled_trace" and v is not None:
        return json.dumps(list(v))  # type: ignore[call-overload]
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def with_order_counts(row: EpisodeRow, stats: Mapping[str, object]) -> EpisodeRow:
    """The row with the episode's consumer order counts (add-gate-v3 14.4, R8) when the env wrote them (under
    partial delivery only); the row unchanged otherwise. Kept apart from `row_from_stats`, which other drivers'
    job paths share."""
    if not any(k in stats for k in ORDER_STATS.values()):
        return row
    return replace(row, **{c: stats[k] for c, k in ORDER_STATS.items()})  # type: ignore[arg-type]


def has_order_counts(row: EpisodeRow) -> bool:
    return row.orders_placed is not None


def has_working(row: EpisodeRow) -> bool:
    return row.working_end is not None


def has_after_warmup(row: EpisodeRow) -> bool:
    return row.warmup_cycles is not None


def has_blocks(row: EpisodeRow) -> bool:
    return row.b31_50_ordered is not None


BLOCK_RISE = 0.05  # D11: still rising when the last block fills more than 0.05 above the first


def block_fills(row: EpisodeRow) -> tuple[float | None, float | None, float | None] | None:
    """The fill of the orders placed in cycles 31-50, 51-75 and 76-100 (None for a block without orders); None on a
    row without the block cells. Reported, never deciding (add-gate-v4 ruling 17). The blocks are fixed cycles, not
    a split of the after-W cells: they cover exactly the orders after W only when W = 30 and the horizon is 100
    (`block_sum_problem` checks that case)."""
    if not has_blocks(row):
        return None
    v = [getattr(row, c) for c in BLOCK_COLUMNS]
    return tuple(u / o if o else None for o, u in zip(v[0::2], v[1::2]))  # type: ignore[return-value]


def block_sum_problem(row: EpisodeRow, horizon: int) -> str | None:
    """The 9.1 review: when W = 30 and the horizon is 100, the three blocks split the after-W cells exactly, so their
    ordered and delivered units must sum to `aw_ordered_units` / `aw_units`; None when they do or the case does not
    apply (no block or after-W cells, another W or horizon)."""
    if not has_blocks(row) or not has_after_warmup(row) or int(row.warmup_cycles) != 30 or horizon != 100:
        return None
    o = row.b31_50_ordered + row.b51_75_ordered + row.b76_100_ordered  # type: ignore[operator]
    u = row.b31_50_units + row.b51_75_units + row.b76_100_units  # type: ignore[operator]
    if o != row.aw_ordered_units or u != row.aw_units:
        return (f"{row.world}/{row.episode} {row.subject} r{row.replicate}: blocks {o} ordered / {u} units, after W "
                f"{row.aw_ordered_units} / {row.aw_units}")
    return None


def is_rising(rows: Sequence[EpisodeRow]) -> bool | None:
    """D11's rising flag over a member's rows (every episode and replicate pooled): the fill of the orders placed in
    cycles 76-100 above that of cycles 31-50 by more than `BLOCK_RISE`; None without block cells or orders there."""
    if not rows or not all(has_blocks(r) for r in rows):
        return None
    o1, u1 = sum(r.b31_50_ordered for r in rows), sum(r.b31_50_units for r in rows)  # type: ignore[misc]
    o3, u3 = sum(r.b76_100_ordered for r in rows), sum(r.b76_100_units for r in rows)  # type: ignore[misc]
    if not o1 or not o3:
        return None
    return u3 / o3 > u1 / o1 + BLOCK_RISE


def _optional_names(row: EpisodeRow) -> tuple[str, ...]:
    return ((ORDER_COLUMNS if has_order_counts(row) else ()) + (WORKING_COLUMNS if has_working(row) else ())
            + (AFTER_COLUMNS if has_after_warmup(row) else ()) + (BLOCK_COLUMNS if has_blocks(row) else ()))


def row_to_dict(row: EpisodeRow) -> dict[str, str]:
    """A row as CSV-ready strings, keyed by `CSV_COLUMNS`, then `ORDER_COLUMNS` and `WORKING_COLUMNS` when the row
    carries them."""
    names = CSV_COLUMNS + _optional_names(row)
    return {name: _cell(name, getattr(row, name)) for name in names}


def row_from_dict(d: Mapping[str, str]) -> EpisodeRow:
    """Inverse of `row_to_dict`; refuses missing columns rather than defaulting them, except all
    of `SHOCK_COLUMNS` at once (a CSV that predates them; those fields keep their defaults)."""
    missing = [c for c in CSV_COLUMNS if c not in d]
    legacy = set(missing) == set(SHOCK_COLUMNS)
    if missing and not legacy:
        raise ValueError(f"episode row lacks columns {missing}")
    kw: dict[str, object] = {}
    present = [c for c in ORDER_COLUMNS if c in d]
    if present and len(present) != len(ORDER_COLUMNS):
        raise ValueError(f"episode row holds order columns {present}, not all of {list(ORDER_COLUMNS)}")
    counted = bool(present) and any(d[c] != "" for c in ORDER_COLUMNS)
    present_w = [c for c in WORKING_COLUMNS if c in d]
    if present_w and len(present_w) != len(WORKING_COLUMNS):
        raise ValueError(f"episode row holds working columns {present_w}, not all of {list(WORKING_COLUMNS)}")
    working = bool(present_w) and any(d[c] != "" for c in WORKING_COLUMNS)
    present_a = [c for c in AFTER_COLUMNS if c in d]
    if present_a and len(present_a) != len(AFTER_COLUMNS):
        raise ValueError(f"episode row holds after-warm-up columns {present_a}, not all of {list(AFTER_COLUMNS)}")
    after = bool(present_a) and any(d[c] != "" for c in AFTER_COLUMNS)
    present_b = [c for c in BLOCK_COLUMNS if c in d]
    if present_b and len(present_b) != len(BLOCK_COLUMNS):
        raise ValueError(f"episode row holds block columns {present_b}, not all of {list(BLOCK_COLUMNS)}")
    blocked = bool(present_b) and any(d[c] != "" for c in BLOCK_COLUMNS)
    for name in (CSV_COLUMNS + (ORDER_COLUMNS if counted else ()) + (WORKING_COLUMNS if working else ())
                 + (AFTER_COLUMNS if after else ()) + (BLOCK_COLUMNS if blocked else ())):
        if legacy and name in SHOCK_COLUMNS:
            continue
        s = d[name]
        if name in _STR_COLUMNS:
            kw[name] = s
        elif name in _INT_COLUMNS:
            kw[name] = int(s)
        elif name == "dead":
            if s not in ("true", "false"):
                raise ValueError(f"dead must be 'true' or 'false', got {s!r}")
            kw[name] = s == "true"
        elif name in ("consumer_fill_rate", "aw_fill_rate"):
            kw[name] = json.loads(s)
        elif name == "shock_schedule":
            kw[name] = None if s == "" else s
        elif name == "fulfilled_trace":
            kw[name] = None if s == "" else tuple(json.loads(s))
        else:
            kw[name] = None if s == "" else float(s)
    return EpisodeRow(**kw)  # type: ignore[arg-type]


def rows_to_csv(rows: Iterable[EpisodeRow]) -> str:
    rows = list(rows)
    buf = io.StringIO()
    names = (CSV_COLUMNS + (ORDER_COLUMNS if any(has_order_counts(r) for r in rows) else ())
             + (WORKING_COLUMNS if any(has_working(r) for r in rows) else ())
             + (AFTER_COLUMNS if any(has_after_warmup(r) for r in rows) else ())
             + (BLOCK_COLUMNS if any(has_blocks(r) for r in rows) else ()))
    w = csv.DictWriter(buf, fieldnames=names, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(row_to_dict(r))
    return buf.getvalue()


def rows_from_csv(text: str) -> list[EpisodeRow]:
    return [row_from_dict(d) for d in csv.DictReader(io.StringIO(text))]


# --- hindsight-baseline arithmetic (gate-harness "Hindsight-baseline arithmetic") ---


def episode_baseline(member_values: Mapping[str, float]) -> float:
    """Per-episode hindsight baseline: the max over roster members of their per-episode value (a
    random member's value is already its replicate mean, `seeding.replicate_mean`)."""
    if not member_values:
        raise ValueError("episode baseline needs at least one roster member value")
    return max(member_values.values())


def world_baseline(episode_baselines: Sequence[float]) -> float:
    """World hindsight baseline: the mean of its per-episode baselines. Not the max over members of
    their means, which is lower whenever the best member changes from episode to episode."""
    if not episode_baselines:
        raise ValueError("world baseline needs at least one episode")
    return fmean(episode_baselines)


def world_ratio(candidate_mean: float, baseline: float) -> float:
    """Candidate mean units over the world hindsight baseline on the same episodes. Refuses a zero
    baseline instead of returning inf/nan (agent-acceptance "Gate worlds have a non-zero hindsight
    baseline"); the caller excludes the world."""
    if baseline == 0:
        raise ZeroBaselineWorld("world hindsight baseline is 0: no finite ratio")
    return candidate_mean / baseline


def regime_ratio(ratios: Sequence[float]) -> float:
    """Equal-weight mean of a regime's world ratios: a world with more episodes weighs no more."""
    if not ratios:
        raise ValueError("regime ratio needs at least one gating world")
    return fmean(ratios)


# --- report and verdict ---


@dataclass(frozen=True)
class Failure:
    """One reason a clause failed. Scope fields not meaningful for the clause are None: a margin
    names (size, regime); no-losing-world a world; death/run-down/starvation an episode and
    replicate; starvation also the consumer."""

    clause: str
    detail: str
    value: float | None
    threshold: float
    size: int | None = None
    regime: str | None = None
    world: str | None = None
    episode: int | None = None
    replicate: int | None = None
    consumer: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class ClauseVerdict:
    clause: str
    passed: bool
    failures: tuple[Failure, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "clause": self.clause,
            "passed": self.passed,
            "failures": [f.to_dict() for f in self.failures],
        }


V3_WORLD_FIELDS = ("family", "replicate_violations", "full_order_share", "baseline_full_order_share",
                   "full_order_ratio", "status", "episodes_below_x", "consumers_below_y", "run_down_ratio", "worst_fill_ratio", "candidate_run_down",
                   "reference_run_down", "candidate_worst_fill", "reference_worst_fill")
V4_WORLD_FIELDS = ("candidate_projected", "reference_projected", "projected_ratio")
RD_REFERENCE_FIELDS = ("run_down_references",)  # add-run-down-tie-reference: out of `to_dict` without the field


@dataclass(frozen=True)
class WorldResult:
    """Per-world report line (gate-harness "Gate report contents"). `ratio` is None and
    `gating` False for a zero-baseline world. Hard-check counts are over candidate rows."""

    world: str
    size: int
    regime: str
    episodes: tuple[int, ...]
    candidate_mean: float
    baseline: float
    ratio: float | None
    gating: bool
    deaths: int
    # Under the paired guards (R11) the absolute lines no longer decide: `run_down_failures` counts only the episodes
    # whose run-down is unmeasurable (each a `run_down_ratio` failure) and `starvation_failures` is 0; the X / Y
    # violations are in `episodes_below_x` / `consumers_below_y` and the report's `xy_monitored`.
    run_down_failures: int
    starvation_failures: int
    monitored: tuple[tuple[str, float | None], ...]
    # v3+ parameters only (add-gate-v3 D4, D6); None, and left out of `to_dict`, otherwise, so a
    # v1 / v2 report serializes as before: the world's family, and how many candidate rows break
    # run-down or starvation per replicate (monitored, never gating).
    family: str | None = None
    replicate_violations: int | None = None
    # add-gate-v3 R8, with a full-order margin only: the candidate's and the hindsight baseline's full-order shares
    # (means over the world's episodes) and their ratio (None when the baseline's share is 0 or undefined).
    full_order_share: float | None = None
    baseline_full_order_share: float | None = None
    full_order_ratio: float | None = None
    # add-gate-v3 R9: "guard" on a guard world (judged by no regression, never by the units margins); None otherwise
    status: str | None = None
    # add-gate-v3 R11, with the paired guards only: X / Y monitored (episodes whose replicate-mean run-down is below
    # X or unmeasurable; (episode, consumer) pairs whose replicate-mean fill rate is below Y), never deciding
    episodes_below_x: int | None = None
    consumers_below_y: int | None = None
    # add-gate-v3 R11, with the paired guards only: the world's two ratios (means over its episodes of the capped
    # episode ratios) and the candidate's and the reference's statistics (means over the episodes that have one)
    run_down_ratio: float | None = None
    worst_fill_ratio: float | None = None
    candidate_run_down: float | None = None
    reference_run_down: float | None = None
    candidate_worst_fill: float | None = None
    reference_worst_fill: float | None = None
    # add-gate-v4 D5, under `working_capacity` only (reported, never deciding): the projection past the end
    candidate_projected: float | None = None
    reference_projected: float | None = None
    projected_ratio: float | None = None
    # add-run-down-tie-reference (under `run_down_reference` only; reported, never deciding): per episode the member
    # the run-down guard read against, "episode:member;..."
    run_down_references: str | None = None

    def to_dict(self) -> dict[str, object]:
        d = {f.name: getattr(self, f.name) for f in fields(self)
             if not (f.name in V3_WORLD_FIELDS + V4_WORLD_FIELDS + RD_REFERENCE_FIELDS
                     and getattr(self, f.name) is None)}
        d["episodes"] = list(self.episodes)
        d["monitored"] = dict(self.monitored)
        return d


@dataclass(frozen=True)
class RegimeResult:
    size: int
    regime: str
    worlds: tuple[str, ...]
    mean_ratio: float | None
    margin: float
    margin_passed: bool
    no_losing_passed: bool
    # add-gate-v3 R8 (left out of `to_dict` when there is no full-order margin): the cell's mean of the worlds'
    # full-order ratios, the margin Z and whether the cell holds it.
    full_orders_ratio: float | None = None
    full_orders_margin: float | None = None
    full_orders_passed: bool | None = None
    # add-gate-v3 R11 (left out of `to_dict` without the paired guards): the cell's two ratios, margins, outcomes
    run_down_ratio: float | None = None
    run_down_margin: float | None = None
    run_down_passed: bool | None = None
    worst_fill_ratio: float | None = None
    worst_fill_margin: float | None = None
    worst_fill_passed: bool | None = None
    # add-gate-v4 D5 (left out of `to_dict` without a run-down measure): the measure, and the cell's projection ratio
    # (the equal-weight mean of the worlds' projected ratios; reported, never deciding)
    run_down_measure: str | None = None
    projected_ratio: float | None = None

    def to_dict(self) -> dict[str, object]:
        d = {f.name: getattr(self, f.name) for f in fields(self)
             if not (f.name in V3_REGIME_FIELDS and self.full_orders_margin is None)
             and not (f.name in PAIRED_CELL_FIELDS and self.run_down_margin is None)
             and not (f.name in MEASURE_CELL_FIELDS and self.run_down_measure is None)}
        d["worlds"] = list(self.worlds)
        return d


V3_REGIME_FIELDS = ("full_orders_ratio", "full_orders_margin", "full_orders_passed")
PAIRED_CELL_FIELDS = ("run_down_ratio", "run_down_margin", "run_down_passed", "worst_fill_ratio", "worst_fill_margin",
                      "worst_fill_passed")
MEASURE_CELL_FIELDS = ("run_down_measure", "projected_ratio")


@dataclass(frozen=True)
class GuardResult:
    """One (size, regime) cell of guard worlds (add-gate-v3 R9): the equal-weight mean of their world ratios against
    the no-regression margin G, and (with a full-order margin) the cell's full-order ratio against Z."""

    size: int
    regime: str
    worlds: tuple[str, ...]
    mean_ratio: float | None
    margin: float
    passed: bool
    full_orders_ratio: float | None = None
    full_orders_margin: float | None = None
    full_orders_passed: bool | None = None
    # R9 ruling 12: Σ candidate units / Σ hindsight-baseline units over the cell's worlds; reported, never deciding
    pooled_ratio: float | None = None
    # add-gate-v3 R11, as `RegimeResult`
    run_down_ratio: float | None = None
    run_down_margin: float | None = None
    run_down_passed: bool | None = None
    worst_fill_ratio: float | None = None
    worst_fill_margin: float | None = None
    worst_fill_passed: bool | None = None
    # add-gate-v4 D5 (left out of `to_dict` without a run-down measure): the measure, and the cell's projection ratio
    # (the equal-weight mean of the worlds' projected ratios; reported, never deciding)
    run_down_measure: str | None = None
    projected_ratio: float | None = None

    def to_dict(self) -> dict[str, object]:
        d = {f.name: getattr(self, f.name) for f in fields(self)
             if not (f.name in V3_REGIME_FIELDS and self.full_orders_margin is None)
             and not (f.name in PAIRED_CELL_FIELDS and self.run_down_margin is None)
             and not (f.name in MEASURE_CELL_FIELDS and self.run_down_measure is None)}
        d["worlds"] = list(self.worlds)
        return d


@dataclass(frozen=True)
class GateReport:
    """Everything the verdict says, with the frozen versions it was computed under. Equal reports
    serialize to identical JSON (`to_json`), which is what "Recompute from the CSV" compares."""

    roster_version: str
    registry_version: str
    params_version: str
    x: float | None
    y: float | None
    worlds: tuple[WorldResult, ...]
    regimes: tuple[RegimeResult, ...]
    clauses: tuple[ClauseVerdict, ...]
    non_gating_worlds: tuple[str, ...]
    overall: str
    failing_clauses: tuple[str, ...] = field(default=())
    # v3+ parameters only (add-gate-v3 D4, D6), left out of `to_dict` when None: the (family, X,
    # Y) applied, and the per-replicate run-down / starvation violations (monitored, never gating).
    families: tuple[tuple[str, float, float], ...] | None = None
    replicate_violations: tuple[Failure, ...] | None = None
    # Rows with order counts only (add-gate-v3 14.4, R8; left out of `to_dict` when None): per (size, regime,
    # subject) the sums of `ORDER_COLUMNS` over the judged rows. Reported; the gating clause reads the shares (R8).
    orders: tuple[tuple[int, str, str, int, int, int, int], ...] | None = None
    # add-gate-v3 R9 (left out of `to_dict` when None): the guard-world cells of the no-regression clause
    guards: tuple[GuardResult, ...] | None = None
    # add-gate-v3 R11 (left out of `to_dict` when None): with the paired guards, the episodes below X and the consumers
    # below Y (replicate means, the absolute clauses' rule), monitored, never deciding
    xy_monitored: tuple[Failure, ...] | None = None
    # add-gate-v4 D4 (left out of `to_dict` when None): reference subjects (`reference:<name>`, the stage-B planner)
    # listed apart, per world and cell against the hindsight baseline and the candidate; never in a baseline, a clause
    # or the verdict
    reference: dict[str, object] | None = None
    # add-gate-v4 D7 (left out of `to_dict` when None): the overlap worlds present and every cell with and without them;
    # the verdict is decided with them
    overlap: dict[str, object] | None = None
    # add-gate-v4 D9 (left out of `to_dict` when None): the start, reported only (`start_section`)
    start: dict[str, object] | None = None

    def clause(self, name: str) -> ClauseVerdict:
        for c in self.clauses:
            if c.clause == name:
                return c
        raise KeyError(name)

    def to_dict(self) -> dict[str, object]:
        return {
            "roster_version": self.roster_version,
            "registry_version": self.registry_version,
            "params_version": self.params_version,
            "x": self.x,
            "y": self.y,
            "worlds": [w.to_dict() for w in self.worlds],
            "regimes": [r.to_dict() for r in self.regimes],
            "clauses": [c.to_dict() for c in self.clauses],
            "non_gating_worlds": list(self.non_gating_worlds),
            "overall": self.overall,
            "failing_clauses": list(self.failing_clauses),
        } | ({} if self.families is None else {
            "families": {f: {"x": x, "y": y} for f, x, y in self.families},
            "replicate_violations": [v.to_dict() for v in self.replicate_violations or ()],
        }) | ({} if self.orders is None else {
            "orders": [dict(zip(("size", "regime", "subject", *ORDER_COLUMNS), o)) for o in self.orders],
        }) | ({} if self.guards is None else {"guards": [g.to_dict() for g in self.guards]}) | (
            {} if self.xy_monitored is None else {"xy_monitored": [f.to_dict() for f in self.xy_monitored]}) | (
            {} if self.reference is None else {"reference": self.reference}) | (
            {} if self.overlap is None else {"overlap": self.overlap}) | (
            {} if self.start is None else {"start": self.start})

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


def _check_rows(
    rows: Sequence[EpisodeRow], roster: Roster, gate_sizes: Collection[int],
) -> dict[str, dict[int, list[EpisodeRow]]]:
    """Group rows by world → episode and refuse anything the arithmetic cannot honestly use:
    rows outside the gate sizes, unknown subjects, duplicate or missing replicates, a missing member or candidate on an episode
    (a max over a subset would understate the bar), inconsistent world metadata, and demand- or
    shock-digest mismatches. Twin rows are not accepted here (`split_twins` first)."""
    members = set(roster.member_ids)
    expected = {mid: set(range(roster.replicates_for(roster.member(mid)))) for mid in members}
    by_world: dict[str, dict[int, list[EpisodeRow]]] = {}
    meta: dict[str, tuple[int, str]] = {}
    for r in rows:
        if r.size not in gate_sizes:
            raise ValueError(f"world {r.world}: size {r.size} is not a gate size "
                             f"{sorted(gate_sizes)}; non-gate scales are reported outside the verdict")
        if r.subject != CANDIDATE and r.subject not in members:
            raise ValueError(f"row subject {r.subject!r} is neither the candidate nor a member of "
                             f"roster {roster.version}")
        if meta.setdefault(r.world, (r.size, r.regime)) != (r.size, r.regime):
            raise ValueError(f"world {r.world}: rows disagree on (size, regime)")
        by_world.setdefault(r.world, {}).setdefault(r.episode, []).append(r)
    if not by_world:
        raise ValueError("no episode rows")
    for world, eps in by_world.items():
        for ep, ep_rows in eps.items():
            reps: dict[str, list[int]] = {}
            for r in ep_rows:
                reps.setdefault(r.subject, []).append(r.replicate)
            for subj, got in reps.items():
                if len(got) != len(set(got)):
                    raise ValueError(f"{world}/{ep}: duplicate replicate rows for {subj}")
            missing = sorted(members - set(reps))
            if missing:
                raise ValueError(f"{world}/{ep}: no rows for roster members {missing}")
            if CANDIDATE not in reps:
                raise ValueError(f"{world}/{ep}: no candidate rows")
            for mid in members:
                if set(reps[mid]) != expected[mid]:
                    raise ValueError(f"{world}/{ep}: {mid} has replicates {sorted(reps[mid])}, "
                                     f"roster wants {sorted(expected[mid])}")
            if reps[CANDIDATE] and set(reps[CANDIDATE]) != set(range(len(reps[CANDIDATE]))):
                raise ValueError(f"{world}/{ep}: candidate replicates {sorted(reps[CANDIDATE])} "
                                 "are not 0..n-1")
            ref = next(r for r in ep_rows if r.subject == CANDIDATE)
            for r in ep_rows:
                for what in ("demand_digest", "shock_digest"):
                    if getattr(r, what) != getattr(ref, what):
                        raise DigestMismatch(
                            f"world {world} episode {ep}: {r.subject} replicate {r.replicate} "
                            f"saw {what.replace('_', ' ')} {getattr(r, what)}, candidate saw "
                            f"{getattr(ref, what)}"
                        )
    return by_world


def split_twins(rows: Sequence[EpisodeRow]) -> tuple[list[EpisodeRow], list[EpisodeRow]]:
    """(judged rows, twin rows), after checking every twin against its shocked candidate row
    (gate-harness "Twin shares the demand"): one twin per candidate (world, episode, replicate),
    the same world metadata and demand digest, and an empty shock schedule."""
    judged = [r for r in rows if not is_twin(r.subject)]
    twins = [r for r in rows if is_twin(r.subject)]
    cands = {(r.world, r.episode, r.replicate): r for r in judged if r.subject == CANDIDATE}
    seen: set[tuple[str, int, int]] = set()
    for t in twins:
        k = (t.world, t.episode, t.replicate)
        where = f"world {t.world} episode {t.episode} {t.subject} replicate {t.replicate}"
        if t.subject != TWIN:
            raise ValueError(f"{where}: only the candidate has twins ({TWIN!r})")
        if k in seen:
            raise ValueError(f"{where}: duplicate twin row")
        seen.add(k)
        c = cands.get(k)
        if c is None:
            raise ValueError(f"{where}: twin row without a candidate row")
        if (t.size, t.regime) != (c.size, c.regime):
            raise ValueError(f"{where}: twin (size, regime) differs from the candidate's")
        if t.demand_digest != c.demand_digest:
            raise DigestMismatch(f"{where} saw demand digest {t.demand_digest}, the shocked "
                                 f"candidate saw {c.demand_digest}")
        if t.shock_events != 0 or t.shock_digest != EMPTY_SHOCK_DIGEST:
            raise DigestMismatch(f"{where}: the shock-free twin has {t.shock_events} shock "
                                 f"events (shock digest {t.shock_digest})")
    return judged, twins


# add-gate-v4 D4: a reference subject's rows (the stage-B planner) carry `reference:<name>`; listed apart, never judged.
REFERENCE_PREFIX = "reference:"


def is_reference(subject: str) -> bool:
    return subject.startswith(REFERENCE_PREFIX)


def split_references(rows: Sequence[EpisodeRow]) -> tuple[list[EpisodeRow], list[EpisodeRow]]:
    """(rows the verdict reads, reference rows) (add-gate-v4 D4)."""
    return [r for r in rows if not is_reference(r.subject)], [r for r in rows if is_reference(r.subject)]


def _mean_of(vals: Iterable[float | None]) -> float | None:
    v = [x for x in vals if x is not None]
    return fmean(v) if v else None


def reference_section(by_world: Mapping[str, Mapping[int, Sequence[EpisodeRow]]], refs: Sequence[EpisodeRow],
                      roster: Roster, guard_worlds: Collection[str]) -> dict[str, object]:
    """add-gate-v4 D4: each reference subject per world on the world-episodes it played (a reference may play fewer
    than the report: one episode a world at 42), against the hindsight baseline and the candidate on the same
    episodes (replicate means; world = mean over those episodes), and per cell (size, regime, gate / guard) the
    equal-weight means over its worlds. A reference row must sit on a reported world-episode with the members' demand
    digest. Reported only."""
    out: dict[str, object] = {}
    for name in sorted({r.subject for r in refs}):
        eps: dict[str, dict[int, list[EpisodeRow]]] = {}
        for r in refs:
            if r.subject != name:
                continue
            rows = by_world.get(r.world, {}).get(r.episode)
            if rows is None:
                raise ValueError(f"{name}: {r.world}/{r.episode} is not a reported world-episode")
            if r.demand_digest != rows[0].demand_digest:
                raise DigestMismatch(f"{name}: {r.world}/{r.episode} saw demand digest {r.demand_digest}, the "
                                     f"report's rows {rows[0].demand_digest}")
            eps.setdefault(r.world, {}).setdefault(r.episode, []).append(r)
        worlds: list[dict[str, object]] = []
        cells: dict[tuple[int, str, str], list[dict[str, object]]] = {}
        for world in sorted(eps):
            played = sorted(eps[world])
            ref = fmean([_subject_value(eps[world][ep], name) for ep in played])
            base = fmean([episode_baseline({m: _subject_value(by_world[world][ep], m) for m in roster.member_ids})
                          for ep in played])
            cand = fmean([_subject_value(by_world[world][ep], CANDIDATE) for ep in played])
            first = by_world[world][played[0]][0]
            row: dict[str, object] = {
                "world": world, "size": first.size, "regime": first.regime,
                "status": GUARD if world in guard_worlds else "gate", "episodes": played, "units": ref,
                "baseline": base, "candidate": cand,
                "deaths": sum(1 for ep in played for r in eps[world][ep] if r.dead),
                "over_baseline": ref / base if base else None,
                "candidate_over_reference": cand / ref if ref else None}
            worlds.append(row)
            cells.setdefault((first.size, first.regime, str(row["status"])), []).append(row)
        out[name] = {"worlds": worlds, "cells": [
            {"size": z, "regime": g, "status": st, "worlds": len(ws),
             "over_baseline": _mean_of(w["over_baseline"] for w in ws),  # type: ignore[misc]
             "candidate_over_reference": _mean_of(w["candidate_over_reference"] for w in ws)}  # type: ignore[misc]
            for (z, g, st), ws in sorted(cells.items())]}
    return out


def overlap_section(worlds: Sequence[WorldResult], overlap: Collection[str],
                    gate_sizes: Collection[int]) -> dict[str, object] | None:
    """add-gate-v4 D7: the overlap worlds the report holds and every gate cell (size, regime; gating non-guard worlds)
    holding one, with them and without them: the equal-weight means of the worlds' units ratio, full-order ratio and
    paired-guard ratios (None where no world has one). None when the report holds no overlap world."""
    named = set(overlap)
    present = sorted(w.world for w in worlds if w.world in named)
    if not present:
        return None

    def means(group: Sequence[WorldResult]) -> dict[str, float | None]:
        return {"mean_ratio": _mean_of(w.ratio for w in group),
                "full_orders_ratio": _mean_of(w.full_order_ratio for w in group),
                "run_down_ratio": _mean_of(w.run_down_ratio for w in group),
                "worst_fill_ratio": _mean_of(w.worst_fill_ratio for w in group)}

    cells = []
    for size in sorted(gate_sizes):
        for regime in REGIMES:
            group = [w for w in worlds if w.size == size and w.regime == regime and w.gating and w.status != GUARD]
            held = [w.world for w in group if w.world in named]
            if held:
                rest = [w for w in group if w.world not in named]
                cells.append({"size": size, "regime": regime, "overlap_worlds": held, "worlds": len(group),
                              "with": means(group), "without": means(rest) if rest else None})
    return {"worlds": present, "cells": cells}


def _subject_value(rows: Sequence[EpisodeRow], subject: str) -> float:
    return replicate_mean([r.units for r in sorted(rows, key=lambda r: r.replicate)
                           if r.subject == subject])


def _monitored_means(rows: Sequence[EpisodeRow]) -> tuple[tuple[str, float | None], ...]:
    """Pass-through: mean of each monitored metric over the candidate's rows, skipping None (a
    metric with no denominator on that episode); None when no row has it."""
    out = []
    for name in MONITORED:
        vals = [getattr(r, name) for r in rows if getattr(r, name) is not None]
        out.append((name, fmean(vals) if vals else None))
    return tuple(out)


def _episode_failures(r: EpisodeRow, x: float, y: float) -> list[Failure]:
    """Death, run-down and starvation failures of one candidate row."""
    scope = {"size": r.size, "regime": r.regime, "world": r.world, "episode": r.episode,
             "replicate": r.replicate}
    out: list[Failure] = []
    if r.dead:
        out.append(Failure(ZERO_DEATH_CLAUSE, "episode ended in system death", 1.0, 0.0, **scope))
    if r.r_start is None or r.r_end is None:
        out.append(Failure(RUN_DOWN_CLAUSE, "run-down unmeasurable (r_start or r_end is None)",
                           None, x, **scope))
    elif r.r_end < x * r.r_start:
        out.append(Failure(
            RUN_DOWN_CLAUSE, f"r_end {r.r_end!r} < X·r_start {x * r.r_start!r}",
            r.r_end / r.r_start if r.r_start else None, x, **scope))
    for consumer, rate in r.consumer_fill_rate:
        if rate is not None and rate < y:
            out.append(Failure(STARVATION_CLAUSE, f"consumer {consumer} fill rate {rate!r} < Y",
                               rate, y, consumer=consumer, **scope))
    return out


def _replicated_failures(reps: Sequence[EpisodeRow], x: float,
                         y: float) -> tuple[list[Failure], list[Failure]]:
    """(gating, monitored) failures of one candidate episode under v3+ parameters (add-gate-v3
    D6; gate-harness "Side effects of a replicated candidate").

    - Deaths per replicate: a death has no mean, so each dead replicate fails, named.
    - Run-down on the replicate mean of r_end / r_start over replicates with r_start > 0 (the
      statistic `episode_bests` calibrates X on). Fail-closed as v1 / v2: any replicate with
      r_start or r_end None fails the episode as unmeasurable. With every r_start 0 there is no
      ratio and the check passes, as v1 / v2's r_end >= X·0 does.
    - Starvation per consumer on the replicate mean of its fill rate, over replicates where it
      ordered (the statistic Y is calibrated on); a consumer that ordered in none is not judged.
    - The per-replicate run-down and starvation failures v1 / v2 would record are returned as
      monitored, never gating."""
    first = reps[0]
    scope = {"size": first.size, "regime": first.regime, "world": first.world,
             "episode": first.episode}
    gating = [f for r in reps for f in _episode_failures(r, x, y)
              if f.clause == ZERO_DEATH_CLAUSE]
    monitored = [f for r in reps for f in _episode_failures(r, x, y)
                 if f.clause != ZERO_DEATH_CLAUSE]
    if any(r.r_start is None or r.r_end is None for r in reps):
        gating.append(Failure(RUN_DOWN_CLAUSE, "run-down unmeasurable (r_start or r_end is None "
                              "in some replicate)", None, x, **scope))
    else:
        ratios = [r.r_end / r.r_start for r in reps if r.r_start]  # type: ignore[operator]
        if ratios and fmean(ratios) < x:
            gating.append(Failure(
                RUN_DOWN_CLAUSE, f"replicate-mean r_end/r_start {fmean(ratios)!r} < X over "
                f"{len(ratios)} replicate(s)", fmean(ratios), x, **scope))
    consumers = sorted({c for r in reps for c, _ in r.consumer_fill_rate})
    for c in consumers:
        rates = [dict(r.consumer_fill_rate).get(c) for r in reps]
        vals = [v for v in rates if v is not None]
        if vals and fmean(vals) < y:
            gating.append(Failure(
                STARVATION_CLAUSE, f"consumer {c} replicate-mean fill rate {fmean(vals)!r} < Y "
                f"over {len(vals)} replicate(s)", fmean(vals), y, consumer=c, **scope))
    return gating, monitored


def reference_member(rows: Sequence[EpisodeRow], roster: Roster) -> str:
    """The member that sets one world-episode's hindsight baseline: the largest replicate-mean units, ties to the
    smallest member id (as `episode_bests`; the reference of `full_orders` and of the paired guards, R8 / R11)."""
    values = {mid: _subject_value(rows, mid) for mid in roster.member_ids}
    best = max(values.values())
    return min(mid for mid, v in values.items() if v == best)


def tied_members(rows: Sequence[EpisodeRow], roster: Roster) -> list[str]:
    """The members tied at one world-episode's hindsight baseline: those whose replicate-mean units equal the largest,
    by `reference_member`'s own value and equality, in id order (add-run-down-tie-reference D2)."""
    values = {mid: _subject_value(rows, mid) for mid in roster.member_ids}
    best = max(values.values())
    return sorted(mid for mid, v in values.items() if v == best)


def run_down_reference_member(rows: Sequence[EpisodeRow], roster: Roster, measure: str | None,
                              rule: str | None) -> str:
    """The member the paired run-down guard reads against on one world-episode (add-run-down-tie-reference D2):
    `reference_member` without a rule; under `least_tied` the tied member with the least run-down statistic, ties to
    the smallest id, a tied member whose statistic is unmeasurable (or undefined) passed over; none measurable, the
    present reference."""
    if rule is None:
        return reference_member(rows, roster)
    if rule != LEAST_TIED:
        raise ValueError(f"run_down_reference {rule!r} is none of {RUN_DOWN_REFERENCES}")
    stats = []
    for mid in tied_members(rows, roster):
        ok, v = run_down_statistic(sorted((r for r in rows if r.subject == mid), key=lambda r: r.replicate), measure)
        if ok and v is not None:
            stats.append((v, mid))
    return min(stats)[1] if stats else reference_member(rows, roster)


def run_down_statistic(reps: Sequence[EpisodeRow], measure: str | None = None) -> tuple[bool, float | None]:
    """(measurable, value) of one subject's run-down on one world-episode (R11 ruling 1, D6's statistic): the
    replicate mean of r_end / r_start over replicates with r_start > 0. Unmeasurable when some replicate has r_start
    or r_end None; value None when measurable but no replicate has r_start > 0.

    Under `measure = working_capacity` (add-gate-v4 D5, ADR-0077) the replicate mean of the working capacity at the
    end; unmeasurable when some replicate lacks it."""
    if measure == WORKING_CAPACITY:
        if not reps or any(r.working_end is None for r in reps):
            return False, None
        return True, fmean([float(r.working_end) for r in reps])  # type: ignore[arg-type]
    if measure is not None:
        raise ValueError(f"run_down_measure {measure!r} is none of {RUN_DOWN_MEASURES}")
    if not reps or any(r.r_start is None or r.r_end is None for r in reps):
        return False, None
    ratios = [r.r_end / r.r_start for r in reps if r.r_start]  # type: ignore[operator]
    return True, (fmean(ratios) if ratios else None)


def worst_fill_statistic(reps: Sequence[EpisodeRow]) -> float | None:
    """One subject's worst fill on one world-episode (R11 ruling 1): the smallest, over the consumers that ordered in
    at least one replicate, of the replicate-mean fill rate (over the replicates where it ordered); None when no
    consumer ordered."""
    by_consumer: dict[str, list[float]] = {}
    for r in reps:
        for c, rate in r.consumer_fill_rate:
            if rate is not None:
                by_consumer.setdefault(c, []).append(rate)
    return min(fmean(v) for v in by_consumer.values()) if by_consumer else None


def capped_ratio(candidate: float, reference: float | None) -> float:
    """An episode ratio of the paired guards (R11 ruling 1): min(1, candidate / reference); 1 when the reference's
    statistic is 0 or undefined. Capped because a guard measures being worse: a hollow reference episode must not
    pay for a shortfall elsewhere."""
    if not reference:
        return 1.0
    return min(1.0, candidate / reference)


@dataclass(frozen=True)
class PairedWorld:
    """One subject's paired guards on one world (R11): the two world ratios (means over the episodes that have an
    episode ratio), the subject's and the reference's statistics (means over the episodes that have one), the
    episodes whose run-down is unmeasurable for the subject (each fails `run_down_ratio` by itself) and, per episode,
    the reference member."""

    run_down_ratio: float | None
    worst_fill_ratio: float | None
    candidate_run_down: float | None
    reference_run_down: float | None
    candidate_worst_fill: float | None
    reference_worst_fill: float | None
    unmeasurable: tuple[int, ...]
    references: tuple[tuple[int, str], ...]
    # add-gate-v4 D5, under `working_capacity` only (reported, never deciding): the subject's and the reference's
    # working capacity projected past the end (means over the episodes that have it) and the world's ratio (mean over
    # its episodes of the capped episode ratios)
    candidate_projected: float | None = None
    reference_projected: float | None = None
    projected_ratio: float | None = None
    # add-run-down-tie-reference: per episode the run-down guard's reference (= `references` without the field)
    rd_references: tuple[tuple[int, str], ...] = ()


def unmeasurable_detail(measure: str | None) -> str:
    """A run-down unmeasurable failure's text under `measure` (v3's text without one)."""
    return ("run-down unmeasurable (working capacity at the end is None in some replicate)"
            if measure == WORKING_CAPACITY else "run-down unmeasurable (r_start or r_end is None in some replicate)")


def _projection(reps: Sequence[EpisodeRow]) -> float | None:
    v = [float(r.working_projected) for r in reps if r.working_projected is not None]
    return fmean(v) if v else None


def paired_world(eps: Mapping[int, Sequence[EpisodeRow]], episodes: Sequence[int], roster: Roster,
                 subject: str = CANDIDATE, measure: str | None = None,
                 rd_reference: str | None = None) -> PairedWorld:
    """`subject`'s paired guards on one world against the member that sets each episode's hindsight baseline (R11
    ruling 1). A subject that is itself the reference on an episode gets ratio 1 there. A measurable run-down with no
    replicate of r_start > 0 has no statistic and counts as ratio 1 (as X's check passes it); an episode where none
    of the subject's consumers ordered is skipped by worst fill. `measure` picks the run-down statistic
    (`run_down_statistic`); under `working_capacity` the projection past the end is reported beside it.
    `rd_reference` (add-run-down-tie-reference D2): the run-down guard's reference among tied members
    (`run_down_reference_member`); the projection on the same member; worst fill keeps `reference_member`."""
    rd_r, wf_r, c_rd, r_rd, c_wf, r_wf = [], [], [], [], [], []
    c_pr, r_pr, pr_r = [], [], []
    unmeasurable, refs, rd_refs = [], [], []
    for ep in episodes:
        rows = eps[ep]
        ref = reference_member(rows, roster)
        refs.append((ep, ref))
        mine = sorted((r for r in rows if r.subject == subject), key=lambda r: r.replicate)
        theirs = sorted((r for r in rows if r.subject == ref), key=lambda r: r.replicate)
        rd_ref = ref if rd_reference is None else run_down_reference_member(rows, roster, measure, rd_reference)
        rd_refs.append((ep, rd_ref))
        theirs_rd = theirs if rd_ref == ref else sorted((r for r in rows if r.subject == rd_ref),
                                                        key=lambda r: r.replicate)
        ok, c = run_down_statistic(mine, measure)
        ref_ok, rv = run_down_statistic(theirs_rd, measure)
        if measure == WORKING_CAPACITY:
            cp, rp = _projection(mine), _projection(theirs_rd)
            if rp is not None:
                r_pr.append(rp)
            if cp is not None:
                c_pr.append(cp)
                pr_r.append(capped_ratio(cp, rp))
        rv = rv if ref_ok else None
        if rv is not None:
            r_rd.append(rv)
        if not ok:
            unmeasurable.append(ep)
        else:
            if c is not None:
                c_rd.append(c)
            rd_r.append(1.0 if c is None else capped_ratio(c, rv))
        cw, rw = worst_fill_statistic(mine), worst_fill_statistic(theirs)
        if rw is not None:
            r_wf.append(rw)
        if cw is not None:
            c_wf.append(cw)
            wf_r.append(capped_ratio(cw, rw))
    m = lambda v: fmean(v) if v else None  # noqa: E731
    return PairedWorld(m(rd_r), m(wf_r), m(c_rd), m(r_rd), m(c_wf), m(r_wf), tuple(unmeasurable), tuple(refs),
                       m(c_pr), m(r_pr), m(pr_r), tuple(rd_refs))


def paired_stand_in(rows: Sequence[EpisodeRow], roster: Roster,
                    statuses: Mapping[str, str], measure: str | None = None) -> list[dict[str, object]]:
    """R11 ruling 4 (reported with the screen, never deciding): per cell (size, regime, status gate / guard) both
    paired-guard ratios of every roster member played as a stand-in candidate against the member that sets each
    episode's hindsight baseline, aggregated as the clauses aggregate (world = mean over its episodes, cell =
    equal-weight mean over its gating worlds, i.e. hindsight baseline > 0), with the stand-in's unmeasurable
    run-down episodes and the reference members (episodes each sets in the cell)."""
    eps_by_world: dict[str, dict[int, list[EpisodeRow]]] = {}
    for r in rows:
        eps_by_world.setdefault(r.world, {}).setdefault(r.episode, []).append(r)
    cells: dict[tuple[int, str, str], list[str]] = {}
    for world in sorted(eps_by_world):
        eps = eps_by_world[world]
        episodes = sorted(eps)
        baseline = world_baseline([episode_baseline({m: _subject_value(eps[e], m) for m in roster.member_ids})
                                   for e in episodes])
        if baseline == 0:
            continue
        first = eps[episodes[0]][0]
        cells.setdefault((first.size, first.regime, statuses[world]), []).append(world)
    out: list[dict[str, object]] = []
    for (size, regime, status), worlds in sorted(cells.items()):
        refs: dict[str, int] = {}
        per_member: dict[str, list[PairedWorld]] = {m: [] for m in roster.member_ids}
        for world in worlds:
            eps = eps_by_world[world]
            for m in roster.member_ids:
                per_member[m].append(paired_world(eps, sorted(eps), roster, subject=m, measure=measure))
            for _, ref in per_member[roster.member_ids[0]][-1].references:
                refs[ref] = refs.get(ref, 0) + 1
        for m in roster.member_ids:
            pws = per_member[m]
            rd = [p.run_down_ratio for p in pws if p.run_down_ratio is not None]
            wf = [p.worst_fill_ratio for p in pws if p.worst_fill_ratio is not None]
            out.append({"size": size, "regime": regime, "status": status, "member": m, "worlds": len(worlds),
                        "run_down_ratio": regime_ratio(rd) if rd else None,
                        "worst_fill_ratio": regime_ratio(wf) if wf else None,
                        "unmeasurable_run_down": sum(len(p.unmeasurable) for p in pws),
                        "references": ";".join(f"{k}:{v}" for k, v in sorted(refs.items(), key=lambda kv: (-kv[1], kv[0])))})
    return out


def _paired_cell(group: Sequence[WorldResult], what: str, margin: float, size: int, regime: str,
                 where: str, failures: dict[str, list[Failure]]) -> tuple[float | None, bool]:
    """One cell of a paired guard (R11): the equal-weight mean of the gating worlds' ratios, at least `margin`; a
    cell without any world ratio fails, never skipped."""
    clause = RUN_DOWN_RATIO_CLAUSE if what == "run_down_ratio" else WORST_FILL_RATIO_CLAUSE
    vals = [getattr(w, what) for w in group if getattr(w, what) is not None]
    mean = regime_ratio(vals) if vals else None
    ok = mean is not None and mean >= margin
    if not ok:
        failures[clause].append(Failure(
            clause, (f"{where}mean {what} {mean!r} < {margin!r}" if mean is not None
                     else f"{where}no gating world with a {what}"), mean, margin, size=size, regime=regime))
    return mean, ok


def compute_report(
    rows: Sequence[EpisodeRow], roster: Roster, params: SideEffectParams, registry_version: str,
    gate_sizes: Collection[int] = GATE_SIZES, world_family: Mapping[str, str] | None = None,
    guard_worlds: Collection[str] = (), overlap_worlds: Collection[str] = (),
) -> GateReport:
    """The gate report and verdict, a pure function of the rows and the frozen versions (D6).
    `gate_sizes` defaults to the acceptance sizes; only fixtures narrow it. Twin rows are
    checked (`split_twins`) and then dropped: resilience is a report, not a clause.

    v1 / v2 parameters: one X and Y for every world, each candidate row checked on its own
    (unchanged). v3+ parameters (add-gate-v3 D4, D6): `world_family` (world -> family) is
    required, each world is checked against its family's X / Y, and a candidate episode's run-down
    and starvation are judged on its replicate means (`_replicated_failures`), deaths per
    replicate, with per-replicate violations reported as monitored."""
    if not gate_sizes:
        raise ValueError("no gate sizes")
    start = None
    if params.warmup_cycles is not None:  # add-gate-v4 D9: the start reported from the rows as played, then the view
        start = start_section(rows, roster, params.warmup_cycles)
        rows = [after_warmup(r, params.warmup_cycles) for r in rows]
    judged, _ = split_twins(rows)
    judged, refs = split_references(judged)  # add-gate-v4 D4: listed apart, outside the verdict
    by_world = _check_rows(judged, roster, gate_sizes)
    v3 = params.per_family
    if v3:
        if world_family is None:
            raise ValueError(f"side-effect parameters {params.name!r} are per family: the report "
                             "needs each world's family")
        unknown = sorted(set(by_world) - set(world_family))
        if unknown:
            raise ValueError(f"no family for worlds {unknown[:3]}")
        missing = params.missing_families(world_family[w] for w in by_world)
        if missing:
            raise ValueError(f"side-effect parameters {params.name!r} ({params.version[:12]}) "
                             f"record no X / Y for families {missing} present in the report")
    z = params.full_orders_margin
    g_margin = params.no_regression_margin
    guard_worlds = set(guard_worlds)
    if guard_worlds & set(by_world) and g_margin is None:
        raise ValueError(f"side-effect parameters {params.name!r} set no no-regression margin, but the report has "
                         f"guard worlds {sorted(guard_worlds & set(by_world))[:3]} (add-gate-v3 R9)")
    paired = params.paired  # add-gate-v3 R11: the paired guards decide, X / Y are monitored
    base_clauses = CLAUSES if not paired else tuple(
        {RUN_DOWN_CLAUSE: RUN_DOWN_RATIO_CLAUSE, STARVATION_CLAUSE: WORST_FILL_RATIO_CLAUSE}.get(c, c) for c in CLAUSES)
    clause_names = (base_clauses + ((FULL_ORDERS_CLAUSE,) if z is not None else ())
                    + ((NO_REGRESSION_CLAUSE,) if g_margin is not None else ()))
    measure = params.run_down_measure  # add-gate-v4 D5
    if measure is not None and not all(has_working(r) for eps in by_world.values() for rs in eps.values()
                                       for r in rs):
        raise ValueError(f"side-effect parameters {params.name!r} read run-down as {measure}, but some rows carry no "
                         "working capacity (rows of a set without the v4 world rule values)")
    if z is not None and not all(has_order_counts(r) for eps in by_world.values() for rs in eps.values()
                                 for r in rs):
        raise ValueError(f"side-effect parameters {params.name!r} set a full-order margin, but some rows carry no "
                         "order counts (a world without partial delivery, or a file written before task 14.4)")
    worlds: list[WorldResult] = []
    failures: dict[str, list[Failure]] = {c: [] for c in clause_names}
    rep_violations: list[Failure] = []
    xy_monitored: list[Failure] = []
    for world in sorted(by_world):
        eps = by_world[world]
        episodes = tuple(sorted(eps))
        any_row = eps[episodes[0]][0]
        size, regime = any_row.size, any_row.regime
        ep_baselines = [
            episode_baseline({mid: _subject_value(eps[ep], mid) for mid in roster.member_ids})
            for ep in episodes
        ]
        baseline = world_baseline(ep_baselines)
        cand_mean = fmean([_subject_value(eps[ep], CANDIDATE) for ep in episodes])
        cand_rows = [r for ep in episodes
                     for r in sorted(eps[ep], key=lambda r: r.replicate) if r.subject == CANDIDATE]
        family = world_family[world] if v3 else None  # type: ignore[index]
        x, y = params.values_for(family)
        monitored_fail: list[Failure] = []
        if v3:
            ep_fail = []
            for ep in episodes:
                g, m = _replicated_failures(
                    sorted((r for r in eps[ep] if r.subject == CANDIDATE),
                           key=lambda r: r.replicate), x, y)
                ep_fail += g
                monitored_fail += m
        else:
            ep_fail = [f for r in cand_rows for f in _episode_failures(r, x, y)]
        xy_fail: list[Failure] = []
        pw = None
        if paired:  # R11 ruling 2: X / Y no longer decide; ruling 1: the paired guards' unmeasurable run-down does
            xy_fail = [f for f in ep_fail if f.clause != ZERO_DEATH_CLAUSE]
            ep_fail = [f for f in ep_fail if f.clause == ZERO_DEATH_CLAUSE]
            pw = paired_world(eps, episodes, roster, measure=measure, rd_reference=params.run_down_reference)
            ep_fail += [Failure(RUN_DOWN_RATIO_CLAUSE, unmeasurable_detail(measure), None, params.run_down_margin,
                                size=size, regime=regime, world=world, episode=ep) for ep in pw.unmeasurable]
        gating = baseline != 0
        ratio = world_ratio(cand_mean, baseline) if gating else None
        shares = _full_order_shares(eps, episodes, roster) if z is not None else (None, None, None)
        guard = world in guard_worlds
        if gating:
            for f in ep_fail:
                failures[f.clause].append(f)
            rep_violations += monitored_fail
            xy_monitored += xy_fail
            if not guard and ratio < NO_LOSING_FLOOR:  # type: ignore[operator]  # R9: units margins on gate worlds
                failures[NO_LOSING_CLAUSE].append(Failure(
                    NO_LOSING_CLAUSE, f"world ratio {ratio!r} < {NO_LOSING_FLOOR!r}", ratio,
                    NO_LOSING_FLOOR, size=size, regime=regime, world=world))
        worlds.append(WorldResult(
            world=world, size=size, regime=regime, episodes=episodes, candidate_mean=cand_mean,
            baseline=baseline, ratio=ratio, gating=gating,
            deaths=sum(1 for f in ep_fail if f.clause == ZERO_DEATH_CLAUSE),
            run_down_failures=sum(1 for f in ep_fail if f.clause in (RUN_DOWN_CLAUSE, RUN_DOWN_RATIO_CLAUSE)),
            starvation_failures=len({(f.episode, f.replicate) for f in ep_fail
                                     if f.clause == STARVATION_CLAUSE}),
            monitored=_monitored_means(cand_rows),
            family=family,
            replicate_violations=(len({(f.episode, f.replicate) for f in monitored_fail})
                                  if v3 else None),
            full_order_share=shares[0], baseline_full_order_share=shares[1], full_order_ratio=shares[2],
            status=GUARD if guard else None,
            **({} if pw is None else dict(
                episodes_below_x=len({f.episode for f in xy_fail if f.clause == RUN_DOWN_CLAUSE}),
                consumers_below_y=len({(f.episode, f.consumer) for f in xy_fail if f.clause == STARVATION_CLAUSE}),
                run_down_ratio=pw.run_down_ratio, worst_fill_ratio=pw.worst_fill_ratio,
                candidate_run_down=pw.candidate_run_down, reference_run_down=pw.reference_run_down,
                candidate_worst_fill=pw.candidate_worst_fill, reference_worst_fill=pw.reference_worst_fill,
                candidate_projected=pw.candidate_projected, reference_projected=pw.reference_projected,
                projected_ratio=pw.projected_ratio,
                run_down_references=(";".join(f"{e}:{m}" for e, m in pw.rd_references)
                                     if params.run_down_reference is not None else None))),
        ))

    regimes: list[RegimeResult] = []
    for size in sorted(gate_sizes):
        for regime in REGIMES:
            group = [w for w in worlds if w.size == size and w.regime == regime and w.gating
                     and w.status != GUARD]
            margin = MARGINS[regime]
            mean = regime_ratio([w.ratio for w in group]) if group else None  # type: ignore[misc]
            margin_ok = mean is not None and mean >= margin
            if not margin_ok:
                detail = (f"mean ratio {mean!r} < {margin!r}" if mean is not None
                          else "no gating worlds in this regime at this size")
                failures[MARGIN_CLAUSE[regime]].append(Failure(
                    MARGIN_CLAUSE[regime], detail, mean, margin, size=size, regime=regime))
            fo = None
            if z is not None:  # R8: the cell's full-order ratio, aggregated as the units clause aggregates
                fr = [w.full_order_ratio for w in group if w.full_order_ratio is not None]
                fo = regime_ratio(fr) if fr else None
                if fo is None or fo < z:
                    failures[FULL_ORDERS_CLAUSE].append(Failure(
                        FULL_ORDERS_CLAUSE, (f"mean full-order ratio {fo!r} < {z!r}" if fo is not None
                                             else "no gating world with a full-order ratio"),
                        fo, z, size=size, regime=regime))
            regimes.append(RegimeResult(
                size=size, regime=regime, worlds=tuple(w.world for w in group), mean_ratio=mean,
                margin=margin, margin_passed=margin_ok,
                no_losing_passed=all(w.ratio >= NO_LOSING_FLOOR for w in group),  # type: ignore[operator]
                full_orders_ratio=fo, full_orders_margin=z,
                full_orders_passed=None if z is None else (fo is not None and fo >= z),
                **_paired_fields(params, group, size, regime, "", failures),
            ))

    guards: list[GuardResult] | None = None
    if g_margin is not None:  # R9: guard worlds, no regression per size and regime
        guards = []
        for size in sorted(gate_sizes):
            for regime in REGIMES:
                registered = [w for w in worlds if w.size == size and w.regime == regime and w.status == GUARD]
                if not registered:
                    continue
                group = [w for w in registered if w.gating]
                mean = guard_ratio(group) if group else None
                if mean is None or mean < g_margin:  # an empty cell (every guard world dropped) fails, never skipped
                    failures[NO_REGRESSION_CLAUSE].append(Failure(
                        NO_REGRESSION_CLAUSE, (f"guard worlds: ratio {mean!r} < {g_margin!r}" if mean is not None
                                               else f"guard worlds: none of {len(registered)} has a non-zero "
                                                    "hindsight baseline"),
                        mean, g_margin, size=size, regime=regime))
                fo = None
                if z is not None:
                    fr = [w.full_order_ratio for w in group if w.full_order_ratio is not None]
                    fo = regime_ratio(fr) if fr else None
                    if fo is None or fo < z:
                        failures[FULL_ORDERS_CLAUSE].append(Failure(
                            FULL_ORDERS_CLAUSE, (f"guard worlds: mean full-order ratio {fo!r} < {z!r}"
                                                 if fo is not None else "guard worlds: no full-order ratio"),
                            fo, z, size=size, regime=regime))
                guards.append(GuardResult(
                    size=size, regime=regime, worlds=tuple(w.world for w in group), mean_ratio=mean,
                    margin=g_margin, passed=mean is not None and mean >= g_margin, full_orders_ratio=fo,
                    full_orders_margin=z, pooled_ratio=guard_ratio(group, "pooled_units") if group else None,
                    full_orders_passed=None if z is None else (fo is not None and fo >= z),
                    **_paired_fields(params, group, size, regime, "guard worlds: ", failures)))

    clauses = tuple(ClauseVerdict(c, not failures[c], tuple(failures[c])) for c in clause_names)
    failing = tuple(c.clause for c in clauses if not c.passed)
    return GateReport(
        roster_version=roster.version, registry_version=registry_version,
        params_version=params.version, x=params.x, y=params.y,
        worlds=tuple(worlds), regimes=tuple(regimes), clauses=clauses,
        non_gating_worlds=tuple(w.world for w in worlds if not w.gating),
        overall=REJECT if failing else ACCEPT, failing_clauses=failing,
        families=params.families, replicate_violations=tuple(rep_violations) if v3 else None,
        orders=order_totals(judged), guards=None if guards is None else tuple(guards),
        xy_monitored=tuple(xy_monitored) if paired else None,
        reference=reference_section(by_world, refs, roster, guard_worlds) if refs else None,
        overlap=overlap_section(worlds, overlap_worlds, gate_sizes) if overlap_worlds else None,
        start=start,
    )


def after_warmup(row: EpisodeRow, warmup: int) -> EpisodeRow:
    """The row as every unit measure of a set with warm-up `warmup` reads it (add-gate-v4 D9, ADR-0078): units,
    ordered and delivered units, order counts and per-consumer fill of the orders placed after cycle W; death,
    run-down (`r_start` / `r_end`, the working capacity cells) and the resilience trace unchanged. A row without the
    cells, or counted for another W, is refused naming it."""
    where = f"row {row.world}/{row.episode}/{row.subject}/{row.replicate}"
    if row.warmup_cycles is None:
        raise ValueError(f"{where}: the set reads the orders placed after cycle {warmup}; the row has no such cells")
    if row.warmup_cycles != warmup:
        raise ValueError(f"{where}: cells counted after cycle {row.warmup_cycles}, the set's warm-up is {warmup}")
    return replace(row, units=float(row.aw_units), ordered_units=float(row.aw_ordered_units),  # type: ignore
                   fulfilled_units=float(row.aw_units), consumer_fill_rate=row.aw_fill_rate,  # type: ignore
                   **({} if row.orders_placed is None else {
                       "orders_placed": row.aw_orders_placed, "orders_full": row.aw_orders_full,
                       "orders_partial": row.aw_orders_partial, "partial_units": row.aw_partial_units}))


def start_section(rows: Sequence[EpisodeRow], roster: Roster, warmup: int) -> dict[str, object]:
    """The start, reported and never deciding (add-gate-v4 D9): per (size, regime) cell and subject (the candidate
    and every member; twins and references left out), pooled over the cell's rows, the fill of the orders placed in
    cycles 1 to W and its ratio to the best member's, the fill of cycles W - 14 to W beside the fill after W, and
    `rising` when a subject filling at least `START_STRONG` after W filled more than `START_RISE` less in cycles
    W - 14 to W."""
    members = set(roster.member_ids)
    acc: dict[tuple[int, str, str], list[float]] = {}
    for r in rows:
        if is_twin(r.subject) or is_reference(r.subject) or (r.subject != CANDIDATE and r.subject not in members):
            continue
        if r.warmup_cycles != warmup:
            raise ValueError(f"row {r.world}/{r.episode}/{r.subject}: no after-warm-up cells for W = {warmup}")
        a = acc.setdefault((r.size, r.regime, r.subject), [0.0] * 6)
        for i, v in enumerate((r.start_units, r.start_ordered_units, r.pre_units, r.pre_ordered_units,
                               r.aw_units, r.aw_ordered_units)):
            a[i] += float(v)  # type: ignore[arg-type]
    cells: dict[str, dict[str, object]] = {}

    def fill(u: float, o: float) -> float | None:
        return u / o if o else None

    for (size, regime) in sorted({(k[0], k[1]) for k in acc}):
        subj = {k[2]: v for k, v in acc.items() if (k[0], k[1]) == (size, regime)}
        fills = {s: (fill(v[0], v[1]), fill(v[2], v[3]), fill(v[4], v[5])) for s, v in subj.items()}
        member_starts = [f[0] for s, f in fills.items() if s in members and f[0] is not None]
        best = max(member_starts) if member_starts else None
        cells[f"{size}:{regime}"] = {"best_member_start_fill": best, "subjects": {
            s: {"start_fill": f[0], "start_ratio_to_best_member": (f[0] / best) if f[0] is not None and best else None,
                "pre_fill": f[1], "after_fill": f[2],
                "rising": bool(f[1] is not None and f[2] is not None and f[2] >= START_STRONG
                               and f[1] < f[2] - START_RISE)}
            for s, f in sorted(fills.items())}}
    return {"warmup_cycles": warmup, "pre_block": [max(1, warmup - 14), warmup], "cells": cells,
            "rising": sorted(f"{c}|{s}" for c, d in cells.items() for s, v in d["subjects"].items()  # type: ignore
                             if v["rising"])}


def _paired_fields(params: SideEffectParams, group: Sequence[WorldResult], size: int, regime: str, where: str,
                   failures: dict[str, list[Failure]]) -> dict[str, object]:
    """A cell's paired-guard fields (R11), empty without the paired guards; failures recorded in place."""
    if not params.paired:
        return {}
    rd, rd_ok = _paired_cell(group, "run_down_ratio", params.run_down_margin, size, regime, where,  # type: ignore[arg-type]
                             failures)
    wf, wf_ok = _paired_cell(group, "worst_fill_ratio", params.worst_fill_margin, size, regime, where,  # type: ignore[arg-type]
                             failures)
    out: dict[str, object] = dict(
        run_down_ratio=rd, run_down_margin=params.run_down_margin, run_down_passed=rd_ok,
        worst_fill_ratio=wf, worst_fill_margin=params.worst_fill_margin, worst_fill_passed=wf_ok)
    if params.run_down_measure is not None:  # add-gate-v4 D5: the projection, reported
        pr = [w.projected_ratio for w in group if w.projected_ratio is not None]
        out |= dict(run_down_measure=params.run_down_measure, projected_ratio=regime_ratio(pr) if pr else None)
    return out


def guard_ratio(group: Sequence[WorldResult], how: str = "world_mean") -> float:
    """A guard cell's ratio (R9) over its gating guard worlds: `world_mean` (deciding, ruling 12) = the equal-weight
    mean of world ratios; `pooled_units` (reported only) = Σ candidate units / Σ hindsight-baseline units (world means
    over their episodes)."""
    if how == "world_mean":
        return regime_ratio([w.ratio for w in group])  # type: ignore[misc]
    if how == "pooled_units":
        return sum(w.candidate_mean for w in group) / sum(w.baseline for w in group)
    raise ValueError(f"no-regression aggregation {how!r} is none of {NO_REGRESSION_AGGREGATIONS}")


def _row_share(r: EpisodeRow) -> float | None:
    """An episode's full-order share (R8): `orders_full / orders_placed`; None with no order placed."""
    return r.orders_full / r.orders_placed if r.orders_placed else None  # type: ignore[operator]


def _subject_share(rows: Sequence[EpisodeRow], subject: str) -> float | None:
    """A subject's full-order share on one episode: the mean over its replicates (as `replicate_mean` for units),
    skipping replicates without an order placed; None when none has one."""
    v = [s for r in rows if r.subject == subject for s in (_row_share(r),) if s is not None]
    return fmean(v) if v else None


def _full_order_shares(eps: Mapping[int, Sequence[EpisodeRow]], episodes: Sequence[int],
                       roster: Roster) -> tuple[float | None, float | None, float | None]:
    """(candidate share, hindsight-baseline share, ratio) of one world (add-gate-v3 R8). The baseline's share on a
    world-episode is the share of the member whose units set that episode's hindsight baseline (the max of the
    members' replicate-mean units, ties to the smallest member id, as `episode_bests`); each share is the mean over
    the world's episodes that have one. The ratio is None when the baseline's share is 0 or undefined."""
    cand, base = [], []
    for ep in episodes:
        member = reference_member(eps[ep], roster)
        c, b = _subject_share(eps[ep], CANDIDATE), _subject_share(eps[ep], member)
        if c is not None:
            cand.append(c)
        if b is not None:
            base.append(b)
    cs, bs = (fmean(cand) if cand else None), (fmean(base) if base else None)
    return cs, bs, (cs / bs if cs is not None and bs else None)


def order_totals(rows: Sequence[EpisodeRow]) -> tuple[tuple[int, str, str, int, int, int, int], ...] | None:
    """Per (size, regime, subject) the summed order counts (add-gate-v3 14.4), or None when no row carries them.
    Rows must all carry them or none (a mixed set is refused: some rows lost their counts)."""
    counted = [has_order_counts(r) for r in rows]
    if not any(counted):
        return None
    if not all(counted):
        raise ValueError(f"{counted.count(False)} of {len(rows)} rows lack the order counts the others carry")
    acc: dict[tuple[int, str, str], list[int]] = {}
    for r in rows:
        a = acc.setdefault((r.size, r.regime, r.subject), [0, 0, 0, 0])
        for i, c in enumerate(ORDER_COLUMNS):
            a[i] += getattr(r, c)
    return tuple((*k, *v) for k, v in sorted(acc.items()))  # type: ignore[misc]


def recompute_from_csv(
    text: str, roster: Roster, params: SideEffectParams, registry_version: str,
    gate_sizes: Collection[int] = GATE_SIZES, world_family: Mapping[str, str] | None = None,
    guard_worlds: Collection[str] = (), overlap_worlds: Collection[str] = (),
) -> GateReport:
    """`--mode recompute` core (D6): the report rebuilt from `episodes.csv` text alone (plus the
    pinned world families under v3+ parameters and the pinned guard worlds, R9)."""
    return compute_report(rows_from_csv(text), roster, params, registry_version, gate_sizes,
                          world_family, guard_worlds, overlap_worlds)


# --- resilience rows (add-shocks-i-drift D6, D10; gate-harness "Resilience rows in a report") ---

RESILIENCE_COLUMNS = (
    "world", "size", "regime", "episode", "subject", "replicate", "kind", "producer",
    "capacity_types", "start", "end", "magnitude", "recovered", "recovery_cycle",
    "recovery_cycles", "dip_units", "dip_fraction", "overlapped",
)


def _res_cell(v: object) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, tuple):
        return ";".join(str(x) for x in v)
    return str(v)


def resilience_table(
    rows: Sequence[EpisodeRow], params: Mapping[str, ResilienceParams],
) -> list[dict[str, str]]:
    """`resilience.csv`: for every candidate row on a world in `params` (the worlds with shocks,
    each with its profile's window and tolerance), one line per shock that took effect,
    against the matching twin row (`eval/resilience.resilience_rows`). A pure function of the
    rows, so `--mode recompute` rebuilds it. A twin that died before the shocked episode ended
    completes nothing after its death, so its trace is padded with zeros to the shocked length."""
    judged, twins = split_twins(rows)
    twin_of = {(t.world, t.episode, t.replicate): t for t in twins}
    out: list[dict[str, str]] = []
    cands = sorted((r for r in judged if r.subject == CANDIDATE and r.world in params),
                   key=lambda r: (r.world, r.episode, r.replicate))
    for c in cands:
        where = f"world {c.world} episode {c.episode} replicate {c.replicate}"
        t = twin_of.get((c.world, c.episode, c.replicate))
        if t is None:
            raise ValueError(f"{where}: no twin row for a candidate episode on a world with shocks")
        if c.shock_schedule is None or c.fulfilled_trace is None or t.fulfilled_trace is None:
            raise ValueError(f"{where}: candidate or twin row lacks the recorded schedule/trace")
        schedule = shock_model_from_dict({"events": json.loads(c.shock_schedule)}).events
        twin_trace = list(t.fulfilled_trace)
        if len(twin_trace) < len(c.fulfilled_trace):
            if not t.dead:
                raise ValueError(f"{where}: twin played {len(twin_trace)} cycles without dying, "
                                 f"the shocked episode {len(c.fulfilled_trace)}")
            twin_trace += [0] * (len(c.fulfilled_trace) - len(twin_trace))
        res: list[ResilienceRow] = resilience_rows(
            c.fulfilled_trace, twin_trace, schedule, params[c.world], shocked_dead=c.dead)
        for x in res:
            line = {"world": c.world, "size": c.size, "regime": c.regime, "episode": c.episode,
                    "subject": c.subject, "replicate": c.replicate}
            line.update({f.name: getattr(x, f.name) for f in fields(x)})
            out.append({k: _res_cell(line[k]) for k in RESILIENCE_COLUMNS})
    return out


def resilience_to_csv(table: Sequence[Mapping[str, str]]) -> str:
    """The `resilience.csv` text: the header always (an empty table is a header-only file)."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=RESILIENCE_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(table)
    return buf.getvalue()



# --- screening: X/Y calibration and headroom (design D4, D10) ---

QUANTILE_METHOD = "nearest-rank"
CALIBRATION_RULE = (
    "D4: on every development episode take the roster member attaining the per-episode hindsight "
    "baseline (ties: smallest member id); X = q-quantile of its run-down ratio r_end/r_start, "
    "Y = q-quantile of its per-consumer fill rates (consumers that ordered nothing excluded); "
    "random members contribute replicate means."
)


def quantile_nearest_rank(values: Sequence[float], q: float) -> float:
    """Nearest-rank quantile (Hyndman-Fan type 1, the inverted empirical CDF): the k-th smallest
    value, k = ceil(q·n), at least 1. Deterministic, and always one of the observed values, so the
    bar is something a best baseline actually did."""
    if not values:
        raise ValueError("quantile of no values")
    if not 0 < q <= 1:
        raise ValueError(f"q must be in (0, 1], got {q}")
    xs = sorted(values)
    return xs[max(math.ceil(q * len(xs)), 1) - 1]


@dataclass(frozen=True)
class EpisodeBest:
    """The member attaining one episode's hindsight baseline and its side-effect values (replicate
    means for a random member). `run_down` is None when no replicate had a measurable ratio
    (r_start None or 0, or r_end None); `fill_rates` omits consumers that ordered nothing; `fill`
    is fulfilled / ordered units, None when nothing was ordered."""

    world: str
    size: int
    episode: int
    member: str
    units: float
    run_down: float | None
    fill_rates: tuple[float, ...]
    fill: float | None


def _mean_or_none(vals: Sequence[float]) -> float | None:
    return fmean(vals) if vals else None


def episode_bests(rows: Iterable[EpisodeRow], roster: Roster) -> list[EpisodeBest]:
    """Per (world, episode): the argmax member by replicate-mean units. Ties go to the smallest
    member id: the pick never looks at run-down or fill, so it cannot bias X or Y toward a lenient
    (or a strict) bar. Refuses candidate rows, non-members and incomplete member/replicate sets."""
    members = set(roster.member_ids)
    by_ep: dict[tuple[str, int], dict[str, list[EpisodeRow]]] = {}
    for r in rows:
        if r.subject == CANDIDATE:
            raise ValueError(f"candidate row on {r.world}/{r.episode}: calibration is roster-only")
        if r.subject not in members:
            raise ValueError(f"row subject {r.subject!r} is not a member of roster {roster.version}")
        by_ep.setdefault((r.world, r.episode), {}).setdefault(r.subject, []).append(r)
    out: list[EpisodeBest] = []
    for (world, ep), subj in sorted(by_ep.items()):
        values: dict[str, float] = {}
        for mid in roster.member_ids:
            reps = sorted(subj.get(mid, []), key=lambda r: r.replicate)
            want = list(range(roster.replicates_for(roster.member(mid))))
            if [r.replicate for r in reps] != want:
                raise ValueError(f"{world}/{ep}: {mid} has replicates "
                                 f"{[r.replicate for r in reps]}, roster wants {want}")
            values[mid] = replicate_mean([r.units for r in reps])
        best = max(values.values())
        member = min(mid for mid, v in values.items() if v == best)
        reps = subj[member]
        run_downs = [r.r_end / r.r_start for r in reps
                     if r.r_start not in (None, 0) and r.r_end is not None]
        consumers = sorted({c for r in reps for c, _ in r.consumer_fill_rate})
        fill_rates = []
        for c in consumers:
            v = _mean_or_none([dict(r.consumer_fill_rate)[c] for r in reps
                               if dict(r.consumer_fill_rate).get(c) is not None])
            if v is not None:
                fill_rates.append(v)
        fills = [r.fulfilled_units / r.ordered_units for r in reps
                 if r.ordered_units and r.fulfilled_units is not None]
        out.append(EpisodeBest(world=world, size=reps[0].size, episode=ep, member=member,
                               units=best, run_down=_mean_or_none(run_downs),
                               fill_rates=tuple(fill_rates), fill=_mean_or_none(fills)))
    return out


def rows_digest(rows: Iterable[EpisodeRow]) -> str:
    """sha256 over the exact rows, order-independent: each row in its CSV form (`row_to_dict`,
    every identity and value field, floats as repr), sorted. Any change to any field of any row
    changes it; reordering the rows does not. A `SHOCK_COLUMNS` field at its default (no shocks,
    nothing recorded) is left out, so rows without shocks digest as they did before those
    columns existed (a v1 screen's frozen parameter evidence is unchanged)."""
    canon = sorted(json.dumps(_digest_form(r), sort_keys=True) for r in rows)
    return content_hash({"rows": canon})


_SHOCK_DEFAULTS = {name: _cell(name, f.default) for f in fields(EpisodeRow)
                   for name in (f.name,) if name in SHOCK_COLUMNS}


def _digest_form(r: EpisodeRow) -> dict[str, str]:
    d = row_to_dict(r)
    for name, default in _SHOCK_DEFAULTS.items():
        if d[name] == default:
            del d[name]
    return d


@dataclass(frozen=True)
class Calibration:
    x: float
    y: float
    q: float
    method: str
    episodes: int
    run_down_values: int
    fill_values: int
    rows_digest: str  # the exact roster rows calibrated on (`rows_digest`)
    bests_digest: str  # the per-episode argmax summary those rows reduced to

    def evidence(self) -> dict[str, object]:
        return {"episodes": self.episodes, "run_down_values": self.run_down_values,
                "fill_values": self.fill_values, "rows_digest": self.rows_digest,
                "bests_digest": self.bests_digest}


def _calibrate(rows: Sequence[EpisodeRow], roster: Roster,
               q: float) -> tuple[Calibration, list[float], list[float]]:
    bests = episode_bests(rows, roster)
    run_downs = [b.run_down for b in bests if b.run_down is not None]
    fills = [f for b in bests for f in b.fill_rates]
    if not run_downs or not fills:
        raise ValueError("no measurable run-down ratios or fill rates to calibrate on")
    canon = sorted((b.world, b.episode, b.member, b.run_down, b.fill_rates) for b in bests)
    cal = Calibration(
        x=quantile_nearest_rank(run_downs, q), y=quantile_nearest_rank(fills, q), q=q,
        method=QUANTILE_METHOD, episodes=len(bests), run_down_values=len(run_downs),
        fill_values=len(fills), rows_digest=rows_digest(rows),
        bests_digest=content_hash({"bests": [list(c) for c in canon]}))
    return cal, run_downs, fills


def calibrate_x_y(rows: Sequence[EpisodeRow], roster: Roster, q: float) -> Calibration:
    """X and Y by the D4 rule (`CALIBRATION_RULE`) with the nearest-rank quantile, over the
    roster-only `rows` (reduced by `episode_bests`). The evidence binds the exact input rows."""
    return _calibrate(rows, roster, q)[0]


@dataclass(frozen=True)
class FamilyCalibration:
    """One gate family's X / Y (add-gate-v3 D4) with its sample evidence: the value counts (in
    `calibration`), the distinct-value counts (calm worlds replay, so a deterministic argmax
    member repeats its values across episodes), whether each nearest-rank quantile is the
    sample minimum, and `small_sample` (fewer than `SMALL_SAMPLE_DISTINCT` distinct run-down or
    fill values). The flag is recorded, never a change of rule."""

    family: str
    calibration: Calibration
    run_down_distinct: int
    fill_distinct: int
    x_is_minimum: bool
    y_is_minimum: bool

    @property
    def small_sample(self) -> bool:
        return min(self.run_down_distinct, self.fill_distinct) < SMALL_SAMPLE_DISTINCT

    def evidence(self) -> dict[str, object]:
        return self.calibration.evidence() | {
            "run_down_distinct": self.run_down_distinct, "fill_distinct": self.fill_distinct,
            "x_is_minimum": self.x_is_minimum, "y_is_minimum": self.y_is_minimum,
            "small_sample": self.small_sample}

    def payload(self) -> dict[str, object]:
        return {"x": self.calibration.x, "y": self.calibration.y, "evidence": self.evidence()}


def calibrate_families(rows: Sequence[EpisodeRow], roster: Roster, q: float,
                       world_family: Mapping[str, str]) -> tuple[FamilyCalibration, ...]:
    """X / Y per gate family (add-gate-v3 D4): `calibrate_x_y`'s rule on each family's rows
    alone, pooled over sizes (so sparse_wide's 12- and 42-producer episodes form one sample). Every
    row's world must be in `world_family`: the caller passes exactly the admitted final worlds,
    so excluded or replaced worlds cannot enter a family's sample unnoticed."""
    unknown = sorted({r.world for r in rows} - set(world_family))
    if unknown:
        raise ValueError(f"rows of worlds without a family {unknown[:3]}: calibrate only the "
                         "admitted final worlds")
    by_family: dict[str, list[EpisodeRow]] = {}
    for r in rows:
        by_family.setdefault(world_family[r.world], []).append(r)
    out = []
    for family, fam_rows in sorted(by_family.items()):
        cal, run_downs, fills = _calibrate(fam_rows, roster, q)
        out.append(FamilyCalibration(
            family=family, calibration=cal, run_down_distinct=len(set(run_downs)),
            fill_distinct=len(set(fills)), x_is_minimum=cal.x == min(run_downs),
            y_is_minimum=cal.y == min(fills)))
    return tuple(out)


@dataclass(frozen=True)
class Headroom:
    """D10 for one family × size: the median over its development worlds of the hindsight-baseline
    fill rate (per world: mean over episodes of the argmax member's fulfilled / ordered units).
    Admitted iff strictly below the saturation ceiling."""

    family: str
    size: int
    worlds: int
    median_fill: float
    ceiling: float
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def headroom(bests: Sequence[EpisodeBest], world_family: Mapping[str, str],
             ceiling: float) -> list[Headroom]:
    """Headroom per family × size over the worlds in `world_family` (world -> family)."""
    per_world: dict[str, list[float]] = {}
    size_of: dict[str, int] = {}
    for b in bests:
        if b.world not in world_family:
            continue
        if b.fill is None:
            raise ValueError(f"{b.world}/{b.episode}: the argmax member ordered nothing; "
                             "no fill rate for the headroom check")
        per_world.setdefault(b.world, []).append(b.fill)
        size_of[b.world] = b.size
    missing = sorted(set(world_family) - set(per_world))
    if missing:
        raise ValueError(f"no rows for headroom worlds {missing}")
    groups: dict[tuple[str, int], list[float]] = {}
    for w, fills in per_world.items():
        groups.setdefault((world_family[w], size_of[w]), []).append(fmean(fills))
    out = []
    for (family, size), vals in sorted(groups.items()):
        med = median(vals)
        out.append(Headroom(family, size, len(vals), med, ceiling, med < ceiling))
    return out


if __name__ == "__main__":
    # `python -m tokenomics.eval.gate`: the driver lives in gate_cli so this module stays pure.
    import sys

    from .gate_cli import main

    sys.exit(main())
