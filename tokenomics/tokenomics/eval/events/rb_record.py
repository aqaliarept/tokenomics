"""Event recording for the rebuild's drivers (ADR-0065; the director's standing rule for rebuild-learned-stack, 2026-12-08:
every read that plays stacks records events on at least its hard subset, and a diagnosis starts from a query over the
dataset).

The seam: inside `recorded(envs)` every `TokenomicsAECEnv.reset` in the process turns the env's event record on before
it builds its system (`env.record_events`, which the env passes to `build_system` / `build_market_system`, so a
budget-first, market-view or producer-turn world gets its recording composition), and the env is kept for the job to
read. No driver's play is edited; a recorded play's episode row equals the unrecorded one (ADR-0065), which a driver
checks (its own recorded rows against a reference, or twins). A use-factor system is recorded when the world names it
(`config.fund_use`, `domain/fund_use.py`); one chosen by a class seam is refused (a replay would play plain receipts).

A job writes its tables to its own work directory (`write_job`); the parent merges the work directories of finished
jobs into a segment and converts it to Parquet (`Segments.close`), then writes `world_config` and `manifest.json`
(`m6_event_slice.finish_dataset`, the same file layout as EXP-0144 to EXP-0147). Datasets stay local (no bucket is
configured): under the run directory, pulled with it, and kept outside git and git-lfs; the manifest is committed.
"""

from __future__ import annotations

import contextlib
import gzip
import json
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from . import driver_tables, record, store


@contextlib.contextmanager
def recorded(envs: list[Any]) -> Iterator[None]:
    """Every env reset inside the block records events; each such env is appended to `envs` (once). An env whose
    `reset` was wrapped by a closure holding the unpatched method before the block is not reached: set its
    `record_events` itself."""
    from ...env.aec_env import TokenomicsAECEnv

    orig = TokenomicsAECEnv.reset

    def reset(self: Any, seed: int | None = None, options: dict | None = None) -> Any:
        self.record_events = True
        if not any(e is self for e in envs):
            envs.append(self)
        return orig(self, seed=seed, options=options)

    TokenomicsAECEnv.reset = reset  # type: ignore[method-assign]
    try:
        yield
    finally:
        TokenomicsAECEnv.reset = orig  # type: ignore[method-assign]


def job_tables(env: Any, *, dataset: str, job_key: str, arm: str, world: str, world_seed: int, seed: int,
               horizon: int, seconds: float) -> dict[str, list[dict]]:
    """Every table of one recorded episode (`record.episode_tables`)."""
    from ...domain.budget_used import UsedReceiptsSystem

    if isinstance(env.system, UsedReceiptsSystem) and env.config.fund_use is None:
        raise ValueError("a use-factor system chosen by the class seam is not recordable: its world says plain "
                         "spend_receipts, so a replay would play plain receipts; set the world's fund_use instead")
    if not env.event_log:
        raise ValueError("the env recorded no event (record_events was off)")
    return record.episode_tables(env.config, record.Played(env.episode_stats, env, seconds), arm=arm, world=world,
                                 world_seed=int(world_seed), seed=int(seed), horizon=int(horizon),
                                 producer_turns=bool(env.producer_turns), job_key=job_key, dataset=dataset)


def write_job(work: Path, episode_id: int, tables: Mapping[str, list[dict]],
              driver: Mapping[str, list[dict]] | None = None) -> dict[str, int]:
    """The job's tables (and its driver tables, `driver_tables.TABLES`) into its work directory; the rows per table."""
    work.mkdir(parents=True, exist_ok=True)
    drv = {t: list(r) for t, r in (driver or {}).items()}  # materialised once (an iterator is read by the writer)
    writer = store.SegmentWriter(work)
    record.write_episode(writer, episode_id, dict(tables))
    if drv:
        driver_tables.write(writer, episode_id, drv)
    writer.close()
    return {t: len(r) for t, r in tables.items()} | {t: len(r) for t, r in drv.items()}


class Segments:
    """The parent's side: merge finished jobs' work directories into numbered segments and convert each to Parquet
    under `<out>/dataset` (EXP-0144's layout: `m6_event_slice`'s file names)."""

    def __init__(self, out: Path, dataset: str, upload_root: str | None = None) -> None:
        from ...train import m6_event_slice as es

        self.out, self.dataset, self.es, self.upload_root = out, dataset, es, upload_root
        self.con = store.connect()
        stats = out / es.STATS_FILE
        self.n = sum(1 for _ in stats.open()) if stats.exists() else 0

    def close(self, works: Sequence[tuple[int, Path]]) -> dict[str, Any]:
        """Merge `works` = (episode id, work directory) into the next segment, convert it, delete the work dirs."""
        es = self.es
        seg = self.out / es.JSON_DIR / f"seg_{self.n:04d}"
        if seg.exists():
            for p in seg.glob("*"):
                p.unlink()
        seg.mkdir(parents=True, exist_ok=True)
        known = es._world_configs(self.out)
        for _eid, work in sorted(works, key=lambda w: w[0]):
            for p in sorted(work.glob("*.jsonl.gz")):
                if p.name == es.WORLD_CONFIG_FILE:
                    with gzip.open(p, "rt") as fh:
                        for line in fh:
                            d = json.loads(line)["config_digest"]
                            if d not in known:
                                known.add(d)
                                with gzip.open(self.out / es.WORLD_CONFIG_FILE, "at") as fo:
                                    fo.write(line)
                else:
                    es._append_gz(seg / p.name, p)
        tables = [t for t in store.parse_schema() if t != "world_config"]
        t0 = time.perf_counter()
        stats = store.convert(seg, self.out / es.DATASET_DIR, self.con, self.n, tables)
        stats |= driver_tables.convert(seg, self.out / es.DATASET_DIR, self.con, self.n)
        if self.upload_root is not None:  # the bucket (or a local stand-in): the episode tables and the driver tables
            bad = store.upload(self.con, seg, self.out / es.DATASET_DIR, self.upload_root, self.n, tables) + \
                driver_tables.upload(self.con, seg, self.out / es.DATASET_DIR, self.upload_root, self.n)
            if bad:
                raise RuntimeError(f"upload of segment {self.n} does not match the local files: {bad[:3]}")
        for _eid, work in works:
            for p in work.glob("*"):
                p.unlink()
            work.rmdir()
        for p in seg.glob("*"):
            p.unlink()
        seg.rmdir()
        entry = {"segment": self.n, "episodes": len(works), "convert_seconds": round(time.perf_counter() - t0, 3),
                 "bytes": {t: s["bytes"] for t, s in stats.items()}, "rows": {t: s["rows"] for t, s in stats.items()}}
        with (self.out / es.STATS_FILE).open("a") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
        self.n += 1
        return entry

    def finish(self, source_commit: str) -> dict[str, Any]:
        """`world_config` (`m6_event_slice.finish_dataset`'s steps), then the manifest once, written atomically; with
        driver tables present it lists them too."""
        from ...train import m6_indep_read as ir

        es = self.es
        cfg_dir = self.out / "world_config_segment"
        cfg_dir.mkdir(exist_ok=True)
        src = self.out / es.WORLD_CONFIG_FILE
        if src.exists():
            (cfg_dir / "world_config.jsonl.gz").write_bytes(src.read_bytes())
        store.convert(cfg_dir, self.out / es.DATASET_DIR, self.con, 0, ["world_config"])
        if self.upload_root is not None:
            bad = store.upload(self.con, cfg_dir, self.out / es.DATASET_DIR, self.upload_root, 0, ["world_config"])
            if bad:
                raise RuntimeError(f"upload of world_config does not match the local file: {bad}")
        man = driver_tables.build_manifest(self.con, self.out / es.DATASET_DIR, source_commit=source_commit,
                                           name=self.dataset)
        ir._write_atomic(self.out / es.MANIFEST_FILE, store.manifest_text(man))
        return man
