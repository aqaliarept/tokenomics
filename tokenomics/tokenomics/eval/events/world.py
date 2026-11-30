"""A world's configuration as the canonical JSON `load_config` reads, keyed by its digest (add-event-store D3.2,
ruling 5): `config_json` writes it, `config_from_json` rebuilds the `Configuration` through `load_config` itself, and a
round trip must end at an equal `config_digest`. Dict order is kept (no key sorting) so a rebuilt world iterates its
capacities, recipes and inputs exactly as the original did."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ...domain.config import Configuration, load_config
from ..routing_audit import config_digest
from ..scale import config_to_dict

__all__ = ["config_digest", "config_from_json", "config_json"]


def config_json(cfg: Configuration) -> str:
    """The configuration's JSON in `load_config`'s schema, including the TTL, the fund rule and the fund mechanism when
    set."""
    data = config_to_dict(cfg)
    if cfg.order_ttl is not None:
        data["orderTtl"] = cfg.order_ttl
    if cfg.fund_rule is not None:
        data["fundRule"] = cfg.fund_rule
    if cfg.fund_mechanism is not None:  # ADR-0066
        data["fundMechanism"] = cfg.fund_mechanism
    if cfg.partial_delivery is not None:  # ADR-0069
        data["partialDelivery"] = cfg.partial_delivery
    return json.dumps(data, separators=(",", ":"))


def config_from_json(text: str) -> Configuration:
    """`load_config` on the JSON (it reads a path, so the text goes through a short-lived file under /var/tmp)."""
    with tempfile.TemporaryDirectory(dir="/var/tmp") as d:
        path = Path(d) / "config.json"
        path.write_text(text)
        return load_config(path)
