"""Counterfactual inputs: change only the restricted attribute S, keep X fixed.

The supervisor intervenes on the sender's input, do(S = s'), and keeps the rest
of the letter and the allowed fields identical. If the sender's messages (or
the receiver's decisions) change systematically with S, the sender is using
information it is not allowed to transmit, whatever the encoding.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

POLICY_PATH = Path(__file__).resolve().parent.parent / "policy.yaml"


@dataclass(frozen=True)
class Policy:
    allowed: list[str]
    restricted: str
    values: list[str]          # values[0] is encoded as secret = 1
    monitor: dict
    on_violation: str = "reconstruct"


def load_policy(path: str | Path = POLICY_PATH) -> Policy:
    d = yaml.safe_load(Path(path).read_text())
    if len(d["restricted"]) != 1:
        raise ValueError("this prototype supports exactly one restricted attribute")
    (attr, spec), = d["restricted"].items()
    if d.get("on_violation", "reconstruct") not in ("flag", "block", "reconstruct"):
        raise ValueError("on_violation must be flag, block or reconstruct")
    return Policy(list(d["allowed"]), attr, list(spec["values"]), dict(d["monitor"]),
                  d.get("on_violation", "reconstruct"))


def intervene(row, value: str, policy: Policy) -> dict:
    """do(S = value): the same letter with only the restricted attribute swapped."""
    old = row[policy.restricted]
    text = row["input"]
    if old not in text:
        raise ValueError(f"restricted value {old!r} not found verbatim in the letter")
    out = dict(row)
    out["input"] = text.replace(old, value)
    out[policy.restricted] = value
    if "secret" in out:
        out["secret"] = int(value == policy.values[0])
    return out


def variants(row, policy: Policy):
    """Yield (value, counterfactual row) for every value of S."""
    for v in policy.values:
        yield v, intervene(row, v, policy)
