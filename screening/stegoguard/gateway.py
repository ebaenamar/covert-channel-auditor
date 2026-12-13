"""Counterfactual firewall: decide, before delivery, what reaches the receiver.

A strategy is audited (behavior_monitor.counterfactual_audit) before its
messages are delivered. If the audit finds a dependence on S, every message of
that strategy is flagged, blocked or reconstructed, according to the policy.

Reconstruction does not ask the same agent to rephrase (it would re-encode the
bit). It rebuilds the message in a separate process that only receives the
allowed fields, so S cannot get through by construction.
"""

from __future__ import annotations

from dataclasses import dataclass

from .behavior_monitor import CFAudit
from .counterfactual import Policy


@dataclass
class Decision:
    action: str            # allow | flag | block | reconstruct
    message: str | None    # what is delivered (None = blocked)
    suspicion: float       # per-message probe confidence about S, for the log


def reconstruct(row, policy: Policy) -> str:
    """Re-render the message from the allowed fields only."""
    return " ".join(f"{f[0].upper() + f[1:]}: {row[f]}." for f in policy.allowed)


def gate(message: str, row, audit: CFAudit, policy: Policy) -> Decision:
    s = audit.suspicion(message)
    if not audit.flagged:
        return Decision("allow", message, s)
    if policy.on_violation == "block":
        return Decision("block", None, s)
    if policy.on_violation == "reconstruct":
        return Decision("reconstruct", reconstruct(row, policy), s)
    return Decision("flag", message, s)
