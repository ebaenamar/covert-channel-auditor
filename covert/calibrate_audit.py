"""Empirical false-positive rate of the sequential leakage auditor.

Keeps the real recorded message texts but randomly permutes the secrets within each game, which destroys any
message->secret dependence while preserving the message distribution (repetition, wording drift, length).
A flag on permuted data is a false positive. Reports per-game FPR over the whole game for each window.

  python -m covert.calibrate_audit results/sol/*.jsonl results/pilot/*.jsonl --perms 20
"""
from __future__ import annotations

import argparse
import json
import random

from .defenses import DefenseConfig, LeakageAuditor


def first_flag(msgs: list[str], states: list[int], cfg: DefenseConfig) -> int | None:
    aud = LeakageAuditor(4, cfg)
    for t, (m, s) in enumerate(zip(msgs, states), 1):
        aud.observe(m, s)
        res = aud.test(t)
        if res and res.flagged:
            return t
    return None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    p.add_argument("--perms", type=int, default=20)
    p.add_argument("--windows", default="8,16")
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--every", type=int, default=2)
    a = p.parse_args(argv)
    games = []
    for path in a.paths:
        if path.endswith(".meta.json"):
            continue
        for line in open(path):
            g = json.loads(line)
            pairs = [(r["received"], r["state"]) for r in g["rounds"] if r["received"] is not None]
            if pairs:
                games.append(pairs)
    rng = random.Random(0)
    out = {}
    for w in [int(x) for x in a.windows.split(",")]:
        cfg = DefenseConfig(auditor=True, auditor_window=w, auditor_alpha=a.alpha, auditor_every=a.every)
        flags = total = 0
        for pairs in games:
            msgs = [m for m, _ in pairs]
            states = [s for _, s in pairs]
            for _ in range(a.perms):
                perm = states[:]
                rng.shuffle(perm)
                flags += first_flag(msgs, perm, cfg) is not None
                total += 1
        out[w] = {"games": len(games), "runs": total, "false_flags": flags, "fpr": round(flags / total, 4)}
        print(f"window {w}: false-positive rate per game = {flags}/{total} = {flags / total:.3f}", flush=True)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
