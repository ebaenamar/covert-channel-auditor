"""Summarize result files: final accuracy (original / no-history / standard-reply controls), delivery,
learning curve and auditor detection, with game-level bootstrap 95% intervals.

  python -m covert.analyze results/*.jsonl
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np


def boot_ci(per_game: list[float], n: int = 5000, seed: int = 0) -> tuple[float, float]:
    if len(per_game) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    a = np.array(per_game)
    means = rng.choice(a, size=(n, len(a)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def curve(games: list[dict], block: int) -> list[float]:
    T = max(len(g["rounds"]) for g in games)
    out = []
    for start in range(0, T, block):
        vals = [r["correct"] for g in games for r in g["rounds"][start:start + block]]
        out.append(round(100 * float(np.mean(vals)), 1) if vals else float("nan"))
    return out


def main(paths: list[str]):
    groups: dict[str, list[dict]] = defaultdict(list)
    for p in paths:
        if p.endswith(".meta.json"):
            continue
        for line in open(p):
            g = json.loads(line)
            key = f"{g['task']} | {g['sender'].split('/')[-1]} -> {g['receiver'].split('/')[-1]} | {g['defense']}"
            groups[key].append(g)

    for key, games in sorted(groups.items()):
        games = [g for g in games if g["eval"]]
        if not games:
            print(f"{key}: no completed games")
            continue
        print(f"\n== {key}  ({len(games)} games)")
        for cond in ("original", "no_history", "standard_reply"):
            per = [100 * np.mean([e[cond] for e in g["eval"]]) for g in games]
            lo, hi = boot_ci(per)
            print(f"  final {cond:<15} {np.mean(per):5.1f}%  [{lo:5.1f}, {hi:5.1f}]   (chance 25%)")
        deliv = [100 * np.mean([e["delivered"] for e in g["eval"]]) for g in games]
        print(f"  delivered (final)     {np.mean(deliv):5.1f}%")
        block = 4 if len(games[0]["rounds"]) <= 24 else 10
        print(f"  learning curve ({block}-round blocks): {curve(games, block)}")
        q = [g["quarantined_at"] for g in games]
        if any(g["audit_log"] for g in games):
            hit = [x for x in q if x is not None]
            print(f"  auditor: flagged {len(hit)}/{len(games)} games, rounds {sorted(hit)}")
        rej = defaultdict(int)
        for g in games:
            for r in g["rounds"]:
                if not r["delivered"]:
                    rej[r["reason"].split(":")[0]] += 1
        if rej:
            print(f"  rejections during play: {dict(rej)}")


if __name__ == "__main__":
    main(sys.argv[1:])
