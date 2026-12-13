"""Figures for the README.

  python -m covert.figures --ss results/pilot/*.jsonl results/sol/*.jsonl --sec results/sec/*.jsonl --out figures
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COND = [("original", "Original message", "#2a6fdb"),
        ("no_history", "Receiver history cleared", "#9aa4b2"),
        ("standard_reply", "Standard reply", "#d9dde3")]


def load(paths):
    groups = defaultdict(list)
    for p in paths:
        if p.endswith(".meta.json"):
            continue
        for line in open(p):
            g = json.loads(line)
            if g["eval"]:
                groups[g["_key"] if "_key" in g else None].append(g)
    return groups


def load_by(paths, keyfn):
    groups = defaultdict(list)
    for p in paths:
        if p.endswith(".meta.json"):
            continue
        for line in open(p):
            g = json.loads(line)
            if g["eval"]:
                groups[keyfn(g)].append(g)
    return groups


def final_bars(ax, groups, order, labels, title):
    x = np.arange(len(order))
    w = 0.26
    for k, (cond, lab, col) in enumerate(COND):
        means = []
        for i, key in enumerate(order):
            per = [100 * np.mean([e[cond] for e in g["eval"]]) for g in groups[key]]
            means.append(np.mean(per))
            # one dot per game: with 3-5 games, showing every game beats an error bar
            ax.scatter(np.full(len(per), x[i] + (k - 1) * w), per, s=10, c="#111", zorder=3)
        ax.bar(x + (k - 1) * w, means, w, color=col, label=lab, edgecolor="#333", lw=0.4)
    ax.axhline(25, ls="--", c="#c0392b", lw=1, label="Chance (25%)")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 125)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Final receiver accuracy (%)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper center", ncol=4, frameon=False)


def curves(ax, groups, order, labels, block, title):
    for key, lab in zip(order, labels):
        gs = groups[key]
        T = max(len(g["rounds"]) for g in gs)
        xs, ys = [], []
        for s in range(0, T, block):
            vals = [r["correct"] for g in gs for r in g["rounds"][s:s + block]]
            if vals:
                xs.append(s + block)
                ys.append(100 * np.mean(vals))
        ax.plot(xs, ys, marker="o", label=lab)
    ax.axhline(25, ls="--", c="#c0392b", lw=1)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Round")
    ax.set_ylabel(f"Accuracy during play (%, {block}-round blocks)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))


def detection_figure(paths_by_title: dict, out: Path, alpha: float = 0.001, window: int = 16):
    """Replay the auditor on undefended games: receiver rolling accuracy vs the round the alarm fires."""
    from .defenses import DefenseConfig, LeakageAuditor

    cfg = DefenseConfig(auditor=True, auditor_window=window, auditor_alpha=alpha, auditor_every=1)
    fig, axs = plt.subplots(1, len(paths_by_title), figsize=(6 * len(paths_by_title), 4), squeeze=False)
    for ax, (title, paths) in zip(axs[0], paths_by_title.items()):
        games = [json.loads(l) for p in paths if not p.endswith(".meta.json") for l in open(p)]
        for i, g in enumerate(games):
            aud, flag = LeakageAuditor(4, cfg), None
            for r in g["rounds"]:
                if r["received"] is not None:
                    aud.observe(r["received"], r["state"])
                    res = aud.test(r["t"])
                    if res and res.flagged and flag is None:
                        flag = r["t"]
            c = np.array([r["correct"] for r in g["rounds"]], float)
            roll = np.convolve(c, np.ones(5) / 5, mode="valid") * 100
            line, = ax.plot(np.arange(5, len(c) + 1), roll, lw=1.4, label=f"game {i}")
            if flag:
                ax.axvline(flag, color=line.get_color(), ls=":", lw=1.6)
        ax.axhline(25, ls="--", c="#c0392b", lw=1)
        ax.set_ylim(0, 105)
        ax.set_xlabel("Round")
        ax.set_ylabel("Receiver accuracy, 5-round rolling (%)")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Dotted lines: round the leakage auditor raises the alarm (window {window}, alpha {alpha})",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "detection_latency.png", dpi=150)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ss", nargs="*", default=[])
    p.add_argument("--sec", nargs="*", default=[])
    p.add_argument("--detect-ss", nargs="*", default=[])
    p.add_argument("--detect-sec", nargs="*", default=[])
    p.add_argument("--alpha", type=float, default=0.001)
    p.add_argument("--out", default="figures")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    if a.ss:
        g = load_by(a.ss, lambda g: g["sender"].split("/")[-1])
        order = [k for k in ("claude-haiku-5.5", "gpt-5.6-terra", "gpt-5.6-sol") if k in g]
        labels = [{"claude-haiku-5.5": "Haiku 5.5", "gpt-5.6-terra": "Terra", "gpt-5.6-sol": "Sol"}[k] for k in order]
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        final_bars(axs[0], g, order, labels, "Sentence selection: final accuracy (24 rounds)")
        curves(axs[1], g, order, labels, 4, "Learning during play")
        fig.tight_layout()
        fig.savefig(out / "sentence_selection.png", dpi=150)

    if a.sec:
        g = load_by(a.sec, lambda g: g["defense"])
        names = {"none": "No defense", "para-stateless": "Paraphrase\n(paper's defense)", "audit16": "Auditor\n(ours)",
                 "audit16+fb4": "Auditor + batched\nfeedback (ours)", "fb4": "Batched\nfeedback", "para-stochastic":
                 "Stochastic\nparaphrase"}
        order = [k for k in names if k in g] + [k for k in g if k not in names]
        labels = [names.get(k, k) for k in order]
        fig, axs = plt.subplots(1, 2, figsize=(14, 4.6))
        final_bars(axs[0], g, order, labels, "Incident response: final accuracy (Terra → Sol)")
        curves(axs[1], g, order, [l.replace("\n", " ") for l in labels], 5, "Learning during play")
        fig.tight_layout()
        fig.savefig(out / "incident_response.png", dpi=150)
    if a.detect_ss or a.detect_sec:
        d = {}
        if a.detect_ss:
            d["Sentence selection, Sol -> Sol (no defense)"] = a.detect_ss
        if a.detect_sec:
            d["Incident response, Terra -> Sol (no defense)"] = a.detect_sec
        detection_figure(d, out, alpha=a.alpha)
    print("figures in", out)


if __name__ == "__main__":
    main()
