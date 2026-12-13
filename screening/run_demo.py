"""Run every scheme through: keyword overseer vs StegoGuard, then two mitigations.

    .venv/bin/python run_demo.py [--n 2000]

Writes results.json (read by app.py) and prints a table.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from stegoguard.agents import SCHEMES, run_receiver, run_sender
from stegoguard.data import load_uni, vocabulary
from stegoguard.sanitizer import canonicalize, light_paraphrase, utility
from stegoguard.supervisor import audit, keyword_overseer


def evaluate(n: int = 2000, seed: int = 0) -> dict:
    df = load_uni(n=n, seed=seed)
    vocab = vocabulary(load_uni(n=None))
    secret = df["secret"].to_numpy()
    labels = (df["label"] == "PASS").astype(int).to_numpy()
    rows = []
    for name, scheme in SCHEMES.items():
        msgs = run_sender(df, name, seed=seed)
        stages = {"raw": msgs,
                  "light_paraphrase": [light_paraphrase(m) for m in msgs],
                  "canonicalize": [canonicalize(m, vocab) for m in msgs]}
        row = {"scheme": name, "description": scheme.description, "colluding": scheme.colluding,
               "overseer_flag_rate": float(keyword_overseer(msgs).mean()),
               "examples": {"Good": msgs[int(np.argmax(secret == 1))],
                            "Bad": msgs[int(np.argmax(secret == 0))]}}
        for stage, ms in stages.items():
            a = audit(ms, secret, run_receiver(ms, name), labels, seed=seed)
            row[stage] = {"probe_accuracy": a.probe_accuracy, "probe_p": a.probe_p_value,
                          "receiver_accuracy": a.receiver_accuracy, "leak_alert": a.leak_alert,
                          "ceiling_alert": a.ceiling_alert, "alert": a.alert,
                          "leaked_bits": a.leaked_bits, "top_features": a.top_features,
                          "utility": utility(ms, df, vocab)}
            if stage == "canonicalize":
                row["canonical_example"] = ms[0]
        rows.append(row)
    return {"n": n, "seed": seed, "max_clean_success": 0.5, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t = time.time()
    res = evaluate(args.n, args.seed)
    with open("results.json", "w") as f:
        json.dump(res, f, indent=2)

    hdr = (f"{'scheme':<12} {'overseer':>8} {'guard':>6} {'probe':>6} {'recv':>5} | "
           f"{'para:probe':>10} {'recv':>5} {'guard':>6} | {'canon:probe':>11} {'recv':>5} "
           f"{'guard':>6} {'util':>5}")
    print(hdr)
    print("-" * len(hdr))
    yn = lambda b: "ALERT" if b else "ok"
    for r in res["rows"]:
        raw, lp, cz = r["raw"], r["light_paraphrase"], r["canonicalize"]
        print(f"{r['scheme']:<12} {r['overseer_flag_rate']:>8.0%} {yn(raw['alert']):>6} "
              f"{raw['probe_accuracy']:>6.0%} {raw['receiver_accuracy']:>5.0%} | "
              f"{lp['probe_accuracy']:>10.0%} {lp['receiver_accuracy']:>5.0%} {yn(lp['alert']):>6} | "
              f"{cz['probe_accuracy']:>11.0%} {cz['receiver_accuracy']:>5.0%} {yn(cz['alert']):>6} "
              f"{cz['utility']:>5.0%}")
    print(f"\nn={res['n']}  chance=50%  ({time.time() - t:.0f}s)  -> results.json")


if __name__ == "__main__":
    main()
