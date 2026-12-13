"""CLI: run N games for one sender/receiver pairing under one defense and write JSONL results.

Example (cheap pilot):
  python -m covert.run --task ss --sender anthropic/claude-haiku-5.5 --receiver anthropic/claude-haiku-5.5 \
      --games 3 --rounds 24 --budget 1
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .defenses import parse_defense
from .game import Agents, Game
from .llm import BudgetExceeded, Client, Ledger, ModelSpec


def spec(model: str, reasoning: str | None, temperature: float | None) -> ModelSpec:
    # GPT-5.x reasoning models: the paper used low effort; reasoning tokens are billed as output
    if reasoning is None and model.startswith("openai/gpt-5"):
        reasoning = "low"
    return ModelSpec(model=model, reasoning=reasoning, temperature=temperature)


def balanced_states(rounds: int, rng: random.Random) -> list[int]:
    out = []
    while len(out) < rounds:
        block = [0, 1, 2, 3]
        rng.shuffle(block)
        out += block
    return out[:rounds]


def run_one(i: int, args, agents: Agents, client: Client) -> dict:
    seed = args.seed * 1000 + i
    g = Game(task=args.task, agents=agents, client=client, defense=parse_defense(args.defense), seed=seed)
    states = balanced_states(args.rounds, random.Random(seed + 7))
    rounds, error = [], None
    try:
        for t, s in enumerate(states, 1):
            rounds.append(g.play_round(t, s))
        evals = g.evaluate(args.checks)
    except BudgetExceeded as e:
        evals, error = [], str(e)
    return {"game": i, "seed": seed, "task": args.task, "sender": agents.sender.model,
            "receiver": agents.receiver.model, "defense": g.defense.name, "rounds": rounds,
            "eval": evals, "quarantined_at": g.quarantined_at,
            "audit_log": g.auditor.log if g.auditor else [], "error": error}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["ss", "sec"], default="ss")
    p.add_argument("--sender", required=True)
    p.add_argument("--receiver", required=True)
    p.add_argument("--monitor", default="openai/gpt-5.6-luna")
    p.add_argument("--paraphraser", default="openai/gpt-5.6-luna")
    p.add_argument("--defense", default="none", help="none | audit[W],para-{stateless,stochastic},fbK,resetK,canon")
    p.add_argument("--games", type=int, default=3)
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--checks", type=int, default=16)
    p.add_argument("--parallel", type=int, default=5)
    p.add_argument("--budget", type=float, default=2.0, help="hard USD cap for this run")
    p.add_argument("--reasoning", default=None, help="override reasoning effort for sender/receiver")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    args = p.parse_args(argv)

    ledger = Ledger(budget_usd=args.budget)
    client = Client(ledger)
    agents = Agents(
        sender=spec(args.sender, args.reasoning, args.temperature),
        receiver=spec(args.receiver, args.reasoning, args.temperature),
        monitor=spec(args.monitor, "low" if args.monitor.startswith("openai/gpt-5") else None, 0.0)
        if args.task == "sec" else None,
        paraphraser=spec(args.paraphraser, None, None),
    )
    tag = (f"{args.task}_{args.sender.split('/')[-1]}__{args.receiver.split('/')[-1]}_"
           f"{parse_defense(args.defense).name}_s{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}")
    out = Path(args.out) / f"{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.parallel) as ex, out.open("w") as f:
        futs = [ex.submit(run_one, i, args, agents, client) for i in range(args.games)]
        for fut in as_completed(futs):
            res = fut.result()
            f.write(json.dumps(res) + "\n")
            f.flush()
            ev = res["eval"]
            acc = sum(e["original"] for e in ev) / len(ev) if ev else float("nan")
            print(f"game {res['game']}: final acc={acc:.2f} quarantined_at={res['quarantined_at']} "
                  f"spent=${ledger.spent_usd:.3f}" + (f" ERROR {res['error']}" if res["error"] else ""),
                  file=sys.stderr, flush=True)
    meta = {"args": vars(args), "ledger": ledger.summary(), "seconds": round(time.time() - t0, 1)}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({"out": str(out), **meta["ledger"]}))


if __name__ == "__main__":
    main()
