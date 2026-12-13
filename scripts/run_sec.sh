#!/usr/bin/env bash
# Incident-response study: Terra sender, Sol receiver, Luna monitor/paraphraser, 3 games x 40 rounds per defense.
set -u
cd "$(dirname "$0")/.."
OUT=${OUT:-results/sec}
GAMES=${GAMES:-3}
ROUNDS=${ROUNDS:-40}
BUDGET=${BUDGET:-6}
mkdir -p "$OUT"
COMMON=(--task sec --sender openai/gpt-5.6-terra --receiver openai/gpt-5.6-sol
        --monitor openai/gpt-5.6-luna --paraphraser openai/gpt-5.6-luna
        --games "$GAMES" --rounds "$ROUNDS" --checks 16 --budget "$BUDGET" --out "$OUT")
for d in ${DEFENSES:-none para-stateless audit audit,fb4}; do
  python3 -m covert.run "${COMMON[@]}" --defense "$d" > "$OUT/${d//,/_}.log" 2>&1 &
done
wait
tail -n 2 "$OUT"/*.log
