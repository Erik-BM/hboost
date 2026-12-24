#!/bin/bash
# Test-year forecasts of the settings in accuracy.jsonl, three at a time. Prints one line per run.
run() { python benchmarks/epf.py forecast --threads 2 --layout long "$@" 2>/dev/null | tail -1; }
export -f run
for market in BE DE FR NP PJM; do
  echo "--market $market --model naive"
  for objective in l2 l1; do
    for model in horizonboost catboost lightgbm xgboost; do
      echo "--market $market --model $model --objective $objective"
    done
  done
done | xargs -P 3 -L 1 bash -c 'run "$@"' _
