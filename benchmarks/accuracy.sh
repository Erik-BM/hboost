#!/bin/bash
# Every accuracy run, three at a time; about an hour on ten cores. Appends to benchmarks/accuracy.jsonl.
# Needs benchmarks/data/{BE,DE,FR,NP,PJM}.csv from https://zenodo.org/records/4624805
run() { python benchmarks/epf.py accuracy --threads 2 "$@" 2>/dev/null | tail -1 >> benchmarks/accuracy.jsonl; }
export -f run
for market in BE DE FR NP PJM; do
  echo "--market $market --model naive"
  for objective in l2 l1; do
    for model in horizonboost catboost lightgbm xgboost; do
      for layout in long wide; do
        # CatBoost has no multi-output absolute-error loss.
        [ "$objective$model$layout" = l1catboostwide ] && continue
        echo "--market $market --model $model --layout $layout --objective $objective"
      done
    done
  done
done | xargs -P 3 -L 1 bash -c 'run "$@"' _
