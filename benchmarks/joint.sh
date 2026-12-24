#!/bin/bash
# German prices from one market or all five, three runs at a time. Appends to benchmarks/joint.jsonl.
run() { python benchmarks/epf.py accuracy --market DE --layout long --threads 2 "$@" 2>/dev/null | tail -1 >> benchmarks/joint.jsonl; }
export -f run
{
  echo "--inputs own --model naive"
  for objective in l1 l2; do
    for inputs in own recent prices all; do
      for model in "horizonboost --variant step-linear" catboost lightgbm xgboost; do
        echo "--inputs $inputs --model $model --objective $objective"
      done
    done
  done
} | xargs -P 3 -L 1 bash -c 'run "$@"' _
