#!/bin/bash
# Germany with load minus a share of wind and solar as an extra input. Appends to benchmarks/residual.jsonl.
run() { python benchmarks/epf.py accuracy --market DE --layout long --threads 2 "$@" 2>/dev/null | tail -1 >> benchmarks/residual.jsonl; }
export -f run
for objective in l1 l2; do
  for variant in step-linear step-linear-normalize thief-normalize; do
    for share in 0.4 1; do
      echo "--model horizonboost --objective $objective --variant $variant --residual $share"
    done
  done
  for variant in step-linear-median thief-median; do
    echo "--model horizonboost --objective $objective --variant $variant --residual 0.4"
  done
  echo "--model catboost --objective $objective --residual 0.4"
done | xargs -P 3 -L 1 bash -c 'run "$@"' _
