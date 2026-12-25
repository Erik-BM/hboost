#!/bin/bash
# The setups in epf.py on all markets, three runs at a time. Appends to benchmarks/variants.jsonl.
run() { python benchmarks/epf.py accuracy --threads 2 "$@" 2>/dev/null | tail -1 >> benchmarks/variants.jsonl; }
export -f run
for market in DE BE FR NP PJM; do
  for objective in l1 l2; do
    for variant in trajectory trajectory-lines trajectory-linear step step-lines step-linear \
      step-linear-lines step-monotone step-linear-monotone step-linear-normalize step-linear-median thief thief-normalize thief-median ensembler cascade causal causal-slow neighbors neighbors-1 neighbors-back neighbors-all \
      stacked-own stacked-neighbors; do
      echo "--model hboost --market $market --objective $objective --variant $variant"
    done
  done
  echo "--model lightgbm --layout long --market $market --variant linear-tree"
done | xargs -P 3 -L 1 bash -c 'run "$@"' _
