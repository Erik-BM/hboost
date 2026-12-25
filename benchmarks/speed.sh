#!/bin/bash
# Interleaved sweeps, so that background load hits every library alike. Compare the best run of each.
# hBoost runs with linear leaves, and with one row per hour also as Thief with normalising and as Ensembler.
# usage: benchmarks/speed.sh SWEEPS THREADS ROUNDS LAYOUT
for _ in $(seq "$1"); do
  if [ "$4" = long ]; then own="step-linear thief-normalize ensembler"; else own="trajectory-linear"; fi
  for model in $own lightgbm xgboost catboost; do
    case $model in
      step-* | thief-* | trajectory-* | ensembler) which="hboost --variant $model" ;;
      *) which=$model ;;
    esac
    python benchmarks/epf.py speed --threads "$2" --rounds "$3" --layout "$4" --model $which 2>/dev/null | tail -1
  done
done
