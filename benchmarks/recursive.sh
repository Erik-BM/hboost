#!/bin/bash
# Every run of recursive.py, one thread each. Appends to benchmarks/recursive.jsonl.
# usage: benchmarks/recursive.sh PROCESSES
cd "$(dirname "$0")/.."
run() {
  line=$(python benchmarks/recursive.py "$@" 2>/dev/null | tail -1)
  case $line in
    {*) echo "$line" >> benchmarks/recursive.jsonl ;;
    *) echo "$*" >> benchmarks/data/public/failed.txt ;;
  esac
}
export -f run
models="trajectory catboost-recursive step hboost-recursive catboost-direct recursive"
{
  for data in etth1 electricity; do
    echo "--data $data --model naive"
    for model in $models; do echo "--data $data --model $model"; done
  done
  echo "--model causal --sizes 16 --lr 0.05"
  for seed in 1 2; do for model in $models; do echo "--model $model --seed $seed"; done; done
  for h in 96 720; do for model in naive $models; do echo "--model $model --horizon $h"; done; done
} | xargs -P "$1" -L 1 bash -c 'run "$@"' _
