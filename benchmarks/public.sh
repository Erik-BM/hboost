#!/bin/bash
# Every run of public.py. Appends to benchmarks/public_speed.jsonl and public_accuracy.jsonl; failures go to
# benchmarks/data/public/failed.txt. Speed runs go one at a time and need an idle machine.
# usage: benchmarks/public.sh speed SWEEPS ROUNDS | benchmarks/public.sh accuracy PROCESSES
cd "$(dirname "$0")/.."
run() {
  out=$1; shift
  line=$(python benchmarks/public.py "$@" 2>benchmarks/data/public/log-$$.txt | tail -1)
  case $line in
    {*) echo "$line" >> "$out" ;;
    *) echo "$* :: $(tail -1 benchmarks/data/public/log-$$.txt)" >> benchmarks/data/public/failed.txt ;;
  esac
  rm -f benchmarks/data/public/log-$$.txt
}
export -f run
datasets="grocery ili prices exchange etth1 weather solar electricity traffic m4"
if [ "$1" = speed ]; then
  # Interleaved sweeps, so that background load hits every library alike. Compare the best run of each.
  for _ in $(seq "$2"); do for data in $datasets; do for layout in long wide; do
    for model in hboost hboost-constant lightgbm xgboost catboost; do
      run benchmarks/public_speed.jsonl speed --threads 4 --rounds "$3" --data $data --layout $layout --model $model
    done
  done; done; done
else
  for data in $datasets; do
    echo "--data $data --model naive"
    for model in hboost hboost-constant lightgbm xgboost catboost; do
      echo "--data $data --model $model --layout long"
      echo "--data $data --model $model --layout wide"
      echo "--data $data --model $model --layout long --objective l1"
    done
    echo "--data $data --model lightgbm-linear --layout long"
  done | xargs -P "$2" -L 1 bash -c 'run benchmarks/public_accuracy.jsonl accuracy --threads 1 "$@"' _
fi
