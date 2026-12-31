#!/bin/bash
# hBoost with and without dropout of trees, on the price benchmark and the ten public datasets. Writes
# benchmarks/dropout_prices.jsonl and dropout_public.jsonl. Run benchmarks/public_download.sh first.
# usage: benchmarks/dropout.sh PROCESSES
cd "$(dirname "$0")/.."
run() {
  out=$1; shift
  line=$(python "$@" --threads 2 | tail -1)
  case $line in
    {*) echo "$line" >> "$out" ;;
    *) echo "failed: $*" >&2 ;;
  esac
}
export -f run
: > benchmarks/dropout_prices.jsonl
: > benchmarks/dropout_public.jsonl
rates="0 0.01 0.02 0.1"
for market in DE BE FR NP PJM; do for layout in long wide; do for rate in $rates; do
  echo "benchmarks/dropout_prices.jsonl benchmarks/epf.py accuracy --market $market --model hboost --layout $layout --drop-rate $rate"
done; done; done | xargs -P "$1" -L 1 bash -c 'run "$@"' _
for data in grocery ili prices exchange etth1 weather solar electricity traffic m4; do for layout in long wide; do for rate in $rates; do
  echo "benchmarks/dropout_public.jsonl benchmarks/public.py accuracy --data $data --model hboost --layout $layout --drop-rate $rate"
done; done; done | xargs -P "$1" -L 1 bash -c 'run "$@"' _
