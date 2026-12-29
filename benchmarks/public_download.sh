#!/bin/bash
# The datasets of public.py, about 450 MB, into benchmarks/data/public.
set -e
cd "$(dirname "$0")" && mkdir -p data/public && cd data/public && mkdir -p ett lai nhits/x m4 epf retail
get() { [ -s "$1" ] || curl -sfL -o "$1" "$2"; }
github=https://raw.githubusercontent.com
get ett/ETTh1.csv $github/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv
for f in electricity/electricity traffic/traffic solar-energy/solar_AL exchange_rate/exchange_rate; do
  get "lai/$(basename $f).txt.gz" $github/laiguokun/multivariate-time-series-data/master/$f.txt.gz
done
get m4/Monthly-Train.csv $github/Mcompetitions/M4-methods/master/Dataset/Train/Monthly-train.csv
get m4/Monthly-Test.csv $github/Mcompetitions/M4-methods/master/Dataset/Test/Monthly-test.csv
get epf/EPF_FR_BE.csv https://datasets-nixtla.s3.amazonaws.com/EPF_FR_BE.csv
get retail/test.csv https://autogluon.s3.amazonaws.com/datasets/timeseries/grocery_sales/test.csv
get nhits/datasets.zip https://nhits-experiments.s3.amazonaws.com/datasets.zip
for name in weather ili; do
  member=$(unzip -Z1 nhits/datasets.zip | grep "$name/M/df_y.csv")
  mkdir -p "nhits/x/$name/M" && unzip -p nhits/datasets.zip "$member" > "nhits/x/$name/M/df_y.csv"
done
