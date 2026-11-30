#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
for f in lab1 lab2 lab3 lab4 lab5 comparison; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 "$f.ipynb"
done
