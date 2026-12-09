#!/usr/bin/env bash
# Runs the Task 2 pipeline: load and split the data, then train, evaluate and compare the models.
# Extra options are passed on to train.py, e.g. "bash run.sh --tune" to tune the models first.
set -e
cd "$(dirname "$0")"
python src/train.py "$@"
