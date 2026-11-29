#!/usr/bin/env bash
# Runs the Task 2 pipeline.
set -e
cd "$(dirname "$0")"
python src/pipeline.py
