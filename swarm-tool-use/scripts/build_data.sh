#!/usr/bin/env bash
# Builds data/swarm_train.jsonl and data/swarm_eval.jsonl; options go to build_data.py.
source "$(dirname "$0")/_common.sh"
halo_run -- python build_data.py "$@"
