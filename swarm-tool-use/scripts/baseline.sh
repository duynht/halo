#!/usr/bin/env bash
# Scores the evaluation batches with a fixed swarm policy on the pools of configs/gemma4-swarm.yaml. Options go to
# baseline.py; the pools' keys come from .env.
#
#   scripts/baseline.sh single --pool nebius-gpt-oss             one call per problem
#   scripts/baseline.sh vote --pool nebius-gpt-oss --batches 8   the budget shared equally, the most common answer
#   scripts/baseline.sh mix --pool nebius-deepseek,nebius-gpt-oss  problem i to the i-th pool, within the budget
source "$(dirname "$0")/_common.sh"
halo_run -- python baseline.py "$@"
