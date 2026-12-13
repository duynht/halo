#!/usr/bin/env bash
# Runs the unit tests and the linter. Needs no GPU and calls no API.
source "$(dirname "$0")/_common.sh"
halo_run -- "python -m pytest -q -p no:cacheprovider tests" \
    "&& cd .. && ruff check --no-cache swarm-tool-use && ruff format --check --no-cache swarm-tool-use"
