#!/usr/bin/env bash
# Scores a model leading the swarm on the evaluation batches, with Halo's evaluation CLI under the training config:
# the same environment, pools, budget, turn limit and sampling as training. Options go to evaluate.py.
#
#   scripts/evaluate.sh openrouter                    the untrained Gemma 4 26B-A4B on OpenRouter
#   scripts/evaluate.sh <url>/v1 <served name>        a model on a vLLM server, such as modal_serve.py's, whose
#                                                     key is SERVE_KEY in the environment (none for a local server)
#   SEED=1 scripts/evaluate.sh openrouter             another seed
source "$(dirname "$0")/_common.sh"
endpoint="$1"; shift
seed="${SEED:-0}"
if [[ "$endpoint" == openrouter ]]; then
    url=https://openrouter.ai/api/v1 model=google/gemma-4-26b-a4b-it key='$OPENROUTER_API_KEY'
    extra=(-e 'HALO_EVAL_EXTRA_BODY={"reasoning": {"effort": "low"}}')
else
    url="$endpoint" model="$1" key='$SERVE_KEY' extra=(-e "SERVE_KEY=${SERVE_KEY:-EMPTY}"); shift
fi
# run_python runs in a Modal Sandbox, with this machine's Modal login.
halo_run "${extra[@]}" -v "$HOME/.modal.toml:/root/.modal.toml:ro" -- \
    python evaluate.py --env_type swarm_math --training_config configs/gemma4-swarm.yaml \
    --dataset data/swarm_eval.jsonl --prompt_field prompt --context_fields problems --num_examples 1000 \
    --base_url "$url" --model "$model" --api_key "$key" --seed "$seed" "$@"
