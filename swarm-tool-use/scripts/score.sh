#!/usr/bin/env bash
# Scores one model leading the swarm on the 22 evaluation batches, on this machine: it serves Gemma 4 26B-A4B with
# Halo's vLLM image on one GPU, with the trained LoRA adapter when one is named, runs scripts/evaluate.sh against it
# and stops the server. The judges' eval command.
#
#   bash scripts/score.sh base                    the untrained Gemma 4 26B-A4B-it
#   bash scripts/score.sh <adapter>               the trained adapter: a Hugging Face repo id or a local folder
#   SEED=1 bash scripts/score.sh base             another seed; the reported numbers use seeds 0, 1 and 2
#
# It needs Docker with one free GPU (GPU=<index>, 0 by default), data/swarm_eval.jsonl (scripts/build_data.sh), and
# the subagent pools' keys, NEBIUS_API_KEY and OPENROUTER_API_KEY, in the repository's .env. run_python runs in a
# Modal Sandbox with ~/.modal.toml; without a Modal login, SANDBOX=bubblewrap runs it on this machine instead. The
# scores go to results/score-<model>-seed<seed>.json, with every episode in a -trajectories.jsonl beside it.
source "$(dirname "$0")/_common.sh"
cd "$PROJECT_DIR"

model="${1:?base, or the repo id or folder of the trained adapter}"
seed="${SEED:-0}"
config=configs/gemma4-swarm.yaml
[[ -f data/swarm_eval.jsonl ]] || { echo "missing data/swarm_eval.jsonl: run scripts/build_data.sh first"; exit 1; }

policy_server "$config"
served=$(config_value "$config" model_name_or_path)
mounts=(-v "$HF_CACHE:/root/.cache/huggingface" -v "$REPO_DIR:/workspace:ro")
if [[ "$model" != base ]]; then
    adapter="$model"
    if [[ -d "$model" ]]; then
        mounts+=(-v "$(cd "$model" && pwd):/adapter:ro")
        adapter=/adapter
    fi
    serve="$serve --enable-lora --max-lora-rank 64 --lora-modules swarm=$adapter"
    served=swarm
fi
server=$(docker run -d --gpus all --network host --ipc=host -e CUDA_VISIBLE_DEVICES="${GPU:-0}" "${mounts[@]}" \
    -e HF_TOKEN="${HF_TOKEN:-}" --entrypoint bash "$server_image" -lc "$serve")
trap 'docker rm -f "$server" >/dev/null' EXIT

echo "waiting for the policy server"
timeout 2400 bash -c "until curl -sf localhost:8000/health >/dev/null; do sleep 5; done"

name=$(basename "$model")
sandbox=()
# Single-quoted inside, because halo_run hands the command to bash -lc as one string, which splits it again. The Modal
# backend's options are emptied, since another backend refuses them.
[[ -n "${SANDBOX:-}" ]] && sandbox=(--env_kwargs "'{\"sandbox_backend\":\"$SANDBOX\",\"sandbox_options\":{}}'")
SEED="$seed" bash scripts/evaluate.sh http://localhost:8000/v1 "$served" "${sandbox[@]}" \
    --output_path "results/score-$name-seed$seed.json" --save_trajectories "results/score-$name-seed$seed-trajectories.jsonl"
