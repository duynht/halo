# Settings shared by the scripts in this folder. The other scripts source this file.
#
# The scripts write only inside swarm-tool-use/, to data/, runs/ and results/, which git ignores. Models download to
# your Hugging Face cache, ~/.cache/huggingface unless HF_HOME says otherwise.

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(dirname "$PROJECT_DIR")"
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"
TRAIN_IMAGE="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"   # the blackwell image on B200 or B300

mkdir -p "$PROJECT_DIR/data" "$PROJECT_DIR/runs" "$PROJECT_DIR/results"

# Runs a command in Halo's trainer image, in swarm-tool-use/. The repo is mounted at /workspace, and the API keys
# come from the repo's .env file. Docker options go before "--" and the command after it.
halo_run() {
    local opts=()
    while [[ "$1" != "--" ]]; do opts+=("$1"); shift; done
    shift
    docker run --rm --network host --ipc=host --env-file "$REPO_DIR/.env" "${opts[@]}" \
        -v "$REPO_DIR:/workspace" -v "$HF_CACHE:/root/.cache/huggingface" \
        -e PYTHONPATH=/workspace/swarm-tool-use:/workspace -w /workspace/swarm-tool-use \
        "$TRAIN_IMAGE" bash -lc "$*"
}

VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
# The keys the subagent pools read; the trainer gets them from .env, or on Hugging Face Jobs as secrets.
POOL_KEYS=(NEBIUS_API_KEY OPENROUTER_API_KEY)

# The value of a top-level key in a config, without its comment; empty when the key is absent.
config_value() {
    sed -n "s/^$2: *\([^ #]*\).*/\1/p" "$1"
}

# Sets server_image, server_env (docker -e options) and serve (the policy server's command line) for a config, at the
# config's model_revision. The
# flags are the ones Halo's Gemma 4 recipe names for vLLM (examples/grpo/environmental/gemma4/vllm/): the gemma4 tool
# and reasoning parsers, the Triton MoE backend and the config's chat template, an absolute path under /workspace, so
# the server must mount the repo there. A context of 65,536 tokens holds an episode, whose sampled tokens the config
# caps at 32,768, with its prompt and tool results.
policy_server() {
    local config="$1" model revision template
    model=$(config_value "$config" model_name_or_path)
    revision=$(config_value "$config" model_revision)
    template=$(config_value "$config" chat_template)
    server_image="$VLLM_IMAGE"
    server_env=(-e VLLM_SERVER_DEV_MODE=1)
    serve="vllm serve $model --revision $revision --port 8000 --gpu-memory-utilization 0.85 --max-model-len 65536 \
--weight-transfer-config '{\"backend\": \"nccl\"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
--enable-prefix-caching --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
--moe-backend triton --chat-template $template"
}

# The private bucket that holds every run's code and checkpoints, so a run can continue on another platform.
runs_bucket() {
    local user
    user=$(hf auth whoami -q 2>/dev/null | head -1)
    [[ -n "$user" ]] || { echo "not logged in to Hugging Face: run hf auth login" >&2; return 1; }
    echo "hf://buckets/$user/swarm-tool-use-runs"
}
