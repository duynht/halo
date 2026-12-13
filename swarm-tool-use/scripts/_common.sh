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
