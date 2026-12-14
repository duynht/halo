#!/usr/bin/env bash
# Trains on Hugging Face Jobs: two one-GPU jobs in one network group, the vLLM policy server and the trainer, the layout
# Halo documents for online GRPO (human-docs/huggingface-jobs.md). The subagents run at their providers and run_python
# in Modal Sandboxes, so the trainer job gets the pools' keys from .env and this machine's Modal tokens as secrets.
#
#   scripts/train_hf.sh                                   configs/gemma4-swarm.yaml, seed 0
#   MAX_STEPS=2 scripts/train_hf.sh                       two training steps, to time one step
#   GPU=h200 scripts/train_hf.sh                          H200s in place of RTX PRO 6000s
#   DRY_RUN=1 scripts/train_hf.sh                         print both jobs, submit nothing
#   RESUME=<run> scripts/train_hf.sh <config>             continue runs/<run> from its newest checkpoint
#   GUIDANCE=rule scripts/train_hf.sh <config>            the fixed rule's episode in each group (swarm_tool_use/guidance.py)
#   INIT_ADAPTER=<run>/checkpoint-<n> scripts/train_hf.sh <config>   start the adapter from a saved one, fresh optimizer
#
# GPU is rtx-pro-6000 by default, $2.75 an hour per job, or h200, $5 an hour. Each GPU type needs its own trainer image.
#
# What it does:
# 1. Refuses to run with uncommitted changes in swarm-tool-use/, so a run always uses a commit.
# 2. Packs that commit (git archive) and the dataset folder data/swarm into the private bucket
#    <user>/swarm-tool-use-runs under code/<commit>/. The trainer mounts it over /workspace.
# 3. Starts the policy server job, then the trainer job. Checkpoints go to runs/<run>/ in the same bucket, and Halo
#    copies everything the trainer prints to runs/<run>/log/run.log. <run> ends with the start time, so a rerun of
#    the same commit gets a new folder: Halo refuses to start in a folder that holds files.
# 4. Waits for the trainer, then stops the server. The trainer also writes runs/<run>.done, which the server watches,
#    so the server stops even if this script is interrupted.
#
# Follow a job with `hf jobs logs <job id>`; stop one with `hf jobs cancel <job id>`.
source "$(dirname "$0")/_common.sh"
cd "$PROJECT_DIR"

config="${1:-configs/gemma4-swarm.yaml}"
seed="${2:-0}"
hours="${HOURS:-6}"   # the hard limit on both jobs
gpu="${GPU:-rtx-pro-6000}"
case "$gpu" in
    h200) trainer_image=public.ecr.aws/whitecircle/halo:hopper-1.3.0 ;;
    rtx-pro-6000) trainer_image=public.ecr.aws/whitecircle/halo:blackwell-1.3.0 ;;
    *) echo "GPU must be h200 or rtx-pro-6000"; exit 1 ;;
esac

bucket=$(runs_bucket)
if [[ -n "$(git -C "$REPO_DIR" status --porcelain -- swarm-tool-use ':!swarm-tool-use/partner-credits.md')" ]]; then
    echo "uncommitted changes in swarm-tool-use/: commit them first, so the run uses a known commit"
    exit 1
fi
for key in "${POOL_KEYS[@]}"; do
    grep -q "^$key=" "$REPO_DIR/.env" || { echo "$key is missing from .env"; exit 1; }
done
commit=$(git -C "$REPO_DIR" rev-parse --short HEAD)
started=$(date +%m%d-%H%M%S)
run="${RESUME:-$(basename "$config" .yaml)-seed$seed-$commit-$started}"
group="swarm-tool-use-$started"

# The commit, plus the dataset folder, which git ignores.
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
git -C "$REPO_DIR" archive "$commit" | tar -x -C "$stage"
[[ -d data/swarm ]] || { echo "missing data/swarm: run scripts/build_data.sh first"; exit 1; }
mkdir -p "$stage/swarm-tool-use/data" && cp -r data/swarm "$stage/swarm-tool-use/data/"

nccl="NCCL_IB_DISABLE=1"
policy_server "$config"
# A resumed run's earlier job left its .done file, so the server removes it before it starts watching.
server_cmd="rm -f /outputs/$run.done; $serve & server=\$!; \
until [ -f /outputs/$run.done ]; do sleep 30; done; kill \$server"
trainer_cmd="trap 'touch /outputs/$run.done' EXIT && cd /workspace/swarm-tool-use && \
torchrun --nproc_per_node=1 train.py $config --output_dir=/outputs/$run --seed=$seed \
--rollout_server_url=http://\${HF_NETWORK_GROUP_PREFIX}policy:8000 \
${MAX_STEPS:+--max_steps=$MAX_STEPS} ${RESUME:+--resume_from_checkpoint=True}"

secrets=()
for key in "${POOL_KEYS[@]}" MODAL_TOKEN_ID MODAL_TOKEN_SECRET; do secrets+=(--secrets "$key"); done
server=(hf jobs run --flavor "$gpu" --timeout "${hours}h" --network-group "$group" --network-alias policy
    "${server_env[@]}" -e "$nccl" -v "$bucket/code/$commit:/workspace:ro" -v "$bucket/runs:/outputs"
    "$server_image" -- bash -lc "$server_cmd")
trainer=(hf jobs run --flavor "$gpu" --timeout "${hours}h" --network-group "$group" "${secrets[@]}"
    -e "$nccl" -e DIST_NCCL_TIMEOUT_MINUTES=120 -e PYTHONPATH=/workspace/swarm-tool-use:/workspace
    -e HF_HOME=/tmp/hf -e TMPDIR=/tmp ${GUIDANCE:+-e SWARM_GUIDANCE=$GUIDANCE}
    ${INIT_ADAPTER:+-e SWARM_INIT_ADAPTER=/outputs/$INIT_ADAPTER}
    -v "$bucket/code/$commit:/workspace:ro" -v "$bucket/runs:/outputs" "$trainer_image" -- bash -lc "$trainer_cmd")

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    "${server[@]:0:3}" --dry-run "${server[@]:3}"
    "${trainer[@]:0:3}" --dry-run "${trainer[@]:3}"
    exit
fi

# --secrets NAME reads the value from this shell, so the keys are exported here and never printed.
set -a
# shellcheck disable=SC1091
source "$REPO_DIR/.env"
set +a
# run_python runs in a Modal Sandbox: the active profile of this machine's Modal login.
modal_tokens=$(python3 -c '
import tomllib, pathlib
profiles = tomllib.loads((pathlib.Path.home() / ".modal.toml").read_text())
name, conf = next(((n, c) for n, c in profiles.items() if c.get("active")), next(iter(profiles.items())))
print("export MODAL_TOKEN_ID=" + conf["token_id"] + " MODAL_TOKEN_SECRET=" + conf["token_secret"])
')
eval "$modal_tokens"
hf buckets info "${bucket#hf://buckets/}" >/dev/null 2>&1 || hf buckets create swarm-tool-use-runs --private
hf buckets sync "$stage" "$bucket/code/$commit"

server_id=$("${server[@]:0:3}" --detach "${server[@]:3}" | grep -oE '[0-9a-f]{24}' | head -1)
echo "policy server job: $server_id"
trainer_id=$("${trainer[@]:0:3}" --detach "${trainer[@]:3}" | grep -oE '[0-9a-f]{24}' | head -1)
echo "trainer job: $trainer_id; results in $bucket/runs/$run/"
hf jobs wait "$trainer_id" || true
hf jobs cancel "$server_id" >/dev/null 2>&1 || true
echo "trainer finished; server stopped"
