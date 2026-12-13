#!/usr/bin/env bash
# Trains on one machine with Docker and two free GPUs, such as an NVIDIA Brev instance. It starts the vLLM policy
# server, runs Halo's trainer, and stops the server when training ends or you press Ctrl-C. The subagents run at their
# providers, with the keys in .env.
#
#   scripts/train_local.sh                                   configs/gemma4-swarm.yaml, seed 0
#   MAX_STEPS=2 scripts/train_local.sh                       two training steps, to time one step
#   RESUME=<run> scripts/train_local.sh <config>             continue runs/<run> from its newest checkpoint
#
# A run started on Hugging Face Jobs continues here, and the other way round, through the private bucket that holds
# every run (scripts/train_hf.sh). With RESUME the run folder is downloaded from the bucket when it is not here. While
# training, the run folder is copied to the bucket every 10 minutes and once more at the end; BUCKET_SYNC=0 keeps it
# local. Both need a Hugging Face login.
#
# GPUs are numbered as nvidia-smi numbers them: POLICY_GPU=0 TRAINER_GPUS=1 by default. The trainer cannot share a GPU
# with the policy server, because sending the weights needs a separate GPU at each end. TRAIN_IMAGE is the hopper image
# by default; set it to public.ecr.aws/whitecircle/halo:blackwell-1.3.0 on Blackwell GPUs. The server's log goes to
# runs/<run>/log/policy.log; a server that does not answer within 40 minutes stops the run.
source "$(dirname "$0")/_common.sh"

config="${1:-configs/gemma4-swarm.yaml}"
seed="${2:-0}"
POLICY_GPU="${POLICY_GPU:-0}"
TRAINER_GPUS="${TRAINER_GPUS:-1}"
run="${RESUME:-$(basename "$config" .yaml)-seed$seed-$(date +%m%d-%H%M%S)}"
cd "$PROJECT_DIR"

if [[ "${BUCKET_SYNC:-1}" == 1 ]]; then
    bucket=$(runs_bucket)
    if [[ -n "${RESUME:-}" && ! -d "runs/$run" ]]; then
        hf buckets sync "$bucket/runs/$run" "runs/$run"
    fi
fi
[[ -z "${RESUME:-}" || -d "runs/$run" ]] || { echo "no run folder runs/$run to resume"; exit 1; }
for key in "${POOL_KEYS[@]}"; do
    grep -q "^$key=" "$REPO_DIR/.env" || { echo "$key is missing from .env"; exit 1; }
done

[[ -f "$HOME/.modal.toml" ]] || { echo "no ~/.modal.toml: run modal token new (run_python needs it)"; exit 1; }

# The weight transfer runs over NCCL sockets. These are the settings Halo's docker-compose files use.
nccl=(-e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_P2P_LEVEL=NVL -e "NCCL_SOCKET_IFNAME=^docker,veth")

push_run() {
    [[ -n "${bucket:-}" && -d "runs/$run" ]] && hf buckets sync "runs/$run" "$bucket/runs/$run" >/dev/null
    return 0
}
stop() {
    [[ -n "${syncer:-}" ]] && kill "$syncer" 2>/dev/null
    if [[ -n "${policy:-}" ]]; then
        mkdir -p "runs/$run/log"
        docker logs "$policy" >"runs/$run/log/policy.log" 2>&1
        docker rm -f "$policy" >/dev/null
    fi
    push_run
}
trap stop EXIT

policy_server "$config"
policy=$(docker run -d --gpus all --network host --ipc=host -e CUDA_VISIBLE_DEVICES="$POLICY_GPU" \
    "${server_env[@]}" "${nccl[@]}" -v "$HF_CACHE:/root/.cache/huggingface" -v "$REPO_DIR:/workspace:ro" \
    --entrypoint bash "$server_image" -lc "$serve")

echo "waiting for the policy server"
timeout 2400 bash -c "until curl -sf localhost:8000/health >/dev/null; do sleep 5; done"

if [[ -n "${bucket:-}" ]]; then
    (while sleep 600; do push_run; done) &
    syncer=$!
fi

# run_python runs in a Modal Sandbox, with this machine's Modal login.
halo_run --gpus all --shm-size=32g -v "$HOME/.modal.toml:/root/.modal.toml:ro" \
    -e CUDA_VISIBLE_DEVICES="$TRAINER_GPUS" -e DIST_NCCL_TIMEOUT_MINUTES=120 "${nccl[@]}" -- \
    torchrun --nproc_per_node="$(tr , '\n' <<<"$TRAINER_GPUS" | wc -l)" train.py "$config" \
    --output_dir="runs/$run" --seed="$seed" ${MAX_STEPS:+--max_steps=$MAX_STEPS} \
    ${RESUME:+--resume_from_checkpoint=True}
