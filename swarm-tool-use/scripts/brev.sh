#!/usr/bin/env bash
# Trains on an NVIDIA Brev instance with two GPUs, through scripts/train_local.sh on the instance.
#
#   scripts/brev.sh create                   start the instance, INSTANCE_TYPE (dmz.h100x2.pcie: two 96 GB H100s)
#   scripts/brev.sh setup                    copy this commit, the dataset and the keys, and pull Halo's images
#   scripts/brev.sh train [config] [seed]    run train_local.sh there in the background; MAX_STEPS and RESUME pass on
#   scripts/brev.sh log                      the last lines of the run's output
#   scripts/brev.sh delete                   delete the instance, which stops its billing
#
# Setup sends the instance what training needs: the repository at this commit (a git bundle), data/swarm/, the repo's
# .env with the pools' keys, ~/.modal.toml for run_python's Modal Sandbox, and the Hugging Face token, with which
# train_local.sh copies the run to the private bucket every 10 minutes. The run therefore survives the instance and
# continues on Hugging Face Jobs with RESUME.
#
# Every step after create connects to the instance over SSH, on a high port such as 27932. A network that allows only
# listed outbound ports blocks it, and brev exec then times out; run these steps from a machine without that limit.
source "$(dirname "$0")/_common.sh"

name="${INSTANCE:-swarm-tool-use}"
type="${INSTANCE_TYPE:-dmz.h100x2.pcie}"
remote="~/halo-private"   # the home folder: the user is nvidia on dmz.h100x2.pcie
step="${1:?create, setup, train, log or delete}"
shift

case "$step" in
create)
    brev create "$name" --type "$type"
    ;;
setup)
    [[ -z "$(git -C "$REPO_DIR" status --porcelain -- swarm-tool-use ':!swarm-tool-use/partner-credits.md')" ]] \
        || { echo "uncommitted changes in swarm-tool-use/: commit them first"; exit 1; }
    stage=$(mktemp -d)
    trap 'rm -rf "$stage"' EXIT
    git -C "$REPO_DIR" bundle create "$stage/repo.bundle" HEAD
    cp -r "$PROJECT_DIR/data/swarm" "$stage/swarm-data"
    cp "$REPO_DIR/.env" "$stage/env" && cp "$HOME/.modal.toml" "$stage/modal.toml"
    cp "${HF_HOME:-$HOME/.cache/huggingface}/token" "$stage/hf-token"
    brev copy --host "$stage/" "$name:stage/"
    brev exec --host "$name" "set -e
        rm -rf $remote && git clone -q ~/stage/repo.bundle $remote
        mkdir -p $remote/swarm-tool-use/data && cp -r ~/stage/swarm-data $remote/swarm-tool-use/data/swarm
        install -m 600 ~/stage/env $remote/.env
        install -m 600 ~/stage/modal.toml ~/.modal.toml
        mkdir -p ~/.cache/huggingface && install -m 600 ~/stage/hf-token ~/.cache/huggingface/token
        rm -rf ~/stage
        pip install -q -U 'huggingface_hub[cli]' >/dev/null
        docker pull -q $TRAIN_IMAGE && docker pull -q $VLLM_IMAGE
        nvidia-smi --query-gpu=name,memory.total --format=csv"
    ;;
train)
    config="${1:-configs/gemma4-swarm.yaml}" seed="${2:-0}"
    brev exec --host "$name" "cd $remote/swarm-tool-use && MAX_STEPS=${MAX_STEPS:-} RESUME=${RESUME:-} \
        nohup bash scripts/train_local.sh $config $seed > ~/train.log 2>&1 &
        echo started; sleep 2; tail -3 ~/train.log"
    ;;
log)
    brev exec --host "$name" "tail -${LINES:-40} ~/train.log"
    ;;
delete)
    brev delete "$name"
    ;;
*)
    echo "unknown step $step: create, setup, train, log or delete"; exit 1
    ;;
esac
