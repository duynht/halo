"""Trains on Modal: one container with two H200s, the vLLM policy server on one and Halo's trainer on the other, the
layout of scripts/train_local.sh. The weights go from the trainer to the server over NCCL inside the container.

The image is Halo's trainer image with vLLM 0.32.0 in a venv of its own, since vLLM pins torch 2.13 and the trainer
runs torch 2.11. Halo's vLLM image adds source edits, import-time patches and a pinned NCCL to stock vLLM
(Dockerfile.vllm); the venv gets the same. run_python runs in the container (the config's sandbox_backend: local), so
the run starts no Modal Sandboxes. The model weights come from the Volume that modal_serve.py fills, and the run's folder is
written to the same Volume under /runs, committed every 10 minutes.

    modal run --detach modal_train.py --config configs/gemma4-swarm-guided.yaml \\
        --init-adapter /cache/adapters/checkpoint-35 --guidance rule
"""

import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
VLLM = "/opt/vllm/bin"
NCCL_PIN = "nvidia-nccl-cu13==2.31.2"  # uv.lock's pin, the one Halo's vLLM image installs

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(
        "uv venv /opt/vllm --python 3.12 --seed",
        f"uv pip install --python {VLLM}/python --no-cache vllm==0.32.0",
        f"uv pip install --python {VLLM}/python --no-cache --no-deps {NCCL_PIN}",
    )
    .add_local_file(REPO / "docker/engine_source_patch.py", "/opt/halo/engine_source_patch.py", copy=True)
    .add_local_file(REPO / "docker/vllm/patches/patch_vllm_source.py", "/opt/halo/patch_vllm_source.py", copy=True)
    .add_local_dir(REPO / "docker/vllm/patches", "/opt/vllm_patches", copy=True)
    .run_commands(
        f"cd /opt/halo && {VLLM}/python patch_vllm_source.py",
        "mkdir -p /opt/nccl_compat/halo/weight_sync/transport /opt/halo-nccl",
        "touch /opt/nccl_compat/halo/__init__.py /opt/nccl_compat/halo/weight_sync/__init__.py "
        "/opt/nccl_compat/halo/weight_sync/transport/__init__.py",
        "echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *' "
        "> /opt/nccl_compat/halo/weight_sync/transport/nccl_library.py",
        f'ln -s $({VLLM}/python -c "from importlib.metadata import distribution; '
        "print(distribution('nvidia-nccl-cu13').locate_file('nvidia/nccl/lib/libnccl.so.2'))\") "
        "/opt/halo-nccl/libnccl.so.2",
    )
    # The repo's Halo, scripts and templates over the image's, as the Hugging Face Jobs run mounts its commit.
    .add_local_dir(REPO / "halo", "/workspace/halo")
    .add_local_dir(REPO / "scripts", "/workspace/scripts")
    .add_local_dir(REPO / "jinja-templates", "/workspace/jinja-templates")
    .add_local_dir(
        HERE,
        "/workspace/swarm-tool-use",
        ignore=["runs", "results", "data/swarm_*.jsonl", "**/__pycache__", "hub"],
    )
)
cache = modal.Volume.from_name("swarm-tool-use-hf-cache")
# Read on the launching machine only: the container gets them as the secret built here.
POOL_KEYS = (
    {
        key: value
        for line in (REPO / ".env").read_text().splitlines()
        if "=" in line and not line.startswith("#")
        for key, value in [line.split("=", 1)]
        if key in ("NEBIUS_API_KEY", "OPENROUTER_API_KEY")
    }
    if modal.is_local()
    else {}
)
app = modal.App("swarm-tool-use-train")

NCCL = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_P2P_LEVEL": "NVL"}
SERVER_ENV = {
    "CUDA_VISIBLE_DEVICES": "1",
    "VLLM_SERVER_DEV_MODE": "1",
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    "VLLM_NCCL_SO_PATH": "/opt/halo-nccl/libnccl.so.2",
    "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
}


def server_command(config: dict) -> list[str]:
    """scripts/_common.sh's policy_server, for this config."""
    return [
        f"{VLLM}/vllm", "serve", config["model_name_or_path"], "--revision", config["model_revision"],
        "--port", "8000", "--gpu-memory-utilization", "0.85", "--max-model-len", "65536",
        "--weight-transfer-config", '{"backend": "nccl"}', "--return-tokens-as-token-ids",
        "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching", "--enable-auto-tool-choice",
        "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4", "--moe-backend", "triton",
        "--chat-template", config["chat_template"],
    ]  # fmt: skip


def commit_every(seconds: int, stop: threading.Event) -> None:
    while not stop.wait(seconds):
        cache.commit()


@app.function(
    image=image,
    gpu="H200:2",
    volumes={"/cache": cache},
    # Only the subagent pools' keys, read from .env when the run is launched.
    secrets=[modal.Secret.from_dict(POOL_KEYS)],
    timeout=4 * 3600,
)
def train(config_path: str, run: str, init_adapter: str, guidance: str, max_steps: int, save_steps: int) -> None:
    import yaml  # noqa: PLC0415  (installed in the image, not needed to launch)

    config = yaml.safe_load((Path("/workspace/swarm-tool-use") / config_path).read_text())
    base = {**os.environ, "HF_HOME": "/cache/hf", **NCCL}
    log_dir = Path(f"/cache/runs/{run}-log")
    log_dir.mkdir(parents=True, exist_ok=True)
    server_log = open(log_dir / "policy.log", "w")  # noqa: SIM115  (open while the server runs)
    server = subprocess.Popen(server_command(config), env={**base, **SERVER_ENV}, stdout=server_log, stderr=server_log)
    stop = threading.Event()
    threading.Thread(target=commit_every, args=(600, stop), daemon=True).start()
    try:
        for _ in range(2400 // 5):
            if server.poll() is not None:
                raise RuntimeError(f"the policy server exited with {server.returncode}; see {log_dir}/policy.log")
            try:
                urllib.request.urlopen("http://localhost:8000/health", timeout=5)
                break
            except OSError:
                time.sleep(5)
        else:
            raise RuntimeError("the policy server did not answer within 40 minutes")
        print("policy server ready", flush=True)  # noqa: T201
        trainer_env = {
            **base,
            "CUDA_VISIBLE_DEVICES": "0",
            "DIST_NCCL_TIMEOUT_MINUTES": "120",
            "PYTHONPATH": "/workspace/swarm-tool-use:/workspace",
            "TMPDIR": "/tmp",
        }
        if guidance:
            trainer_env["SWARM_GUIDANCE"] = guidance
        if init_adapter:
            trainer_env["SWARM_INIT_ADAPTER"] = init_adapter
        command = [
            "torchrun", "--nproc_per_node=1", "train.py", config_path, f"--output_dir=/cache/runs/{run}",
            "--seed=0", "--rollout_server_url=http://localhost:8000",
        ]  # fmt: skip
        if max_steps:
            command.append(f"--max_steps={max_steps}")
        if save_steps:
            command.append(f"--save_steps={save_steps}")
        subprocess.run(command, cwd="/workspace/swarm-tool-use", env=trainer_env, check=True)
    finally:
        stop.set()
        server.terminate()
        server_log.close()
        cache.commit()


@app.local_entrypoint()
def main(config: str, init_adapter: str = "", guidance: str = "", max_steps: int = 0, save_steps: int = 0) -> None:
    run = f"{Path(config).stem}-{time.strftime('%m%d-%H%M%S')}"
    print(f"run {run}: its folder is /runs/{run} on the Volume swarm-tool-use-hf-cache")  # noqa: T201
    train.remote(config, run, init_adapter, guidance, max_steps, save_steps)
