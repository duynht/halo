"""Serves Gemma 4 26B-A4B on one Modal H100 with Halo's vLLM image and the flags the training server uses
(scripts/_common.sh): the gemma4 tool and reasoning parsers, the Triton MoE backend, the config's chat template and a
65,536-token context. Halo's evaluation then plays the swarm episodes against it under the training config, which
sends vLLM the per-turn thinking cap, so the untrained model is scored as training would see it. With ADAPTER set it
also serves a trained LoRA adapter under the name ``swarm``. The weights stay on a Modal Volume, so they download
once. Follows Halo's human-docs/modal.md, "Serving with vLLM".

    SERVE_KEY=$(openssl rand -hex 16) modal serve modal_serve.py       prints the endpoint's URL; Ctrl-C stops it
    scripts/evaluate.sh <url>/v1 google/gemma-4-26B-A4B-it             with SERVE_KEY in the environment
"""

import os
import subprocess
from pathlib import Path

import modal

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
TEMPLATE = Path(__file__).resolve().parents[1] / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"

image = (
    # Modal cannot tell which Python this image holds, so it adds its own for its runtime; vLLM runs on the image's.
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    # Nothing trains against this server, so vLLM's weight-loading routes stay off.
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/cache/hf"})
    .add_local_file(TEMPLATE, "/template/gemma4.jinja")
)
cache = modal.Volume.from_name("swarm-tool-use-hf-cache", create_if_missing=True)
app = modal.App("swarm-tool-use-serve")


@app.function(
    image=image,
    gpu="H100",
    volumes={"/cache": cache},
    secrets=[
        modal.Secret.from_dict(
            {"SERVE_KEY": os.environ.get("SERVE_KEY", ""), "ADAPTER": os.environ.get("ADAPTER", "")}
        )
    ],
    timeout=4 * 3600,
    scaledown_window=300,
)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=8000, startup_timeout=40 * 60)
def serve():
    key = os.environ["SERVE_KEY"]
    if not key:
        raise RuntimeError("set SERVE_KEY before modal serve, so the endpoint is not open to anyone")
    command = [
        "vllm",
        "serve",
        MODEL,
        "--revision",
        REVISION,
        "--port",
        "8000",
        "--api-key",
        key,
        "--gpu-memory-utilization",
        "0.85",
        "--max-model-len",
        "65536",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--moe-backend",
        "triton",
        "--chat-template",
        "/template/gemma4.jinja",
    ]
    adapter = os.environ.get("ADAPTER")
    if adapter:
        command += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"swarm={adapter}"]
    subprocess.Popen(command)
