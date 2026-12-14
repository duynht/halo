"""Starts a run's LoRA adapter from a saved one, with a fresh optimizer and learning-rate schedule, which Halo's
``resume_from_checkpoint`` cannot do: a resume restores the old run's schedule and its step count with it. Set
``SWARM_INIT_ADAPTER`` to the saved adapter's folder (``adapter_model.safetensors`` inside it) in the trainer's
environment; ``train.py`` imports this module.

The weights are copied into the trainer's adapter in place just before the first push to the rollout server
(``_start_rollout_generation``), after the model is prepared, so the server's first rollouts come from the saved
adapter. Every tensor of the saved adapter must find its parameter, and every LoRA parameter its tensor, or the run
stops there.
"""

import logging
import os
import re
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.distributed.tensor import DTensor, distribute_tensor

from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer as Trainer

logger = logging.getLogger(__name__)

# Wrapper segments in a prepared model's parameter names, and PEFT's adapter name, which a saved adapter leaves out.
WRAPPERS = re.compile(r"(_checkpoint_wrapped_module|_fsdp_wrapped_module|_orig_mod|module)\.")


def saved_key(name: str) -> str:
    return WRAPPERS.sub("", name).replace(".default.", ".")


def load_adapter_weights(model: torch.nn.Module, folder: str) -> int:
    saved = load_file(str(Path(folder) / "adapter_model.safetensors"))
    saved = {WRAPPERS.sub("", k): v for k, v in saved.items()}
    params = {saved_key(n): p for n, p in model.named_parameters() if "lora_" in n}
    if set(saved) != set(params):
        missing, extra = sorted(set(params) - set(saved)), sorted(set(saved) - set(params))
        raise RuntimeError(
            f"the adapter in {folder} does not match the model's LoRA parameters: {len(missing)} parameters have no "
            f"saved tensor (first {missing[:3]}), {len(extra)} saved tensors have no parameter (first {extra[:3]})"
        )
    with torch.no_grad():
        for key, param in params.items():
            value = saved[key].to(dtype=param.dtype)
            if isinstance(param, DTensor):  # a sharded parameter: each rank takes its own shards of the whole value
                mesh = param.device_mesh
                param.copy_(distribute_tensor(value.to(mesh.device_type), mesh, param.placements))
            else:
                param.copy_(value.to(param.device))
    return len(params)


def _start_from_adapter(self):
    if not self._rollout_generation_started:
        count = load_adapter_weights(self.model, os.environ["SWARM_INIT_ADAPTER"])
        logger.info("started the adapter from %s: %d tensors", os.environ["SWARM_INIT_ADAPTER"], count)
    _start(self)


_start = Trainer._start_rollout_generation
if os.environ.get("SWARM_INIT_ADAPTER"):
    Trainer._start_rollout_generation = _start_from_adapter
