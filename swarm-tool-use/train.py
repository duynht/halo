"""Halo's environment GRPO entry point with the ``swarm_math`` environment registered; launch it in place of
``scripts/training/grpo/environmental.py`` with the same arguments."""

import swarm_tool_use.guidance  # noqa: F401  (the fixed rule's episodes in each group, when SWARM_GUIDANCE=rule)
import swarm_tool_use.registration  # noqa: F401  (registers the environment)
import swarm_tool_use.warm_start  # noqa: F401  (the adapter starts from a saved one, when SWARM_INIT_ADAPTER is set)

from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
