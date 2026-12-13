"""Registers the ``swarm_math`` environment for YAML configs; importing this module is enough."""

from halo.environments.registry import register_environment
from swarm_tool_use.environment import SwarmMathEnvironment

ENVIRONMENT_NAME = "swarm_math"

register_environment(ENVIRONMENT_NAME, lambda env_config: SwarmMathEnvironment(**env_config))
