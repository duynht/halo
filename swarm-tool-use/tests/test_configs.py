"""The two stages of the training config differ only in the helper-term weights and in evaluation, which the
second stage leaves out."""

from pathlib import Path

import yaml

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_stage_two_differs_only_in_the_helper_weights_and_evaluation():
    first = yaml.safe_load((CONFIGS / "gemma4-swarm.yaml").read_text())
    second = yaml.safe_load((CONFIGS / "gemma4-swarm-stage2.yaml").read_text())
    first_env, second_env = first.pop("environment_kwargs"), second.pop("environment_kwargs")
    assert (second.pop("eval_strategy"), second.pop("eval_on_start")) == ("no", False)
    assert (first.pop("eval_strategy"), first.pop("eval_on_start")) == ("steps", True)
    assert first == second
    assert (first_env["parallel_weight"], first_env["finish_weight"]) == (0.1, 0.1)
    assert (second_env["parallel_weight"], second_env["finish_weight"]) == (0.0, 0.0)
    for key in ("parallel_weight", "finish_weight"):
        first_env.pop(key), second_env.pop(key)
    assert first_env == second_env
