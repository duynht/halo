"""Halo's environment evaluation CLI, scripts/environments/inference/eval_env.py, with the ``swarm_math``
environment registered; it takes the same arguments. With ``--training_config`` it plays training's own episode loop
under the run's environment, pools, budget, turn limit and sampling, against any OpenAI-compatible endpoint.

    python evaluate.py --env_type swarm_math --training_config configs/gemma4-swarm.yaml \
        --dataset data/swarm_eval.jsonl --prompt_field prompt --context_fields problems \
        --base_url http://localhost:8000/v1 --model <served name> --num_examples 1000
"""

import swarm_tool_use.registration  # noqa: F401  (registers the environment)

from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
