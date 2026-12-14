---
license: cc-by-nc-sa-4.0
tags:
  - math
  - multi-agent
  - white-circle-halo-competition
configs:
  - config_name: default
    data_files:
      - split: train
        path: swarm_train.jsonl
      - split: test
        path: swarm_eval.jsonl
---

# Swarm maths batches

This dataset is part of a submission to the White Circle Halo Competition, track `ft-gemma`. It trains and evaluates `duynht/gemma-4-26b-a4b-swarm-orchestrator`, a Gemma 4 26B-A4B LoRA trained with Halo's environmental GRPO.

Each row is one episode of the swarm environment: `prompt` names the batch and `problems` is a JSON list of four problems, each with an id, the problem text and its integer answer.

- `train`: 2,000 batches of four from DAPO-Math-17k (`open-r1/DAPO-Math-17k-Processed`, English config, processed from `BytedTsinghua-SIA/DAPO-Math-17k`, Apache 2.0). Only problems with integer answers, de-duplicated, with every problem that also appears in the test split removed.
- `test`: 22 batches of four from MathArena's `aime_2025`, `aime_2026`, `hmmt_feb_2025` and `hmmt_feb_2026` (CC BY-NC-SA 4.0): the 88 integer-answer problems the evaluation uses.

The test split carries MathArena's CC BY-NC-SA 4.0 licence, and so does this dataset as a whole. `build_data.py` in the code builds both splits from the public sources with seed 0.

- Code: https://github.com/duynht/halo/tree/swarm-tool-use/swarm-tool-use
- Writeup: https://huggingface.co/spaces/duynht/gemma-4-swarm-orchestrator
