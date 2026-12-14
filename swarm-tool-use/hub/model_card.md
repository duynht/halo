---
base_model: google/gemma-4-26B-A4B-it
library_name: peft
license: apache-2.0
tags:
  - halo
  - grpo
  - lora
  - multi-agent
  - white-circle-halo-competition
datasets:
  - duynht/swarm-math-batches
---

# Gemma 4 26B-A4B as a leader of stronger models (LoRA)

This adapter is a submission to the White Circle Halo Competition, track `ft-gemma`.

It trains a weaker model to orchestrate stronger ones. Gemma 4 26B-A4B leads a swarm of workers on batches of four competition maths problems, and two of those workers are better at the task than it is: DeepSeek V4.1 Flash answers 91% of the evaluation problems alone and gpt-oss-120b 78%, against 57% for Gemma 4 itself. The leader sends problems to workers at Nebius Token Factory and OpenRouter with a `solve` tool, can run Python with `run_python`, and hands in one answer per problem with `submit`, within a budget of 24 units and 8 turns. It never sees whether a worker's answer was right.

It is a LoRA adapter (rank 64, alpha 128, on the q, k, v and o projections) for `google/gemma-4-26B-A4B-it`, trained with Halo's environmental GRPO in two runs: 35 steps of plain GRPO, then 13 steps in which every group of 8 episodes contains one episode of a fixed rule (three problems to DeepSeek, one to gpt-oss), so the leader is shown a good policy and can still beat it.

On 22 held-out batches of AIME and HMMT 2025 and 2026 problems (mean of 3 seeds):

- untrained: 0.417
- after the first run: 0.451
- after 10 steps of the second run: 0.523
- this adapter, after 13 steps of the second run: 0.583 (+0.167 per batch over the untrained model, 95% interval +0.045 to +0.280)
- the fixed rule itself: 0.852 (one run)

Serve it with vLLM and the chat template and flags in the code: `--enable-lora --max-lora-rank 64 --lora-modules swarm=duynht/gemma-4-26b-a4b-swarm-orchestrator --tool-call-parser gemma4 --reasoning-parser gemma4`. It only makes sense inside the swarm environment, with its system prompt and tools.

- Code: https://github.com/duynht/halo/tree/swarm-tool-use/swarm-tool-use
- Writeup: https://huggingface.co/spaces/duynht/gemma-4-swarm-orchestrator
- Training data: https://huggingface.co/datasets/duynht/swarm-math-batches
