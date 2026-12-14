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

# Gemma 4 26B-A4B swarm orchestrator (LoRA)

This adapter is a submission to the White Circle Halo Competition, track `ft-gemma`.

It is a LoRA adapter (rank 64, alpha 128, on q, k, v and o projections) for `google/gemma-4-26B-A4B-it` at revision
`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, trained with Halo's environmental GRPO for 35 steps. The model leads a
swarm of subagents on batches of four competition maths problems: it sends problems to subagent pools at Nebius Token
Factory and OpenRouter with a `solve` tool, checks answers with `run_python`, and hands in one answer per problem with
`submit`, within a budget of 24 units and 8 turns.

On 22 held-out batches of AIME and HMMT 2025 and 2026 problems, it scores RESULT_TRAINED against RESULT_BASE for the
untrained model (mean of 3 seeds). A fixed rule that sends three problems to DeepSeek V4.1 Flash and one to gpt-oss-120b
scores 0.852, so this adapter does not beat a hand-written policy.

Serve it with vLLM and the chat template and flags in the code:
`--enable-lora --max-lora-rank 64 --lora-modules swarm=duynht/MODEL_REPO --tool-call-parser gemma4
--reasoning-parser gemma4`. It only makes sense inside the swarm environment, with its system prompt and tools.

- Code: https://github.com/duynht/halo/tree/swarm-tool-use/swarm-tool-use
- Writeup: WRITEUP_URL
- Training data: https://huggingface.co/datasets/duynht/swarm-math-batches
