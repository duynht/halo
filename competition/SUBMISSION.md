# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: nebius, openrouter, modal
- Team lead: @duynht
- Branch of the public fork that holds the final code: swarm-tool-use

## What changed and why

I post-trained Gemma 4 26B-A4B with Halo's environmental GRPO to lead a swarm of subagents on competition maths,
following the Parallel-Agent RL of Kimi K2.5: only the orchestrator trains, and the subagents are fixed models behind
their providers' APIs. The new environment, `swarm-tool-use/swarm_tool_use/environment.py`, builds on Halo's
`AsyncNativeToolUseEnvironment`. The orchestrator gets four problems and 24 budget units, sends problems to four pools
at Nebius Token Factory and OpenRouter with `solve`, checks answers with `run_python` in a Modal Sandbox, and ends with
`submit`. The reward is the share of problems right plus Kimi's two helper terms at 0.1. Nothing in `halo/` changed.

## Result

The score is the mean share of problems answered correctly on 22 held-out batches of four AIME and HMMT 2025 and
2026 problems, under the training config's environment, budget, turn limit and caps.

- Gemma 4 26B-A4B-it: RESULT_BASE, mean of seeds 0, 1 and 2 (RESULT_BASE_SEEDS).
- Trained, checkpoint 35: RESULT_TRAINED, mean of seeds 0, 1 and 2 (RESULT_TRAINED_SEEDS).
- A fixed rule, three problems to DeepSeek V4.1 Flash and one to gpt-oss-120b: 0.852, one run. The trained model does
  not reach it.

Training ran one seed for 36 steps of 32 episodes on two RTX PRO 6000 GPUs; the evaluations served the model with
vLLM on Modal H100s.

## How to reproduce

```bash
bash swarm-tool-use/scripts/score.sh base   # the untrained model; the trained adapter: score.sh duynht/MODEL_REPO
```

It needs one GPU, Docker with Halo's 1.3.0 vLLM image, `NEBIUS_API_KEY` and `OPENROUTER_API_KEY` in `.env`, and a
Modal login or `SANDBOX=bubblewrap`. One seed takes about 25 minutes; `SEED=1` and `SEED=2` give the others. Training:
`HOURS=12 bash swarm-tool-use/scripts/train_hf.sh`.

## What it builds on

The Kimi K2.5 technical report's Parallel-Agent RL, for the reward's helper terms and the Critical Steps metric (no
code reused), and Halo's Gemma 4 environmental GRPO recipe for the training settings.

## Limits

The trained orchestrator scores far below the fixed rule; most of its gain comes from submitting before it runs out of
tokens. One training run, one seed. The helper terms were never switched off as planned, because the run stopped at
the 12-hour job limit. The evaluation needs paid API keys for the subagent pools.

## Acknowledgment

- Rules read and accepted by: @duynht, 2026-12-13
