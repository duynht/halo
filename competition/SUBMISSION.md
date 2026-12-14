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

I trained a weaker model to orchestrate stronger ones. Gemma 4 26B-A4B leads a swarm of workers on batches of four competition maths problems, and two of its workers are better at the task than it is: DeepSeek V4.1 Flash answers 91% of the evaluation problems alone and gpt-oss-120b 78%, against 57% for Gemma 4 itself. The leader's job is to route each problem to a worker within a budget of 24 units, where DeepSeek costs 7 and the others 3, and to submit before its 8 turns or its writing limit run out. It never learns whether a worker's answer was right, only the reward at the end.

The new environment, `swarm-tool-use/swarm_tool_use/environment.py`, builds on Halo's `AsyncNativeToolUseEnvironment`: `solve` sends a problem to a worker pool at Nebius Token Factory or OpenRouter, `run_python` runs a program, and `submit` ends the batch. Only the leader trains, as in the Parallel-Agent RL of Kimi K2.5. The reward is the share of problems right plus Kimi's two helper terms at 0.1.

Training ran in two stages. The first is plain GRPO from the untrained model (36 steps). It never found the obvious policy, so the second stage continues from it with off-policy guidance after LUFFY: in each group of 8 episodes, one is the fixed rule playing the same batch with real worker calls, which pulls the leader toward the rule while its own episodes can still beat it (`swarm_tool_use/guidance.py`, 13 steps). Nothing in `halo/` changed.

## Result

The score is the mean share of problems answered correctly on 22 held-out batches of four AIME and HMMT 2025 and 2026 problems, under the training config's environment, budget, turn limit and caps, each with seeds 0, 1 and 2.

- Gemma 4 26B-A4B-it, untrained: 0.417 (0.330, 0.318, 0.602).
- After the first stage, checkpoint 35: 0.451 (0.409, 0.443, 0.500).
- During the second stage, checkpoint 10: 0.523 (0.591, 0.523, 0.455).
- After the second stage, checkpoint 13, the submitted adapter: 0.583 (0.523, 0.591, 0.636).
- The fixed rule, three problems to DeepSeek and one to gpt-oss: 0.852, one run.

The second stage gives the best leader: +0.167 over the untrained model per batch, with a 95% bootstrap interval from +0.045 to +0.280, and +0.133 over the first stage (+0.011 to +0.258). Its behaviour moved toward the rule: it sends more calls to gpt-oss than to the weaker Lightning, which cost the same, and submits more batches. It still calls DeepSeek far less than the rule does, so most of the gap to 0.852 remains.

## How to reproduce

```bash
bash swarm-tool-use/scripts/score.sh base   # the untrained model; the trained adapter: score.sh duynht/gemma-4-26b-a4b-swarm-orchestrator
```

It needs one GPU, Docker with Halo's 1.3.0 vLLM image, `NEBIUS_API_KEY` and `OPENROUTER_API_KEY` in `.env`, and a Modal login or `SANDBOX=bubblewrap`. One seed takes about 25 minutes; `SEED=1` and `SEED=2` give the others. Training: `HOURS=12 bash swarm-tool-use/scripts/train_hf.sh` for the first stage, then `modal run --detach swarm-tool-use/modal_train.py --config configs/gemma4-swarm-guided.yaml --init-adapter /cache/adapters/checkpoint-35 --guidance rule` for the second.

## What it builds on

The Kimi K2.5 technical report's Parallel-Agent RL, for the reward's helper terms and the Critical Steps metric; LUFFY (Yan et al., 2025) for off-policy guidance; and Halo's Gemma 4 environmental GRPO recipe for the training settings. No code was reused from the papers.

## Limits

The fixed rule and the workers' prices were chosen from accuracies measured on the evaluation problems, so the rule is tuned to the test set. One training run per stage. The helper terms were never switched off in the first stage. Provider overload errors (529) during evaluation add noise; the environment refunds such calls. The evaluation needs paid API keys for the worker pools.

## Acknowledgment

- Rules read and accepted by: @duynht, 2026-12-13
