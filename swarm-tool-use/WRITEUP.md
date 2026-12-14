# A weaker model orchestrating stronger models

Team lead: @duynht

This project trains a weak model to lead strong ones. The leader is Gemma 4 26B-A4B, a mixture-of-experts model with 4 billion parameters active per token. Its workers include DeepSeek V4.1 Flash and gpt-oss-120b, which solve far more of the task than the leader does. The leader's job is to route work: it decides which worker gets each problem, spends a fixed budget, and hands in the answers. Reinforcement learning has to teach it whom to trust, using only the final reward. This matters because a small model is cheap enough to run every turn, while strong models are expensive per call: a leader that routes well gets strong-model answers at small-model cost.

I post-trained the leader with Halo's environmental GRPO on competition maths. The workers stay fixed behind their providers' APIs and only the leader trains, as in the Parallel-Agent RL of the Kimi K2.5 report. Evaluation uses 22 held-out batches of four AIME and HMMT problems from 2025 and 2026. These are recent competition problems with integer answers, so grading is exact, and the four workers span a wide range of accuracy on them.

The final leader scores 0.583, up from 0.417 for the untrained model, a gain of +0.167 per batch (95% interval +0.045 to +0.280). Plain GRPO reached 0.451; the jump came from off-policy guidance, which places a fixed rule's episode in every training group.

## A weaker leader, stronger workers

Each model below answered all 88 evaluation problems on its own, one call per problem:

| Role | Model | Pool name | Accuracy alone | Price per call, in budget units |
|---|---|---|---|---|
| Leader, trained | `google/gemma-4-26B-A4B-it`, low reasoning | | 0.568 (as the worker below) | |
| Worker | `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Nebius Token Factory | nebius-deepseek | 0.909 | 7 |
| Worker | `openai/gpt-oss-120b` on Nebius Token Factory | nebius-gpt-oss | 0.784 | 3 |
| Worker | `google/gemma-4-26b-a4b-it` on OpenRouter, the leader's own model | openrouter-gemma | 0.568 | 3 |
| Worker | `nvidia/Nemotron-3_5-Lightning` on Nebius Token Factory | nebius-lightning | 0.432 | 3 |

This structure shapes what leading means:

- The leader routes. Its own attempt is right 57% of the time, so its value lies in sending each problem to a worker that is right more often.
- The leader trusts by reward. It sees each worker's name, model and price, the answer, the worker's token count and whether two workers agree, and it can run 4 short Python programs per batch. Correctness reaches it only through the reward at the end of the episode, because re-solving a problem would make it wrong more often than the worker it checks.
- The leader rations the strongest worker. DeepSeek costs 7 units of a 24-unit budget, so at most three of the four problems go to DeepSeek and the rest go to cheaper workers.
- The leader finishes. A batch scores only when the leader submits by its last turn, and its own thinking counts against a 32,768-token writing limit.

A fixed rule, three problems to DeepSeek and one to gpt-oss, reaches 0.852 with these workers. I set the rule and the prices from the accuracies above, which come from the evaluation problems, so the rule serves as a ceiling for these workers rather than as a competitor.

## The task

Each episode is one batch of four problems with integer answers. The leader has three tools:

| Tool | What it does |
|---|---|
| `solve(problem_id, pool, approach?)` | Sends one problem to a fresh worker of the named pool, with an optional approach to try, and returns its boxed answer and its token count. Calls in the same turn run in parallel. |
| `run_python(code)` | Runs a program and returns what it prints, 4 times per batch. |
| `submit(answers)` | Hands in one answer per problem and ends the episode. |

The system prompt states each pool's name, model and price, the 24-unit budget, the 8-turn limit and the writing limit. The reward is the share of the four problems answered correctly plus two helper terms from Kimi K2.5, each weighted 0.1: the share of `solve` calls made in parallel with another, and the share of calls that returned an answer.

## Method

- **Model.** `google/gemma-4-26B-A4B-it` with Halo's Gemma 4 chat template at low reasoning effort, and LoRA of rank 64 and alpha 128 on the attention projections.
- **Stage 1, plain GRPO.** Halo's environmental GRPO with the settings of its Gemma 4 recipe: 8 episodes per batch, 4 batches per step, learning rate 5e-6 with cosine decay, the DAPO loss without a KL term. Each turn thinks for up to 4,096 tokens and answers in up to 2,048. vLLM serves the policy on one GPU, the trainer runs on another, and the weights move over NCCL after each step. 36 steps on Hugging Face Jobs; checkpoint 35 starts stage 2.
- **Stage 2, GRPO guided by the fixed rule.** After LUFFY (Yan et al., 2025, "Learning to Reason under Off-Policy Guidance"): in each group of 8 episodes on one batch, the fixed rule plays one episode with real worker calls and real grading (`swarm_tool_use/guidance.py`). The rule usually outscores the leader's own episodes, so its positive advantage pulls the leader toward its actions, while the sampled episodes remain free to find something better. Halo re-tokenizes the rule's episode from its messages and trains it with an importance ratio of 1. The stage starts from checkpoint 35 with a fresh optimizer (`swarm_tool_use/warm_start.py`) at learning rate 1e-5, and uses Halo's per-sequence `grpo` loss so the rule's 200-token turns weigh as much as a sampled turn. It ran 13 steps on Modal, with the vLLM server and the trainer in one container on two H200s (`modal_train.py`); checkpoint 13 is the final model.
- **Data.** Training batches come from DAPO-Math-17k (`open-r1/DAPO-Math-17k-Processed`): integer-answer problems, de-duplicated, with every evaluation problem removed, in 2,000 batches of four. Evaluation batches are the 88 integer-answer problems of MathArena's AIME 2025, AIME 2026, HMMT February 2025 and HMMT February 2026 sets. `build_data.py` builds both.

## Results

Each evaluation plays the 22 batches with Halo's evaluation CLI under the training config, with seeds 0, 1 and 2. The score is the share of problems answered correctly.

| Leader | Mean | Seeds 0, 1, 2 | Batches submitted |
|---|---|---|---|
| Untrained | 0.417 | 0.330, 0.318, 0.602 | 0.45 |
| Stage 1, checkpoint 35 | 0.451 | 0.409, 0.443, 0.500 | 0.50 |
| Stage 2, checkpoint 10 | 0.523 | 0.591, 0.523, 0.455 | 0.58 |
| Stage 2, checkpoint 13 (final) | 0.583 | 0.523, 0.591, 0.636 | 0.65 |
| Fixed rule | 0.852 | one run | 1.00 |

Per batch, the final leader beats the untrained model by 0.167 (95% bootstrap interval 0.045 to 0.280; 14 batches better, 6 worse) and stage 1 by 0.133 (0.011 to 0.258). Stage 1 alone moved the score by 0.034 (−0.098 to 0.159).

Calls per batch to each worker, averaged over the seeds:

| Leader | Lightning | Gemma 4 | gpt-oss | DeepSeek |
|---|---|---|---|---|
| Untrained | 2.5 | 0.4 | 1.2 | 0.8 |
| Stage 1, checkpoint 35 | 2.7 | 0.3 | 1.5 | 0.6 |
| Stage 2, checkpoint 13 | 1.7 | 0.4 | 2.1 | 0.8 |
| Fixed rule | 0 | 0 | 1 | 3 |

The guided leader learned two things the rule teaches. It submits two batches in three, up from under half, and it prefers gpt-oss to Lightning, which cost the same while gpt-oss is right nearly twice as often. Stage 1 kept favouring Lightning: a leader weaker than its workers learns whom to trust only from the reward, and plain GRPO rarely samples the two-turn policy of four calls then submit, so it has little to reinforce. Guidance supplies that episode in every group. The remaining gap to the rule is DeepSeek, which the final leader calls under once per batch where the rule calls it three times.

## Limits

The fixed rule and the worker prices come from accuracies measured on the evaluation problems. Each stage is one training run. Provider overload errors (HTTP 529) add noise to the evaluations; the environment refunds those calls.

## How to reproduce

From a checkout of the `swarm-tool-use` branch, with Halo's 1.3.0 images, `NEBIUS_API_KEY` and `OPENROUTER_API_KEY` in `.env`, and a Modal login:

```bash
cd swarm-tool-use
bash scripts/build_data.sh                     # training and evaluation batches
HOURS=12 bash scripts/train_hf.sh              # stage 1, on Hugging Face Jobs
modal run --detach modal_train.py --config configs/gemma4-swarm-guided.yaml \
    --init-adapter /cache/adapters/checkpoint-35 --guidance rule    # stage 2, on Modal
bash scripts/score.sh base                     # score the untrained model, SEED=0, 1 or 2
bash scripts/score.sh duynht/gemma-4-26b-a4b-swarm-orchestrator    # score the final adapter
python baseline.py mix --pool nebius-deepseek,nebius-deepseek,nebius-deepseek,nebius-gpt-oss   # the fixed rule
```

Stage 2 reads checkpoint 35 of stage 1 from the Modal Volume `swarm-tool-use-hf-cache` at `/adapters/checkpoint-35`. The reported numbers come from `scripts/evaluate.sh` against vLLM servers on Modal H100s (`modal_serve.py`) with the same flags as `scripts/score.sh`.

## Third-party models and data

- `google/gemma-4-26B-A4B-it`, Apache 2.0: the trained model, and one worker through OpenRouter.
- Workers through their providers' APIs: `nvidia/Nemotron-3_5-Lightning`, `openai/gpt-oss-120b` and `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Nebius Token Factory.
- `open-r1/DAPO-Math-17k-Processed`, processed from DAPO-Math-17k (Apache 2.0): training problems.
- MathArena `aime_2025`, `aime_2026`, `hmmt_feb_2025` and `hmmt_feb_2026` (CC BY-NC-SA 4.0): evaluation problems.
- Ideas from the Kimi K2.5 technical report (the reward's helper terms) and LUFFY (off-policy guidance); all code is new.

## Platforms used

- **Nebius Token Factory** serves three of the four workers (DeepSeek V4.1 Flash, gpt-oss-120b and Nemotron 3.5 Lightning) in training, in the evaluations and in the fixed rule, including the rule's guiding episodes in stage 2: 1,500 training episodes and 220 evaluation episodes at 5 worker calls each.
- **OpenRouter** serves the fourth worker, Gemma 4 26B-A4B, in the same episodes.
- **Modal** runs stage 2, with the vLLM policy server and the trainer in one container on two H200s for 2 hours, and the vLLM servers on H100s that score each model, 3 GPU-hours in all.
- **Hugging Face Jobs** ran stage 1: a vLLM policy server and a trainer, each on one RTX PRO 6000, for 12 hours.
