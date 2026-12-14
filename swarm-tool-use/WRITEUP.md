# A weaker model orchestrating stronger models

Team lead: @duynht

This project trains a weak model to lead strong ones. The leader is Gemma 4 26B-A4B, a mixture-of-experts model with about 4 billion parameters active per token. Its workers are models that solve the task better than it does: DeepSeek V4.1 Flash and gpt-oss-120b. The usual multi-agent setup is the other way round, with the strongest model in charge and cheaper models doing the work. Here the leader cannot do the work as well as its workers, and the question is whether reinforcement learning can teach it to manage them anyway.

I post-trained the leader with Halo's environmental GRPO on competition maths. Only the leader trains; the workers are fixed models behind their providers' APIs, as the subagents are in the Parallel-Agent RL of the Kimi K2.5 report. The evaluation set is 22 held-out batches of four AIME and HMMT problems from 2025 and 2026.

The first training run did not improve the leader measurably, and the reasons are what this writeup is about:

- 36 steps of plain GRPO took the score from 0.417 to 0.451 (3 seeds each), a gain that is not significant.
- A fixed rule with no learning, three problems to DeepSeek and one to gpt-oss, scores 0.852. The trained leader never found it: it kept sending most of its calls to the weakest worker, whose name and price give no hint of its accuracy.
- A second run continued from the first with the fixed rule's episode placed in every training group, so the leader is shown the rule and can still beat it. After 13 more steps it scores 0.583 against 0.417 for the untrained leader, a gain of +0.167 per batch with a 95% interval from +0.045 to +0.280, and it moved its calls toward the stronger workers. The fixed rule's 0.852 is still well above it.

## A weaker leader, stronger workers

Each model below answered all 88 evaluation problems on its own, one call per problem (one run, 16,384-token cap):

| Role | Model | Pool name the leader uses | Accuracy alone | Price a call, in budget units |
|---|---|---|---|---|
| Leader, trained | `google/gemma-4-26B-A4B-it`, low reasoning | | see the worker below | |
| Worker | `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Nebius Token Factory | nebius-deepseek | 0.909 | 7 |
| Worker | `openai/gpt-oss-120b` on Nebius Token Factory, medium reasoning | nebius-gpt-oss | 0.784 | 3 |
| Worker | `google/gemma-4-26b-a4b-it` on OpenRouter, medium reasoning: the leader's own model | openrouter-gemma | 0.568 | 3 |
| Worker | `nvidia/Nemotron-3_5-Lightning` on Nebius Token Factory | nebius-lightning | 0.432 | 3 |

Two of the four workers are clearly stronger than the leader, one is the leader's own model, and one is weaker. This changes what leading means:

- The leader does not solve. Its own attempt would be right 57% of the time, so its value lies in sending each problem to a worker that is right more often.
- It cannot check the workers by redoing their work. A strong leader could re-solve a problem and catch a wrong answer; this one would be wrong more often than the worker it checks. What it can see is each worker's name, model and price, the answer that comes back, how many tokens the worker wrote, and whether two workers agree. It can also run 4 short Python programs per batch. It is never told whether an answer was right, so it can learn which workers to trust only from the reward at the end of the episode.
- It cannot call the strongest worker every time. DeepSeek costs 7 units and the budget is 24 per batch of four, so at most three problems can go to DeepSeek and the rest must go to weaker workers. The leader has to decide which.
- It has to finish. A batch scores only if the leader submits by its last turn, and its own thinking counts against a writing limit. A weak leader that tries to work the problems out itself runs out of room before it submits.

The fixed rule shows what the workers can reach when these decisions are made well: 0.852, against 0.417 for the untrained leader. The gap between the two is what the weak leader loses here.

## The task

Each episode is one batch of four problems with integer answers. The leader has three tools:

| Tool | What it does |
|---|---|
| `solve(problem_id, pool, approach?)` | Sends one problem to a fresh subagent of the named pool, optionally with an approach to try, and returns its boxed answer and how many tokens it wrote. Calls in the same turn run at the same time. |
| `run_python(code)` | Runs a program and returns what it prints, 4 times per batch. |
| `submit(answers)` | Hands in one answer per problem and ends the episode. |

The workers are the four pools of the table above. The leader is told each pool's name, model and price, but not its accuracy. The budget is 24 units a batch and the leader has 8 turns. The system prompt states the pools, their prices, the budget, the turn limit and a limit of about 32,768 tokens on the leader's own writing. A batch that is not submitted by the last turn scores 0.

The reward is the share of the four problems answered correctly, plus two helper terms from Kimi K2.5: 0.1 times the share of `solve` calls that ran beside another call in the same turn, so that the leader does not fall back to working alone, and 0.1 times the share of calls that came back with an answer, so that it cannot earn the first term with calls that do nothing. I also log Kimi's Critical Steps: the leader's turns, plus one for each turn that called subagents.

I chose the prices and the fixed rule from the accuracies above, which were measured on the evaluation problems. The rule is therefore tuned to the test set; it is a reference point for what the pools can do, not a fair competitor.

## Method

- **Model.** `google/gemma-4-26B-A4B-it`, with Halo's Gemma 4 chat template at low reasoning effort. LoRA of rank 64 and alpha 128 on the attention projections (q, k, v, o).
- **First run, plain GRPO.** Halo's environmental GRPO with the settings of its Gemma 4 recipe (`examples/grpo/environmental/gemma4/vllm/`): 8 episodes per batch, 4 batches per step, learning rate 5e-6 with cosine decay, the DAPO loss with no KL term. Each leader turn may think for up to 4,096 tokens and answer in up to 2,048, and an episode may write up to 32,768. The policy is served by vLLM on one GPU and trained on another, with the weights sent over NCCL after each step. It ran on Hugging Face Jobs with two RTX PRO 6000 GPUs and stopped at the jobs' 12-hour limit after 36 steps, about 19 minutes a step. Checkpoint 35, the last one saved, is the model I evaluate. I had planned to switch the helper terms off at step 20; the switch did not happen, so all 36 steps trained with both at 0.1.
- **Second run, GRPO guided by the fixed rule.** After LUFFY (Yan et al., 2025, "Learning to Reason under Off-Policy Guidance"): in each group of 8 episodes on one batch, one sampled episode is replaced by the fixed rule playing the same batch, with real subagent calls and real grading (`swarm_tool_use/guidance.py`). The rule usually scores above the leader's own episodes, so it gets a positive advantage and pulls the leader toward its actions, while the sampled episodes can still find something better. Its turns carry no sampled token ids, so Halo re-tokenizes the episode from its messages and trains it with an importance ratio of 1. The run starts from checkpoint 35 with a fresh optimizer (`swarm_tool_use/warm_start.py`), at learning rate 1e-5, and uses Halo's per-sequence `grpo` loss, because under the token-mean DAPO loss the rule's turns of about 200 tokens would carry about 0.3% of the gradient. It ran on Modal, with the vLLM server and the trainer in one container on two H200s (`modal_train.py`), for 13 steps: 10 steps, then 3 more from its checkpoint 10 with a fresh optimizer, stopped by the competition's deadline. Checkpoint 13, the last one, is the final model.
- **Data.** Training batches come from DAPO-Math-17k (`open-r1/DAPO-Math-17k-Processed`, English): problems with integer answers, de-duplicated, with any problem that also appears in the evaluation set removed, shuffled into 2,000 batches of four. Evaluation batches come from MathArena's AIME 2025, AIME 2026, HMMT February 2025 and HMMT February 2026 sets: 88 integer-answer problems in 22 batches. `swarm-tool-use/build_data.py` builds both.

## Results

Each evaluation plays the 22 batches once with Halo's evaluation CLI (`scripts/environments/inference/eval_env.py`) under the first run's config, so the environment, pools, budget, turn limit and per-turn caps are the ones training used. The score is the mean share of problems answered correctly. Each model was evaluated with seeds 0, 1 and 2.

| Model | Score, mean of 3 seeds | Seeds 0, 1, 2 | Batches submitted |
|---|---|---|---|
| Gemma 4 26B-A4B-it, untrained | 0.417 | 0.330, 0.318, 0.602 | 0.45 |
| First run, checkpoint 35 | 0.451 | 0.409, 0.443, 0.500 | 0.50 |
| Second run, guided, checkpoint 10 | 0.523 | 0.591, 0.523, 0.455 | 0.58 |
| Second run, guided, checkpoint 13 (final) | 0.583 | 0.523, 0.591, 0.636 | 0.65 |
| Fixed rule: 3 problems to DeepSeek, 1 to gpt-oss | 0.852 ± 0.036 (one run) | | 1.00 |

Compared batch by batch and averaged over the seeds, checkpoint 35 beats the untrained model by 0.034, with a 95% bootstrap interval from −0.098 to 0.159: 10 batches improved, 6 got worse and 6 did not change. At checkpoint 10 the guided leader beats the untrained model by 0.106 (95% interval −0.045 to 0.246) and checkpoint 35 by 0.072 (−0.076 to 0.223), neither significant. At checkpoint 13 it beats the untrained model by 0.167 (95% interval 0.045 to 0.280; 14 batches better, 6 worse, 2 equal) and checkpoint 35 by 0.133 (0.011 to 0.258), the first gains here that are significant at 95%.

Where each leader sends its calls, per batch and averaged over the 3 seeds of the evaluation:

| Model | Lightning | Gemma 4 | gpt-oss | DeepSeek |
|---|---|---|---|---|
| Untrained | 2.5 | 0.4 | 1.2 | 0.8 |
| First run, checkpoint 35 | 2.7 | 0.3 | 1.5 | 0.6 |
| Second run, guided, checkpoint 10 | 2.0 | 0.4 | 2.3 | 0.6 |
| Second run, guided, checkpoint 13 | 1.7 | 0.4 | 2.1 | 0.8 |
| Fixed rule | 0 | 0 | 1 | 3 |

The guided leader is the first to send more calls to gpt-oss than to Lightning, which cost the same, and it submits more often. It still sends DeepSeek well under one call per batch, where the rule sends three. Nebius's Lightning pool was overloaded during the guided model's evaluation: 74 of its calls failed, against 31 and 23 in the other two. The environment refunds such calls, but a leader that loses an answer has to call again or submit without it, so the failures likely cost the guided model a little.

During the first run, Halo evaluated the same 22 batches every 10 steps, with one episode each:

| Step | 0 | 10 | 20 | 30 |
|---|---|---|---|---|
| Score | 0.307 | 0.466 | 0.500 | 0.455 |
| Batches submitted | 0.32 | 0.55 | 0.50 | 0.50 |
| Calls to Lightning per batch | 3.05 | 2.55 | 3.09 | 3.23 |
| Calls to gpt-oss per batch | 0.73 | 1.41 | 1.05 | 1.09 |

## What a weak leader gets wrong

- In about half the batches the leader does not hand in. The untrained leader thinks until it reaches its writing limit, and a batch it does not submit scores 0. This holds for both the untrained model and checkpoint 35. When the leader does submit, most of its answers are right, because its workers did the solving.
- It cannot tell its workers apart. The leader sees each pool's name, model and price, and the answers that come back, but never whether an answer was right. Lightning and gpt-oss cost the same, and gpt-oss is right almost twice as often, yet the untrained leader and the first run's leader send Lightning more calls than gpt-oss. A leader that is weaker than its workers cannot re-solve the problems to check them, so it can learn who to trust only from the reward. 36 steps of plain GRPO did not change its choice; the guided run did, as the table in Results shows.
- The obvious policy is hard to find by sampling. The fixed rule is two turns: four calls, then submit. The leader almost never samples it, so plain GRPO has nothing to reinforce. Putting the rule's episode into each group, as the second run does, gives it one.

## What did not work

- The trained leader of the first run is far below the fixed rule, and its gain over the untrained model is not significant.
- The two helper terms were never switched off in the first run, so its last steps still trained on them.
- A provider answered 529 (overloaded) to some subagent calls, during training and much more in the evaluations of the untrained model. The environment refunds a call that fails at the provider and counts it as `swarm/failed_calls`; these failures add noise to the scores above.
- One training run per setup, so I did not measure how much the result varies between training runs.

## How to reproduce

From a checkout of the `swarm-tool-use` branch, with Halo's 1.3.0 images, `NEBIUS_API_KEY` and `OPENROUTER_API_KEY` in `.env`, and a Modal login:

```bash
cd swarm-tool-use
bash scripts/build_data.sh                                   # data/swarm (training) and data/swarm_eval.jsonl
HOURS=12 bash scripts/train_hf.sh                            # first run, on Hugging Face Jobs
modal run --detach modal_train.py --config configs/gemma4-swarm-guided.yaml \
    --init-adapter /cache/adapters/checkpoint-35 --guidance rule      # second run, on Modal
bash scripts/score.sh base                                   # score the untrained model on one GPU
bash scripts/score.sh duynht/gemma-4-26b-a4b-swarm-orchestrator                      # score the trained adapter
SEED=1 bash scripts/score.sh base                            # the other seeds: SEED=1 and SEED=2
python baseline.py mix --pool nebius-deepseek,nebius-deepseek,nebius-deepseek,nebius-gpt-oss   # the fixed rule
```

The second run needs checkpoint 35 of the first on the Modal Volume `swarm-tool-use-hf-cache` under `/adapters/checkpoint-35`. The numbers above were measured with `scripts/evaluate.sh` against a vLLM server on Modal H100s (`modal_serve.py`), with the same model, adapter, flags and evaluation; `scripts/score.sh` runs that server on a local GPU and was not run end to end.

## Third-party models and data

- `google/gemma-4-26B-A4B-it`, Apache 2.0: the trained model, and one subagent pool through OpenRouter.
- Subagents through their providers' APIs: `nvidia/Nemotron-3_5-Lightning`, `openai/gpt-oss-120b` and `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Nebius Token Factory.
- `open-r1/DAPO-Math-17k-Processed`, English config, processed from DAPO-Math-17k (Apache 2.0): training problems.
- MathArena `aime_2025`, `aime_2026`, `hmmt_feb_2025` and `hmmt_feb_2026` (CC BY-NC-SA 4.0): evaluation problems.
- The method follows the Parallel-Agent RL of the Kimi K2.5 technical report (the reward's helper terms and the Critical Steps metric) and LUFFY's off-policy guidance (the second run). No code was reused from either.

## Platforms used

- **Nebius Token Factory** serves three of the four workers (DeepSeek V4.1 Flash, gpt-oss-120b and Nemotron 3.5 Lightning) in training, in the evaluations and in the fixed rule, including the rule's episodes that guide the second run. That is about 1,500 training episodes and 220 evaluation episodes, at about 5 worker calls each, plus 88 calls per worker to measure each one alone.
- **OpenRouter** serves the fourth worker, Gemma 4 26B-A4B, the leader's own model, in the same episodes.
- **Modal** runs the second training run, with the vLLM policy server and the trainer in one container on two H200s for about 2 hours, and the vLLM servers on H100s that score each model in the evaluations, about 3 GPU-hours in all. In the first run it also ran `run_python`.
- **Hugging Face Jobs** ran the first training run: a vLLM policy server and a trainer, each on one RTX PRO 6000, for 12 hours.
