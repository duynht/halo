# Teaching Gemma 4 to lead a swarm of subagents with Halo

Team lead: @duynht

I post-trained Gemma 4 26B-A4B with Halo's environmental GRPO to lead a swarm of subagents on competition maths. The
model gets a batch of four problems and a budget, sends problems to subagents from four pools at three providers, can
check answers with Python, and hands in one answer per problem. Only the orchestrator trains: the subagents are fixed
models behind their providers' APIs, as in the Parallel-Agent RL of Kimi K2.5. On 22 held-out batches of AIME and HMMT
problems from 2025 and 2026, the score went from RESULT_BASE for the untrained model to RESULT_TRAINED after 35 steps
(3 seeds each). A fixed rule that sends three problems to the strongest pool and one to the next scores 0.852, so the
trained orchestrator still falls well short of a hand-written policy.

## The task

Each episode is one batch of four problems with integer answers. The orchestrator has three tools:

| Tool | What it does |
|---|---|
| `solve(problem_id, pool, approach?)` | Sends one problem to a fresh subagent of the named pool, optionally with an approach to try, and returns its boxed answer and how many tokens it wrote. Calls in the same turn run at the same time. |
| `run_python(code)` | Runs a program in a Modal Sandbox and returns what it prints, 4 times per batch. |
| `submit(answers)` | Hands in one answer per problem and ends the episode. |

The pools, with their price per call in budget units and their accuracy when each answers all 88 evaluation problems
alone (one run, 16,384-token cap):

| Pool | Provider | Model | Units a call | Accuracy alone |
|---|---|---|---|---|
| nebius-lightning | Nebius Token Factory | `nvidia/Nemotron-3_5-Lightning` | 3 | 0.432 |
| openrouter-gemma | OpenRouter | `google/gemma-4-26b-a4b-it`, medium reasoning | 3 | 0.568 |
| nebius-gpt-oss | Nebius Token Factory | `openai/gpt-oss-120b`, medium reasoning | 3 | 0.784 |
| nebius-deepseek | Nebius Token Factory | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | 7 | 0.909 |

The budget is 24 units a batch and the orchestrator has 8 turns. The system prompt states the pools, their prices,
the budget, the turn limit and a limit of about 32,768 tokens on the orchestrator's own writing. A batch that is not
submitted by the last turn scores 0.

The reward is the share of the four problems answered correctly, plus two helper terms from Kimi K2.5: 0.1 times the
share of `solve` calls that ran beside another call in the same turn, so that the orchestrator does not fall back to
working alone, and 0.1 times the share of calls that came back with an answer, so that it cannot earn the first term
with calls that do nothing. I also log Kimi's Critical Steps: the orchestrator's turns, plus one for each turn that
called subagents.

## Method

- **Model.** `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, with Halo's Gemma 4
  chat template at low reasoning effort. LoRA of rank 64 and alpha 128 on the attention projections (q, k, v, o).
- **Training.** Halo's environmental GRPO with the settings of its Gemma 4 recipe
  (`examples/grpo/environmental/gemma4/vllm/`): 8 episodes per batch, 4 batches per step, learning rate 5e-6 with
  cosine decay and 3 warmup steps, the DAPO loss with no KL term. Each orchestrator turn may think for up to 4,096 tokens and answer in up to 2,048, and an
  episode may write up to 32,768. The policy is served by vLLM on one GPU and trained on another, with the weights
  sent over NCCL after each step. The environment is `swarm-tool-use/swarm_tool_use/environment.py`, built on Halo's
  `AsyncNativeToolUseEnvironment`, so a turn's calls run concurrently.
- **Data.** Training batches come from DAPO-Math-17k (`open-r1/DAPO-Math-17k-Processed`, English): problems with
  integer answers, de-duplicated, with any problem that also appears in the evaluation set removed, shuffled into
  2,000 batches of four. Evaluation batches come from MathArena's AIME 2025, AIME 2026, HMMT February 2025 and HMMT
  February 2026 sets: 88 integer-answer problems in 22 batches. `swarm-tool-use/build_data.py` builds both.
- **Run.** One run, seed 0, on Hugging Face Jobs with two RTX PRO 6000 GPUs. It stopped at the jobs' 12-hour limit
  after 36 of the planned 40 steps of 32 episodes each, about 19 minutes a step. I had planned to switch
  the helper terms off at step 20, as a two-step form of Kimi's decay to zero; the switch did not happen, so all 36
  steps trained with both terms at 0.1. Checkpoint 35, the last one saved, is the model I evaluate.

## Results

Each evaluation plays the 22 batches once with Halo's evaluation CLI (`scripts/environments/inference/eval_env.py`)
under the training config, so the environment, pools, budget, turn limit and per-turn caps are the ones training
used. The score is the mean share of problems answered correctly.

| Model | Score, mean of 3 seeds | Seeds 0, 1, 2 | Submitted |
|---|---|---|---|
| Gemma 4 26B-A4B-it | RESULT_BASE | RESULT_BASE_SEEDS | RESULT_BASE_SUBMITTED |
| Trained, checkpoint 35 | RESULT_TRAINED | RESULT_TRAINED_SEEDS | RESULT_TRAINED_SUBMITTED |
| Fixed rule: 3 problems to DeepSeek, 1 to gpt-oss | 0.852 ± 0.036 (one run) | | 1.00 |

During training, Halo evaluated the same 22 batches every 10 steps, with one episode each:

| Step | 0 | 10 | 20 | 30 |
|---|---|---|---|---|
| Score | 0.307 | 0.466 | 0.500 | 0.455 |
| Batches submitted | 0.32 | 0.55 | 0.50 | 0.50 |
| Calls to Lightning per batch | 3.05 | 2.55 | 3.09 | 3.23 |
| Calls to gpt-oss per batch | 0.73 | 1.41 | 1.05 | 1.09 |

The score rose by step 10 and then held. Almost all of the gain comes from batches that the untrained model never
submitted: it thinks until it reaches the writing limit, and a batch it does not submit scores 0. Comparing step 0
with step 10 batch by batch, 6 batches improved, 2 got worse and 14 did not change, and 4 of the 6 improvements went
from 0 to 0.75 or 1. When the orchestrator does submit, it is right on most problems at every step.

## What did not work

- The trained orchestrator is far below a fixed rule. Three calls to DeepSeek and one to gpt-oss fill the budget and
  score 0.852, against RESULT_TRAINED. The orchestrator still sends most of its calls to Nemotron Lightning, the
  weakest pool, at the same price as gpt-oss, and still runs out of writing before it submits in about half of the
  batches.
- The two helper terms were never switched off, so the reward of the last steps still included them.
- One training run with one seed. I did not measure how much the result varies between training runs.
- A provider answered 529 (overloaded) to a few subagent calls during training. Those calls counted against the
  budget; the environment now refunds a call that fails at the provider and counts it as `swarm/failed_calls`.

## How to reproduce

From a checkout of the `swarm-tool-use` branch, with Halo's 1.3.0 images, `NEBIUS_API_KEY` and `OPENROUTER_API_KEY` in
`.env`, and a Modal login for `run_python`'s sandbox:

```bash
cd swarm-tool-use
bash scripts/build_data.sh                                   # data/swarm (training) and data/swarm_eval.jsonl
HOURS=12 bash scripts/train_hf.sh                            # train on Hugging Face Jobs, two RTX PRO 6000
bash scripts/score.sh base                                   # score the untrained model on one GPU
bash scripts/score.sh duynht/MODEL_REPO                      # score the trained adapter
SEED=1 bash scripts/score.sh base                            # the other seeds: SEED=1 and SEED=2
python baseline.py mix --pool nebius-deepseek,nebius-deepseek,nebius-deepseek,nebius-gpt-oss   # the fixed rule
```

`scripts/train_local.sh` trains on one machine with two GPUs instead. The numbers above were measured with
`scripts/evaluate.sh` against a vLLM server on Modal H100s (`modal_serve.py`), with the same model, adapter, flags and
evaluation; `scripts/score.sh` runs that server on a local GPU and was not run end to end.

## Third-party models and data

- `google/gemma-4-26B-A4B-it`, revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, Apache 2.0: the trained model,
  and one subagent pool through OpenRouter.
- Subagents through their providers' APIs: `nvidia/Nemotron-3_5-Lightning`, `openai/gpt-oss-120b` and
  `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Nebius Token Factory.
- `open-r1/DAPO-Math-17k-Processed`, English config, processed from DAPO-Math-17k (Apache 2.0): training problems.
- MathArena `aime_2025`, `aime_2026`, `hmmt_feb_2025` and `hmmt_feb_2026` (CC BY-NC-SA 4.0): evaluation problems.
- The method follows the Parallel-Agent RL of the Kimi K2.5 technical report: the reward's helper terms and the
  Critical Steps metric. No code was reused from it.

## Platforms used

- **Hugging Face Jobs**: the training run, a vLLM policy server and a trainer, each on one RTX PRO 6000, for 12 hours,
  about $66.
- **Nebius Token Factory**: three of the four subagent pools, in training, in the evaluations and in the fixed-rule
  baselines. COST_NEBIUS.
- **OpenRouter**: the Gemma 4 subagent pool, in training and the evaluations, about $13.
- **Modal**: `run_python`'s sandboxes in training and evaluation, and the vLLM servers on H100s for the evaluations.
  COST_MODAL.
