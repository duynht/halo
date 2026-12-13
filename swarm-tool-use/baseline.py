"""Scores the evaluation batches with fixed swarm policies, through the environment, the pools, the budget and the turn
limit of a training config. evaluate.py scores a model leading the swarm; these are what it has to beat.

Three policies:
- ``single``: one call per problem to the pool ``--pool`` names, its answer submitted, with no budget. The score is
  that pool's accuracy.
- ``vote``: the budget shared equally among the problems, all on ``--pool``, the most common answer submitted (ties go
  to the earliest). A fixed swarm policy that training has to beat.
- ``mix``: one call per problem within the config's budget, problem i to the i-th pool of a comma-separated
  ``--pool``, its answer submitted. Three calls to the strongest pool and one to the next fill the budget of 24.

    python baseline.py single --pool nebius-gpt-oss
    python baseline.py vote --pool nebius-gpt-oss --batches 8
    python baseline.py mix --pool nebius-deepseek,nebius-deepseek,nebius-deepseek,nebius-gpt-oss

Each episode's metrics go to results/baseline-<policy>-<time>.jsonl, and the mean score with its standard error is
printed.
"""

import argparse
import asyncio
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import yaml
from swarm_tool_use.environment import METRICS_KEY, STATE_KEY, SwarmMathEnvironment


def call(name: str, index: int, **arguments) -> dict:
    return {"id": f"c{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


async def scripted_episode(env: SwarmMathEnvironment, row: dict, pools: list[str], calls_per_problem: int) -> dict:
    """Sends problem i to ``pools[i % len(pools)]``, each ``calls_per_problem`` times, and submits the answers."""
    ids, _ = await env.reset_async([row["prompt"]], [row])
    problems = json.loads(row["problems"]) * calls_per_problem
    solves = [call("solve", i, problem_id=p["id"], pool=pools[i % len(pools)]) for i, p in enumerate(problems)]
    (step,) = await env.step_async(ids, [""], [{"tool_calls": solves}])
    answers: dict[str, list[str]] = {}
    for attempt in step.trajectory.info[STATE_KEY].attempts:
        if attempt.answer is not None:
            answers.setdefault(attempt.problem_id, []).append(attempt.answer)
    chosen = {pid: Counter(found).most_common(1)[0][0] for pid, found in answers.items()}
    (step,) = await env.step_async(ids, [""], [{"tool_calls": [call("submit", 0, answers=chosen)]}])
    return step.info[METRICS_KEY]


async def run(args) -> list[dict]:
    config = yaml.safe_load(Path(args.config).read_text())
    kwargs = dict(config["environment_kwargs"])
    kwargs["max_turns"] = config.get("max_turns", SwarmMathEnvironment.DEFAULT_MAX_TURNS)
    pools = args.pool.split(",")
    if args.policy != "mix" and len(pools) > 1:
        raise SystemExit(f"{args.policy} takes one pool")
    kwargs["subagents"] = [s for s in kwargs["subagents"] if s["name"] in pools]
    missing = set(pools) - {s["name"] for s in kwargs["subagents"]}
    if missing:
        raise SystemExit(f"no pool {sorted(missing)} in {args.config}")
    if args.policy == "single":
        # One call per problem whatever the pool costs: this policy measures the pool's accuracy, not a budget.
        kwargs["budget"] = kwargs["subagents"][0].get("cost", 1.0) * 1000
    env = SwarmMathEnvironment(**kwargs)
    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines()][: args.batches]
    gate = asyncio.Semaphore(args.concurrency)

    async def one(row: dict) -> dict:
        async with gate:
            problems = len(json.loads(row["problems"]))
            share = 1 if args.policy != "vote" else int(env.budget // (env.pools[pools[0]].cost * problems))
            return await scripted_episode(env, row, pools, max(share, 1))

    return await asyncio.gather(*[one(row) for row in rows])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", choices=["single", "vote", "mix"])
    parser.add_argument("--config", default="configs/gemma4-swarm.yaml", help="the training config to read")
    parser.add_argument("--pool", required=True, help="the pool the policy calls; for mix, one per problem, by commas")
    parser.add_argument("--data", default="data/swarm_eval.jsonl")
    parser.add_argument("--batches", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=8, help="episodes at once")
    args = parser.parse_args()

    started = time.time()
    metrics = asyncio.run(run(args))
    label = f"{args.policy}-{'-'.join(dict.fromkeys(args.pool.split(',')))}"
    out = Path("results") / f"baseline-{label}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        f.writelines(json.dumps(m) + "\n" for m in metrics)
    scores = [m["outcome/score"] for m in metrics]
    spread = statistics.stdev(scores) / len(scores) ** 0.5 if len(scores) > 1 else 0.0
    spent = statistics.mean(m.get("swarm/spent", 0.0) for m in metrics)
    print(  # noqa: T201 (the script's output)
        f"{label}: score {statistics.mean(scores):.3f} ± {spread:.3f} over {len(scores)} batches, "
        f"{spent:.1f} units spent per batch, {time.time() - started:.0f} s; {out}"
    )


if __name__ == "__main__":
    main()
