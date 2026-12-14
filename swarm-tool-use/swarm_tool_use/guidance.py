"""Off-policy guidance from the fixed rule, after LUFFY (Yan et al., 2025, "Learning to Reason under Off-Policy
Guidance"): in every training group of ``num_generations`` episodes, one sampled episode is replaced by an episode in
which the rule of ``baseline.py mix`` leads the swarm on the same batch. The rule sends P1 to P3 to DeepSeek and P4 to
gpt-oss in its first turn and submits their answers in its second.

The rule's episode is played through the real environment with real subagent calls, by Halo's own episode loop with
a scripted turn in place of the policy server, so its messages, reward and metrics are those of any other episode. Its
turns carry no sampled token ids, so Halo re-tokenizes it from its chat-template render and trains it with an
importance ratio of 1 (``StepBatchMixin._stack_rows``): its gradient is the advantage times the gradient of its
log-probability, with no clipping. It joins its group's mean and spread like any other episode, so it lifts the
baseline for the sampled ones, and the policy can still beat it. Evaluation is untouched.

Set ``SWARM_GUIDANCE=rule`` in the trainer's environment to turn it on; ``train.py`` imports this module.
"""

import asyncio
import json
import logging
import os
import re
import time

from halo.environments.episodes.messages import task_prompt
from halo.environments.episodes.reasoning_effort import bind_episode_effort
from halo.environments.registry import build_environment
from halo.environments.rollout_config import resolve_reasoning_end_token_id
from halo.environments.rollouts.episode_loop import RolloutResult, TurnGeneration, play_episode
from halo.trainers.grpo.environmental.reasoning import reasoning_token_counts
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer as Trainer

logger = logging.getLogger(__name__)

RULE = ["nebius-deepseek", "nebius-deepseek", "nebius-deepseek", "nebius-gpt-oss"]
FIRST_THOUGHT = (
    "One call per problem. Three calls to nebius-deepseek, the most accurate pool, cost 21 units, and one call to "
    "nebius-gpt-oss costs the other 3, so P1 to P3 go to DeepSeek and P4 to gpt-oss, all in this turn."
)
SECOND_THOUGHT = "The subagents have answered and the budget is spent, so I submit their answers."
PROBLEM_LINE = re.compile(r"^(P\d+): ", re.MULTILINE)
# The environment's solve result: "<pool> on <id>: <answer> (<tokens> tokens). <left> units left."
SOLVE_RESULT = re.compile(r"^\S+ on (P\d+): (.+) \([\d,]+ tokens\)\.")


def _call(index: int, name: str, arguments: dict) -> dict:
    return {"id": f"rule-{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _text(message: dict) -> str:
    content = message.get("content") or ""
    return content if isinstance(content, str) else " ".join(part.get("text", "") for part in content)


async def rule_turn(observation: list[dict], config, effort) -> TurnGeneration:
    """The rule's reply to the conversation so far: the four solve calls first, then the submit."""
    results = [_text(m) for m in observation if m.get("role") == "tool"]
    if not results:
        user = next(_text(m) for m in observation if m.get("role") == "user")
        ids = list(dict.fromkeys(PROBLEM_LINE.findall(user)))[: len(RULE)]
        calls = [_call(i, "solve", {"problem_id": pid, "pool": RULE[i]}) for i, pid in enumerate(ids)]
        return TurnGeneration(text="", tool_calls=calls, reasoning=FIRST_THOUGHT, tokens=150)
    answers = {}
    for text in results:
        match = SOLVE_RESULT.match(text)
        if match and match.group(2) != "no final answer":
            answers[match.group(1)] = match.group(2)
    submit = _call(len(RULE), "submit", {"answers": answers})
    return TurnGeneration(text="", tool_calls=[submit], reasoning=SECOND_THOUGHT, tokens=80)


async def play_rule(env, prompt: str, context: dict | None, rollout) -> RolloutResult:
    """One episode of the rule, built as the rollout actors build theirs (``ray_actors._play_episode``)."""
    start = time.time()
    effort = bind_episode_effort(
        context,
        env,
        max_tokens=rollout.max_tokens,
        max_thinking_tokens=rollout.max_thinking_tokens,
        max_episode_tokens=rollout.max_episode_tokens,
        max_answer_tokens=rollout.max_answer_tokens,
    )
    played = await play_episode(
        env, prompt, context, effort, rule_turn, rollout, log_prefix="Rule", keep_lost=lambda _: False
    )
    traj = played.trajectory
    return RolloutResult(
        prompt=prompt,
        trajectory=traj,
        episode_length=len(played.turns),
        total_reward=traj.total_reward,
        metrics=env.rollout_metrics(traj),
        terminated_naturally=not traj.truncated,
        latency=time.time() - start,
        generation_tokens=played.generated,
    )


def _guided(self, rollout_results, device, mode, num_padding, reasoning_tokens):
    """Swaps the last episode of each training group for the rule's episode on that group's batch."""
    size = self.num_generations
    if mode != "train" or not size or len(rollout_results) % size:
        return _unguided(self, rollout_results, device, mode, num_padding, reasoning_tokens)
    if not hasattr(self, "_rule_env"):
        self._rule_env = build_environment(self._environment_spec, self._env_config_dict)
        self._rule_rollout = self.async_config.get_rollout_config(
            stop_token_ids=self._rollout_stop_token_ids,
            reasoning_end_token_id=resolve_reasoning_end_token_id(self._reasoning_end_ids),
        )
        self._rule_contexts = {}
        for row in self.train_dataset:
            self._rule_contexts[task_prompt(row["prompt"])] = {k: v for k, v in row.items() if k != "prompt"}
    slots = []
    for start in range(0, len(rollout_results), size):
        group = rollout_results[start : start + size]
        prompt = group[0].prompt
        # A group whose rows disagree on the batch, or whose batch is unknown, trains unguided.
        if all(r.prompt == prompt for r in group) and prompt in self._rule_contexts:
            slots.append((start + size - 1, prompt))
    guides = self._loop.run_until_complete(
        asyncio.gather(
            *[play_rule(self._rule_env, p, self._rule_contexts[p], self._rule_rollout) for _, p in slots],
            return_exceptions=True,
        )
    )
    results, tokens = list(rollout_results), list(reasoning_tokens)
    scores = []
    for (slot, _), guide in zip(slots, guides, strict=True):
        if isinstance(guide, BaseException) or guide.error:
            logger.warning("the rule's episode failed and its group trains unguided: %s", guide)
            continue
        results[slot] = guide
        tokens[slot] = reasoning_token_counts(self._tokenizer, guide.trajectory)
        scores.append(guide.metrics.get("outcome/score", 0.0))
    if scores:
        sampled = [r.metrics.get("outcome/score", 0.0) for r in rollout_results if not r.error]
        logger.info(
            "rule guidance: %d of %d groups guided, rule score %.3f, sampled score %.3f",
            len(scores),
            len(rollout_results) // size,
            sum(scores) / len(scores),
            sum(sampled) / max(len(sampled), 1),
        )
    return _unguided(self, results, device, mode, num_padding, tokens)


_unguided = Trainer._build_training_tensors
if os.environ.get("SWARM_GUIDANCE") == "rule":
    Trainer._build_training_tensors = _guided
