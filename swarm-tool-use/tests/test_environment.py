"""The swarm environment against two scripted subagent pools: every score, budget refusal and metric below is worked
out by hand from the pools' fixed answers and prices."""

import asyncio
import json
import re

import httpx
import openai
from swarm_tool_use.environment import METRICS_KEY, SwarmMathEnvironment

from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY

PROBLEMS = [
    {"id": "P1", "problem": "Compute 3+4.", "answer": "7"},
    {"id": "P2", "problem": "Compute 3*4.", "answer": "12"},
]
# What the scripted pool answers to each problem, in turn: P1 right then wrong, P2 always wrong.
SCRIPT = {"3+4": ["7", "8"], "3*4": ["13"]}
RIGHT = {"3+4": "7", "3*4": "12"}


class ScriptedPool:
    """Answers as ``SCRIPT`` says, or always right when ``always_right``."""

    def __init__(self, name: str, cost: float, always_right: bool = False):
        self.name, self.cost, self.about, self.always_right = name, cost, f"{name} model", always_right
        self.prompts: list[str] = []

    async def solve(self, prompt: str) -> tuple[str, int]:
        self.prompts.append(prompt)
        key = re.search(r"Compute (\S+)\.", prompt).group(1)
        if self.always_right:
            return f"\\boxed{{{RIGHT[key]}}}", 300
        answers = SCRIPT[key]
        answer = answers[min(sum(key in p for p in self.prompts) - 1, len(answers) - 1)]
        return f"Working. \\boxed{{{answer}}}", 100


def call(name: str, index: int, **arguments) -> dict:
    return {"id": f"c{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


class Episode:
    def __init__(self, **kwargs):
        self.cheap, self.strong = ScriptedPool("cheap", 1), ScriptedPool("strong", 3, always_right=True)
        self.subagent = self.cheap
        kwargs.setdefault("budget", 12)
        self.env = SwarmMathEnvironment(pools=[self.cheap, self.strong], **kwargs)
        ids, _ = asyncio.run(self.env.reset_async(["p"], [{"problems": json.dumps(PROBLEMS)}]))
        self.episode_id = ids[0]

    def turn(self, *calls: dict, text: str = ""):
        context = {"tool_calls": list(calls)} if calls else {}
        (step,) = asyncio.run(self.env.step_async([self.episode_id], [text], [context]))
        return step


def tool_texts(step) -> list[str]:
    return [m.content for m in step.trajectory.messages if m.role == "tool"]


def test_prompt_lists_the_pools_the_problems_and_the_budget():
    episode = Episode(budget=5)
    trajectory = episode.env.get_trajectories([episode.episode_id])[0]
    assert "you have 5 units" in trajectory.messages[0].content
    assert "- strong: strong model; 3 units a call" in trajectory.messages[0].content
    assert "P2: Compute 3*4." in trajectory.messages[-1].content


def test_parallel_solves_then_submit_scores_the_submitted_answers():
    episode = Episode()
    step = episode.turn(
        call("solve", 0, problem_id="P1", pool="cheap"), call("solve", 1, problem_id="P2", pool="cheap")
    )
    texts = tool_texts(step)
    assert any(t.startswith("cheap on P1: 7 (100 tokens).") for t in texts)
    assert any(t.startswith("cheap on P2: 13 (100 tokens).") for t in texts)
    step = episode.turn(call("submit", 2, answers={"P1": "7", "P2": "12"}))
    assert step.done
    metrics = step.info[METRICS_KEY]
    assert metrics["outcome/score"] == 1.0  # the orchestrator corrected P2 itself
    assert metrics["swarm/calls"] == 2.0
    assert metrics["swarm/most_calls_in_one_turn"] == 2.0
    assert metrics["pool/cheap/accuracy"] == 0.5
    assert metrics["pool/strong/calls"] == 0.0
    assert metrics["swarm/some_subagent_right_share"] == 0.5


def test_a_left_out_problem_counts_as_wrong():
    episode = Episode()
    step = episode.turn(call("submit", 0, answers={"P1": "7"}))
    assert step.done
    assert step.info[METRICS_KEY]["outcome/score"] == 0.5
    assert step.info[METRICS_KEY]["swarm/problems_delegated_share"] == 0.0


def test_the_budget_refuses_calls_it_cannot_cover_even_in_one_turn():
    episode = Episode(budget=4)
    step = episode.turn(*[call("solve", i, problem_id="P1", pool="strong") for i in range(2)])
    texts = tool_texts(step)
    assert sum(t.startswith("strong on P1: 7") for t in texts) == 1
    assert any("strong costs 3 and 1 units are left" in t for t in texts)
    step = episode.turn(call("solve", 2, problem_id="P2", pool="cheap"))
    assert any(t.startswith("cheap on P2: 13") and t.endswith("0 units left.") for t in tool_texts(step))
    assert len(episode.strong.prompts) == 1


def test_approach_reaches_the_subagent_and_errors_name_the_problems():
    episode = Episode()
    step = episode.turn(
        call("solve", 0, problem_id="P1", pool="cheap", approach="count on fingers"),
        call("solve", 1, problem_id="P9", pool="cheap"),
        call("solve", 2, problem_id="P1", pool="big"),
    )
    assert "Try this approach: count on fingers" in episode.cheap.prompts[0]
    texts = tool_texts(step)
    assert any("no problem 'P9'" in t and "P1" in t for t in texts)
    assert any("no pool 'big'" in t and "strong" in t for t in texts)


def test_spend_cost_is_charged_per_unit_spent():
    episode = Episode(spend_cost=0.05)
    episode.turn(call("solve", 0, problem_id="P1", pool="cheap"), call("solve", 1, problem_id="P2", pool="strong"))
    step = episode.turn(call("submit", 2, answers={"P1": "7", "P2": "12"}))
    assert step.info[METRICS_KEY]["outcome/score"] == 1.0
    assert step.info[METRICS_KEY]["swarm/spent"] == 4.0
    assert abs(step.info[REWARD_COMPONENTS_KEY]["reward/spend"] + 0.2) < 1e-9


def test_an_unsubmitted_episode_scores_zero_at_the_turn_limit():
    episode = Episode(max_turns=1)
    step = episode.turn(call("solve", 0, problem_id="P1", pool="cheap"))
    assert step.done and step.truncated
    assert step.info[METRICS_KEY]["outcome/score"] == 0.0


def test_run_python_prints_and_its_runs_are_capped():
    episode = Episode(python_runs=1, sandbox_backend="local")
    system = episode.env.get_trajectories([episode.episode_id])[0].messages[0].content
    assert "`run_python`, 1 times" in system
    step = episode.turn(call("run_python", 0, code="print(6 * 7)"))
    assert tool_texts(step)[-1].strip() == "42"
    step = episode.turn(call("run_python", 1, code="print(1)"))
    assert "42" not in tool_texts(step)[-1] and tool_texts(step)[-1].strip() != "1"
    step = episode.turn(call("submit", 2, answers={"P1": "7"}))
    assert step.info[METRICS_KEY]["swarm/python_runs"] == 1.0


def test_no_python_tool_unless_runs_are_given():
    episode = Episode()
    names = {tool["function"]["name"] for tool in episode.env.get_tools_schema()}
    assert names == {"solve", "submit"}


def test_helper_terms_pay_parallel_and_finished_calls_and_critical_steps_count_turns():
    episode = Episode(parallel_weight=0.1, finish_weight=0.2)
    # Turn 1: two calls side by side. Turn 2: one call alone. Turn 3: submit.
    episode.turn(call("solve", 0, problem_id="P1", pool="cheap"), call("solve", 1, problem_id="P2", pool="cheap"))
    episode.turn(call("solve", 2, problem_id="P2", pool="strong"))
    step = episode.turn(call("submit", 3, answers={"P1": "7", "P2": "12"}))
    metrics = step.info[METRICS_KEY]
    assert metrics["swarm/parallel_share"] == 2 / 3
    assert metrics["swarm/finished_share"] == 1.0
    assert metrics["swarm/critical_steps"] == 5.0  # three turns, two of them with subagent calls
    components = step.info[REWARD_COMPONENTS_KEY]
    assert abs(components["reward/parallel"] - 0.1 * 2 / 3) < 1e-9
    assert abs(components["reward/finish"] - 0.2) < 1e-9


def test_writing_limit_is_stated_only_when_set():
    assert "32,768 tokens" in Episode(writing_limit=32768).env.system_prompt
    assert "tokens for the whole batch" not in Episode().env.system_prompt


def test_the_turn_limit_is_stated():
    assert "You have 3 turns" in Episode(max_turns=3).env.system_prompt
    assert "You have 8 turns" in Episode().env.system_prompt


class DownPool(ScriptedPool):
    """A pool whose provider fails every call."""

    async def solve(self, prompt: str) -> tuple[str, int]:
        raise openai.APIConnectionError(request=httpx.Request("POST", "http://provider"))


def test_a_call_the_provider_fails_is_refunded_and_counted():
    down = DownPool("down", 3)
    env = SwarmMathEnvironment(pools=[down], budget=5)
    ids, _ = asyncio.run(env.reset_async(["p"], [{"problems": json.dumps(PROBLEMS)}]))
    (step,) = asyncio.run(
        env.step_async(ids, [""], [{"tool_calls": [call("solve", 0, problem_id="P1", pool="down")]}])
    )
    assert tool_texts(step) == ["down failed on P1 at its provider (APIConnectionError); the call was refunded."]
    calls = [call("submit", 1, answers={"P1": "7"})]
    (step,) = asyncio.run(env.step_async(ids, [""], [{"tool_calls": calls}]))
    assert step.info[METRICS_KEY]["swarm/spent"] == 0.0
    assert step.info[METRICS_KEY]["swarm/failed_calls"] == 1.0
