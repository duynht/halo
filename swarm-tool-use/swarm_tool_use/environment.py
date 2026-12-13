"""An orchestrator that solves a batch of competition maths problems with a swarm of subagents from several providers.
It sends a problem to a fresh subagent of a pool it names with ``solve``, as many at once as it likes within one turn,
while its budget lasts, and hands in one answer per problem with ``submit``. Each pool is a fixed model behind an
OpenAI-compatible API, with a price per call in budget units, so only the orchestrator trains, as in Kimi K2.5's
Parallel-Agent RL. The score is the share of problems answered correctly. Two helper terms from that paper can be added
to it: one for calls that run beside others in the same turn, so the orchestrator does not fall back to working alone,
and one for calls that finish with an answer, so it cannot earn the first by starting calls that do nothing."""

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

import openai

from halo.env import env_str
from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.factory import build_sandbox, warn_if_unisolated
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolArgumentError, ToolParameter
from halo.inference.openai_client import build_openai_client, chat_completion
from halo.rewards.graders.matching import extract_last_boxed, is_correct_answer

# Private: ``_``-prefixed info is dropped with the grading payload once the episode is settled.
STATE_KEY = "_swarm"
METRICS_KEY = "swarm_metrics"

SYSTEM_PROMPT = (
    "You lead a swarm of subagents that solve competition maths problems. `solve` sends one problem to a fresh "
    "subagent from the pool you name, which works on it alone and returns its final answer and how many tokens it "
    "wrote. Calls in the same turn run at the same time, and you may send one problem to several subagents, "
    "optionally each with a different approach to try. Each call costs its pool's price, and you have {budget:g} "
    "units for the whole batch.\n\nPools:\n{pools}\n\nWhen you are done, call `submit` once with an object that maps "
    'each problem id to your answer, such as `{{"P1": "42", "P2": "7"}}`. Every answer is an integer. A problem you '
    "leave out counts as wrong."
)
TURNS_PROMPT = (
    " You have {turns} turns: each of your replies is one, and one reply can make many calls. Submit by your last "
    "turn, or the batch scores 0."
)
WRITING_PROMPT = (
    " Your own writing, your thinking included, is limited to about {tokens:,} tokens for the whole batch, so leave "
    "the solving to the subagents and submit before you run out."
)
PYTHON_PROMPT = (
    " You can also run Python with `run_python`, {runs} times for the batch, to check an answer by computation; it "
    "shows what the program prints."
)
# The most characters of a program's output the orchestrator sees.
PYTHON_OUTPUT_CHARS = 2000
SUBAGENT_PROMPT = "Solve this problem. Give your final answer, an integer, in \\boxed{{}}.\n\n{problem}{approach}"


class SubagentPool:
    """A fixed model behind an OpenAI-compatible endpoint, and its price per call. ``api_key_env`` names the variable
    that holds the key, so a key never enters a config file. ``extra_body`` goes into every request as it is, for the
    fields that switch a model's thinking on, which differ between servers: ``{"reasoning": {"effort": "medium"}}`` on
    OpenRouter, ``{"chat_template_kwargs": {"enable_thinking": true}}`` on vLLM."""

    def __init__(
        self,
        name: str,
        base_url: str,
        model: str,
        cost: float = 1.0,
        about: str = "",
        api_key_env: str = "OPENAI_API_KEY",
        max_tokens: int = 8192,
        temperature: float | None = 1.0,
        extra_body: dict[str, Any] | None = None,
        timeout: float = 600.0,
    ):
        if cost <= 0:
            raise ValueError(f"subagent pool {name!r}: cost must be positive")
        self.name, self.cost, self.about = name, float(cost), about or model
        self._client = build_openai_client(base_url, api_key_override=env_str(api_key_env) or "EMPTY")
        self.request: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "timeout": timeout}
        if temperature is not None:
            self.request["temperature"] = temperature
        if extra_body:
            self.request["extra_body"] = extra_body

    async def solve(self, prompt: str) -> tuple[str, int]:
        """The subagent's visible answer text and the tokens it wrote, reasoning included."""
        completion = await chat_completion(
            self._client, messages=[{"role": "user", "content": prompt}], **self.request
        )
        usage = getattr(completion, "usage", None)
        return completion.choices[0].message.content or "", int(getattr(usage, "completion_tokens", 0) or 0)


@dataclass
class Attempt:
    problem_id: str
    pool: str
    turn: int
    answer: str | None
    tokens: int
    correct: bool


@dataclass
class SwarmState:
    problems: dict[str, dict[str, Any]]
    attempts: list[Attempt] = field(default_factory=list)
    spent: float = 0.0
    python_runs: int = 0
    failed_calls: int = 0
    submitted: dict[str, str] | None = None
    turn: int = 0


class SwarmMathEnvironment(AsyncNativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 8
    # Halo pays each successful call by default; here only the answers count, and spend_cost prices the calls.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    SHAPING_COMPONENTS = ("spend", "parallel", "finish")

    def __init__(
        self,
        subagents: list[dict[str, Any]] | None = None,
        budget: float = 12.0,
        spend_cost: float = 0.0,
        parallel_weight: float = 0.0,
        finish_weight: float = 0.0,
        writing_limit: int | None = None,
        python_runs: int = 0,
        python_timeout: float = 30.0,
        sandbox_backend: str | None = None,
        sandbox_options: dict[str, Any] | None = None,
        pools: list | None = None,
        sandbox: SandboxExecutor | None = None,
        **kwargs,
    ):
        """``subagents`` lists the pools, each with the arguments of :class:`SubagentPool`. ``budget`` is what an
        episode may spend, in the units of the pools' prices, and ``spend_cost`` is charged per unit spent, against a
        score of 1 for a batch all correct. ``parallel_weight`` pays for the share of ``solve`` calls made in a turn
        with at least one other, and ``finish_weight`` for the share that returned a final answer. ``writing_limit``,
        when set, tells the orchestrator how many tokens it may write in an episode: the config's
        ``rollout_max_episode_tokens``, which it would otherwise meet unwarned. ``python_runs`` above 0 adds the ``run_python`` tool with that many runs
        an episode, each in a fresh session of Halo's sandbox ``sandbox_backend`` (local, bubblewrap, modal or
        baseten). ``pools`` and ``sandbox`` replace the pools and the sandbox in tests."""
        if pools is None:
            pools = [SubagentPool(**spec) for spec in subagents or []]
        if not pools:
            raise ValueError("the environment needs at least one subagent pool in subagents")
        if len({p.name for p in pools}) != len(pools):
            raise ValueError("subagent pool names must be unique")
        if budget < min(p.cost for p in pools):
            raise ValueError("budget must cover one call of the cheapest pool")
        if min(spend_cost, parallel_weight, finish_weight) < 0:
            raise ValueError("spend_cost, parallel_weight and finish_weight must not be negative")
        self.pools = {p.name: p for p in pools}
        self.budget = float(budget)
        self.spend_cost = spend_cost
        self.parallel_weight = parallel_weight
        self.finish_weight = finish_weight
        self.python_runs = python_runs
        self.python_timeout = python_timeout
        self.sandbox = None
        if python_runs > 0:
            self.sandbox = sandbox or build_sandbox(backend=sandbox_backend, **(sandbox_options or {}))
            warn_if_unisolated(self.sandbox, "swarm_math run_python")
            kwargs.setdefault("tool_budgets", {"run_python": python_runs})
        kwargs.setdefault("max_tool_calls_per_turn", 16)
        listing = "\n".join(f"- {p.name}: {p.about}; {p.cost:g} units a call" for p in pools)
        prompt = SYSTEM_PROMPT.format(budget=self.budget, pools=listing)
        prompt += TURNS_PROMPT.format(turns=kwargs.get("max_turns") or self.DEFAULT_MAX_TURNS)
        if writing_limit:
            prompt += WRITING_PROMPT.format(tokens=writing_limit)
        if python_runs > 0:
            prompt += PYTHON_PROMPT.format(runs=python_runs)
        super().__init__(tool_registry=self._build_tools(), system_prompt=prompt, **kwargs)

    # ---- episode lifecycle -------------------------------------------------------------------------------------

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        problems = json.loads((context or {})["problems"])
        state = SwarmState(problems={p["id"]: p for p in problems})
        lines = [f"A batch of {len(problems)} problems. Your budget is {self.budget:g} units.", ""]
        lines.extend(f"{p['id']}: {p['problem']}\n" for p in problems)
        trajectory = super()._reset_single("\n".join(lines).rstrip(), context)
        trajectory.info[STATE_KEY] = state
        return trajectory

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        state: SwarmState = trajectory.info[STATE_KEY]
        outcome = await super()._step_single_async(trajectory, action, context)
        state.turn += 1
        if state.submitted is not None and not outcome.done:
            trajectory.info[COMPLETED_KEY] = True
            return outcome._replace(done=True)
        return outcome

    # ---- tools ---------------------------------------------------------------------------------------------------

    def _build_tools(self) -> NativeToolRegistry:
        registry = NativeToolRegistry()
        registry.register(
            NativeTool(
                name="solve",
                description="Send one problem to a fresh subagent of a pool; returns its final answer and its length.",
                parameters=[
                    ToolParameter("problem_id", "string", "The problem's id, for example P1"),
                    ToolParameter("pool", "string", "The name of the subagent pool"),
                    ToolParameter("approach", "string", "An approach for the subagent to try", required=False),
                ],
                async_handler=self._solve,
            )
        )
        if self.python_runs > 0:
            registry.register(
                NativeTool(
                    name="run_python",
                    description="Run a Python program in a sandbox; returns what it prints.",
                    parameters=[ToolParameter("code", "string", "The program")],
                    async_handler=self._run_python,
                )
            )
        registry.register(
            NativeTool(
                name="submit",
                description="Hand in one answer per problem and end the batch.",
                parameters=[ToolParameter("answers", "object", "Maps each problem id to your integer answer")],
                async_handler=self._submit,
            )
        )
        return registry

    def _state(self) -> SwarmState:
        return self.active_trajectory().info[STATE_KEY]

    async def _solve(self, problem_id: str, pool: str, approach: str | None = None) -> str:
        state = self._state()
        if state.submitted is not None:
            raise ToolArgumentError("solve: the batch is already submitted")
        problem = state.problems.get(str(problem_id).strip())
        if problem is None:
            raise ToolArgumentError(f"solve: no problem {problem_id!r}; the batch has {sorted(state.problems)}")
        subagents = self.pools.get(str(pool).strip())
        if subagents is None:
            raise ToolArgumentError(f"solve: no pool {pool!r}; the pools are {sorted(self.pools)}")
        left = self.budget - state.spent
        if subagents.cost > left + 1e-9:
            raise ToolArgumentError(f"solve: {subagents.name} costs {subagents.cost:g} and {left:g} units are left")
        # Charged before the call, so calls running at the same time cannot overspend together.
        state.spent += subagents.cost
        hint = f"\n\nTry this approach: {approach.strip()}" if approach and str(approach).strip() else ""
        try:
            text, tokens = await subagents.solve(SUBAGENT_PROMPT.format(problem=problem["problem"], approach=hint))
        except openai.APIError as error:
            # The provider failed after the client's own retries, such as a 529 when it is overloaded. The call is
            # refunded and the orchestrator told, so a provider outage does not cost it budget.
            state.spent -= subagents.cost
            state.failed_calls += 1
            reason = getattr(error, "status_code", None) or type(error).__name__
            return f"{subagents.name} failed on {problem['id']} at its provider ({reason}); the call was refunded."
        boxed = extract_last_boxed(text)
        answer = boxed.strip() if boxed else None
        correct = answer is not None and is_correct_answer(answer, problem["answer"])
        state.attempts.append(Attempt(problem["id"], subagents.name, state.turn, answer, tokens, correct))
        shown = answer if answer is not None else "no final answer"
        return (
            f"{subagents.name} on {problem['id']}: {shown} ({tokens:,} tokens). "
            f"{self.budget - state.spent:g} units left."
        )

    async def _run_python(self, code: str) -> str:
        state = self._state()
        state.python_runs += 1
        result = await asyncio.to_thread(self.sandbox.run, str(code), timeout=self.python_timeout)
        if result.error:
            return f"The sandbox failed: {result.error}"
        if result.timed_out:
            return f"The program ran past {self.python_timeout:g} seconds and was stopped."
        output = (result.stdout or "") + (f"\n[stderr]\n{result.stderr}" if result.stderr else "")
        if len(output) > PYTHON_OUTPUT_CHARS:
            output = output[:PYTHON_OUTPUT_CHARS] + f"\n[cut at {PYTHON_OUTPUT_CHARS} characters]"
        return output or f"The program printed nothing (exit code {result.returncode})."

    async def _submit(self, answers: dict[str, Any] | str) -> str:
        state = self._state()
        if state.submitted is not None:
            raise ToolArgumentError("submit: the batch is already submitted")
        if isinstance(answers, str):
            try:
                answers = json.loads(answers)
            except json.JSONDecodeError:
                answers = None
        if not isinstance(answers, dict):
            raise ToolArgumentError('submit: answers must map problem ids to answers, such as {"P1": "42"}')
        unknown = sorted(str(k) for k in answers if str(k).strip() not in state.problems)
        if unknown:
            raise ToolArgumentError(f"submit: no problem {unknown}; the batch has {sorted(state.problems)}")
        state.submitted = {str(k).strip(): str(v).strip() for k, v in answers.items()}
        return f"Recorded {len(state.submitted)} of {len(state.problems)} answers."

    # ---- grading -------------------------------------------------------------------------------------------------

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        state: SwarmState = trajectory.info[STATE_KEY]
        submitted = state.submitted or {}
        correct = sum(
            is_correct_answer(submitted[pid], p["answer"]) for pid, p in state.problems.items() if pid in submitted
        )
        score = correct / len(state.problems)
        metrics = self._metrics(state, score)
        trajectory.info[METRICS_KEY] = metrics
        shaping = {
            "spend": -self.spend_cost * state.spent,
            "parallel": self.parallel_weight * metrics["swarm/parallel_share"],
            "finish": self.finish_weight * metrics["swarm/finished_share"],
        }
        return EpisodeGrade(score, shaping)

    def _metrics(self, state: SwarmState, score: float) -> dict[str, float]:
        attempts, count = state.attempts, len(state.problems)
        per_turn: dict[int, int] = {}
        for a in attempts:
            per_turn[a.turn] = per_turn.get(a.turn, 0) + 1
        beside_others = sum(n for n in per_turn.values() if n > 1)
        metrics = {
            "outcome/score": score,
            "swarm/submitted": float(state.submitted is not None),
            "swarm/spent": state.spent,
            "swarm/calls": float(len(attempts)),
            "swarm/python_runs": float(state.python_runs),
            "swarm/failed_calls": float(state.failed_calls),
            "swarm/most_calls_in_one_turn": float(max(per_turn.values(), default=0)),
            "swarm/parallel_share": beside_others / len(attempts) if attempts else 0.0,
            "swarm/finished_share": sum(a.answer is not None for a in attempts) / len(attempts) if attempts else 0.0,
            # Kimi's Critical Steps: the steps that had to run one after another. Each orchestrator turn is one, and a
            # turn that called subagents adds one more, since its calls ran side by side.
            "swarm/critical_steps": float(state.turn + len(per_turn)),
            "swarm/problems_delegated_share": len({a.problem_id for a in attempts}) / count,
            # The best any choice among the subagents' answers could have scored.
            "swarm/some_subagent_right_share": len({a.problem_id for a in attempts if a.correct}) / count,
        }
        for name in self.pools:
            mine = [a for a in attempts if a.pool == name]
            metrics[f"pool/{name}/calls"] = float(len(mine))
            metrics[f"pool/{name}/accuracy"] = sum(a.correct for a in mine) / len(mine) if mine else 0.0
            metrics[f"pool/{name}/tokens"] = sum(a.tokens for a in mine) / len(mine) if mine else 0.0
        return metrics

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        return super().rollout_metrics(trajectory) | trajectory.info.get(METRICS_KEY, {})
