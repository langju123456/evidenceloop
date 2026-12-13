"""EvidenceLoop as a training environment for TRL's `GRPOTrainer(environment_factory=...)` (TRL 1.20 contract).

One class serves three uses, so SFT, GRPO and evaluation see one conversation format:
  - GRPO: TRL builds one instance per generation with no arguments, calls `reset(**row)` with the dataset row,
    exposes every public method as a tool, and calls `get_reward()` after the episode;
  - SFT data: `expert_episode` drives the scripted reference policy through the same class;
  - evaluation: `_trace()` turns the episode into the trace the verifier and `el eval` already read.

Contract details (https://huggingface.co/docs/trl/main/en/openenv, "Environment class requirements"):
  - `__init__` takes no argument. The task files are configured once per process with `configure(...)`, or with
    the environment variables EL_RL_TASKS and EL_RL_PRIVATE (needed when TRL builds environments in another process).
  - `reset(task_id=..., **_)` receives every dataset column. The opening messages are in the dataset's `prompt`
    column, so it returns None.
  - eight tools, one public method each, with type hints and a docstring with Args. The method passes the arguments
    to the same `Environment.call` the evaluation loop uses; a tool error comes back as the environment's own error
    observation (a JSON string), as in evaluation. An argument the method does not know is refused by Python before
    the environment sees it; TRL catches that and sends the error text back to the model (TRL's behaviour).
  - the reward comes only from the verifier and the environment's records (rl/shaping.py), never from model text.
  - reward modes (rl/rewards.py): terminal (alias binary), process (alias shaped), strict_timed. TRL calls one
    method per tool call and does not say which calls one generation made, and `_call` numbers every call as its
    own turn. So strict_timed works only when the driver marks generations with `_begin_generation()` (as
    `expert_episode` does, one call per generation); otherwise `get_reward` raises rewards.TimingUnknown instead of
    scoring a same-generation save-and-compute as if the save had seen the result.

TRL renders the tool list from the methods' signatures by default. To keep the tool text token-identical to the
evaluation and SFT prompts, render `TOOL_SCHEMAS` instead (the environment's own schemas; scripts/rl/el_grpo.py does
this). `scripts/rl/selfcheck.py` checks the token sequences.

No TRL import here: the module runs and is tested on a CPU-only machine.
"""

from __future__ import annotations

import json
import os
from typing import Any, ClassVar

from evidenceloop.common import ENV_VERSION, VERIFIER_VERSION_NEXT
from evidenceloop.env.tools import TOOL_SPECS, Environment, observation_text, tool_schemas
from evidenceloop.harness.parser import parse_assistant_output
from evidenceloop.harness.scripted import next_action
from evidenceloop.rl import rewards

_TASKS: dict[str, dict[str, Any]] = {}
_PRIVATE: dict[str, dict[str, Any]] = {}
_SETTINGS: dict[str, Any] = {"verifier": VERIFIER_VERSION_NEXT, "reward": "process", "attempt_seed": 0}
REWARDS = ("shaped", "binary") + rewards.MODES  # the two old names stay accepted (aliases of process and terminal)


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def configure(public: str | list[str], private: str | list[str], verifier: str = VERIFIER_VERSION_NEXT,
              reward: str = "process") -> None:
    """Load the task files every environment instance of this process reads from."""
    if reward not in REWARDS:
        raise ValueError(f"reward must be one of {REWARDS}")
    reward = rewards.canonical(reward)
    publics = [public] if isinstance(public, str) else public
    privates = [private] if isinstance(private, str) else private
    _TASKS.clear()
    _PRIVATE.clear()
    for path in publics:
        _TASKS.update({t["task_id"]: t for t in _read_jsonl(path)})
    for path in privates:
        _PRIVATE.update({p["task_id"]: p for p in _read_jsonl(path)})
    missing = [tid for tid in _TASKS if tid not in _PRIVATE]
    if missing:
        raise ValueError(f"{len(missing)} tasks have no private record, e.g. {missing[0]}")
    _SETTINGS.update(verifier=verifier, reward=reward)


def _ensure_configured() -> None:
    if _TASKS:
        return
    public, private = os.environ.get("EL_RL_TASKS"), os.environ.get("EL_RL_PRIVATE")
    if not public or not private:
        raise RuntimeError("call evidenceloop.rl.trl_env.configure(...) or set EL_RL_TASKS and EL_RL_PRIVATE")
    configure(public.split(","), private.split(","), os.environ.get("EL_RL_VERIFIER", VERIFIER_VERSION_NEXT),
              os.environ.get("EL_RL_REWARD", "process"))


def prompt_messages(task: dict[str, Any]) -> list[dict[str, str]]:
    """The opening messages, exactly as the evaluation loop builds them (harness/loop.py)."""
    return [{"role": "system", "content": task["system_prompt"]}, {"role": "user", "content": task["prompt"]}]


def dataset_rows(task_ids: list[str] | None = None) -> list[dict[str, Any]]:
    """Rows for a `datasets.Dataset`: the prompt and the task id that `reset` receives."""
    _ensure_configured()
    ids = task_ids if task_ids is not None else list(_TASKS)
    return [{"prompt": prompt_messages(_TASKS[tid]), "task_id": tid} for tid in ids]


class EvidenceLoopEnv:
    """One EvidenceLoop task per `reset`. The public methods other than `reset` and `get_reward` are the tools."""

    TOOL_SCHEMAS: ClassVar[list[dict[str, Any]]] = tool_schemas()

    def __init__(self) -> None:
        _ensure_configured()
        self.task: dict[str, Any] | None = None
        self.env: Environment | None = None
        self.events: list[dict[str, Any]] = []
        self.messages: list[dict[str, Any]] = []
        self.init_snapshot: dict[str, Any] = {}
        self.reward: float | None = None
        self.result: dict[str, Any] | None = None
        self._generation: int | None = None  # set only by a driver that knows generation boundaries

    # ---- TRL's environment contract ----------------------------------------------------------------------------
    def reset(self, task_id: str | None = None, **_: Any) -> str | None:
        if task_id not in _TASKS:
            raise ValueError(f"unknown task_id {task_id!r}; the dataset must carry a task_id column")
        self.task = _TASKS[task_id]
        self.env = Environment(self.task, episode_seed=self.task["seed"] * 1000 + _SETTINGS["attempt_seed"])
        self.init_snapshot = self.env.snapshot()
        self.events, self.messages = [], prompt_messages(self.task)
        self.reward, self.result = None, None
        self._generation = None
        return None  # the opening messages are the dataset's prompt

    def get_reward(self) -> float:
        if self.reward is None:
            self.result = self._score()
            mode = _SETTINGS["reward"]
            if self.result[mode] is None:
                raise rewards.TimingUnknown("strict_timed needs each call's generation and this episode has none "
                                            f"({self.result['timing_grouping']}); use terminal or process, or mark "
                                            "generations with _begin_generation()")
            self.reward = self.result[mode]
        return self.reward

    def _begin_generation(self) -> int:
        """Mark that the calls from here on come from one new model generation (private: not exposed as a tool).
        Only a driver that really knows the boundaries may call it; TRL's GRPO loop does not."""
        self._generation = 1 if self._generation is None else self._generation + 1
        return self._generation

    # ---- the eight tools ----------------------------------------------------------------------------------------
    def list_versions(self, resource_id: str) -> str:
        return self._call("list_versions", resource_id=resource_id)

    def read_dataset(self, dataset_id: str, version: str) -> str:
        return self._call("read_dataset", dataset_id=dataset_id, version=version)

    def read_protocol(self, protocol_id: str, version: str) -> str:
        return self._call("read_protocol", protocol_id=protocol_id, version=version)

    def filter_rows(self, table_ref: str, column: str, op: str, value: Any = None) -> str:
        return self._call("filter_rows", table_ref=table_ref, column=column, op=op, value=value)

    def convert_units(self, table_ref: str, column: str, from_unit: str, to_unit: str) -> str:
        return self._call("convert_units", table_ref=table_ref, column=column, from_unit=from_unit, to_unit=to_unit)

    def compute_statistics(self, table_ref: str, column: str, statistics: list[str]) -> str:
        return self._call("compute_statistics", table_ref=table_ref, column=column, statistics=statistics)

    def save_draft(self, dataset_id: str, dataset_version: str, protocol_id: str, protocol_version: str, unit: str,
                   mean: float | None = None, max: float | None = None, min: float | None = None,  # noqa: A002
                   median: float | None = None, notes: str | None = None, draft_key: str | None = None) -> str:
        return self._call("save_draft", dataset_id=dataset_id, dataset_version=dataset_version, protocol_id=protocol_id,
                          protocol_version=protocol_version, unit=unit, mean=mean, max=max, min=min, median=median,
                          notes=notes, draft_key=draft_key)

    def publish_report(self, draft_id: str) -> str:
        return self._call("publish_report", draft_id=draft_id)

    # ---- one call -----------------------------------------------------------------------------------------------
    def _call(self, name: str, **kwargs: Any) -> str:
        if self.env is None:
            raise RuntimeError("reset() was not called")
        args = {k: v for k, v in kwargs.items() if v is not None}  # an omitted optional argument stays omitted
        obs = self.env.call(name, args)
        turn = len(self.events) + 1
        self.messages.append({"role": "assistant", "content": "",
                              "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]})
        self.messages.append({"role": "tool", "name": name, "content": observation_text(obs)})
        event = {"turn": turn, "kind": "tool_call", "tool": name, "args": args, "observation": obs,
                 "status": "error" if "error" in obs else "ok"}
        if self._generation is not None:
            event["generation"] = self._generation
        self.events.append(event)
        return observation_text(obs)

    # ---- scoring --------------------------------------------------------------------------------------------------
    def _trace(self, final_message: str | None = None, termination: str = "trl") -> dict[str, Any]:
        """The episode in the evaluation trace format (harness/loop.py). The verifier's checks read only events and
        the report store; `messages` is rebuilt from the tool calls (no free text) for the grounding diagnosis."""
        assert self.task is not None and self.env is not None
        return {"task_id": self.task["task_id"], "split": self.task.get("split"), "bucket": self.task.get("bucket"),
                "attempt_seed": _SETTINGS["attempt_seed"], "env_version": ENV_VERSION,
                "backend": {"backend": "trl"}, "inference_config_hash": None, "execution_mode": "trl",
                "messages": list(self.messages), "events": list(self.events), "raw_outputs": [],
                "final_message": final_message, "termination": termination, "turns": len(self.events),
                "init_snapshot": self.init_snapshot, "final_snapshot": self.env.snapshot()}

    def _score(self) -> dict[str, Any]:
        assert self.task is not None
        private = _PRIVATE[self.task["task_id"]]
        trace = self._trace()
        s = rewards.score(trace, private, _SETTINGS["verifier"])
        verdict, ret = s["verdict"], s["shaping"]
        return {"task_id": self.task["task_id"], "binary": s["terminal"], "shaped": s["process"],
                "terminal": s["terminal"], "process": s["process"], "strict_timed": s["strict_timed"],
                "strict_success": s["strict_success"], "timing_grouping": s["timing"]["grouping"],
                "timing_final_write": s["timing"]["final_write"], "timing_every_write": s["timing"]["every_write"],
                "verifier_version": verdict["verifier_version"], "checks": verdict["checks"],
                "failure": (verdict["failure"] or {}).get("primary"), "phi_end": ret["phi_end"],
                "milestones": ret["milestones"], "penalties": ret["penalties"], "calls": len(self.events)}


def _docstring(spec: dict[str, Any]) -> str:
    """A Google-style docstring from the environment's own tool spec, so the default TRL schema carries the same words."""
    lines = [spec["description"], "", "Args:"]
    for name, prop in spec["properties"].items():
        text = prop.get("description", name)
        if "enum" in prop:
            text += " (choices: " + json.dumps(prop["enum"]) + ")"
        lines.append(f"    {name}: {text}")
    return "\n".join(lines)


for _name, _spec in TOOL_SPECS.items():
    getattr(EvidenceLoopEnv, _name).__doc__ = _docstring(_spec)


# ---- the scripted reference policy through the same class ---------------------------------------------------------
def expert_episode(task_id: str, corruption: str | None = None, order: str = "filter_first",
                   max_turns: int = 12) -> dict[str, Any]:
    """Drive the scripted policy (harness/scripted.py) through `EvidenceLoopEnv`, one tool call per assistant turn,
    as TRL runs a model. Returns the conversation (prompt + turns), the reward and the score."""
    env = EvidenceLoopEnv()
    env.reset(task_id=task_id)
    assert env.task is not None
    turns: list[dict[str, Any]] = []
    final = None
    for _ in range(max_turns):
        text = next_action(prompt_messages(env.task) + turns, corruption, order)
        parsed = parse_assistant_output(text)
        if parsed.error:
            raise RuntimeError(f"scripted policy produced an unparsable turn: {parsed.error}")
        if not parsed.calls:
            final = parsed.content
            turns.append({"role": "assistant", "content": final})
            break
        call = parsed.calls[0]
        env._begin_generation()  # one call per assistant turn: each call is its own generation
        result = getattr(env, call["name"])(**call["arguments"])
        turns.append({"role": "assistant", "content": parsed.content or "",
                      "tool_calls": [{"type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}]})
        turns.append({"role": "tool", "name": call["name"], "content": result})
    reward = env.get_reward()
    return {"task_id": task_id, "prompt": prompt_messages(env.task), "turns": turns, "final_message": final,
            "reward": reward, "score": env.result, "trace": env._trace(final, "final_answer" if final else "budget_exhausted")}
