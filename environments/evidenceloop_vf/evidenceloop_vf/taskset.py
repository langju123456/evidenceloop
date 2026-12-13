"""EvidenceLoop as a verifiers v1 taskset (verifiers 0.5.1).

Same tasks: the generator's split files (`data/tasks/gen-0.2.1/<split>.{public,private}.jsonl`), the task's own
system prompt and prompt. Same tools: `servers/tools.py` runs the eight tools on `EvidenceLoopEnv`. Same grading:
the reward is `evaluate(trace, private, "ver-0.1.7")["task_success"]` on the episode rebuilt from the recorded
calls; the shaped return of docs/rl-reward.md and the ver-0.1.6 verdict are metrics. Like TRL, the grade reads only
the tool calls and the environment's records, never the model's final text.
"""

from __future__ import annotations

from typing import Any

import verifiers.v1 as vf
from evidenceloop.common import VERIFIER_VERSION, VERIFIER_VERSION_NEXT
from evidenceloop.rl import trl_env
from evidenceloop.rl.shaping import episode_return
from evidenceloop.verify.verifier import evaluate

from evidenceloop_vf.common import configure, replay
from evidenceloop_vf.servers.tools import EvidenceLoopState, EvidenceLoopToolset, EvidenceLoopToolsetConfig

MAX_TOOL_CALLS = 12  # the same budget as `el eval` and the TRL config


class EvidenceLoopTaskConfig(vf.TaskConfig):
    tools: EvidenceLoopToolsetConfig = EvidenceLoopToolsetConfig()


class EvidenceLoopTaskData(vf.TaskData):
    task_id: str
    split: str
    bucket: str | None = None


def _score(task_id: str, calls: list[dict[str, Any]], verifier: str) -> dict[str, Any]:
    env = replay(task_id, calls)
    trace = env._trace(final_message=None, termination="verifiers")
    private = trl_env._PRIVATE[task_id]
    verdict = evaluate(trace, private, verifier)
    old = evaluate(trace, private, VERIFIER_VERSION)
    ret = episode_return(trace, private, verdict["task_success"])
    return {"success": float(verdict["task_success"]), "success_v016": float(old["task_success"]),
            "shaped": ret["return"], "phi_end": ret["phi_end"], "calls": len(calls),
            "failure": (verdict["failure"] or {}).get("primary")}


class EvidenceLoopTask(vf.Task[EvidenceLoopTaskData, EvidenceLoopState, EvidenceLoopTaskConfig]):
    @classmethod
    def toolsets(cls, config: EvidenceLoopTaskConfig) -> list[vf.Toolset]:
        return [EvidenceLoopToolset(config.tools)]

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        trace.state.task_id = self.data.task_id
        trace.state.calls = []

    @vf.stop
    async def budget(self, trace: vf.Trace) -> bool:
        return len(trace.state.calls) >= MAX_TOOL_CALLS

    def _result(self, trace: vf.Trace) -> dict[str, Any]:
        cached = trace.info.get("evidenceloop")
        if cached is None or cached.get("calls") != len(trace.state.calls):
            tools = self.config.tools
            configure(tools.data_dir, tools.split, tools.verifier)
            cached = _score(self.data.task_id, list(trace.state.calls), tools.verifier)
            cached["tool_calls"] = list(trace.state.calls)
            trace.info["evidenceloop"] = cached
        return cached

    @vf.reward(weight=1.0)
    async def success(self, trace: vf.Trace) -> float:
        return self._result(trace)["success"]

    @vf.metric
    async def shaped_return(self, trace: vf.Trace) -> float:
        return self._result(trace)["shaped"]

    @vf.metric
    async def success_v016(self, trace: vf.Trace) -> float:
        return self._result(trace)["success_v016"]

    @vf.metric
    async def tool_calls(self, trace: vf.Trace) -> float:
        return float(self._result(trace)["calls"])

    async def validate(self, runtime: vf.Runtime) -> bool:
        """Gold check without a model: the scripted reference policy, driven through the same environment class,
        must pass the same grade (ver-0.1.7) that the `success` reward gives."""
        tools = self.config.tools
        configure(tools.data_dir, tools.split, tools.verifier)
        episode = trl_env.expert_episode(self.data.task_id)
        calls = [{"tool": e["tool"], "args": e["args"]} for e in episode["trace"]["events"]]
        return _score(self.data.task_id, calls, tools.verifier)["success"] == 1.0


class EvidenceLoopConfig(vf.TasksetConfig):
    task: EvidenceLoopTaskConfig = EvidenceLoopTaskConfig()
    limit: int | None = None
    """Load only the first N tasks of the split."""


class EvidenceLoopTaskset(vf.Taskset[EvidenceLoopTask, EvidenceLoopConfig]):
    def load(self) -> list[EvidenceLoopTask]:
        tools = self.config.task.tools
        configure(tools.data_dir, tools.split, tools.verifier)
        tasks = list(trl_env._TASKS.values())
        if self.config.limit is not None:
            tasks = tasks[: self.config.limit]
        return [
            EvidenceLoopTask(
                EvidenceLoopTaskData(
                    id=t["task_id"], task_id=t["task_id"], split=t.get("split", tools.split), bucket=t.get("bucket"),
                    system_prompt=t["system_prompt"], prompt=t["prompt"],
                ),
                self.config.task,
            )
            for t in tasks
        ]


__all__ = ["EvidenceLoopTaskset", "VERIFIER_VERSION_NEXT"]
