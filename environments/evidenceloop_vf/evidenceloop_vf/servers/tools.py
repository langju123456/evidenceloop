"""The eight EvidenceLoop tools as a verifiers MCP tool server, one server per rollout.

Each call runs on the same `EvidenceLoopEnv` the TRL trainer uses and is recorded in the rollout's shared state
(`EvidenceLoopState.calls`), which the task's scoring replays. A tool error is returned to the model as the
environment's own error observation, as in `el eval` and TRL.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

import verifiers.v1 as vf
from evidenceloop.common import VERIFIER_VERSION_NEXT
from evidenceloop.env.tools import TOOL_SPECS
from evidenceloop.rl.trl_env import _docstring

from evidenceloop_vf.common import configure, replay

# The one enum in TOOL_SPECS, so the MCP schema lists the same choices as TRL's.
FilterOp = Literal[tuple(TOOL_SPECS["filter_rows"]["properties"]["op"]["enum"])]  # type: ignore[valid-type]


class EvidenceLoopState(vf.State):
    task_id: str = ""
    calls: list[dict[str, Any]] = []
    """One entry per tool call: {"tool": name, "args": args as the environment received them}."""


class EvidenceLoopToolsetConfig(vf.ToolsetConfig):
    data_dir: str | None = None
    """Directory with `<split>.public.jsonl` and `<split>.private.jsonl`; default: the repo's data/tasks/gen-0.2.1."""
    split: str = "test_ood"
    verifier: str = VERIFIER_VERSION_NEXT


class EvidenceLoopToolset(vf.Toolset[EvidenceLoopToolsetConfig, EvidenceLoopState]):
    TOOL_PREFIX = None  # advertise the bare names, as in `el eval` and TRL

    async def setup(self) -> None:
        configure(self.config.data_dir, self.config.split, self.config.verifier)
        self._env = None
        self._lock = asyncio.Lock()

    def register(self, mcp) -> None:
        # One server serves one rollout. Calls are serialized so a turn with several tool calls cannot lose an update
        # (verifiers replaces the whole state on every call: last write wins).
        for fn in vf_tools(self):
            wrapped = self._with_state(fn)

            async def locked(*args, _wrapped=wrapped, **kwargs):
                async with self._lock:
                    return await _wrapped(*args, **kwargs)

            locked.__wrapped__ = fn  # the MCP schema comes from the tool's own signature
            locked.__name__ = fn.__name__
            locked.__doc__ = fn.__doc__
            mcp.add_tool(locked, name=fn.__name__, description=(fn.__doc__ or "").strip() or None)

    def _do(self, name: str, **kwargs: Any) -> str:
        state = self.state
        if not state.task_id:
            raise RuntimeError("the rollout state has no task_id; Task.setup must set it")
        env = self._env
        if env is None or env.task["task_id"] != state.task_id or len(env.events) != len(state.calls):
            env = self._env = replay(state.task_id, state.calls)
        before = len(env.events)
        text = env._call(name, **kwargs)
        state.calls = [*state.calls, {"tool": name, "args": env.events[before]["args"]}]
        return text

    @vf.tool
    async def list_versions(self, resource_id: str) -> str:
        return self._do("list_versions", resource_id=resource_id)

    @vf.tool
    async def read_dataset(self, dataset_id: str, version: str) -> str:
        return self._do("read_dataset", dataset_id=dataset_id, version=version)

    @vf.tool
    async def read_protocol(self, protocol_id: str, version: str) -> str:
        return self._do("read_protocol", protocol_id=protocol_id, version=version)

    @vf.tool
    async def filter_rows(self, table_ref: str, column: str, op: FilterOp, value: Any = None) -> str:
        return self._do("filter_rows", table_ref=table_ref, column=column, op=op, value=value)

    @vf.tool
    async def convert_units(self, table_ref: str, column: str, from_unit: str, to_unit: str) -> str:
        return self._do("convert_units", table_ref=table_ref, column=column, from_unit=from_unit, to_unit=to_unit)

    @vf.tool
    async def compute_statistics(self, table_ref: str, column: str, statistics: list[str]) -> str:
        return self._do("compute_statistics", table_ref=table_ref, column=column, statistics=statistics)

    @vf.tool
    async def save_draft(self, dataset_id: str, dataset_version: str, protocol_id: str, protocol_version: str,
                         unit: str, mean: float | None = None, max: float | None = None,  # noqa: A002
                         min: float | None = None, median: float | None = None,  # noqa: A002
                         notes: str | None = None, draft_key: str | None = None) -> str:
        return self._do("save_draft", dataset_id=dataset_id, dataset_version=dataset_version, protocol_id=protocol_id,
                        protocol_version=protocol_version, unit=unit, mean=mean, max=max, min=min, median=median,
                        notes=notes, draft_key=draft_key)

    @vf.tool
    async def publish_report(self, draft_id: str) -> str:
        return self._do("publish_report", draft_id=draft_id)


for _name, _spec in TOOL_SPECS.items():
    getattr(EvidenceLoopToolset, _name).__doc__ = _docstring(_spec)


def vf_tools(server: EvidenceLoopToolset):
    from verifiers.v1.utils.decorators import discover_decorated

    return discover_decorated(server, "tool")


if __name__ == "__main__":
    EvidenceLoopToolset.run()
