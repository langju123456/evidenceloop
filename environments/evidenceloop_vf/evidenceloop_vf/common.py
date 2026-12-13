"""Where the task files are, and how one episode is rebuilt from its tool calls.

Both the tool server (a separate process) and the task's scoring import this module, so they read the same task
files and drive the same `EvidenceLoopEnv` (src/evidenceloop/rl/trl_env.py) the TRL trainer uses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evidenceloop.common import VERIFIER_VERSION_NEXT
from evidenceloop.rl import trl_env


def default_data_dir() -> str:
    import evidenceloop

    return str(Path(evidenceloop.__file__).resolve().parents[2] / "data" / "tasks" / "gen-0.2.1")


def task_files(data_dir: str | None, split: str) -> tuple[str, str]:
    root = Path(data_dir or default_data_dir())
    return str(root / f"{split}.public.jsonl"), str(root / f"{split}.private.jsonl")


_LOADED: dict[str, tuple[str, str, str]] = {}


def configure(data_dir: str | None, split: str, verifier: str = VERIFIER_VERSION_NEXT) -> None:
    """Load the split once per process; later calls with the same files are no-ops."""
    public, private = task_files(data_dir, split)
    if _LOADED.get("files") != (public, private, verifier):
        trl_env.configure(public, private, verifier=verifier, reward="shaped")
        _LOADED["files"] = (public, private, verifier)


def replay(task_id: str, calls: list[dict[str, Any]]) -> trl_env.EvidenceLoopEnv:
    """Rebuild the episode: reset the task, then make the recorded calls again (the environment is deterministic)."""
    env = trl_env.EvidenceLoopEnv()
    env.reset(task_id=task_id)
    for call in calls:
        env._call(call["tool"], **call["args"])
    return env
