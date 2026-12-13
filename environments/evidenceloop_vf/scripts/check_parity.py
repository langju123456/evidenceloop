"""Model-free parity checks between the verifiers tool server and the TRL environment class (no network, no GPU):

1. the same eight tool names, the same descriptions (docstrings), the same parameters and required parameters;
2. a rollout with no tool calls scores 0 (success and shaped return), as in TRL;
3. on every task of the split, the reference policy's calls replayed through the verifiers scoring give the same
   success and shaped return as `EvidenceLoopEnv.get_reward()`.

    python check_parity.py [--split test_ood]
"""

from __future__ import annotations

import argparse
import inspect

from evidenceloop.env.tools import TOOL_SPECS
from evidenceloop.rl import trl_env

from evidenceloop_vf.common import configure
from evidenceloop_vf.servers.tools import EvidenceLoopToolset
from evidenceloop_vf.taskset import _score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_ood")
    args = ap.parse_args()
    configure(None, args.split)
    problems = []
    for name, spec in TOOL_SPECS.items():
        fn = getattr(EvidenceLoopToolset, name, None)
        if fn is None:
            problems.append(f"{name}: missing")
            continue
        if fn.__doc__ != getattr(trl_env.EvidenceLoopEnv, name).__doc__:
            problems.append(f"{name}: description differs from the TRL class")
        params = inspect.signature(fn).parameters
        names = [p for p in params if p != "self"]
        required = [p for p in names if params[p].default is inspect.Parameter.empty]
        if set(names) != set(spec["properties"]) or set(required) != set(spec.get("required", [])):
            problems.append(f"{name}: parameters {names} / required {required} differ from TOOL_SPECS")
    tasks = list(trl_env._TASKS)
    noop = [tid for tid in tasks if (s := _score(tid, [], "ver-0.1.7"))["success"] or s["shaped"]]
    if noop:
        problems.append(f"{len(noop)} tasks score above 0 with no tool calls")
    differ = 0
    for tid in tasks:
        ep = trl_env.expert_episode(tid)
        calls = [{"tool": e["tool"], "args": e["args"]} for e in ep["trace"]["events"]]
        mine = _score(tid, calls, "ver-0.1.7")
        if mine["success"] != ep["score"]["binary"] or abs(mine["shaped"] - ep["score"]["shaped"]) > 1e-12:
            differ += 1
    if differ:
        problems.append(f"{differ} tasks: verifiers scoring differs from EvidenceLoopEnv")
    print(f"tools: {len(TOOL_SPECS)}; tasks: {len(tasks)}; no-call episodes scoring 0: {len(tasks) - len(noop)}/{len(tasks)}; "
          f"reference scored the same as EvidenceLoopEnv: {len(tasks) - differ}/{len(tasks)}")
    for p in problems:
        print("PROBLEM:", p)
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
