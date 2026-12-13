"""Check that a `vf-run` of the scripted policy matches the same policy run through EvidenceLoopEnv (the TRL class)
and graded by `evidenceloop.verify`: same tool calls, same ver-0.1.7 success, same shaped return, same ver-0.1.6
success, task by task.

    python compare_with_el.py <run_dir>/traces.jsonl [--corruption wrong_rows] [--out report.md]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from evidenceloop.common import VERIFIER_VERSION, VERIFIER_VERSION_NEXT
from evidenceloop.rl import trl_env
from evidenceloop.rl.shaping import episode_return
from evidenceloop.verify.verifier import evaluate

from evidenceloop_vf.common import configure


NUMBER_ARGS = {"mean", "max", "min", "median"}  # typed `number` in TOOL_SPECS


def as_schema_types(calls: list[dict]) -> list[dict]:
    """The scripted policy writes statistics as decimal strings; MCP (like TRL's parser) casts them to the schema's
    number type before the tool runs. Compare after the same cast."""
    out = []
    for c in calls:
        args = {k: (float(v) if k in NUMBER_ARGS and isinstance(v, str) else v) for k, v in c["args"].items()}
        out.append({"tool": c["tool"], "args": args})
    return out


def expected(task_id: str, corruption: str | None) -> dict:
    if corruption == "wrong_rows":
        from evidenceloop.harness import scripted
        from scripted_traces import wrong_exclusions

        subsets = wrong_exclusions(trl_env._PRIVATE[task_id])
        original = scripted._exclusions
        if subsets:
            scripted._exclusions = lambda text, s=subsets[0]: s
        try:
            ep = trl_env.expert_episode(task_id, None)
        finally:
            scripted._exclusions = original
    else:
        ep = trl_env.expert_episode(task_id, corruption)
    trace, private = ep["trace"], trl_env._PRIVATE[task_id]
    new = evaluate(trace, private, VERIFIER_VERSION_NEXT)
    return {"calls": [{"tool": e["tool"], "args": e["args"]} for e in trace["events"]],
            "success": float(new["task_success"]),
            "success_v016": float(evaluate(trace, private, VERIFIER_VERSION)["task_success"]),
            "shaped": episode_return(trace, private, new["task_success"])["return"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces")
    ap.add_argument("--corruption", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--split", default="test_ood")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    configure(args.data_dir, args.split)
    if args.corruption == "wrong_rows":
        import os
        import sys

        import evidenceloop

        sys.path.insert(0, os.path.join(os.path.dirname(evidenceloop.__file__), "..", "..", "scripts", "rl"))
    rows, diff = [], Counter()
    for line in open(args.traces, encoding="utf-8"):
        rec = json.loads(line)
        for t in rec["traces"]:
            tid = t["task"]["data"]["task_id"]
            got = t["info"]["evidenceloop"]
            exp = expected(tid, args.corruption)
            same = {"calls_exact": got["tool_calls"] == exp["calls"],
                    "calls": got["tool_calls"] == as_schema_types(exp["calls"]),
                    "success": t["rewards"]["success"]["score"] == exp["success"],
                    "shaped": abs(t["metrics"]["shaped_return"] - exp["shaped"]) < 1e-9,
                    "success_v016": t["metrics"]["success_v016"] == exp["success_v016"]}
            for k, v in same.items():
                diff[k] += not v
            rows.append({"task_id": tid, "vf_success": t["rewards"]["success"]["score"],
                         "vf_v016": t["metrics"]["success_v016"], "vf_shaped": t["metrics"]["shaped_return"],
                         "el_success": exp["success"], **{f"same_{k}": v for k, v in same.items()}})
    n = len(rows)
    lines = [f"# vf-run vs EvidenceLoopEnv + evidenceloop.verify ({args.split}, policy: {args.corruption or 'reference'})",
             "", f"- episodes: {n}",
             f"- vf-run success (ver-0.1.7): {sum(r['vf_success'] for r in rows):.0f}/{n}",
             f"- vf-run success (ver-0.1.6 metric): {sum(r['vf_v016'] for r in rows):.0f}/{n}",
             f"- mean shaped return: {sum(r['vf_shaped'] for r in rows) / max(n, 1):.4f}",
             f"- same tool calls, character for character: {n - diff['calls_exact']}/{n}",
             f"- same tool calls once statistics strings are cast to numbers (as MCP does): {n - diff['calls']}/{n}",
             f"- same ver-0.1.7 success: {n - diff['success']}/{n}",
             f"- same ver-0.1.6 success: {n - diff['success_v016']}/{n}",
             f"- same shaped return: {n - diff['shaped']}/{n}", ""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    raise SystemExit(0 if not any(v for k, v in diff.items() if k != "calls_exact") else 1)


if __name__ == "__main__":
    main()
