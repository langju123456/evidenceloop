"""Scripted trajectories for checking `el regrade` and the RL environment without a model.

Writes one traces.jsonl per behaviour under --out:
  reference/          the reference policy
  <corruption>/       each of the 19 scripted wrong behaviours (harness/scripted.py)
  wrong_rows/         the reference policy with a wrong exclusion set whose statistics still land inside the
                      tolerance (only tasks that have one; this is the hole ver-0.1.7 closes)

  python scripts/rl/scripted_traces.py --tasks data/tasks/gen-0.2.1/test_ood.public.jsonl \
      --private data/tasks/gen-0.2.1/test_ood.private.jsonl --out data/scripted/test_ood
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from decimal import Decimal

from evidenceloop.common import within_tolerance
from evidenceloop.data.export import write_jsonl
from evidenceloop.harness import scripted
from evidenceloop.harness.loop import run_episodes
from evidenceloop.harness.scripted import CORRUPTIONS, ScriptedBackend
from evidenceloop.oracle.oracle import _stats, _values

FLAGS = ("ok", "warn", "bad", "saturated", "missing", "recal")


def wrong_exclusions(private: dict) -> list[list[str]]:
    req = private["required"]
    rows = private["dataset_rows"][req["dataset_version"]]
    rule = set(private["protocol_rules"][req["protocol_version"]]["exclude_flags"])
    want = {r["sample_id"] for r in rows if r["quality_flag"] not in rule}
    ref = {k: Decimal(v) for k, v in private["reference"].items()}
    found = []
    for k in range(1, len(FLAGS) + 1):
        for subset in itertools.combinations(FLAGS, k):
            keep = {r["sample_id"] for r in rows if r["quality_flag"] not in subset}
            if keep == want or not keep:
                continue
            got = _stats(_values(rows, set(subset), "full"), req["statistics"])
            if all(within_tolerance(got[s], ref[s]) for s in ref):
                found.append(list(subset))
    return found


def _write(path: str, records: list) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_jsonl(path, records)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--private", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.tasks, encoding="utf-8") as fh:
        tasks = [json.loads(line) for line in fh if line.strip()]
    with open(args.private, encoding="utf-8") as fh:
        privates = {p["task_id"]: p for p in (json.loads(line) for line in fh if line.strip())}
    for mode in (None,) + tuple(CORRUPTIONS):
        traces = run_episodes(tasks, ScriptedBackend(corruption=mode))
        _write(os.path.join(args.out, mode or "reference", "traces.jsonl"), traces)
    original = scripted._exclusions
    wrong = []
    try:
        for task in tasks:
            subsets = wrong_exclusions(privates[task["task_id"]])
            if subsets:  # the first one per task, so every task counts once
                scripted._exclusions = lambda text, s=subsets[0]: s
                wrong += run_episodes([task], ScriptedBackend())
    finally:
        scripted._exclusions = original
    _write(os.path.join(args.out, "wrong_rows", "traces.jsonl"), wrong)
    print(f"{len(tasks)} tasks, {len(CORRUPTIONS) + 1} behaviours, wrong_rows on {len(wrong)} tasks → {args.out}")


if __name__ == "__main__":
    main()
