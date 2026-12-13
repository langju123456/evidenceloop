"""An OOD training split for RL: test_ood's distribution, new seeds, nothing that duplicates an evaluation task.

test_ood (gen-0.2.1, frozen) is drawn from `sample_knobs(..., "test_ood")`: templates T5/T6, schema S3, uV data,
4-5 protocol versions, handle_expired. RL on those knobs needs training tasks from the same distribution that are
not test_ood tasks. This module draws them with the generator's own functions and the test_ood knob sampler, from
a seed range no split uses (SEED_BASE tops at 60_000 for named splits, synth starts at 100_000), under a split name
of its own, and drops every task whose dedup key (the generator's: required-version rows + rules + statistics)
equals the key of any task in the given evaluation files. The generator module is not modified, so every frozen
split still regenerates byte for byte.
"""

from __future__ import annotations

import json
import random
from typing import Any

from evidenceloop.common import GENERATOR_VERSION, content_hash
from evidenceloop.oracle.oracle import non_discriminative_paths, solve
from evidenceloop.tasks.generator import RejectedTask, _build_once, sample_knobs

SPLIT = "rl_ood_train"
SEED_BASE = 70_000


def _dedup_key(private: dict[str, Any]) -> str:
    return content_hash({"rows": private["dataset_rows"][private["required"]["dataset_version"]],
                         "rules": private["protocol_rules"], "stats": private["required"]["statistics"]})


def generate_one(index: int, max_attempts: int = 20) -> tuple[dict, dict]:
    """generator.generate_task with the test_ood knob sampler, this split's name and seed range."""
    seed = SEED_BASE + index
    knobs = sample_knobs(random.Random(f"knobs:{seed}"), "test_ood")
    reasons = []
    for attempt in range(max_attempts):
        rng = random.Random(f"task:{seed}:{attempt}")
        public, private = _build_once(rng, SPLIT, seed, knobs)
        solution = solve(private)
        if solution["reference"] is None:
            reasons.append(f"attempt {attempt}: all rows excluded")
            continue
        weak = non_discriminative_paths(solution)
        if weak:
            reasons.append(f"attempt {attempt}: non-discriminative {','.join(weak)}")
            continue
        private["reference"] = {k: str(v) for k, v in solution["reference"].items()}
        private["error_paths"] = {pid: {k: str(v) for k, v in vals.items()} for pid, vals in solution["error_paths"].items()}
        private["dedup_key"] = _dedup_key(private)
        return public, private
    raise RejectedTask(reasons)


def build(count: int, exclude_private_files: list[str]) -> dict[str, Any]:
    """`count` tasks, none sharing a dedup key with the excluded files or with each other."""
    excluded: set[str] = set()
    sources = {}
    for path in exclude_private_files:
        with open(path, encoding="utf-8") as fh:
            keys = [json.loads(line).get("dedup_key") for line in fh if line.strip()]
        keys = [k for k in keys if k]
        sources[path] = len(keys)
        excluded.update(keys)
    publics, privates, rejects, dropped = [], [], [], []
    seen: set[str] = set()
    index = 0
    while len(publics) < count:
        try:
            public, private = generate_one(index)
        except RejectedTask as err:
            rejects.append({"index": index, "reasons": err.reasons})
            index += 1
            continue
        key = private["dedup_key"]
        if key in excluded or key in seen:
            dropped.append({"index": index, "task_id": public["task_id"], "dedup_key": key,
                            "reason": "evaluation task" if key in excluded else "duplicate"})
        else:
            seen.add(key)
            publics.append(public)
            privates.append(private)
        index += 1
    manifest = {"split": SPLIT, "generator_version": GENERATOR_VERSION, "knob_sampler": "test_ood",
                "seed_range": [SEED_BASE, SEED_BASE + index - 1], "count": len(publics), "rejected": len(rejects),
                "dropped_by_dedup": dropped, "excluded_keys": len(excluded), "excluded_files": sources,
                "buckets": _count([p["bucket"].split("|")[1] for p in publics])}
    return {"public": publics, "private": privates, "rejects": rejects, "manifest": manifest}


def _count(items: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        out[item] = out.get(item, 0) + 1
    return dict(sorted(out.items()))
