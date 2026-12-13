"""OOD training split (rl/ood_split.py) and the probe's dry run (scripts/rl/probe.py, scripted backend)."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import pytest

from evidenceloop.rl import ood_split
from evidenceloop.tasks.generator import generate_task

EVAL = sorted(glob.glob("data/tasks/gen-0.2.1/*.private.jsonl"))
pytestmark = pytest.mark.skipif(not EVAL, reason="generated tasks missing; run `el generate` first")


def test_dedup_key_is_the_generators():
    _, private = generate_task("test_ood", 0)
    assert ood_split._dedup_key(private) == private["dedup_key"]


def test_split_is_deterministic_and_disjoint():
    a = ood_split.build(40, EVAL)
    b = ood_split.build(40, EVAL)
    assert [p["task_id"] for p in a["public"]] == [p["task_id"] for p in b["public"]]
    eval_keys = {json.loads(line)["dedup_key"] for path in EVAL for line in open(path, encoding="utf-8")}
    keys = [p["dedup_key"] for p in a["private"]]
    assert len(set(keys)) == len(keys) and not set(keys) & eval_keys
    assert {p["split"] for p in a["public"]} == {"rl_ood_train"}
    # a key that is excluded gets dropped
    first = a["private"][0]
    path = "tmp_exclude.private.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"dedup_key": first["dedup_key"]}) + "\n")
    try:
        c = ood_split.build(40, EVAL + [path])
    finally:
        os.remove(path)
    assert first["dedup_key"] not in {p["dedup_key"] for p in c["private"]}
    assert len(c["manifest"]["dropped_by_dedup"]) == 1


def test_probe_dry_run(tmp_path):
    split = ood_split.build(12, EVAL)
    for kind in ("public", "private"):
        with open(tmp_path / f"t.{kind}.jsonl", "w", encoding="utf-8") as fh:
            for row in split[kind]:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    sys.path.insert(0, "scripts/rl")
    import probe

    args = argparse.Namespace(backend="scripted", noise=1.0, tasks=str(tmp_path / "t.public.jsonl"),
                              private=str(tmp_path / "t.private.jsonl"), n_tasks=12, temperature=1.0, max_turns=12,
                              out=str(tmp_path / "out"))
    s = probe.run(args)["all"]
    assert s["pass1_greedy"] == 1.0  # temperature 0: the reference, which passes ver-0.1.7 on every task
    assert s["pass1_sampled"] < 1.0  # noise 1.0: every sampled episode is one of the wrong behaviours
    assert 0.0 <= s["groups_identical_binary"] <= 1.0
    assert (tmp_path / "out" / "summary.md").exists()
