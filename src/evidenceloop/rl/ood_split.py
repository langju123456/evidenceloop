"""An OOD training split for RL: test_ood's distribution, its own seeds, no task content shared with any evaluation
or development split.

test_ood (gen-0.2.1, frozen) is drawn from `sample_knobs(..., "test_ood")`: templates T5/T6, schema S3, uV data,
4-5 protocol versions, handle_expired. RL on those knobs needs training tasks from the same distribution that are
not evaluation tasks. This module draws them with the generator's own functions and the test_ood knob sampler,
under a split name of its own, and drops every task whose content key (the generator's dedup key: required-version
rows + rules + statistics) equals the key of a task it must not share content with.

Two protocols, both reproducible byte for byte:

  v1 (default)      seeds from 80_000. The excluded content is regenerated in memory and checked against the
                    recorded hashes before it is used: the six frozen splits (configs/frozen.json,
                    configs/frozen_hard.json) and calib_ood, the D20 development split of the stage6-dpo-diagnosis
                    branch (seeds 70_000+, 150 tasks, drawn with the test_ood knob sampler). calib_ood is checked
                    whether or not its file exists on this machine, so the split no longer depends on which files
                    happen to sit in data/tasks. After generation the result is asserted to share no content key
                    and no (prompt, resources) pair with any of the seven.
  legacy-70000      the original protocol (rl-env up to 55a0103): seeds from 70_000, exclusion = the six frozen
                    splits. Kept only to reproduce the historical split (public c1f66916..., private 97366a03...)
                    and its overlap with calib_ood: calib_ood was later drawn from the same seeds with the same
                    knob sampler, so its 150 tasks are exactly the first 150 tasks of this split. Do not train on it.

Every seed range in use is listed by `seed_ranges()`; tests check that v1 overlaps none of them.
The generator module is not modified, so every frozen split still regenerates byte for byte.
"""

from __future__ import annotations

import functools
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable

from evidenceloop.common import GENERATOR_VERSION, content_hash
from evidenceloop.data.export import jsonl_sha256
from evidenceloop.oracle.oracle import non_discriminative_paths, solve
from evidenceloop.tasks.generator import SEED_BASE as GENERATOR_SEED_BASE
from evidenceloop.tasks.generator import RejectedTask, _build_once, generate_split, sample_knobs

SPLIT = "rl_ood_train"
PROTOCOLS = {
    "v1": {"seed_base": 80_000, "exclude_calib_ood": True},
    "legacy-70000": {"seed_base": 70_000, "exclude_calib_ood": False},
}
DEFAULT_PROTOCOL = "v1"
SEED_BASE = PROTOCOLS[DEFAULT_PROTOCOL]["seed_base"]
LEGACY_SEED_BASE = PROTOCOLS["legacy-70000"]["seed_base"]

REPO = Path(__file__).resolve().parents[3]
FROZEN_RECORDS = ("configs/frozen.json", "configs/frozen_hard.json")
RECORD = "configs/rl_ood_train.json"  # the hashes of both protocols' 300-task splits (probe_mac.sh reads it)
# calib_ood as recorded on stage6-dpo-diagnosis (adc4f66, configs/frozen_calib_ood.json): the test_ood knob sampler,
# split name "calib_ood", seeds 70_000 + index, the generator's own rejection loop. That branch's file need not exist.
CALIB_OOD = {"split": "calib_ood", "seed_base": 70_000, "count": 150,
             "public_sha256": "cebba6d34f07eb7b359ff5b2671eb1bc2a0cdc1ca63b5e9e0d7b78e36493aa9c",
             "private_sha256": "ba329113089397841e3441a2214ba3d35c6f6ff23ce1b4055fc032db921ab228"}


class SplitMismatch(RuntimeError):
    """A regenerated split does not hash to its record, so its content keys cannot be trusted for exclusion."""


def frozen_splits() -> dict[str, tuple[int, str, str]]:
    """The six frozen splits from their records: {split: (count, public sha256, private sha256)}."""
    out = {}
    for rel in FROZEN_RECORDS:
        with open(REPO / rel, encoding="utf-8") as fh:
            record = json.load(fh)
        if record["generator_version"] != GENERATOR_VERSION:
            raise SplitMismatch(f"{rel} is {record['generator_version']}, the generator is {GENERATOR_VERSION}")
        for split, info in record["splits"].items():
            out[split] = (info["n"], info["public_sha256"], info["private_sha256"])
    return out


def _dedup_key(private: dict[str, Any]) -> str:
    return content_hash({"rows": private["dataset_rows"][private["required"]["dataset_version"]],
                         "rules": private["protocol_rules"], "stats": private["required"]["statistics"]})


def _public_key(public: dict[str, Any]) -> str:
    """A second content key, on what the model sees: the prompt and the resources."""
    return content_hash({"prompt": public["prompt"], "resources": public.get("resources")})


def _draw(split: str, seed: int, knob_split: str, max_attempts: int = 20) -> tuple[dict, dict]:
    """generator.generate_task's body with an explicit seed and knob sampler (the generator module is untouched)."""
    knobs = sample_knobs(random.Random(f"knobs:{seed}"), knob_split)
    reasons = []
    for attempt in range(max_attempts):
        rng = random.Random(f"task:{seed}:{attempt}")
        public, private = _build_once(rng, split, seed, knobs)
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


def generate_one(index: int, max_attempts: int = 20, seed_base: int = SEED_BASE) -> tuple[dict, dict]:
    """generator.generate_task with the test_ood knob sampler, this split's name and the protocol's seed range."""
    return _draw(SPLIT, seed_base + index, "test_ood", max_attempts)


def generate_calib_ood() -> tuple[list[dict], list[dict], int]:
    """calib_ood regenerated in memory exactly as stage6-dpo-diagnosis draws it; (publics, privates, indices used)."""
    publics, privates, index = [], [], 0
    while len(publics) < CALIB_OOD["count"]:
        try:
            public, private = _draw(CALIB_OOD["split"], CALIB_OOD["seed_base"] + index, "test_ood")
        except RejectedTask:
            index += 1
            continue
        publics.append(public)
        privates.append(private)
        index += 1
    return publics, privates, index


@functools.lru_cache(maxsize=1)
def reference_splits() -> dict[str, dict[str, Any]]:
    """The seven splits the RL split must not share content with, regenerated and checked against their records.

    {split: {"dedup_keys": {key: task_id}, "public_keys": {key: task_id}, "public_sha256", "private_sha256",
    "seed_range": [first, last]}}. Raises SplitMismatch when a hash differs from its record."""
    out: dict[str, dict[str, Any]] = {}
    for split, (count, want_pub, want_priv) in frozen_splits().items():
        publics, privates, rejects = generate_split(split, count)
        used = count + len(rejects)
        out[split] = _summarise_split(publics, privates, want_pub, want_priv, split,
                                      [GENERATOR_SEED_BASE[split], GENERATOR_SEED_BASE[split] + used - 1])
    publics, privates, used = generate_calib_ood()
    out[CALIB_OOD["split"]] = _summarise_split(publics, privates, CALIB_OOD["public_sha256"], CALIB_OOD["private_sha256"],
                                               CALIB_OOD["split"], [CALIB_OOD["seed_base"], CALIB_OOD["seed_base"] + used - 1])
    return out


def _summarise_split(publics, privates, want_pub, want_priv, split, seed_range) -> dict[str, Any]:
    pub_sha, priv_sha = jsonl_sha256(publics), jsonl_sha256(privates)
    if (pub_sha, priv_sha) != (want_pub, want_priv):
        raise SplitMismatch(f"{split} regenerates to {pub_sha[:12]}/{priv_sha[:12]}, recorded {want_pub[:12]}/{want_priv[:12]}")
    return {"public_sha256": pub_sha, "private_sha256": priv_sha, "seed_range": seed_range,
            "dedup_keys": {q["dedup_key"]: p["task_id"] for p, q in zip(publics, privates)},
            "public_keys": {_public_key(p): p["task_id"] for p in publics}}


def _file_keys(paths: Iterable[str]) -> tuple[set[str], dict[str, dict[str, Any]]]:
    keys: set[str] = set()
    sources: dict[str, dict[str, Any]] = {}
    for path in paths:
        with open(path, "rb") as fh:
            raw = fh.read()
        found = [json.loads(line).get("dedup_key") for line in raw.decode("utf-8").splitlines() if line.strip()]
        found = [k for k in found if k]
        sources[path] = {"keys": len(found), "sha256": hashlib.sha256(raw).hexdigest()}
        keys.update(found)
    return keys, sources


def overlaps(publics: list[dict], privates: list[dict]) -> dict[str, dict[str, int]]:
    """Content shared with each reference split: by dedup key and by (prompt, resources)."""
    dedup = {q["dedup_key"] for q in privates}
    pub = {_public_key(p) for p in publics}
    return {split: {"dedup_key": len(dedup & ref["dedup_keys"].keys()), "prompt_resources": len(pub & ref["public_keys"].keys())}
            for split, ref in reference_splits().items()}


def build(count: int, exclude_private_files: Iterable[str] = (), protocol: str = DEFAULT_PROTOCOL) -> dict[str, Any]:
    """`count` tasks, none sharing a content key with the protocol's excluded splits, the extra files or each other.

    Under v1 the result is asserted to overlap none of the seven reference splits (AssertionError otherwise)."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {sorted(PROTOCOLS)}")
    spec = PROTOCOLS[protocol]
    refs = reference_splits()
    excluded_splits = [s for s in refs if s != CALIB_OOD["split"] or spec["exclude_calib_ood"]]
    excluded: set[str] = set()
    for split in excluded_splits:
        excluded.update(refs[split]["dedup_keys"])
    extra_keys, sources = _file_keys(exclude_private_files)
    excluded |= extra_keys
    publics, privates, rejects, dropped = [], [], [], []
    seen: set[str] = set()
    index = 0
    while len(publics) < count:
        try:
            public, private = generate_one(index, seed_base=spec["seed_base"])
        except RejectedTask as err:
            rejects.append({"index": index, "reasons": err.reasons})
            index += 1
            continue
        key = private["dedup_key"]
        if key in excluded or key in seen:
            dropped.append({"index": index, "task_id": public["task_id"], "dedup_key": key,
                            "reason": "excluded task" if key in excluded else "duplicate"})
        else:
            seen.add(key)
            publics.append(public)
            privates.append(private)
        index += 1
    shared = overlaps(publics, privates)
    if protocol == "v1":
        bad = {s: v for s, v in shared.items() if any(v.values())}
        assert not bad, f"rl_ood_train v1 shares content with {bad}"
    manifest = {"split": SPLIT, "protocol": protocol, "generator_version": GENERATOR_VERSION, "knob_sampler": "test_ood",
                "seed_range": [spec["seed_base"], spec["seed_base"] + index - 1], "count": len(publics),
                "rejected": len(rejects), "dropped_by_dedup": dropped,
                "excluded_splits": {s: {k: refs[s][k] for k in ("public_sha256", "private_sha256", "seed_range")}
                                    | {"keys": len(refs[s]["dedup_keys"])} for s in excluded_splits},
                "excluded_files": sources, "excluded_keys": len(excluded),
                "overlap_with_reference_splits": shared,
                "public_sha256": jsonl_sha256(publics), "private_sha256": jsonl_sha256(privates),
                "buckets": _count([p["bucket"].split("|")[1] for p in publics])}
    return {"public": publics, "private": privates, "rejects": rejects, "manifest": manifest}


def recorded_hashes(protocol: str = DEFAULT_PROTOCOL, count: int = 300) -> dict[str, str]:
    """The recorded hashes of a protocol's split (configs/rl_ood_train.json), for `count` tasks and no extra files."""
    with open(REPO / RECORD, encoding="utf-8") as fh:
        record = json.load(fh)
    entry = record["protocols"][protocol]
    if entry["count"] != count:
        raise KeyError(f"{RECORD} records {protocol} for {entry['count']} tasks, not {count}")
    return {"public": entry["public_sha256"], "private": entry["private_sha256"]}


def seed_ranges(manifest: dict[str, Any] | None = None) -> dict[str, list[int | None]]:
    """Every seed range in use: the seven reference splits as regenerated, synth (open-ended), and an RL split's
    range from its manifest. [first, last]; last None for an open range."""
    out: dict[str, list[int | None]] = {s: list(r["seed_range"]) for s, r in reference_splits().items()}
    out["synth"] = [GENERATOR_SEED_BASE["synth"], None]
    if manifest is not None:
        out[f"{SPLIT}:{manifest['protocol']}"] = list(manifest["seed_range"])
    return out


def ranges_overlap(a: list[int | None], b: list[int | None]) -> bool:
    a_hi = a[1] if a[1] is not None else float("inf")
    b_hi = b[1] if b[1] is not None else float("inf")
    return a[0] <= b_hi and b[0] <= a_hi


def _count(items: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        out[item] = out.get(item, 0) + 1
    return dict(sorted(out.items()))
