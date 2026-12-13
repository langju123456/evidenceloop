"""D19/D20 (drafts), stage 6: why CP's DPO broke the output format, and which fix to try.

calib_ood (D20 draft): a development split drawn exactly the way test_ood is drawn (generator.OOD_SPLITS), from
its own seed range (70_000+). Stage 5 had no development split that was not at the ceiling (validation and
calib_hard are at or near 100% for C), so fixes would otherwise be picked on test_ood, which is a test split.
ood_problems() checks size, generator, templates and that the reference solver solves every task in both orders;
stage5.key_overlaps() checks that no task content is shared with the six frozen splits or with any task already
trained on. The record goes to configs/frozen_calib_ood.json; configs/frozen.json and frozen_hard.json are not
touched.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from evidenceloop.common import ENV_VERSION, GENERATOR_VERSION, VERIFIER_VERSION
from evidenceloop.harness.loop import DEFAULT_MAX_TURNS, run_episodes
from evidenceloop.harness.scripted import ScriptedBackend
from evidenceloop.tasks.generator import OOD_TEMPLATES

from . import prefs

CALIB_OOD = "calib_ood"
CALIB_OOD_SIZE = 150  # as test_ood: the same sampling noise per arm, about 20 minutes of T4 per evaluation
PROFILE_KNOBS = ("family", "template", "schema", "rule_type", "units", "n_versions", "error", "distractors",
                 "number_format")


def ood_problems(publics: list[dict[str, Any]], privates: list[dict[str, Any]], size: int = CALIB_OOD_SIZE) -> list[str]:
    """What is wrong with calib_ood as generated; empty when it is the split the D20 draft defines."""
    problems = []
    if len(publics) != size or len(privates) != len(publics):
        problems.append(f"{CALIB_OOD} 有 {len(publics)} 道题，要求 {size} 道")
    if {p["generator_version"] for p in publics} != {GENERATOR_VERSION}:
        problems.append(f"{CALIB_OOD} 不是用当前生成器 {GENERATOR_VERSION} 生成的")
    if {p["split"] for p in publics} != {CALIB_OOD}:
        problems.append(f"{CALIB_OOD} 里有别的划分的题")
    templates = {p["knobs"]["template"] for p in publics}
    if not templates <= set(OOD_TEMPLATES):
        problems.append(f"{CALIB_OOD} 用了 OOD 以外的提示模板：{sorted(templates - set(OOD_TEMPLATES))}")
    by_id = {p["task_id"]: p for p in privates}
    for order in prefs.ORDERS:
        for trace in run_episodes(publics, ScriptedBackend(order=order), max_turns=DEFAULT_MAX_TURNS):
            status = prefs.gate(trace, by_id[trace["task_id"]])
            if status != "passed":
                problems.append(f"{CALIB_OOD} 的 {trace['task_id']} 参考解法（{order}）没有做对：{status}")
    return problems


def knob_profile(publics: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """How many tasks take each value of each knob, so calib_ood can be read against test_ood."""
    return {knob: {str(k): v for k, v in sorted(Counter(str(p["knobs"][knob]) for p in publics).items())}
            for knob in PROFILE_KNOBS}


def freeze_record(tasks_dir: str, split: dict[str, Any], checked: dict[str, int], test_ood_profile: dict[str, Any],
                  frozen_at: str) -> dict[str, Any]:
    return {
        "decision": "D20（草稿）",
        "frozen_at": frozen_at,
        "generator_version": GENERATOR_VERSION,
        "env_version": ENV_VERSION,
        "verifier_version": VERIFIER_VERSION,
        "tasks_dir": tasks_dir,
        "definition": {
            "sampling": "和 test_ood 同一个分支（generator.OOD_SPLITS）：模板 T5/T6，S3 表结构、uV 单位、4–5 个规则版本、"
                        "3–4 条干扰备注各占一半，40% 的题注入过期句柄，40–60 行。",
            "seeds": "70000 起，和其他划分的种子段不重叠",
        },
        "checks": {"no_duplicates_with_frozen_splits": True, "no_duplicates_with_training_tasks": True,
                   "templates_ood_only": True, "reference_solves_every_task_in_both_orders": True},
        "dedup_keys_checked_against": checked,
        "splits": {CALIB_OOD: split},
        "test_ood_profile_for_comparison": test_ood_profile,
        "use": "只用来挑 D20 的修复臂和定提前停止的步数；test_ood 只在臂定下之后考一次。",
        "reproducibility": "data/ 不进版本库；el stage6 freeze 重新生成后哈希应与这里一致。",
    }


# ---- D19 draft: the probe sets -------------------------------------------------------------------------------

PROBE_SIZES = {"pairs": 24, "sft": 12, "prompts": 20}
PROBE_MAX_NEW_TOKENS = 128  # a reply in the pairs averages about 62 supervised tokens (stage5-status, CP1)


def select_probe(pairs: list[dict[str, Any]], sft: list[dict[str, Any]], seed: int,
                 sizes: dict[str, int] | None = None) -> dict[str, Any]:
    """Fixed probe sets for one seed: `pairs` from that seed's preference file, `sft` demonstrations and `prompts`
    (histories to generate from) from C's SFT file, the last two disjoint. Deterministic in (inputs, seed)."""
    import random

    sizes = dict(PROBE_SIZES, **(sizes or {}))
    rng = random.Random(f"probe:{seed}")
    pair_idx = sorted(rng.sample(range(len(pairs)), sizes["pairs"]))
    sft_pool = rng.sample(range(len(sft)), sizes["sft"] + sizes["prompts"])
    sft_idx, prompt_idx = sorted(sft_pool[:sizes["sft"]]), sorted(sft_pool[sizes["sft"]:])
    return {
        "decision": "D19（草稿）",
        "seed": seed,
        "max_new_tokens": PROBE_MAX_NEW_TOKENS,
        "indices": {"pairs": pair_idx, "sft": sft_idx, "prompts": prompt_idx},
        "pairs": [pairs[i] for i in pair_idx],
        "sft": [sft[i] for i in sft_idx],
        "prompts": [{"prompt": sft[i]["prompt"], "tools": sft[i]["tools"]} for i in prompt_idx],
    }


# ---- D20 draft: the arm "C, then as many steps of SFT" ------------------------------------------------------

def chosen_as_sft(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The chosen side of every pair as an SFT sample, in the pairs' order: the fourth arm D16 named and did not
    run. Training on it from WC with 8 samples per step gives as many steps as CP, on the same prompts and the
    same good replies, without the push away from the rejected ones."""
    return [{"prompt": p["prompt"], "completion": p["chosen"], "tools": p["tools"]} for p in pairs]
