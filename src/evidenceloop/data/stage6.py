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
from ..train.probe import CLASSES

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


# ---- D20 draft: the candidate arms, how each is trained and checked, and the screening rule on calib_ood --------

# Every arm starts from WC_s (W25 with C_s merged in) and uses CP's pairs, so it differs from CP in one thing only.
# "kind" says which trainer; "overrides" what differs from D16's settings (D12's for the SFT arm). The early-stopping
# arm "stop<k>" is CP stopped after step k with the schedule of the full run: on seed 1 it is the adapter the CP
# replay keeps at step k, on seeds 2 and 3 a run with --stop-after k. On-policy rejected replies (plan B)
# need C's own rollouts and a new pair builder that is not written (D20 lists it for a decision).
ARMS = {
    "lr1e6": {"kind": "dpo", "overrides": {"lr": 1e-6}, "what": "学习率 1e-6（TRL DPOConfig 的默认值）"},
    "lr5e6": {"kind": "dpo", "overrides": {"lr": 5e-6}, "what": "学习率 5e-6"},
    "stop": {"kind": "dpo", "overrides": {}, "what": "CP 回放中途存下的 adapter（第 5、8、12 步）"},
    "nll": {"kind": "dpo", "overrides": {"sft_weight": 1.0}, "what": "DPO 加 chosen 的 NLL 项，权重 1"},
    "dpop": {"kind": "dpo", "overrides": {"dpop_lambda": 50.0}, "what": "DPO-Positive，λ = 50"},
    "sftc": {"kind": "sft", "overrides": {"grad_accum": 8}, "what": "C 之后只用 chosen 再做同样步数的 SFT"},
}
STOP_STEPS = (5, 8, 12)
SCHEMA_SLACK = 5  # tasks: a screened arm may lose at most this many more to schema_error than C on calib_ood

# sftc is not a candidate. It is the matched control every fix arm F is measured against (the target increment is
# F − sftc, three seeds paired), so it never takes part in picking the DPO winner, and without it no verdict is given.
CONTROL = "sftc"
DPO_ARMS = tuple(a for a, spec in ARMS.items() if spec["kind"] == "dpo")
SCREEN_ORDER = ("stop5", "stop8", "stop12", "lr1e6", "lr5e6", "nll", "dpop")  # D20: cheapest first, ties to the first


def parse_arm(name: str) -> tuple[str, int]:
    """"stop8" -> ("stop", 8); "sftc_stop8" -> ("sftc", 8); any other arm -> (arm, 0)."""
    if name.startswith("stop") and name[4:].isdigit() and int(name[4:]) in STOP_STEPS:
        return "stop", int(name[4:])
    if name.startswith(CONTROL + "_"):
        matched = name[len(CONTROL) + 1:]
        base, k = parse_arm(matched)
        if base not in ("stop", "lr1e6", "lr5e6"):
            raise ValueError(f"{name}：sftc 只按提前停止臂或学习率臂对齐，{matched} 和 sftc 的训练安排本来就一样")
        return CONTROL, k
    if name in ARMS and name != "stop":
        return name, 0
    raise ValueError(f"D20 没有列出臂 {name}")


def control_for(arm: str) -> str:
    """The SFT run matched to fix arm `arm`: the same chosen replies in the same order from the same start, the same
    number of steps per seed, the same full learning-rate curve and, for stop<k>, the same stop. nll and dpop keep
    D16's schedule, so their control is plain sftc (the one run in the screen); lr1e6 / lr5e6 / stop<k> get
    sftc_<arm>."""
    base, _ = parse_arm(arm)
    if base == CONTROL:
        raise ValueError("sftc 是对照，不是修复臂")
    return f"{CONTROL}_{arm}" if base in ("stop", "lr1e6", "lr5e6") else CONTROL


def expected_config(arm: str, seed: int) -> dict[str, Any]:
    from . import stage4, stage5

    name = arm
    arm, stop_after = parse_arm(arm)
    spec = ARMS[arm]
    if spec["kind"] == "sft":
        matched = {}
        if name != CONTROL:  # sftc_<dpo arm>: the DPO arm's learning rate and stop
            dpo = expected_config(name[len(CONTROL) + 1:], seed)
            matched = {"lr": dpo["lr"]}
        return dict(stage4.D12_TRAINING, seed=seed, **spec["overrides"], **matched, stop_after=stop_after)
    off = {"probe": None, "probe_steps": [], "save_steps": [], "sft_weight": 0.0, "dpop_lambda": 0.0, "stop_after": 0}
    return dict(stage5.D16_TRAINING, seed=seed, **{**off, **spec["overrides"], "stop_after": stop_after})


def training_problems(arm: str, log: dict[str, Any], data_sha256: str, base_fingerprint: str | None, seed: int,
                      adapter_fingerprint: str | None) -> list[str]:
    """Whether a finished run is this arm's run (used to skip it on a resume, and before it is evaluated)."""
    kind = ARMS[parse_arm(arm)[0]]["kind"]
    problems = []
    if (log.get("loss") == "dpo") != (kind == "dpo"):
        problems.append(f"不是 {kind} 的训练日志")
    if log.get("aborted"):
        problems.append(f"训练中途停下：{log['aborted']}")
    if not log.get("adapter_fingerprint") or log.get("adapter_fingerprint") != adapter_fingerprint:
        problems.append("adapter 和训练日志对不上")
    if log.get("data_sha256") != data_sha256:
        problems.append("训练数据不是这一份")
    if base_fingerprint and log.get("base_fingerprint") != base_fingerprint:
        problems.append("起点不是指定的那个模型")
    if log.get("skipped"):
        problems.append(f"有样本因为太长被跳过：{log['skipped']}")
    cfg = log.get("config", {})
    wrong = {k: cfg.get(k, 0 if k == "stop_after" else None) for k, v in expected_config(arm, seed).items()
             if cfg.get(k, 0 if k == "stop_after" else None) != v}  # logs from before stop_after existed: 0
    if wrong:
        problems.append(f"训练设置和 D20 写的 {arm} 不一样：{wrong}")
    return problems


def _summary(evals: list[dict[str, Any]]) -> dict[str, Any]:
    failures = [e for e in evals if not e["task_success"]]
    return {"n": len(evals), "task_ids": sorted(e["task_id"] for e in evals),
            "success": sum(e["task_success"] for e in evals),
            "schema_error": sum(1 for e in failures if e.get("failure") and e["failure"]["primary"] == "schema_error")}


def screen(rows: dict[str, list[dict[str, Any]]], baseline: str = "C", control: str = CONTROL) -> dict[str, Any]:
    """The D20 screening rule on calib_ood, one seed per row. A DPO row is eligible when it succeeds on at least as
    many tasks as the baseline and loses at most SCHEMA_SLACK more tasks to schema_error (its output format did not
    break). The pick is the eligible row with the most successes; a tie goes to the row listed first (the arms are
    listed cheapest first). No eligible row: no pick, and the three-seed run does not start.

    The control (sftc) is reported next to the candidates but is never eligible: it is the baseline the three-seed
    run measures the pick against. Without it there is no pick at all (`pick` is None, `control_missing` is True;
    the row the rule would have chosen is only named as `leader`), so nothing downstream can read a pick from it.
    Rows must be the same tasks (same task ids), else ValueError."""
    if baseline not in rows:
        raise ValueError(f"没有基线 {baseline} 的评测")
    table = {name: _summary(evals) for name, evals in rows.items()}
    ids = {tuple(s["task_ids"]) for s in table.values()}
    if len({s["n"] for s in table.values()}) != 1:
        raise ValueError(f"各行的题数不一样：{ {k: v['n'] for k, v in table.items()} }")
    if len(ids) != 1:
        raise ValueError("各行考的不是同一批题（题 ID 不一致）")
    base = table[baseline]
    candidates = [name for name in rows if name not in (baseline, control) and not name.startswith(control + "_")]
    eligible = [name for name in candidates if table[name]["success"] >= base["success"]
                and table[name]["schema_error"] <= base["schema_error"] + SCHEMA_SLACK]
    leader = max(eligible, key=lambda name: table[name]["success"], default=None)  # max keeps the first on ties
    control_missing = control not in rows
    for s in table.values():
        del s["task_ids"]
    return {"baseline": baseline, "control": control, "table": table, "candidates": candidates, "eligible": eligible,
            "pick": None if control_missing else leader, "leader": leader, "control_missing": control_missing}


def render_screen(result: dict[str, Any], title: str = "阶段六：calib_ood 上的筛选（D20 草稿）") -> str:
    base, control = result["baseline"], result["control"]
    lines = [f"# {title}", "", "| 行 | 成功数 | 主类别为 schema_error 的失败 | 能进三种子 |", "| --- | --- | --- | --- |"]
    for name, s in result["table"].items():
        if name == base:
            mark = "基线"
        elif name == control or name.startswith(control + "_"):
            mark = "对照（不参加筛选）"
        else:
            mark = "是" if name in result["eligible"] else "否"
        lines.append(f"| {name} | {s['success']}/{s['n']} | {s['schema_error']} | {mark} |")
    lines += ["", f"规则：成功数不少于 {base}，schema_error 不比 {base} 多 {SCHEMA_SLACK} 道以上；符合的 DPO 臂里取成功数最多的，"
              "一样多取先列出的（先列便宜的）。只有一个种子、150 道题，只用来挑臂，不下结论。",
              f"{control} 是三种子阶段的配对对照（目标增量 F − {control}），不参加筛选，也不能被挑中。", ""]
    if result["control_missing"]:
        lines.append(f"不挑臂：对照 {control} 没有 calib_ood 的评测，三种子阶段不能开始（先补跑 {control}，再重新筛选）。")
        if result["leader"]:
            lines.append(f"（只作描述）按规则成绩最好的 DPO 臂是 {result['leader']}，没有对照不算挑中。")
        else:
            lines.append("（只作描述）也没有一个 DPO 臂符合规则。")
        return "\n".join(lines) + "\n"
    lines.append(f"挑中：{result['pick']}" if result["pick"] else "没有一个 DPO 臂符合：不跑三种子，如实报告。")
    if result["pick"]:
        p, c = result["table"][result["pick"]], result["table"][control]
        lines.append(f"（只作描述）{result['pick']} − {control}：{p['success'] - c['success']:+d} 道，一个种子，不下结论。")
    return "\n".join(lines) + "\n"


# ---- D20: is the matched SFT control really matched? Read from the two training logs of one seed --------------------

def _execution_problems(name: str, log: dict[str, Any], expected_steps: int, size_key: str, sizes: list[int],
                        curve: list[float]) -> list[str]:
    """What the log says actually ran, held against what had to run: exactly `expected_steps` optimizer steps,
    numbered 1..n with no gap or repeat, each with the planned size and the planned learning rate, no update
    skipped by the fp16 scaler, no abort, and counters that agree with the step list. Any of these failing means the
    evaluated adapter is not the planned one, so no verdict."""
    problems = []
    steps = log.get("steps")
    if not isinstance(steps, list):
        return [f"{name} 日志没有逐步记录"]
    if log.get("aborted"):
        problems.append(f"{name} 训练中途停下了：{log.get('aborted')}")
    if [s.get("step") if isinstance(s, dict) else None for s in steps] != list(range(1, len(steps) + 1)):
        problems.append(f"{name} 逐步记录的步号不是 1 到 {len(steps)} 连续不重复")
    if log.get("optimizer_steps") != len(steps):
        problems.append(f"{name} 记的 optimizer_steps 是 {log.get('optimizer_steps')}，逐步记录有 {len(steps)} 步")
    if len(steps) != expected_steps:
        problems.append(f"{name} 实际训了 {len(steps)} 步，应训 {expected_steps} 步（截短、中止或多训都不行）")
    flagged = [i + 1 for i, s in enumerate(steps) if not isinstance(s, dict) or s.get("overflow_skipped") is not False]
    if flagged:
        problems.append(f"{name} 第 {', '.join(map(str, flagged[:5]))} 步的更新被跳过了（或没有记是否跳过）")
    if log.get("skipped_steps") != 0:
        problems.append(f"{name} 记的 skipped_steps 是 {log.get('skipped_steps')}，应为 0")
    ran = [s for s in steps if isinstance(s, dict)][:len(sizes)]
    if [s.get(size_key) for s in ran] != sizes[:len(ran)]:
        problems.append(f"{name} 每步的样本数和计划不一样（尾批应为 {sizes[-1]}）")
    if [s.get("lr") for s in ran] != curve[:len(ran)]:
        problems.append(f"{name} 的学习率和 {len(curve)} 步的完整安排不一样")
    return problems


def alignment(arm: str, seed: int, dpo_log: dict[str, Any], sft_log: dict[str, Any],
              record: dict[str, Any] | None) -> dict[str, Any]:
    """Whether the control run `sft_log` is matched to fix-arm run `dpo_log` on this seed, from the logs alone.

    Matched: the SFT examples are the chosen side of exactly the DPO pairs (count, and the seed's record in
    configs/stage6.json: both data hashes and the sample count; no record means not checked, so not matched);
    nothing skipped on either side; the same seed, epochs, grad_accum, warm-up and base learning rate; so the same
    plan of windows (train/sft.py's plan_windows: same order, same per-step sizes, same tail batch); the same planned
    number of steps and the same full learning-rate curve; the same start model.

    What actually ran is checked too, not only the plan (`_execution_problems`): a full arm ran every planned step
    on both sides; stop<k> ran exactly k on the SFT side and, on the DPO side, either exactly k (--stop-after k) or
    every planned step of a full run that saved the adapter at step k (the seed-1 CP1 replay); no skipped update,
    no abort, step numbers and counters consistent. Nothing is assumed about the seed's pair count: 407 / 51 steps
    on seed 1 is read, not written in. Returns {"problems": [...], "facts": {...}, "unaligned": [...]}; problems
    empty means matched."""
    from ..train.sft import lr_factor, steps_for

    _, k = parse_arm(arm)
    problems, facts = [], {}
    dcfg, scfg = dpo_log.get("config", {}), sft_log.get("config", {})
    n_dpo, n_sft = dpo_log.get("pairs"), sft_log.get("examples")
    facts["pairs"], facts["sft_examples"] = n_dpo, n_sft
    if n_dpo is None or n_sft is None or n_dpo != n_sft:
        problems.append(f"SFT 样本数 {n_sft} 和偏好对数 {n_dpo} 不一样")
    if dpo_log.get("skipped") or sft_log.get("skipped"):
        problems.append(f"有样本因为太长被跳过（DPO {dpo_log.get('skipped')}，SFT {sft_log.get('skipped')}）：顺序不再对齐")
    if not record:
        problems.append("没有这个种子的数据记录（configs/stage6.json 的 per_seed）：训练数据的哈希没有核对")
    else:
        if not dpo_log.get("data_sha256") or dpo_log.get("data_sha256") != record.get("pairs_sha256"):
            problems.append("DPO 的训练数据不是这个种子记录的偏好对（data_sha256 和 pairs_sha256 不一样）")
        if not sft_log.get("data_sha256") or sft_log.get("data_sha256") != record.get("chosen_sft_sha256"):
            problems.append("SFT 的训练数据不是这个种子的 chosen（data_sha256 和 chosen_sft_sha256 不一样）")
        if record.get("chosen_sft_samples") != n_sft:
            problems.append(f"记录里 chosen 有 {record.get('chosen_sft_samples')} 条，SFT 日志是 {n_sft} 条")
    for key in ("seed", "epochs", "grad_accum", "warmup_steps", "lr", "max_steps"):
        if dcfg.get(key) != scfg.get(key):
            problems.append(f"{key} 不一样：DPO {dcfg.get(key)}，SFT {scfg.get(key)}")
    if dcfg.get("seed") != seed:
        problems.append(f"日志的种子是 {dcfg.get('seed')}，不是 {seed}")
    if dpo_log.get("base_fingerprint") != sft_log.get("base_fingerprint") or not dpo_log.get("base_fingerprint"):
        problems.append("起点不是同一个模型（base_fingerprint）")
    ga, epochs = dcfg.get("grad_accum") or 0, dcfg.get("epochs") or 0
    if problems:
        return {"problems": problems, "facts": facts, "unaligned": UNALIGNED}
    planned = steps_for(n_dpo, epochs, ga)
    tail = n_dpo * epochs - (planned - 1) * ga
    facts.update(planned_steps=planned, tail_batch=tail, grad_accum=ga)
    for name, log in (("DPO", dpo_log), ("SFT", sft_log)):
        if log.get("planned_steps") != planned:
            problems.append(f"{name} 计划 {log.get('planned_steps')} 步，按 {n_dpo} 条、每步 {ga} 条应是 {planned} 步")
    sft_stop, dpo_stop = scfg.get("stop_after", 0) or 0, dcfg.get("stop_after", 0) or 0
    dpo_run = planned  # how many steps the DPO log must show
    if k:
        if sft_stop != k:
            problems.append(f"提前停止臂停在第 {k} 步，SFT 对照停在 {sft_stop or '最后一'} 步")
        if dpo_stop == k:
            dpo_run = k
        elif dpo_stop == 0 and k in (dcfg.get("save_steps") or []):
            if str(k) not in (dpo_log.get("checkpoints") or {}):
                problems.append(f"DPO 整轮训练的日志里没有第 {k} 步存下的 adapter 指纹（checkpoints）")
        else:
            problems.append(f"DPO 日志既没有停在第 {k} 步，也没有存第 {k} 步的 adapter")
    elif sft_stop or dpo_stop:
        problems.append(f"{arm} 不是提前停止臂，日志里却有 stop_after（DPO {dpo_stop}，SFT {sft_stop}）")
    eff = k or planned  # optimizer steps in the evaluated adapter
    facts["evaluated_steps"] = eff
    sizes = [ga] * (planned - 1) + [tail]
    curve = [dcfg.get("lr", 0) * lr_factor(i, planned, dcfg.get("warmup_steps", 0)) for i in range(planned)]
    facts["lr_curve"] = {"first": curve[0], "peak": max(curve), "last": curve[-1], "points": planned}
    problems += _execution_problems("DPO", dpo_log, dpo_run, "pairs", sizes, curve)
    problems += _execution_problems("SFT", sft_log, eff, "samples", sizes, curve)
    dsteps, ssteps = dpo_log.get("steps", [])[:eff], sft_log.get("steps", [])[:eff]
    facts["tokens"] = {"dpo_supervised": sum(s.get("supervised_tokens", 0) for s in dsteps),
                       "sft_supervised": sum(s.get("supervised_tokens", 0) for s in ssteps),
                       "dpo_sequences": 2 * sum(s.get("pairs", 0) for s in dsteps),
                       "sft_sequences": sum(s.get("samples", 0) for s in ssteps)}
    facts["seconds"] = {"dpo": dpo_log.get("seconds"), "dpo_reference": (dpo_log.get("reference") or {}).get("seconds"),
                        "sft": sft_log.get("seconds")}
    return {"problems": problems, "facts": facts, "unaligned": UNALIGNED}


def credential_problems(credential: dict[str, Any], rows: dict[str, list[dict[str, Any]]],
                        hashes: dict[str, str], arm: str | None = None) -> list[str]:
    """Whether a screening credential (written by `el stage6 screen` only when it picked an arm and the control was
    there) still stands for the calib_ood evaluations as they are now: the same rows with the same file hashes, the
    rule recomputed on them gives the same pick with the control present, and `arm`, when given, is that pick. An
    old report, a credential from other files, or an arm named by hand that the screen did not pick all fail."""
    problems = []
    if credential.get("kind") != "stage6-screen" or not credential.get("pick"):
        return ["筛选凭据不是 el stage6 screen 挑中臂时写的"]
    if credential.get("rows") != hashes:
        old, new = set(credential.get("rows") or {}), set(hashes)
        changed = sorted(n for n in old & new if credential["rows"][n] != hashes[n])
        problems.append("现在的 calib_ood 评测和筛选时不一样"
                        + (f"（多了 {', '.join(sorted(new - old))}）" if new - old else "")
                        + (f"（少了 {', '.join(sorted(old - new))}）" if old - new else "")
                        + (f"（内容变了 {', '.join(changed)}）" if changed else ""))
    try:
        again = screen(rows, credential.get("baseline", "C"), credential.get("control", CONTROL))
    except ValueError as err:
        return problems + [f"按现在的评测筛选不了：{err}"]
    if again["control_missing"] or again["pick"] != credential["pick"]:
        problems.append(f"按现在的评测重新筛选，挑中的是 {again['pick']}，凭据上是 {credential['pick']}")
    if arm is not None and arm != credential["pick"]:
        problems.append(f"要跑的臂 {arm} 不是这一轮筛选挑中的 {credential['pick']}")
    return problems


def evidence_problems(evidence: dict[str, Any] | None, arm: str | None, seeds: tuple[int, ...],
                      file_hashes: dict[str, str | None]) -> list[str]:
    """Whether an alignment result (written by `el stage6 align`) lets the three-seed comparison give its main
    verdict: it is for this fix arm and its control, every seed in `seeds` was checked and matched, and the training
    logs and seed record it read still hash the same (`file_hashes` maps each path it names to its hash now, None for
    a missing file)."""
    if evidence is None or arm is None:
        return ["没有逐种子对齐的核验结果（el stage6 align 写的 --alignment 和 --arm）：对照没核对，只作描述"]
    if evidence.get("kind") != "stage6-alignment":
        return ["--alignment 不是 el stage6 align 写的对齐结果"]
    problems = []
    if evidence.get("arm") != arm or evidence.get("control") != control_for(arm):
        problems.append(f"对齐结果是 {evidence.get('arm')} 和 {evidence.get('control')}，不是 {arm} 和 {control_for(arm)}")
    checked = evidence.get("seeds") or {}
    for seed in seeds:
        entry = checked.get(str(seed))
        if entry is None:
            problems.append(f"对齐结果里没有种子 {seed}")
        elif entry.get("problems"):
            problems.append(f"种子 {seed} 没有对齐")
    if not evidence.get("aligned"):
        problems.append("对齐结果写的是没有对齐")
    for path, digest in (evidence.get("files") or {}).items():
        if file_hashes.get(path) != digest:
            problems.append(f"{path} 和对齐时不一样（或不见了）")
    if not evidence.get("files"):
        problems.append("对齐结果没有记下读过的文件")
    return problems


# What the matched control cannot match, said once wherever its results are reported.
UNALIGNED = (
    ("DPO 每对前向、反向两条序列（chosen 和 rejected），还要先用关掉 adapter 的模型算一遍 reference；SFT 只算 chosen 一条。"
     "监督 token 数和算力都不相等（数字见每个种子的 tokens 和 seconds）。"),
    "两边的 loss 归一化不同：SFT 按一步里全部监督 token 平均，DPO 按偏好对平均；同样的学习率不等于同样大小的更新。",
    "nll 臂的 loss 里本来就含 chosen 的 NLL，F − sftc 对它测的是“偏好项加在 SFT 上”的增量，不是“偏好项替代 SFT”。",
    "SFT 看不到 rejected：任何来自 rejected 的信息（包括它和 chosen 只差几个 token 这一点）都只在 DPO 一边。",
    ("提前停止臂的种子 1 用 CP1 回放中途存下的 adapter（整轮训练的第 k 步），对照是 --stop-after k 训到第 k 步停下；"
     "两者学习率安排相同，但 DPO 一侧的 adapter 来自一次没有停的训练。"),
)


def render_alignment(results: dict[int, dict[str, Any]], arm: str, control: str) -> str:
    lines = [f"# 阶段六：修复臂 {arm} 和对照 {control} 的逐种子对齐（D20 草稿）", "",
             "| 种子 | 偏好对 / SFT 样本 | 每步 | 计划步数 | 尾批 | 评测的 adapter 步数 | 学习率（首 / 峰 / 末） | 监督 token（DPO / SFT） | 对齐 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for seed in sorted(results):
        r = results[seed]
        f = r["facts"]
        lr = f.get("lr_curve")
        tok = f.get("tokens")
        lines.append(f"| {seed} | {f.get('pairs')} / {f.get('sft_examples')} | {f.get('grad_accum', '—')} | "
                     f"{f.get('planned_steps', '—')} | {f.get('tail_batch', '—')} | {f.get('evaluated_steps', '—')} | "
                     + (f"{lr['first']:.2e} / {lr['peak']:.2e} / {lr['last']:.2e}" if lr else "—") + " | "
                     + (f"{tok['dpo_supervised']} / {tok['sft_supervised']}" if tok else "—") + " | "
                     + ("是" if not r["problems"] else "否") + " |")
    bad = {s: r["problems"] for s, r in results.items() if r["problems"]}
    if bad:
        lines += ["", "## 没对齐的种子（主结论不给）", ""] + [f"- 种子 {s}：{'；'.join(p)}" for s, p in sorted(bad.items())]
    lines += ["", "## 对不齐的地方（如实写明）", ""] + [f"- {u}" for u in UNALIGNED]
    return "\n".join(lines) + "\n"


# ---- D19: reading the probe log of a replay. The thresholds are written down before any replay runs.
CHOSEN_DROP = 1.0   # nats per probe reply: chosen counts as "falling" once its mean log-prob is this far below step 0
FORMAT_DROP = 4     # of the 20 generation prompts: the format counts as "broken" once this many fewer give a valid call
SFT_DROP = 0.5      # nats per token: the SFT demonstrations count as "eroded" in a class once it falls this far


def probe_verdict(log: dict[str, Any]) -> dict[str, Any]:
    """D19's rules on one replay's probe readings (train_log.json["probe"]).

    t_chosen: first reading where the probe chosen mean log-prob is CHOSEN_DROP below step 0.
    t_format: first reading where the generation probe has FORMAT_DROP fewer valid tool calls than at step 0.
    order:    "chosen_first" (t_chosen < t_format) supports likelihood displacement driving the format break;
              "format_first" (t_format <= t_chosen) does not; "no_break" / "no_drop" when one never happens.
    per_token_drop: for each token class, (chosen sum at the last reading - at step 0) / that class's chosen tokens,
              so classes of different size compare; "worst" is the class with the largest fall per token.
    sft_eroded: classes whose per-token log-prob on the SFT demonstrations fell by SFT_DROP or more.
    """
    probe = log.get("probe")
    if not probe or not probe.get("readings"):
        raise ValueError("训练日志里没有探针读数")
    readings = sorted(probe["readings"], key=lambda r: r["step"])
    first, last = readings[0], readings[-1]
    if first["step"] != 0:
        raise ValueError("探针没有第 0 步的读数")
    t_chosen = next((r["step"] for r in readings
                     if first["logp_chosen"]["all"] - r["logp_chosen"]["all"] >= CHOSEN_DROP), None)
    t_format = next((r["step"] for r in readings
                     if first["generation"]["valid_call"] - r["generation"]["valid_call"] >= FORMAT_DROP), None)
    if t_format is None:
        order = "no_break"
    elif t_chosen is None:
        order = "no_drop"
    else:
        order = "chosen_first" if t_chosen < t_format else "format_first"
    n_pairs = probe["pairs"]
    tokens = probe["tokens_by_class"]["chosen"]
    per_token = {c: ((last["logp_chosen"][c] - first["logp_chosen"][c]) * n_pairs / tokens[c] if tokens[c] else None)
                 for c in CLASSES}
    known = {c: v for c, v in per_token.items() if v is not None}
    worst = min(known, key=known.get) if known else None
    eroded = [c for c in CLASSES if first["sft_logp_per_token"][c] is not None and last["sft_logp_per_token"][c] is not None
              and first["sft_logp_per_token"][c] - last["sft_logp_per_token"][c] >= SFT_DROP]
    return {"t_chosen": t_chosen, "t_format": t_format, "order": order, "per_token_drop": per_token,
            "worst": worst, "sft_eroded": eroded, "readings": readings}


ORDER_TEXT = {
    "chosen_first": "chosen 先掉、格式后坏：支持 likelihood displacement（Razin 等，arXiv 2410.08847）是格式变坏的前因",
    "format_first": "格式先坏（或同一次读数一起坏）：不支持\"chosen 下降先于格式变坏\"，要找别的原因",
    "no_break": "生成探针上格式没有变坏：回放没有复现 0/300 的格式问题，诊断不成立",
    "no_drop": "格式变坏了，但探针上 chosen 没有掉到阈值：不支持 likelihood displacement",
}


def render_probe(verdicts: dict[str, dict[str, Any]], title: str = "阶段六：DPO 回放的探针读数（D19 草稿）") -> str:
    lines = [f"# {title}", "",
             f"阈值（先写下再跑）：chosen 平均对数概率比第 0 步低 {CHOSEN_DROP} 记为\"开始掉\"；20 个生成探针里合法工具调用"
             f"比第 0 步少 {FORMAT_DROP} 个记为\"格式变坏\"；SFT 示范上某类 token 平均对数概率掉 {SFT_DROP} 记为\"被侵蚀\"。", ""]
    for name, v in verdicts.items():
        lines += [f"## {name}", "",
                  "| 步 | 探针 loss | chosen 合计 | 其中结构 | 其中参数值 | 其中其余 | rejected 合计 | SFT 结构/token | SFT 参数值/token | 合法/不合法/无调用 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in v["readings"]:
            c, s, g = r["logp_chosen"], r["sft_logp_per_token"], r["generation"]
            fmt = lambda x: "—" if x is None else f"{x:.2f}"
            lines.append(f"| {r['step']} | {r['loss']:.3f} | {c['all']:.2f} | {c['structure']:.2f} | {c['value']:.2f} | "
                         f"{c['other']:.2f} | {r['logp_rejected']['all']:.2f} | {fmt(s['structure'])} | {fmt(s['value'])} | "
                         f"{g['valid_call']}/{g['invalid_call']}/{g['no_call']} |")
        drop = ", ".join(f"{c} {'—' if x is None else f'{x:.3f}'}" for c, x in v["per_token_drop"].items())
        lines += ["", f"- chosen 开始掉：第 {v['t_chosen']} 步；格式变坏：第 {v['t_format']} 步。",
                  f"- 判定：{ORDER_TEXT[v['order']]}。",
                  f"- 最后一次读数比第 0 步，chosen 每个 token 掉多少（按类）：{drop}；掉得最多的是 {v['worst']}。",
                  f"- SFT 示范上被侵蚀的类别：{'、'.join(v['sft_eroded']) or '没有'}。", ""]
    return "\n".join(lines)
