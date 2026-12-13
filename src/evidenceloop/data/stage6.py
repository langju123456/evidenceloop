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


def parse_arm(name: str) -> tuple[str, int]:
    """"stop8" -> ("stop", 8); any other arm -> (arm, 0)."""
    if name.startswith("stop") and name[4:].isdigit() and int(name[4:]) in STOP_STEPS:
        return "stop", int(name[4:])
    if name in ARMS and name != "stop":
        return name, 0
    raise ValueError(f"D20 没有列出臂 {name}")


def expected_config(arm: str, seed: int) -> dict[str, Any]:
    from . import stage4, stage5

    arm, stop_after = parse_arm(arm)
    spec = ARMS[arm]
    if spec["kind"] == "sft":
        return dict(stage4.D12_TRAINING, seed=seed, **spec["overrides"])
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
    wrong = {k: cfg.get(k) for k, v in expected_config(arm, seed).items() if cfg.get(k) != v}
    if wrong:
        problems.append(f"训练设置和 D20 写的 {arm} 不一样：{wrong}")
    return problems


def screen(rows: dict[str, list[dict[str, Any]]], baseline: str = "C") -> dict[str, Any]:
    """The D20 screening rule on calib_ood, one seed per row. A row is eligible when it succeeds on at least as many
    tasks as the baseline and loses at most SCHEMA_SLACK more tasks to schema_error (its output format did not
    break). The pick is the eligible row with the most successes; a tie goes to the row listed first (the arms are
    listed cheapest first). No eligible row: no pick, and the three-seed run does not start."""
    def summary(evals: list[dict[str, Any]]) -> dict[str, int]:
        failures = [e for e in evals if not e["task_success"]]
        return {"n": len(evals), "success": sum(e["task_success"] for e in evals),
                "schema_error": sum(1 for e in failures if e.get("failure") and e["failure"]["primary"] == "schema_error")}

    if baseline not in rows:
        raise ValueError(f"没有基线 {baseline} 的评测")
    table = {name: summary(evals) for name, evals in rows.items()}
    sizes = {s["n"] for s in table.values()}
    if len(sizes) != 1:
        raise ValueError(f"各行的题数不一样：{ {k: v['n'] for k, v in table.items()} }")
    base = table[baseline]
    eligible = [name for name, s in table.items() if name != baseline and s["success"] >= base["success"]
                and s["schema_error"] <= base["schema_error"] + SCHEMA_SLACK]
    pick = max(eligible, key=lambda name: table[name]["success"], default=None)  # max keeps the first on ties
    return {"baseline": baseline, "table": table, "eligible": eligible, "pick": pick}


def render_screen(result: dict[str, Any], title: str = "阶段六：calib_ood 上的筛选（D20 草稿）") -> str:
    base = result["baseline"]
    lines = [f"# {title}", "", "| 行 | 成功数 | 主类别为 schema_error 的失败 | 能进三种子 |", "| --- | --- | --- | --- |"]
    for name, s in result["table"].items():
        mark = "基线" if name == base else ("是" if name in result["eligible"] else "否")
        lines.append(f"| {name} | {s['success']}/{s['n']} | {s['schema_error']} | {mark} |")
    lines += ["", f"规则：成功数不少于 {base}，schema_error 不比 {base} 多 {SCHEMA_SLACK} 道以上；符合的里取成功数最多的，"
              "一样多取先列出的（先列便宜的）。只有一个种子、150 道题，只用来挑臂，不下结论。", ""]
    lines.append(f"挑中：{result['pick']}" if result["pick"] else "没有一行符合：不跑三种子，如实报告。")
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
