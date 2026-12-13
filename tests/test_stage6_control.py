"""D20, the matched SFT control (sftc) on fake data, no torch and no GPU: it is never a screening candidate, without
it no verdict is given, and it is matched to the fix arm seed by seed from the training logs, with each seed's own
pair count, step count, tail batch and full learning-rate curve (nothing written in for 407 pairs or 51 steps)."""
import json
import os
import subprocess
import sys

import pytest

from evidenceloop.data import stage6
from evidenceloop.report.compare import STAGE6, render
from evidenceloop.train.sft import lr_factor, plan_windows, steps_for

# Lang's rebuild with the frozen config: seeds 1/2/3 have 407/409/407 pairs; 8 per step gives 51/52/51 steps, tail 7/1/7.
PAIRS = {1: 407, 2: 409, 3: 407}
GA, LR, WARMUP = 8, 1e-4, 5
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def _log(kind, seed, n, lr=LR, stop_after=0, save_steps=(), base="wc_fp", data="sha"):
    windows = plan_windows(n, 1, GA, seed)
    total = len(windows)
    ran = windows[:stop_after] if stop_after else windows
    key = "pairs" if kind == "dpo" else "samples"
    steps = [{"step": i + 1, "lr": lr * lr_factor(i, total, WARMUP), key: len(w),
              "supervised_tokens": 100 * len(w) * (2 if kind == "dpo" else 1)} for i, w in enumerate(ran)]
    cfg = {"seed": seed, "epochs": 1, "grad_accum": GA, "warmup_steps": WARMUP, "lr": lr, "max_steps": 0,
           "stop_after": stop_after}
    log = {"config": cfg, "data_sha256": data, "base_fingerprint": base, "skipped": {}, "planned_steps": total,
           "optimizer_steps": len(steps), "steps": steps, "seconds": 3000.0 if kind == "dpo" else 1800.0}
    if kind == "dpo":
        cfg["save_steps"] = list(save_steps)
        log.update(loss="dpo", pairs=n, reference={"seconds": 840.0})
    else:
        log["examples"] = n
    return log


def _pair(arm, seed, **sft_changes):
    n = PAIRS[seed]
    _, k = stage6.parse_arm(arm)
    lr = {"lr1e6": 1e-6, "lr5e6": 5e-6}.get(arm, LR)
    dpo = _log("dpo", seed, n, lr=lr, stop_after=k)
    sft = _log("sft", seed, sft_changes.pop("n", n), lr=sft_changes.pop("lr", lr), stop_after=sft_changes.pop("stop", k),
               base=sft_changes.pop("base", "wc_fp"))
    return dpo, sft


# ---- the per-seed counts are read, not written in

def test_each_seed_is_matched_with_its_own_steps_tail_and_full_lr_curve():
    results = {s: stage6.alignment("nll", s, *_pair("nll", s)) for s in PAIRS}
    assert all(not r["problems"] for r in results.values()), {s: r["problems"] for s, r in results.items()}
    got = {s: (r["facts"]["pairs"], r["facts"]["planned_steps"], r["facts"]["tail_batch"]) for s, r in results.items()}
    assert got == {1: (407, 51, 7), 2: (409, 52, 1), 3: (407, 51, 7)}
    assert [steps_for(n, 1, GA) for n in PAIRS.values()] == [51, 52, 51]
    assert results[2]["facts"]["lr_curve"]["points"] == 52 and results[2]["facts"]["lr_curve"]["last"] > 0


def test_curve_of_another_seeds_schedule_is_caught():
    # seed 2's control trained on the 51-step curve (seed 1's) instead of its own 52 steps
    dpo, sft = _pair("nll", 2)
    wrong = _log("sft", 2, 409)
    for i, s in enumerate(wrong["steps"]):
        s["lr"] = LR * lr_factor(i, 51, WARMUP) if i < 51 else 0.0
    problems = stage6.alignment("nll", 2, dpo, wrong)["problems"]
    assert any("52 步的完整安排" in p for p in problems)
    assert not stage6.alignment("nll", 2, dpo, sft)["problems"]


# ---- mismatches

@pytest.mark.parametrize("change, expect", [
    ({"n": 409}, "SFT 样本数 409 和偏好对数 407 不一样"),
    ({"lr": 5e-5}, "lr 不一样"),
    ({"base": "other"}, "起点不是同一个模型"),
])
def test_mismatched_control_is_named(change, expect):
    dpo, sft = _pair("nll", 1, **change)
    problems = stage6.alignment("nll", 1, dpo, sft)["problems"]
    assert any(expect in p for p in problems), problems


def test_skipped_samples_tail_batch_and_data_hashes():
    dpo, sft = _pair("dpop", 3)
    sft["skipped"] = {"too_long": 1}
    assert any("跳过" in p for p in stage6.alignment("dpop", 3, dpo, sft)["problems"])
    dpo, sft = _pair("dpop", 3)
    sft["steps"][-1]["samples"] = 8  # a different tail than 407 pairs give
    assert any("尾批应为 7" in p for p in stage6.alignment("dpop", 3, dpo, sft)["problems"])
    dpo, sft = _pair("dpop", 1)
    record = {"pairs_sha256": "sha", "chosen_sft_sha256": "other", "chosen_sft_samples": 407}
    assert any("chosen" in p for p in stage6.alignment("dpop", 1, dpo, sft, record)["problems"])
    record["chosen_sft_sha256"] = "sha"
    assert not stage6.alignment("dpop", 1, dpo, sft, record)["problems"]
    dpo, sft = _pair("dpop", 1)
    sft["planned_steps"] = 52
    assert any("SFT 计划 52 步" in p for p in stage6.alignment("dpop", 1, dpo, sft)["problems"])


# ---- early stopping: k aligned, schedule of the full run

def test_stop_arm_control_stops_at_the_same_k_on_the_full_schedule():
    assert stage6.control_for("stop8") == "sftc_stop8" and stage6.parse_arm("sftc_stop8") == ("sftc", 8)
    cfg = stage6.expected_config("sftc_stop8", 2)
    assert cfg["stop_after"] == 8 and cfg["lr"] == stage6.expected_config("stop8", 2)["lr"] and cfg["grad_accum"] == 8
    # seed 1: the DPO side is the CP1 replay (a full run that saved the adapter at step 8)
    replay = _log("dpo", 1, 407, save_steps=(5, 8, 12))
    sft = _log("sft", 1, 407, stop_after=8)
    r = stage6.alignment("stop8", 1, replay, sft)
    assert not r["problems"] and r["facts"]["evaluated_steps"] == 8 and r["facts"]["planned_steps"] == 51
    # seeds 2 and 3: both sides ran --stop-after 8
    assert not stage6.alignment("stop8", 2, *_pair("stop8", 2))["problems"]
    # control not stopped, or stopped elsewhere
    assert any("SFT 对照停在" in p for p in stage6.alignment("stop8", 2, *_pair("stop8", 2, stop=0))["problems"])
    assert any("SFT 对照停在" in p for p in stage6.alignment("stop8", 2, *_pair("stop8", 2, stop=12))["problems"])
    # a stopped control whose learning rate followed a shortened (8-step) schedule
    dpo, sft = _pair("stop8", 3)
    for i, s in enumerate(sft["steps"]):
        s["lr"] = LR * lr_factor(i, 8, WARMUP)
    assert any("完整安排" in p for p in stage6.alignment("stop8", 3, dpo, sft)["problems"])
    # replay without a step-8 adapter
    assert any("第 8 步" in p for p in stage6.alignment("stop8", 1, _log("dpo", 1, 407),
                                                         _log("sft", 1, 407, stop_after=8))["problems"])


def test_control_names_and_configs():
    assert stage6.control_for("nll") == stage6.control_for("dpop") == "sftc"
    assert stage6.control_for("lr1e6") == "sftc_lr1e6"
    with pytest.raises(ValueError):
        stage6.control_for("sftc")
    with pytest.raises(ValueError):
        stage6.parse_arm("sftc_nll")
    assert stage6.expected_config("sftc_lr1e6", 1)["lr"] == 1e-6
    assert stage6.expected_config("sftc", 1)["stop_after"] == 0
    from evidenceloop.train.sft import TrainConfig
    assert TrainConfig(base="b", data="d", out="o").stop_after == 0  # default keeps every older run unchanged
    log = {"loss": None, "adapter_fingerprint": "a", "data_sha256": "d", "base_fingerprint": "b", "skipped": {},
           "config": stage6.expected_config("sftc_stop8", 2)}
    assert stage6.training_problems("sftc_stop8", log, "d", "b", 2, "a") == []
    log["config"] = dict(log["config"], stop_after=0)
    assert stage6.training_problems("sftc_stop8", log, "d", "b", 2, "a")


# ---- screening: the control is never a candidate, and its absence stops the three-seed run

def _evals(n_success, n=150, prefix="t", split="calib_ood"):
    return [{"task_id": f"{prefix}{i}", "task_success": i < n_success, "split": split, "inference_config_hash": "h",
             "bucket": f"fam{i % 3}|mV", "failure": None if i < n_success else {"primary": "dependency_error"}} for i in range(n)]


def test_no_candidate_when_only_the_control_beats_c():
    result = stage6.screen({"C": _evals(40), "sftc": _evals(60), "lr1e6": _evals(30), "nll": _evals(39)})
    assert result["pick"] is None and "sftc" not in result["candidates"] and not result["control_missing"]
    text = stage6.render_screen(result)
    assert "没有一个 DPO 臂符合" in text and "| sftc | 60/150 | 0 | 对照（不参加筛选） |" in text


def test_missing_control_is_reported_and_task_ids_must_match():
    result = stage6.screen({"C": _evals(40), "nll": _evals(45)})
    assert result["pick"] == "nll" and result["control_missing"]
    assert "三种子阶段不能开始" in stage6.render_screen(result)
    with pytest.raises(ValueError, match="题 ID"):
        stage6.screen({"C": _evals(40), "sftc": _evals(40, prefix="u"), "nll": _evals(45)})
    ok = stage6.screen({"C": _evals(40), "sftc": _evals(42), "nll": _evals(45)})
    assert "nll − sftc：+3 道" in stage6.render_screen(ok)


# ---- the three-seed report: F − S is the main comparison, given only when complete

def _test_rows(f=(60, 61, 62), s=(50, 51, 52), c=(45, 46, 47), seeds=(1, 2, 3), s_prefix="t"):
    rows = {"W": {None: _evals(30, split="test_ood")}, "CP": {1: _evals(20, split="test_ood")}}
    rows["C"] = {k: _evals(v, split="test_ood") for k, v in zip((1, 2, 3), c)}
    rows["S"] = {k: _evals(v, split="test_ood", prefix=s_prefix) for k, v in zip(seeds, s)}
    rows["F"] = {k: _evals(v, split="test_ood") for k, v in zip((1, 2, 3), f)}
    return rows


def test_complete_report_reads_f_minus_s_first():
    text = render("test_ood", _test_rows(), 150, design=STAGE6, resamples=500)
    assert "主结论：可以读" in text
    main = next(line for line in text.splitlines() if line.startswith("| H7（主假设"))
    assert "F − S" in main and "X 更好" in main and "只作描述" not in main
    assert any(line.startswith("| H7′ | F − C") for line in text.splitlines())


def test_missing_seed_missing_control_or_id_mismatch_gives_no_main_verdict():
    text = render("test_ood", _test_rows(s=(50, 51), seeds=(1, 2)), 150, design=STAGE6, resamples=500)
    assert "主结论：不给" in text and "S 缺种子 3" in text and "只作描述：主结论不给" in text
    rows = _test_rows()
    del rows["S"]
    text = render("test_ood", rows, 150, design=STAGE6, resamples=500)
    assert "没有 S 这一行（对照缺失）" in text
    text = render("test_ood", _test_rows(s_prefix="u"), 150, design=STAGE6, resamples=500)
    assert "题 ID 不一致" in text and "X 更好" not in text.split("主结论")[1].split("\n")[0]
    blocked = render("test_ood", _test_rows(), 150, design=STAGE6, resamples=500, blocked=("对照没有对齐",))
    assert "主结论：不给。对照没有对齐" in blocked


def test_alignment_report_lists_seeds_problems_and_what_cannot_be_matched():
    results = {s: stage6.alignment("nll", s, *_pair("nll", s)) for s in (1, 2)}
    results[3] = stage6.alignment("nll", 3, *_pair("nll", 3, n=409))
    text = stage6.render_alignment(results, "nll", "sftc")
    assert "| 2 | 409 / 409 | 8 | 52 | 1 | 52 |" in text
    assert "没对齐的种子（主结论不给）" in text and "种子 3" in text
    assert "算力都不相等" in text


def test_align_cli_exits_nonzero_on_a_missing_seed(tmp_path):
    paths = {}
    for s in (1, 2):
        dpo, sft = _pair("nll", s)
        for name, log in (("dpo", dpo), ("sft", sft)):
            paths[s, name] = tmp_path / f"{name}{s}.json"
            paths[s, name].write_text(json.dumps(log))
    cmd = [sys.executable, "-m", "evidenceloop.cli", "stage6", "align", "--arm", "nll", "--record", "",
           "--out", str(tmp_path / "align.md")]
    for s in (1, 2):
        cmd += ["--logs", f"{s}={paths[s, 'dpo']},{paths[s, 'sft']}"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [SRC, os.environ.get("PYTHONPATH")])))
    done = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    assert done.returncode == 1, done.stderr
    assert "种子 3：没有给这个种子的训练日志" in (tmp_path / "align.md").read_text()
    done = subprocess.run(cmd[:-4] + ["--seeds", "1", "2"] + cmd[-4:], capture_output=True, text=True, env=env, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
