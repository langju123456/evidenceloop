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
              "supervised_tokens": 100 * len(w) * (2 if kind == "dpo" else 1), "overflow_skipped": False}
             for i, w in enumerate(ran)]
    cfg = {"seed": seed, "epochs": 1, "grad_accum": GA, "warmup_steps": WARMUP, "lr": lr, "max_steps": 0,
           "stop_after": stop_after}
    log = {"config": cfg, "data_sha256": data, "base_fingerprint": base, "skipped": {}, "planned_steps": total,
           "optimizer_steps": len(steps), "skipped_steps": 0, "steps": steps, "seconds": 3000.0 if kind == "dpo" else 1800.0}
    if kind == "dpo":
        cfg["save_steps"] = list(save_steps)
        log.update(loss="dpo", pairs=n, reference={"seconds": 840.0})
        if save_steps:
            log["checkpoints"] = {str(k): f"fp{k}" for k in save_steps}
    else:
        log["examples"] = n
    return log


def _record(seed, n=None):
    return {"pairs_sha256": "sha", "chosen_sft_sha256": "sha", "chosen_sft_samples": n or PAIRS[seed]}


def _align(arm, seed, dpo, sft, record="default"):
    return stage6.alignment(arm, seed, dpo, sft, _record(seed, dpo.get("pairs")) if record == "default" else record)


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
    results = {s: _align("nll", s, *_pair("nll", s)) for s in PAIRS}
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
    problems = _align("nll", 2, dpo, wrong)["problems"]
    assert any("52 步的完整安排" in p for p in problems)
    assert not _align("nll", 2, dpo, sft)["problems"]


# ---- mismatches

@pytest.mark.parametrize("change, expect", [
    ({"n": 409}, "SFT 样本数 409 和偏好对数 407 不一样"),
    ({"lr": 5e-5}, "lr 不一样"),
    ({"base": "other"}, "起点不是同一个模型"),
])
def test_mismatched_control_is_named(change, expect):
    dpo, sft = _pair("nll", 1, **change)
    problems = _align("nll", 1, dpo, sft)["problems"]
    assert any(expect in p for p in problems), problems


def test_skipped_samples_tail_batch_and_data_hashes():
    dpo, sft = _pair("dpop", 3)
    sft["skipped"] = {"too_long": 1}
    assert any("跳过" in p for p in _align("dpop", 3, dpo, sft)["problems"])
    dpo, sft = _pair("dpop", 3)
    sft["steps"][-1]["samples"] = 8  # a different tail than 407 pairs give
    assert any("尾批应为 7" in p for p in _align("dpop", 3, dpo, sft)["problems"])
    dpo, sft = _pair("dpop", 1)
    record = {"pairs_sha256": "sha", "chosen_sft_sha256": "other", "chosen_sft_samples": 407}
    assert any("chosen" in p for p in _align("dpop", 1, dpo, sft, record)["problems"])
    record["chosen_sft_sha256"] = "sha"
    assert not _align("dpop", 1, dpo, sft, record)["problems"]
    dpo, sft = _pair("dpop", 1)
    sft["planned_steps"] = 52
    assert any("SFT 计划 52 步" in p for p in _align("dpop", 1, dpo, sft)["problems"])


# ---- early stopping: k aligned, schedule of the full run

def test_stop_arm_control_stops_at_the_same_k_on_the_full_schedule():
    assert stage6.control_for("stop8") == "sftc_stop8" and stage6.parse_arm("sftc_stop8") == ("sftc", 8)
    cfg = stage6.expected_config("sftc_stop8", 2)
    assert cfg["stop_after"] == 8 and cfg["lr"] == stage6.expected_config("stop8", 2)["lr"] and cfg["grad_accum"] == 8
    # seed 1: the DPO side is the CP1 replay (a full run that saved the adapter at step 8)
    replay = _log("dpo", 1, 407, save_steps=(5, 8, 12))
    sft = _log("sft", 1, 407, stop_after=8)
    r = _align("stop8", 1, replay, sft)
    assert not r["problems"] and r["facts"]["evaluated_steps"] == 8 and r["facts"]["planned_steps"] == 51
    # seeds 2 and 3: both sides ran --stop-after 8
    assert not _align("stop8", 2, *_pair("stop8", 2))["problems"]
    # control not stopped, or stopped elsewhere
    assert any("SFT 对照停在" in p for p in _align("stop8", 2, *_pair("stop8", 2, stop=0))["problems"])
    assert any("SFT 对照停在" in p for p in _align("stop8", 2, *_pair("stop8", 2, stop=12))["problems"])
    # a stopped control whose learning rate followed a shortened (8-step) schedule
    dpo, sft = _pair("stop8", 3)
    for i, s in enumerate(sft["steps"]):
        s["lr"] = LR * lr_factor(i, 8, WARMUP)
    assert any("完整安排" in p for p in _align("stop8", 3, dpo, sft)["problems"])
    # replay without a step-8 adapter
    assert any("第 8 步" in p for p in _align("stop8", 1, _log("dpo", 1, 407),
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
    assert result["pick"] is None and result["leader"] == "nll" and result["control_missing"]
    text = stage6.render_screen(result)
    assert "三种子阶段不能开始" in text and "挑中：" not in text and "没有对照不算挑中" in text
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
    results = {s: _align("nll", s, *_pair("nll", s)) for s in (1, 2)}
    results[3] = _align("nll", 3, *_pair("nll", 3, n=409))
    text = stage6.render_alignment(results, "nll", "sftc")
    assert "| 2 | 409 / 409 | 8 | 52 | 1 | 52 |" in text
    assert "没对齐的种子（主结论不给）" in text and "种子 3" in text
    assert "算力都不相等" in text


def _cli(*args, cwd=None):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [SRC, os.environ.get("PYTHONPATH")])))
    return subprocess.run([sys.executable, "-m", "evidenceloop.cli", *map(str, args)], capture_output=True, text=True,
                          env=env, check=False, cwd=cwd)


def _write_logs(tmp_path, arm="nll", seeds=(1, 2, 3)):
    specs = []
    for s in seeds:
        dpo, sft = _pair(arm, s)
        paths = []
        for name, log in (("dpo", dpo), ("sft", sft)):
            path = tmp_path / f"{name}{s}.json"
            path.write_text(json.dumps(log))
            paths.append(str(path))
        specs += ["--logs", f"{s}={paths[0]},{paths[1]}"]
    record = tmp_path / "stage6.json"
    record.write_text(json.dumps({"per_seed": {str(s): _record(s) for s in PAIRS}}))
    return specs, record


def test_align_cli_exits_nonzero_on_a_missing_seed(tmp_path):
    specs, record = _write_logs(tmp_path, seeds=(1, 2))
    out = tmp_path / "align.md"
    done = _cli("stage6", "align", "--arm", "nll", "--record", record, "--out", out, *specs)
    assert done.returncode == 1, done.stderr
    assert "种子 3：没有给这个种子的训练日志" in out.read_text()
    done = _cli("stage6", "align", "--arm", "nll", "--record", record, "--out", out, "--seeds", "1", "2", *specs)
    assert done.returncode == 0, done.stdout + done.stderr


# ---- review of bf4d970: what actually ran, the seed record, the screening credential, the alignment evidence

def test_truncated_runs_with_matching_counters_are_not_matched():
    # F and S both cut to 3 steps of seed 1's 51, with optimizer_steps rewritten to 3: the plan still says 51
    dpo, sft = _pair("nll", 1)
    for log in (dpo, sft):
        log["steps"] = log["steps"][:3]
        log["optimizer_steps"] = 3
    problems = _align("nll", 1, dpo, sft)["problems"]
    assert any("DPO 实际训了 3 步，应训 51 步" in p for p in problems), problems
    assert any("SFT 实际训了 3 步，应训 51 步" in p for p in problems), problems


def test_a_skipped_update_on_one_side_is_not_matched():
    dpo, sft = _pair("nll", 1)
    dpo["steps"][2]["overflow_skipped"] = True
    dpo["skipped_steps"] = 1
    problems = _align("nll", 1, dpo, sft)["problems"]
    assert any("DPO 第 3 步的更新被跳过了" in p for p in problems) and any("skipped_steps 是 1" in p for p in problems)
    dpo, sft = _pair("nll", 1)
    del sft["steps"][10]["overflow_skipped"]  # not saying whether it was skipped is not "not skipped"
    assert any("SFT 第 11 步" in p for p in _align("nll", 1, dpo, sft)["problems"])


@pytest.mark.parametrize("damage, expect", [
    (lambda log: log.update(aborted="loss 不是有限数"), "训练中途停下了"),
    (lambda log: log["steps"][5].update(step=5), "步号不是 1 到 51 连续不重复"),
    (lambda log: log.update(optimizer_steps=50), "optimizer_steps 是 50，逐步记录有 51 步"),
    (lambda log: log.update(skipped_steps=None), "skipped_steps 是 None"),
    (lambda log: log["steps"].append(dict(log["steps"][-1], step=52)), "实际训了 52 步，应训 51 步"),
])
def test_aborted_or_inconsistent_step_logs_are_not_matched(damage, expect):
    dpo, sft = _pair("dpop", 3)
    damage(sft)
    problems = _align("dpop", 3, dpo, sft)["problems"]
    assert any(expect in p for p in problems), problems


def test_stop_arm_counts_what_ran_on_each_side():
    # seeds 2, 3: --stop-after 8 on both sides, so exactly 8 steps each
    dpo, sft = _pair("stop8", 2)
    assert not _align("stop8", 2, dpo, sft)["problems"]
    dpo["steps"] = dpo["steps"][:7]
    dpo["optimizer_steps"] = 7
    assert any("DPO 实际训了 7 步，应训 8 步" in p for p in _align("stop8", 2, dpo, sft)["problems"])
    # seed 1: the replay is a full run that kept step 8; it must have run all 51 and recorded the step-8 adapter
    replay, sft = _log("dpo", 1, 407, save_steps=(5, 8, 12)), _log("sft", 1, 407, stop_after=8)
    assert not _align("stop8", 1, replay, sft)["problems"]
    short = dict(replay, steps=replay["steps"][:20], optimizer_steps=20)
    assert any("DPO 实际训了 20 步，应训 51 步" in p for p in _align("stop8", 1, short, sft)["problems"])
    no_fp = dict(replay, checkpoints={"5": "fp5"})
    assert any("checkpoints" in p for p in _align("stop8", 1, no_fp, sft)["problems"])
    skipped_late = _log("dpo", 1, 407, save_steps=(5, 8, 12))
    skipped_late["steps"][30]["overflow_skipped"], skipped_late["skipped_steps"] = True, 1
    assert _align("stop8", 1, skipped_late, sft)["problems"]  # a skip anywhere in the run: no verdict


def test_missing_or_partial_seed_record_is_not_a_pass():
    dpo, sft = _pair("nll", 1)
    assert any("没有这个种子的数据记录" in p for p in _align("nll", 1, dpo, sft, record=None)["problems"])
    partial = {"pairs_sha256": "sha", "chosen_sft_sha256": "sha"}  # no sample count
    assert any("记录里 chosen 有 None 条" in p for p in _align("nll", 1, dpo, sft, record=partial)["problems"])
    dpo["data_sha256"] = sft["data_sha256"] = None
    assert len([p for p in _align("nll", 1, dpo, sft)["problems"] if "data_sha256" in p]) == 2


def test_align_cli_without_the_record_file_or_the_seed_entry_fails(tmp_path):
    specs, record = _write_logs(tmp_path)
    out = tmp_path / "align.md"
    done = _cli("stage6", "align", "--arm", "nll", "--out", out, *specs, cwd=tmp_path)  # default configs/stage6.json absent
    assert done.returncode == 1 and "找不到种子记录 configs/stage6.json" in out.read_text()
    record.write_text(json.dumps({"per_seed": {"1": _record(1), "2": _record(2)}}))
    done = _cli("stage6", "align", "--arm", "nll", "--record", record, "--out", out, *specs)
    assert done.returncode == 1 and "种子 3：没有这个种子的数据记录" in out.read_text()
    record.write_text(json.dumps({"per_seed": {str(s): dict(_record(s), pairs_sha256="real") for s in PAIRS}}))
    done = _cli("stage6", "align", "--arm", "nll", "--record", record, "--out", out, *specs)
    assert done.returncode == 1 and "pairs_sha256 不一样" in out.read_text()


def _calib_files(tmp_path, rows):
    specs = []
    for name, evals in rows.items():
        path = tmp_path / f"{name}.calib.jsonl"
        path.write_text("".join(json.dumps(e) + "\n" for e in evals))
        specs += ["--row", f"{name}={path}"]
    return specs


def test_screen_without_the_control_writes_no_pick_and_removes_an_old_credential(tmp_path):
    cred, report = tmp_path / "screen.json", tmp_path / "screen.md"
    cred.write_text(json.dumps({"kind": "stage6-screen", "pick": "nll"}))  # left over from an earlier round
    rows = _calib_files(tmp_path, {"C": _evals(40), "nll": _evals(45)})
    done = _cli("stage6", "screen", *rows, "--out", report, "--credential", cred)
    assert done.returncode == 4 and not cred.exists() and "挑中：" not in report.read_text()
    check = _cli("stage6", "check-screen", "--credential", cred, *rows, "--arm", "nll")
    assert check.returncode != 0 and "没有筛选凭据" in check.stderr
    rows = _calib_files(tmp_path, {"C": _evals(40), "sftc": _evals(60), "nll": _evals(39)})
    done = _cli("stage6", "screen", *rows, "--credential", cred)
    assert done.returncode == 3 and not cred.exists()


def test_the_credential_must_match_the_current_evaluations_and_the_arm(tmp_path):
    cred = tmp_path / "screen.json"
    base = {"C": _evals(40), "sftc": _evals(42), "nll": _evals(45), "dpop": _evals(44)}
    rows = _calib_files(tmp_path, base)
    assert _cli("stage6", "screen", *rows, "--credential", cred).returncode == 0
    ok = _cli("stage6", "check-screen", "--credential", cred, *rows)
    assert ok.returncode == 0 and ok.stdout.strip() == "nll"
    assert _cli("stage6", "check-screen", "--credential", cred, *rows, "--arm", "nll").returncode == 0
    # an arm named by hand that the screen did not pick
    wrong = _cli("stage6", "check-screen", "--credential", cred, *rows, "--arm", "dpop")
    assert wrong.returncode != 0 and "不是这一轮筛选挑中的 nll" in wrong.stderr
    # a later session added an arm that would win: the old credential no longer stands
    more = _calib_files(tmp_path, {**base, "lr5e6": _evals(50)})
    stale = _cli("stage6", "check-screen", "--credential", cred, *more, "--arm", "nll")
    assert stale.returncode != 0 and "多了 lr5e6" in stale.stderr and "挑中的是 lr5e6" in stale.stderr
    # an evaluation file changed after the screen
    (tmp_path / "sftc.calib.jsonl").write_text("".join(json.dumps(e) + "\n" for e in _evals(41)))
    changed = _cli("stage6", "check-screen", "--credential", cred, *rows)
    assert changed.returncode != 0 and "内容变了 sftc" in changed.stderr


def _compare_rows(tmp_path):
    specs = []
    for arm, per_seed in _test_rows().items():
        for seed, evals in per_seed.items():
            path = tmp_path / f"{arm}{seed}.test.jsonl"
            path.write_text("".join(json.dumps(e) + "\n" for e in evals))
            specs += ["--row", f"{arm}={path}" if seed is None else f"{arm}:{seed}={path}"]
    return specs


def test_standalone_compare_needs_valid_alignment_evidence(tmp_path):
    rows = _compare_rows(tmp_path)
    out = tmp_path / "cmp.md"
    common = ("stage6", "compare", "--split", "test_ood", "--expected-n", "150", "--resamples", "300", "--out", out, *rows)
    assert _cli(*common).returncode == 0
    assert "主结论：不给。没有逐种子对齐的核验结果" in out.read_text()
    specs, record = _write_logs(tmp_path)
    evidence = tmp_path / "align.json"
    assert _cli("stage6", "align", "--arm", "nll", "--record", record, "--out", tmp_path / "a.md",
                "--evidence", evidence, *specs).returncode == 0
    assert _cli(*common, "--arm", "nll", "--alignment", evidence).returncode == 0
    assert "主结论：可以读" in out.read_text()
    _cli(*common, "--arm", "dpop", "--alignment", evidence)  # evidence for another arm
    assert "不是 dpop 和 sftc" in out.read_text()
    log = json.loads((tmp_path / "sft2.json").read_text())
    log["steps"][-1]["lr"] = 0.5
    (tmp_path / "sft2.json").write_text(json.dumps(log))  # a log changed after it was checked
    _cli(*common, "--arm", "nll", "--alignment", evidence)
    assert "sft2.json 和对齐时不一样" in out.read_text()
    assert _cli("stage6", "align", "--arm", "nll", "--record", record, "--out", tmp_path / "a.md",
                "--evidence", evidence, *specs).returncode == 1
    _cli(*common, "--arm", "nll", "--alignment", evidence)
    assert "种子 2 没有对齐" in out.read_text() and "对齐结果写的是没有对齐" in out.read_text()
