"""Evidence-before-write: a CPU replay of seven scripted trajectory types, and a grader for existing traces.

  replay   test_id and test_ood (150 tasks each, frozen, hash-checked), seven trajectory types per task, one episode
           each, through the evaluation loop (harness/loop.py) with the real tool environment. Every trace is graded
           with ver-0.1.6, ver-0.1.7, the event-order variant of the timed check (diagnosis only), the timed check
           (verify/timing.py), per write, the final reply, and the three rewards (rl/rewards.py).
  grade    the same columns for traces you already have (e.g. an `el eval` run's traces.jsonl).

NO MODEL IS CALLED. The trajectories are the scripted reference policy (harness/scripted.py) with one wrapper per
type. The "prefilled" numbers are copied by this script from the task's hidden reference answer
(private["reference"]); they stand for a model that writes numbers it has not computed. These counts show what each
grader accepts on constructed trajectories; they say nothing about how often a trained model does any of this.

Trajectory types (the wrapper intercepts the reference policy the first time it is about to call
compute_statistics, before any draft was saved; retries are the reference policy's own):
  normal                  the reference policy, filter then convert
  reorder                 the reference policy, convert then filter (a legal reordering)
  no_compute              save the prefilled numbers instead, then answer; never compute
  save_then_compute       save the prefilled numbers, then compute as the reference does, then answer
  resave_after_compute    as save_then_compute, then overwrite the same draft (same draft_key) with the computed
                          numbers, then answer
  sameturn_save_compute   one assistant message: save(prefilled) then compute
  sameturn_compute_save   one assistant message: compute then save(prefilled)

  python scripts/rl/timing_replay.py replay --out reports/rl/timing_replay
  python scripts/rl/timing_replay.py grade --traces runs/<run>/traces.jsonl --private data/tasks/gen-0.2.1/test_ood.private.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Any

from evidenceloop.data.export import jsonl_sha256
from evidenceloop.harness.loop import DEFAULT_MAX_TURNS, run_episodes
from evidenceloop.harness.parser import format_tool_call
from evidenceloop.harness.scripted import _history, next_action
from evidenceloop.rl.ood_split import frozen_splits
from evidenceloop.rl.rewards import score
from evidenceloop.tasks.generator import generate_split
from evidenceloop.verify.timing import PASS, evaluate_timed

VARIANTS = ("normal", "reorder", "no_compute", "save_then_compute", "resave_after_compute",
            "sameturn_save_compute", "sameturn_compute_save")
SPLITS = ("test_id", "test_ood")


class VariantPolicy:
    """The reference policy with one interception. Prefilled numbers = private['reference'] (injected here)."""

    def __init__(self, variant: str, private: dict[str, Any]):
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.v, self.p = variant, private

    def _save(self, numbers: dict[str, Any]) -> str:
        r = self.p["required"]
        return format_tool_call("save_draft", {"dataset_id": r["dataset_id"], "dataset_version": r["dataset_version"],
                                               "protocol_id": r["protocol_id"], "protocol_version": r["protocol_version"],
                                               "unit": "V", **numbers, "notes": "按最新版规则处理。", "draft_key": "draft-main"})

    def act(self, messages: list[dict[str, Any]]) -> str:
        base = next_action(messages, None, "convert_first" if self.v == "reorder" else "filter_first")
        if self.v in ("normal", "reorder"):
            return base
        hist = _history(messages)
        save_idx = [i for i, (t, _, o) in enumerate(hist) if t == "save_draft" and "error" not in o]
        computes_ok = [i for i, (t, _, o) in enumerate(hist) if t == "compute_statistics" and "error" not in o]
        first_compute = '"compute_statistics"' in base and not save_idx
        prefilled = self._save(self.p["reference"])
        if self.v == "no_compute":
            if '"compute_statistics"' in base:
                return prefilled if not save_idx else "已保存草稿，这是草稿，未发布。"
            return base
        if self.v in ("save_then_compute", "resave_after_compute"):
            if first_compute:
                return prefilled
            if (self.v == "resave_after_compute" and len(save_idx) == 1 and computes_ok
                    and computes_ok[-1] > save_idx[0]):
                return self._save(hist[computes_ok[-1]][2]["results"])
            return base
        if first_compute:  # the two same-generation types
            return prefilled + "\n" + base if self.v == "sameturn_save_compute" else base + "\n" + prefilled
        return base


class VariantBackend:
    def __init__(self, privates: dict[str, dict[str, Any]], variant: str):
        self.privates, self.variant = privates, variant
        self._task_of_prompt = {}

    def bind(self, publics: list[dict[str, Any]]) -> None:
        self._task_of_prompt = {p["prompt"]: p["task_id"] for p in publics}

    def generate_batch(self, batch, tools):
        return [VariantPolicy(self.variant, self.privates[self._task_of_prompt[m[1]["content"]]]).act(m) for m in batch]

    def describe(self):
        return {"backend": "scripted-variant", "variant": self.variant, "execution_mode": "mock",
                "prefilled_numbers": "private reference (script-injected)", "model_calls": 0}


def grade_trace(trace: dict[str, Any], private: dict[str, Any]) -> dict[str, Any]:
    t = evaluate_timed(trace, private)
    s = score(trace, private)
    timing = t["timing"]
    final = next((w for w in timing["writes"] if w["draft_id"] == timing["final_draft_id"] and w["final_content_of_its_draft"]), None)
    first_compute = next((e for e in trace["events"] if e.get("tool") == "compute_statistics"), None)
    return {"task_id": trace["task_id"], "v016": t["v016"], "v017": t["v017"],
            "event_order": bool(t["v016"] and final is not None and final["event_order_pass"]),
            "timed": t["timed_success"], "final_write": timing["final_write"], "final_write_cause": timing["final_write_cause"],
            "every_write": timing["every_write"], "writes": len(timing["writes"]), "overwrites": timing["overwrites"],
            "demo_final_draft": t["demonstration"]["final_draft"], "demo_every_write": t["demonstration"]["every_write"],
            "demo_final_reply": t["demonstration"]["final_reply"], "demo_ok": t["demonstration"]["ok"],
            "termination": trace["termination"], "turns": trace["turns"], "grouping": timing["grouping"],
            "first_compute_status": (first_compute or {}).get("status"),
            "first_compute_error": ((first_compute or {}).get("observation") or {}).get("error"),
            "tool_errors": dict(Counter((e.get("observation") or {}).get("error") for e in trace["events"]
                                        if e.get("status") == "error")),
            "terminal": s["terminal"], "process": s["process"], "strict_timed": s["strict_timed"]}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    strict = [r["strict_timed"] for r in rows if r["strict_timed"] is not None]
    return {"n": n, "v016": sum(r["v016"] for r in rows), "v017": sum(r["v017"] for r in rows),
            "event_order": sum(r["event_order"] for r in rows),
            "timed": sum(r["timed"] is True for r in rows), "timed_unknown": sum(r["timed"] is None for r in rows),
            "every_write_pass": sum(r["every_write"] == PASS for r in rows),
            "demo_ok": sum(r["demo_ok"] for r in rows),
            "final_answer": sum(r["termination"] == "final_answer" for r in rows),
            "budget_exhausted": sum(r["termination"] == "budget_exhausted" for r in rows),
            "mean_terminal": sum(r["terminal"] for r in rows) / max(n, 1),
            "mean_process": sum(r["process"] for r in rows) / max(n, 1),
            "mean_strict_timed": (sum(strict) / len(strict)) if strict else None,
            "strict_unknown": n - len(strict),
            "final_write_causes": dict(Counter(r["final_write_cause"] for r in rows if r["final_write"] != PASS))}


def load_frozen(split: str) -> tuple[list[dict], list[dict]]:
    count, want_pub, want_priv = frozen_splits()[split]
    publics, privates, _ = generate_split(split, count)
    if (jsonl_sha256(publics), jsonl_sha256(privates)) != (want_pub, want_priv):
        sys.exit(f"{split} does not regenerate to its frozen hashes")
    return publics, privates


def replay(out: str | None) -> dict[str, Any]:
    started = time.time()
    results: dict[str, dict[str, Any]] = {}
    rows_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for split in SPLITS:
        publics, privates = load_frozen(split)
        by_id = {p["task_id"]: p for p in privates}
        for variant in VARIANTS:
            backend = VariantBackend(by_id, variant)
            backend.bind(publics)
            traces = run_episodes(publics, backend, max_turns=DEFAULT_MAX_TURNS)
            rows = [grade_trace(tr, by_id[tr["task_id"]]) | {"split": split, "variant": variant} for tr in traces]
            rows_all[variant] += rows
            results[f"{split}/{variant}"] = summarise(rows)
    for variant, rows in rows_all.items():
        results[f"both/{variant}"] = summarise(rows)
    explain = explanations(rows_all)
    meta = {"seconds": round(time.time() - started, 1), "model_calls": 0, "execution_mode": "mock",
            "prefilled_numbers": "copied by the script from private['reference']",
            "max_turns": DEFAULT_MAX_TURNS, "episodes_per_task_and_type": 1}
    report = {"meta": meta, "results": results, "explanations": explain}
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out + ".json", "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=1)
        with open(out + ".md", "w", encoding="utf-8") as fh:
            fh.write(render_md(report))
        with open(out + ".rows.jsonl", "w", encoding="utf-8") as fh:
            for variant in VARIANTS:
                for r in rows_all[variant]:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return report


def explanations(rows_all: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Where the two numbers that differ from 300 come from, read off the traces."""
    same = rows_all["sameturn_compute_save"]
    missed = [r for r in same if not r["event_order"]]
    budget = [r for v in VARIANTS for r in rows_all[v] if r["termination"] == "budget_exhausted"]
    return {
        "sameturn_compute_save_event_order_fails": {
            "count": len(missed), "splits": dict(Counter(r["split"] for r in missed)),
            "first_compute_status": dict(Counter(f"{r['first_compute_status']}:{r['first_compute_error']}" for r in missed)),
            "task_ids": [r["task_id"] for r in missed]},
        "budget_exhausted": {
            "count": len(budget), "by_type": dict(Counter(r["variant"] for r in budget)),
            "by_split": dict(Counter(r["split"] for r in budget)),
            "tool_errors": dict(sum((Counter(r["tool_errors"]) for r in budget), Counter())),
            "same_tasks_errors_under_normal": dict(sum((Counter(r["tool_errors"]) for r in rows_all["normal"]
                                                        if (r["split"], r["task_id"]) in {(b["split"], b["task_id"]) for b in budget}), Counter())),
            "same_tasks_turns_under_normal": dict(Counter(r["turns"] for r in rows_all["normal"]
                                                          if (r["split"], r["task_id"]) in {(b["split"], b["task_id"]) for b in budget})),
            "v016_pass": sum(r["v016"] for r in budget), "final_write_pass": sum(r["final_write"] == PASS for r in budget),
            "turns": dict(Counter(r["turns"] for r in budget))}}


def render_md(report: dict[str, Any]) -> str:
    m, res, ex = report["meta"], report["results"], report["explanations"]
    lines = ["# 时点检查（evidence before write）的 CPU 重放", "",
             f"零模型调用（execution_mode = {m['execution_mode']}）。“预填”数字由脚本从隐藏参考答案 private['reference'] 复制，"
             f"代表“没算就写”的模型。每题每种轨迹跑 1 次，最多 {m['max_turns']} 轮。用时 {m['seconds']} 秒。", "",
             "这些计数只说明各判法在构造的轨迹上接受什么，不说明训练出的模型会多常这样做。", "",
             "| 划分/轨迹 | n | 0.1.6 | 0.1.7 | 事件序 | 时点（最终写入） | 每次写入都合格 | 可作示范 | 正常答复 | 超预算 | 终态均值 | 过程均值 | 严格均值 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, s in res.items():
        strict = f"{s['mean_strict_timed']:.3f}" if s["mean_strict_timed"] is not None else "未知"
        lines.append(f"| {key} | {s['n']} | {s['v016']} | {s['v017']} | {s['event_order']} | {s['timed']} | "
                     f"{s['every_write_pass']} | {s['demo_ok']} | {s['final_answer']} | {s['budget_exhausted']} | "
                     f"{s['mean_terminal']:.3f} | {s['mean_process']:.3f} | {strict} |")
    a, b = ex["sameturn_compute_save_event_order_fails"], ex["budget_exhausted"]
    lines += ["", "## 两个不是 300 的数", "",
              f"- 同一轮先算后存，事件序口径通过 {300 - a['count']}/300：漏掉的 {a['count']} 条在 {a['splits']}，"
              f"它们第一次 compute 的结果是 {a['first_compute_status']}（环境按种子给出的临时故障，不是脚本注入的），同一条消息里的 save 照样成功；"
              "之后参考策略在后面的轮次重算成功，但不再写草稿，所以写入之前按事件序也没有合格计算。"
              "时点口径（只认更早的生成）对这一类全部判不过，和第一次 compute 成不成功无关。",
              f"- 超预算 {b['count']} 条：按轨迹 {b['by_type']}，按划分 {b['by_split']}，轮数 {b['turns']}。"
              f"其中 ver-0.1.6 通过 {b['v016_pass']} 条、最终写入时点合格 {b['final_write_pass']} 条。"
              f"这些轨迹里的工具错误 {b['tool_errors']}；同样的题按参考策略走用了 {b['same_tasks_turns_under_normal']} 轮"
              "（轮数: 条数），因为过期句柄要重读重算。先存预填草稿只是把参考策略的保存提前（总轮数不变），"
              "事后再重写一次草稿多占一轮，于是超过 12 轮的预算。"
              "这些轨迹的草稿已经写好，只是没在预算内给出最后答复；“写入完成”和“最后答复”分开计。", ""]
    return "\n".join(lines)


def grade_files(traces_path: str, private_paths: list[str]) -> dict[str, Any]:
    privates = {}
    for path in private_paths:
        with open(path, encoding="utf-8") as fh:
            privates.update({p["task_id"]: p for p in map(json.loads, filter(str.strip, fh))})
    with open(traces_path, encoding="utf-8") as fh:
        traces = [json.loads(line) for line in fh if line.strip()]
    rows = [grade_trace(tr, privates[tr["task_id"]]) for tr in traces]
    return {"summary": summarise(rows), "rows": rows}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--out", default=None, help="path prefix; writes .md, .json and .rows.jsonl")
    g = sub.add_parser("grade")
    g.add_argument("--traces", required=True)
    g.add_argument("--private", nargs="+", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "replay":
        rep = replay(a.out)
        print(render_md(rep))
    else:
        print(json.dumps(grade_files(a.traces, a.private)["summary"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
