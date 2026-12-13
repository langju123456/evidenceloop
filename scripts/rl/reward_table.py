"""Return of the scripted reference and of each of the 19 scripted wrong behaviours, per split (CPU, a few seconds).

  python scripts/rl/reward_table.py --splits test_ood test_id validation --out reports/rl/reward_table.md
"""

from __future__ import annotations

import argparse
import json
import os

from evidenceloop.harness.scripted import CORRUPTIONS
from evidenceloop.rl import trl_env as T


def _calls(ep):
    return [(e["tool"], {k: v for k, v in e["args"].items() if k != "notes"}) for e in ep["trace"]["events"]]


def table(split: str, root: str) -> list[dict]:
    T.configure(f"{root}/{split}.public.jsonl", f"{root}/{split}.private.jsonl")
    ids = list(T._TASKS)
    refs = {t: T.expert_episode(t) for t in ids}
    rows = [{"behaviour": "reference", "n": len(ids), "success": sum(r["score"]["binary"] for r in refs.values()),
             "mean_return": sum(r["reward"] for r in refs.values()) / len(ids), "max_return": max(r["reward"] for r in refs.values()),
             "same_calls_as_reference": len(ids), "below_reference": 0, "equal_with_other_calls": 0}]
    for c in CORRUPTIONS:
        eps = {t: T.expert_episode(t, c) for t in ids}
        same = sum(_calls(eps[t]) == _calls(refs[t]) for t in ids)
        below = sum(eps[t]["reward"] < refs[t]["reward"] for t in ids)
        tie_other = sum(eps[t]["reward"] == refs[t]["reward"] and _calls(eps[t]) != _calls(refs[t]) for t in ids)
        above = sum(eps[t]["reward"] > refs[t]["reward"] for t in ids)
        assert above == 0, (split, c)
        rows.append({"behaviour": c, "n": len(ids), "success": sum(e["score"]["binary"] for e in eps.values()),
                     "mean_return": sum(e["reward"] for e in eps.values()) / len(ids),
                     "max_return": max(e["reward"] for e in eps.values()),
                     "same_calls_as_reference": same, "below_reference": below, "equal_with_other_calls": tie_other})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["test_ood", "test_id", "validation"])
    ap.add_argument("--root", default="data/tasks/gen-0.2.1")
    ap.add_argument("--out", default="reports/rl/reward_table.md")
    a = ap.parse_args()
    lines = ["# 参考策略和 19 种脚本错误行为的回报（ver-0.1.7 判分 + 过程分）", "",
             "由 `scripts/rl/reward_table.py` 生成。回报 = 成功(0/1) + 0.5 ×(Φ终 − Φ始) − 惩罚。",
             "“调用相同”指工具调用序列与参考完全相同（不比较 notes 自由文本）；这类任务上错误注入没有改变任何行为，回报必然相同。", ""]
    data = {}
    for split in a.splits:
        rows = table(split, a.root)
        data[split] = rows
        lines += [f"## {split}（{rows[0]['n']} 个任务）", "",
                  "| 行为 | 成功数 | 平均回报 | 最高回报 | 调用与参考相同 | 低于参考 | 调用不同但回报相同 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['behaviour']} | {r['success']:.0f} | {r['mean_return']:.3f} | {r['max_return']:.2f} | "
                         f"{r['same_calls_as_reference']} | {r['below_reference']} | {r['equal_with_other_calls']} |")
        lines.append("")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    with open(a.out.replace(".md", ".json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
