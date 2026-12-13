"""Grade the same trajectories with two verifier versions and report what changes per row.

Reads traces (el run's traces.jsonl), not evals: ver-0.1.7 needs the events. Nothing is written back
to any frozen file; the old evals stay as they are.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from evidenceloop.common import VERIFIER_VERSION, VERIFIER_VERSION_NEXT
from evidenceloop.verify.verifier import evaluate


def regrade(rows: dict[str, dict[Any, list[dict[str, Any]] | None]], privates: dict[str, dict[str, Any]],
            old: str = VERIFIER_VERSION, new: str = VERIFIER_VERSION_NEXT) -> list[dict[str, Any]]:
    """One record per (row, seed): counts under both versions and every task whose verdict flips."""
    out = []
    for arm, seeds in rows.items():
        for seed, traces in seeds.items():
            if traces is None:
                out.append({"row": arm, "seed": seed, "missing": True})
                continue
            known = [t for t in traces if t["task_id"] in privates]
            n_old = n_new = 0
            flips = []
            causes: Counter = Counter()
            for trace in known:
                private = privates[trace["task_id"]]
                a, b = evaluate(trace, private, old), evaluate(trace, private, new)
                n_old += a["task_success"]
                n_new += b["task_success"]
                if a["task_success"] != b["task_success"]:
                    lineage = b.get("lineage") or {}
                    cause = lineage.get("cause") or (b["failure"] or {}).get("primary")
                    causes[cause] += 1
                    flips.append({"task_id": trace["task_id"], "old": a["task_success"], "new": b["task_success"],
                                  "cause": cause, "closest_wrong_table": lineage.get("closest_wrong_table")})
            out.append({"row": arm, "seed": seed, "n": len(known), "skipped": len(traces) - len(known),
                        "success_old": n_old, "success_new": n_new, "flips": flips, "causes": dict(causes)})
    return out


def render(records: list[dict[str, Any]], title: str, old: str = VERIFIER_VERSION, new: str = VERIFIER_VERSION_NEXT) -> str:
    lines = [f"# {title}", "",
             f"同一批轨迹，用 {old} 和 {new} 各判一次。{new} 多一项检查：报告里的每个数，都必须是工具在“规则要求的那些行、"
             "全部换成 V 之后”的表上算出来的（表的来历按轨迹重放，和环境报的行数对不上就不认）。", "",
             f"| 行 | 种子 | 题数 | {old} 成功 | {new} 成功 | 变化 | 翻转的原因 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in records:
        seed = "" if r["seed"] is None else r["seed"]
        if r.get("missing"):
            lines.append(f"| {r['row']} | {seed} | 没跑 |  |  |  |  |")
            continue
        delta = r["success_new"] - r["success_old"]
        causes = "；".join(f"{k} {v}" for k, v in sorted(r["causes"].items())) or "无"
        lines.append(f"| {r['row']} | {seed} | {r['n']} | {r['success_old']} | {r['success_new']} | {delta:+d} | {causes} |")
    flipped = [(r["row"], r["seed"], f) for r in records if not r.get("missing") for f in r["flips"]]
    if flipped:
        lines += ["", "## 翻转的题", "", "| 行 | 种子 | 题 | 旧 → 新 | 原因 | 多出的行（标记） | 少了的行（标记） | 单位 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for arm, seed, f in flipped:
            w = f["closest_wrong_table"] or {}
            lines.append(f"| {arm} | {'' if seed is None else seed} | {f['task_id']} | {f['old']} → {f['new']} | {f['cause']} | "
                         f"{len(w.get('extra', []))}（{','.join(w.get('extra_flags', []))}） | "
                         f"{len(w.get('missing', []))}（{','.join(w.get('missing_flags', []))}） | {','.join(w.get('units', []))} |")
    skipped = sum(r.get("skipped", 0) for r in records)
    if skipped:
        lines += ["", f"有 {skipped} 条轨迹的题不在给的 private 文件里，没有判。"]
    return "\n".join(lines) + "\n"
