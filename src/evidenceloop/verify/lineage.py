"""Table lineage replay, used by ver-0.1.7.

ver-0.1.6 only compares the reported numbers with the reference. A filter that keeps the wrong rows
but whose statistic happens to land inside the tolerance passes it. This module rebuilds, from the
trace events and the private rows alone, which rows and units every table handle held, so the
verifier can ask a different question: was each reported number computed by the tools on exactly the
rows and units the rule asks for?

Shares no code with env/tools.py: its own predicate evaluation and unit factors. Every replayed step
is checked against the row count the environment reported; a mismatch makes that handle unverifiable
instead of guessing.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

from evidenceloop.common import to_decimal, within_tolerance

_VOLTS_PER_UNIT = {"V": Decimal(1), "mV": Decimal("0.001"), "uV": Decimal("0.000001")}
_NUMERIC_OPS = ("lt", "le", "gt", "ge")


class _Unverifiable(Exception):
    pass


def _args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise _Unverifiable("arguments are not JSON") from exc
    if not isinstance(raw, dict):
        raise _Unverifiable("arguments are not an object")
    return raw


def _keep(row: dict[str, Any], column: str, op: str, value: Any) -> bool:
    if column not in row:
        raise _Unverifiable(f"no column {column}")
    cell = row[column]
    if op in ("is_null", "not_null"):
        null = cell is None or (isinstance(cell, str) and cell.strip() == "")
        return null if op == "is_null" else not null
    if op in ("in", "not_in"):
        if isinstance(value, str):  # a list sent as a JSON string
            value = json.loads(value)
        if not isinstance(value, list):
            raise _Unverifiable("in/not_in without a list")
        return (cell in value) if op == "in" else (cell not in value)
    if op in ("eq", "ne"):
        return (cell == value) if op == "eq" else (cell != value)
    if op in _NUMERIC_OPS:
        left, right = to_decimal(cell), to_decimal(value)
        return {"lt": left < right, "le": left <= right, "gt": left > right, "ge": left >= right}[op]
    raise _Unverifiable(f"unknown op {op}")


def replay(trace: dict[str, Any], task_private: dict[str, Any]) -> list[dict[str, Any]]:
    """Every successful compute_statistics call with the table it read, as far as it can be rebuilt.

    Each item: {"turn", "column", "results", "source": (dataset_id, version) or None, "rows": list or None,
    "reason": why rows is None}."""
    return _replay(trace, task_private)[1]


def tables(trace: dict[str, Any], task_private: dict[str, Any]) -> list[dict[str, Any]]:
    """Every table handle the episode created, rebuilt the same way: {"source", "rows", "reason"}."""
    return list(_replay(trace, task_private)[0].values())


def _replay(trace: dict[str, Any], task_private: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    req = task_private["required"]
    known_rows = task_private["dataset_rows"]
    tables: dict[str, dict[str, Any]] = {}
    computes = []
    for ev in trace["events"]:
        if ev.get("kind") != "tool_call" or ev.get("status") != "ok":
            continue
        tool, obs = ev["tool"], ev["observation"]
        try:
            args = _args(ev.get("args"))
        except _Unverifiable as err:
            args, bad_args = {}, str(err)
        else:
            bad_args = None
        if tool == "read_dataset":
            source = (obs.get("dataset_id"), obs.get("version"))
            rows, reason = None, None
            if source[0] != req["dataset_id"] or source[1] not in known_rows:
                reason = f"read {source[0]}@{source[1]}, not a version the task's private rows hold"
            else:
                rows = [dict(r) for r in known_rows[source[1]]]
                if len(rows) != obs.get("row_count"):
                    rows, reason = None, "row count differs from the environment's"
            tables[obs["table_ref"]] = {"source": source, "rows": rows, "reason": reason}
            continue
        if tool not in ("filter_rows", "convert_units", "compute_statistics"):
            continue
        parent = tables.get(args.get("table_ref"))
        if parent is None:
            parent = {"source": None, "rows": None, "reason": bad_args or "input table never seen in this trace"}
        if tool == "compute_statistics":
            computes.append({"turn": ev.get("turn"), "column": args.get("column"), "results": obs.get("results") or {},
                             "source": parent["source"], "rows": parent["rows"], "reason": parent["reason"]})
            continue
        child = {"source": parent["source"], "rows": None, "reason": parent["reason"]}
        if parent["rows"] is not None:
            try:
                if tool == "filter_rows":
                    kept = [r for r in parent["rows"] if _keep(r, args["column"], args["op"], args.get("value"))]
                    if len(kept) != obs.get("row_count"):
                        raise _Unverifiable("filter row count differs from the environment's")
                    child["rows"] = kept
                else:
                    src, dst, column = args["from_unit"], args["to_unit"], args["column"]
                    factor = _VOLTS_PER_UNIT[src] / _VOLTS_PER_UNIT[dst]
                    rows, converted = [], 0
                    for r in parent["rows"]:
                        r = dict(r)
                        if r["unit"] == src:
                            r[column] = str(to_decimal(r[column]) * factor)
                            r["unit"] = dst
                            converted += 1
                        rows.append(r)
                    if converted != obs.get("converted_rows"):
                        raise _Unverifiable("converted row count differs from the environment's")
                    child["rows"] = rows
            except (_Unverifiable, KeyError, ValueError, json.JSONDecodeError) as err:
                child["reason"] = f"{tool} could not be replayed: {err}"
        tables[obs["table_ref"]] = child
    return tables, computes


def reference_rows(task_private: dict[str, Any]) -> set[str]:
    req = task_private["required"]
    exclude = set(task_private["protocol_rules"][req["protocol_version"]]["exclude_flags"])
    return {r["sample_id"] for r in task_private["dataset_rows"][req["dataset_version"]] if r["quality_flag"] not in exclude}


def lineage_check(trace: dict[str, Any], task_private: dict[str, Any], values: dict[str, Decimal]) -> dict[str, Any]:
    """Pass when every reported number equals (within tolerance) a result the tools computed on the column `value`
    of exactly the rule's rows of the required dataset version, with every row in V."""
    req = task_private["required"]
    target = (req["dataset_id"], req["dataset_version"])
    want = reference_rows(task_private)
    computes = replay(trace, task_private)
    qualifying, closest = [], None
    for c in computes:
        if c["rows"] is None or c["source"] != target or c["column"] != "value":
            continue
        ids = {r["sample_id"] for r in c["rows"]}
        units = sorted({r["unit"] for r in c["rows"]})
        if ids == want and units == ["V"]:
            qualifying.append(c)
        elif closest is None or len(ids ^ want) < len(closest["missing"]) + len(closest["extra"]):
            flags = {r["sample_id"]: r["quality_flag"] for r in task_private["dataset_rows"][req["dataset_version"]]}
            closest = {"turn": c["turn"], "missing": sorted(want - ids), "extra": sorted(ids - want),
                       "extra_flags": sorted({flags[i] for i in ids - want}),
                       "missing_flags": sorted({flags[i] for i in want - ids}), "units": units}
    unsupported = []
    for stat, value in values.items():
        if not any(stat in c["results"] and within_tolerance(value, to_decimal(c["results"][stat])) for c in qualifying):
            unsupported.append(stat)
    if not values:
        cause = "no_report"
    elif not unsupported:
        cause = None
    elif qualifying:
        cause = "copied_wrong"  # the right table was computed, the report holds other numbers
    elif closest is None:
        cause = "no_compute_on_required_dataset" if not any(c["source"] == target for c in computes) else "unverifiable"
    elif closest["missing"] or closest["extra"]:
        cause = "wrong_rows"
    else:
        cause = "wrong_units"
    return {
        "lineage_pass": bool(values) and not unsupported,
        "cause": cause,
        "unsupported_statistics": unsupported,
        "computes": len(computes),
        "computes_on_rule_rows": len(qualifying),
        "closest_wrong_table": closest,
        "unverifiable": sorted({c["reason"] for c in computes if c["rows"] is None and c["reason"]}),
    }
