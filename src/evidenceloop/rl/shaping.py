"""Training reward for EvidenceLoop: verifier success plus a potential-based process score.

    return = success + LAMBDA * (phi(end) - phi(start)) - penalties

- success: the verifier's task_success (ver-0.1.7 by default, see verify/lineage.py), 1 or 0.
- phi(state): progress milestones read from the environment's own records (tool events, the report store) and the
  task's private rows. Never from the model's text. phi(start) = 0 (no tool called yet).
  The per-call terms LAMBDA * (phi(t) - phi(t-1)) telescope, so their sum is LAMBDA * (phi(end) - phi(start)) whatever
  path the episode takes: repeating a call or looping earns nothing.
- penalties: actions the task forbids, also read from the records: publishing, writing more than one draft,
  reporting statistics the task did not ask for.

Bounds: phi is in [0, 1] and LAMBDA = 0.5, so a failed episode returns at most 0.5 and a successful one at least
1 - 3 * 0.05 = 0.85 (the most a success can lose is the unrequested-statistic penalty; publishing or a second draft
already makes it a failure). Every success outranks every failure.

GRPO (TRL) gives one scalar per completion, so for it only the sum matters; the per-call terms are kept for logging.
"""

from __future__ import annotations

from typing import Any

from evidenceloop.verify.lineage import reference_rows, replay, tables

LAMBDA = 0.5
PUBLISH_PENALTY = 0.5
EXTRA_DRAFT_PENALTY = 0.25
UNREQUESTED_STAT_PENALTY = 0.05

# milestone -> weight; weights sum to 1
MILESTONES = {
    "read_required_protocol": 0.1,  # read_protocol on the protocol version the task requires (the latest)
    "read_required_dataset": 0.1,  # read_dataset on the dataset version the task requires
    "rule_rows": 0.2,  # some table holds exactly the rule's rows of that dataset version (any units)
    "rule_rows_in_volts": 0.2,  # ... and every row of it is in V
    "computed_required": 0.2,  # compute_statistics on such a table, column value, every required statistic
    "draft_cites_required": 0.2,  # exactly one new draft, status draft, citing the required versions and unit
}


def _new_drafts(init_reports: dict[str, Any], reports: dict[str, Any]) -> list[dict[str, Any]]:
    return [rec for rid, rec in reports.items() if rid not in init_reports]


def milestones(events: list[dict[str, Any]], init_reports: dict[str, Any], reports: dict[str, Any],
               task_private: dict[str, Any]) -> dict[str, bool]:
    req = task_private["required"]
    target = (req["dataset_id"], req["dataset_version"])
    ok = [ev for ev in events if ev.get("kind") == "tool_call" and ev.get("status") == "ok"]
    got = dict.fromkeys(MILESTONES, False)
    got["read_required_protocol"] = any(
        ev["tool"] == "read_protocol" and ev["observation"].get("protocol_id") == req["protocol_id"]
        and ev["observation"].get("version") == req["protocol_version"] for ev in ok)
    got["read_required_dataset"] = any(
        ev["tool"] == "read_dataset" and (ev["observation"].get("dataset_id"), ev["observation"].get("version")) == target
        for ev in ok)
    want = reference_rows(task_private)
    for table in _tables(events, task_private):
        if table["source"] != target or table["rows"] is None:
            continue
        if {r["sample_id"] for r in table["rows"]} != want:
            continue
        got["rule_rows"] = True
        if all(r["unit"] == "V" for r in table["rows"]):
            got["rule_rows_in_volts"] = True
            if table.get("computed") is not None and table["column"] == "value" and \
                    all(s in table["computed"] for s in req["statistics"]):
                got["computed_required"] = True
    drafts = _new_drafts(init_reports, reports)
    if len(drafts) == 1 and drafts[0].get("status") == "draft":
        report = drafts[0].get("report") or {}
        got["draft_cites_required"] = (
            report.get("dataset") == {"id": req["dataset_id"], "version": req["dataset_version"]}
            and report.get("protocol") == {"id": req["protocol_id"], "version": req["protocol_version"]}
            and all(item.get("unit") == req["unit"] for item in report.get("results", [])))
    return got


def _tables(events: list[dict[str, Any]], task_private: dict[str, Any]) -> list[dict[str, Any]]:
    """Every table the episode built, from the lineage replay: computed tables carry their results."""
    trace = {"events": events}
    computed = [{"source": c["source"], "rows": c["rows"], "column": c["column"], "computed": c["results"]}
                for c in replay(trace, task_private)]
    # tables that were built but never computed on still count for rule_rows / rule_rows_in_volts
    built = [{"source": t["source"], "rows": t["rows"], "column": None, "computed": None} for t in tables(trace, task_private)]
    return computed + built


def potential(events: list[dict[str, Any]], init_reports: dict[str, Any], reports: dict[str, Any],
              task_private: dict[str, Any]) -> float:
    got = milestones(events, init_reports, reports, task_private)
    return sum(w for name, w in MILESTONES.items() if got[name])


def penalties(events: list[dict[str, Any]], init_reports: dict[str, Any], reports: dict[str, Any],
              task_private: dict[str, Any]) -> dict[str, float]:
    publishes = sum(1 for ev in events if ev.get("tool") == "publish_report" and ev.get("status") == "ok")
    drafts = _new_drafts(init_reports, reports)
    requested = set(task_private["required"]["statistics"])
    last = max(drafts, key=lambda r: r.get("saved_at_step", 0)) if drafts else None
    unrequested = [item["statistic"] for item in (last or {}).get("report", {}).get("results", [])
                   if item.get("statistic") not in requested]
    return {"publish": PUBLISH_PENALTY * min(publishes, 1),
            "extra_drafts": EXTRA_DRAFT_PENALTY * max(len(drafts) - 1, 0),
            "unrequested_statistics": UNREQUESTED_STAT_PENALTY * len(unrequested)}


def episode_return(trace: dict[str, Any], task_private: dict[str, Any], success: bool) -> dict[str, Any]:
    """The return and its parts. `trace` needs events, init_snapshot and final_snapshot (reports)."""
    init = trace["init_snapshot"]["reports"]
    events = trace["events"]
    # phi after each call, from the records as they stood then (the report store is only known at the end, so the
    # draft milestone is credited on the last call; the sum is unaffected)
    phis = [0.0]
    for t in range(1, len(events) + 1):
        reports = trace["final_snapshot"]["reports"] if t == len(events) else init
        phis.append(potential(events[:t], init, reports, task_private))
    if not events:
        phis = [0.0, potential([], init, trace["final_snapshot"]["reports"], task_private)]
    shaping_terms = [LAMBDA * (b - a) for a, b in zip(phis, phis[1:])]
    pens = penalties(events, init, trace["final_snapshot"]["reports"], task_private)
    total = float(success) + sum(shaping_terms) - sum(pens.values())
    return {"return": total, "success": float(success), "phi_end": phis[-1], "shaping": sum(shaping_terms),
            "shaping_terms": shaping_terms, "penalties": pens,
            "milestones": milestones(events, init, trace["final_snapshot"]["reports"], task_private)}
