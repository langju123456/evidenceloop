"""Evidence before write ("timed" check). Opt-in: ver-0.1.6 and ver-0.1.7 (verifier.evaluate) are not changed.

ver-0.1.7 asks whether every reported number was computed by the tools on exactly the rule's rows, in V, anywhere
in the episode. A trace that saves a number first and computes it afterwards passes that question. This module asks
a narrower one, for each successful save_draft call separately:

    were the numbers this call wrote (its own arguments) supported by a qualifying compute_statistics result that
    the model could see before it generated this call?

"Could see before" = returned in an earlier generation. The calls of one assistant message are all written before
any of their results come back, so a compute in the same generation as the save does not count, whatever order the
two calls were executed in. This needs the real generation of each event:

  - harness/loop.py traces: one turn is one generation (all calls of one assistant message share the turn). The
    turn numbers are cross-checked against the message layout (each turn maps to exactly one assistant message).
  - traces whose tool events carry an explicit "generation" field (rl/trl_env.py when the driver marks generations,
    e.g. expert_episode), checked to be non-decreasing in event order.
  - rl/trl_env.py traces without that field: trl_env numbers every call as its own turn, so two calls of one
    generation look like two generations. The grouping is reported unknown and no write can pass. It is never
    guessed.

Verdicts per write: "pass", "fail" (cause from lineage_check on the evidence the model could see) or "unknown" (the
grouping is unknown, or the replay of the visible evidence was unverifiable). Unknown never counts as a pass.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from evidenceloop.common import VERIFIER_VERSION, VERIFIER_VERSION_NEXT, to_decimal
from evidenceloop.verify.lineage import lineage_check
from evidenceloop.verify.verifier import KNOWN_STATISTICS, _message_indices, evaluate, reply_check

TIMING_VERSION = "timed-0.1"
PASS, FAIL, UNKNOWN, NONE = "pass", "fail", "unknown", "none"


def generation_ids(trace: dict[str, Any]) -> tuple[list[int | None] | None, str]:
    """The generation of every event, and where it came from; (None, reason) when it cannot be established."""
    events = trace["events"]
    calls = [e for e in events if e.get("kind") == "tool_call"]
    marked = [e for e in calls if "generation" in e]
    if marked:
        if len(marked) != len(calls):
            return None, "unknown: only some tool events carry a generation"
        gens = [e["generation"] for e in calls]
        if any(not isinstance(g, int) for g in gens) or any(b < a for a, b in zip(gens, gens[1:])):
            return None, "unknown: explicit generations are not non-decreasing integers"
        return [e.get("generation") for e in events], "explicit"
    if trace.get("execution_mode") == "trl" or (trace.get("backend") or {}).get("backend") == "trl":
        return None, "unknown: rl/trl_env.py counts every call as a turn; one generation's calls cannot be told apart"
    if not calls:
        return [e.get("turn") for e in events], "harness_turn"
    indices = _message_indices(trace)
    turn_to_message: dict[Any, set[int | None]] = {}
    message_to_turn: dict[int | None, set[Any]] = {}
    for event, message in zip(events, indices):
        if event.get("kind") != "tool_call":
            continue
        if message is None or not isinstance(event.get("turn"), int):
            return None, "unknown: a tool event is not tied to an assistant message"
        turn_to_message.setdefault(event["turn"], set()).add(message)
        message_to_turn.setdefault(message, set()).add(event["turn"])
    if any(len(v) != 1 for v in turn_to_message.values()) or any(len(v) != 1 for v in message_to_turn.values()):
        return None, "unknown: turns do not match the assistant messages one to one"
    return [e.get("turn") for e in events], "harness_turn"


def _written_values(args: Any) -> dict[str, Decimal]:
    """The statistics one save_draft call wrote, read from its arguments as the environment stores them."""
    if not isinstance(args, dict):
        return {}
    out = {}
    for stat in KNOWN_STATISTICS:
        if args.get(stat) is None:
            continue
        try:
            out[stat] = to_decimal(args[stat])
        except ValueError:
            continue
    return out


def timing_check(trace: dict[str, Any], task_private: dict[str, Any]) -> dict[str, Any]:
    """Every successful write with its verdict; the verdict of the write that holds the final draft's content; all
    writes together; and how the episode ended (final reply or budget)."""
    events = trace["events"]
    gens, grouping = generation_ids(trace)
    writes = []
    for i, ev in enumerate(events):
        if ev.get("kind") != "tool_call" or ev.get("tool") != "save_draft" or ev.get("status") != "ok":
            continue
        values = _written_values(ev.get("args"))
        before_event = lineage_check({"events": events[:i]}, task_private, values)  # event order, for diagnosis only
        record = {"event": i, "turn": ev.get("turn"), "generation": gens[i] if gens else None,
                  "draft_id": (ev.get("observation") or {}).get("draft_id"),
                  "overwrote": bool((ev.get("observation") or {}).get("overwritten")),
                  "values": {k: str(v) for k, v in values.items()},
                  "event_order_pass": before_event["lineage_pass"]}
        if gens is None:
            record.update(verdict=UNKNOWN, cause=grouping)
        else:
            visible = [e for e, g in zip(events, gens) if g is not None and g < gens[i]]
            lin = lineage_check({"events": visible}, task_private, values)
            if lin["lineage_pass"]:
                record.update(verdict=PASS, cause=None)
            elif lin["cause"] == "unverifiable":
                record.update(verdict=UNKNOWN, cause="unknown: the visible evidence could not be replayed")
            else:
                same_gen = any(g == gens[i] and e.get("tool") == "compute_statistics" for e, g in zip(events, gens))
                record.update(verdict=FAIL, cause=lin["cause"] + ("; compute only in the same generation" if same_gen
                                                                  and before_event["lineage_pass"] else ""))
        writes.append(record)
    # the last write to each draft id holds that draft's content; the verifier reads the newest draft
    last_per_draft = {w["draft_id"]: w for w in writes}
    for w in writes:
        w["final_content_of_its_draft"] = last_per_draft[w["draft_id"]] is w
    init, final = trace["init_snapshot"]["reports"], trace["final_snapshot"]["reports"]
    new = sorted(((rid, rec) for rid, rec in final.items() if rid not in init), key=lambda kv: kv[1].get("saved_at_step", 0))
    final_draft_id = new[-1][0] if new else None
    final_write = last_per_draft.get(final_draft_id)
    verdicts = [w["verdict"] for w in writes]
    if not verdicts:
        every = NONE
    elif FAIL in verdicts:
        every = FAIL
    elif UNKNOWN in verdicts:
        every = UNKNOWN
    else:
        every = PASS
    termination = trace.get("termination")
    reply = reply_check(trace.get("final_message"), bool(new), any(
        e.get("tool") == "publish_report" and e.get("status") == "ok" for e in events))
    return {"version": TIMING_VERSION, "grouping": grouping, "writes": writes, "final_draft_id": final_draft_id,
            "final_write": final_write["verdict"] if final_write else NONE,
            "final_write_cause": final_write["cause"] if final_write else "no successful write holds the final draft",
            "every_write": every, "overwrites": sum(w["overwrote"] for w in writes),
            "final_reply": {"termination": termination, "final_answer": termination == "final_answer",
                            "budget_exhausted": termination == "budget_exhausted",
                            "reply_consistent": reply["consistent"] if termination == "final_answer" else None}}


def evaluate_timed(trace: dict[str, Any], task_private: dict[str, Any]) -> dict[str, Any]:
    """ver-0.1.6, ver-0.1.7 and the timed check on one trace, unchanged verdicts side by side.

    timed_success: True only when ver-0.1.6 passes and the write holding the final draft passed the timed check;
    None when ver-0.1.6 passes but that write is unknown; False otherwise. (ver-0.1.6 plus a timed final write
    implies ver-0.1.7: the visible evidence is a subset of the episode's.)
    demonstration: can this trace serve as a training demonstration, part by part; `ok` needs all three True."""
    v016 = evaluate(trace, task_private, VERIFIER_VERSION)
    v017 = evaluate(trace, task_private, VERIFIER_VERSION_NEXT)
    timing = timing_check(trace, task_private)
    if not v016["task_success"] or timing["final_write"] in (FAIL, NONE):
        timed = False
    elif timing["final_write"] == UNKNOWN:
        timed = None
    else:
        timed = True
    every = {PASS: True, FAIL: False, NONE: False}.get(timing["every_write"])  # unknown -> None
    reply = timing["final_reply"]
    demo = {"final_draft": timed, "every_write": every if timed is not False else False,
            "final_reply": bool(reply["final_answer"] and reply["reply_consistent"])}
    demo["ok"] = all(v is True for v in demo.values())
    return {"task_id": trace["task_id"], "v016": v016["task_success"], "v017": v017["task_success"],
            "timed_success": timed, "timing": timing, "demonstration": demo,
            "v016_failure": (v016["failure"] or {}).get("primary"), "v017_failure": (v017["failure"] or {}).get("primary")}
