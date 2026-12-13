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
    events are not taken on trust: the loop's message layout is replayed from the raw messages (and raw_outputs) and
    must give exactly the trace's events: the k-th assistant message is turn k, each of its tool calls has its tool
    reply right after it with the same tool name, the event has that turn, tool, arguments and the reply's content
    as its observation, the raw output parses to the same calls, and a final reply ends the messages and the episode.
    Any missing, extra or contradictory piece makes the grouping unknown. Explicit "generation" fields on such a
    trace must equal the turns the messages give, else unknown.
  - rl/trl_env.py traces whose tool events carry an explicit "generation" field (the driver marks generations, e.g.
    expert_episode), checked to be non-decreasing in event order. This is a declared protocol: trl_env's messages
    do not follow the loop's layout, so there is nothing to replay them against.
  - rl/trl_env.py traces without that field: trl_env numbers every call as its own turn, so two calls of one
    generation look like two generations. The grouping is reported unknown and no write can pass. It is never
    guessed.

Verdicts per write: "pass", "fail" (cause from lineage_check on the evidence the model could see) or "unknown" (the
grouping is unknown, the replay of the visible evidence was unverifiable, or the write says it overwrote a draft no
earlier write created). Unknown never counts as a pass. A trace missing events, messages or snapshots is unknown
(evaluate_timed) or refused (rl/rewards.score raises ValueError), never scored.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from evidenceloop.common import VERIFIER_VERSION, VERIFIER_VERSION_NEXT, to_decimal
from evidenceloop.env.tools import observation_text
from evidenceloop.harness.parser import parse_assistant_output
from evidenceloop.verify.lineage import lineage_check
from evidenceloop.verify.verifier import KNOWN_STATISTICS, evaluate, reply_check

TIMING_VERSION = "timed-0.2"  # 0.2: harness events replayed against the raw messages
PASS, FAIL, UNKNOWN, NONE = "pass", "fail", "unknown", "none"


def trace_problems(trace: dict[str, Any]) -> list[str]:
    """What a trace lacks to be checked at all (empty: nothing)."""
    problems = [f"no {key}" for key, kind in (("events", list), ("messages", list), ("init_snapshot", dict),
                                              ("final_snapshot", dict)) if not isinstance(trace.get(key), kind)]
    for key in ("init_snapshot", "final_snapshot"):
        if isinstance(trace.get(key), dict) and not isinstance(trace[key].get("reports"), dict):
            problems.append(f"no {key}.reports")
    return problems


def _is_trl(trace: dict[str, Any]) -> bool:
    return trace.get("execution_mode") == "trl" or (trace.get("backend") or {}).get("backend") == "trl"


def _harness_turns(trace: dict[str, Any]) -> tuple[list[int | None] | None, str]:
    """Replay harness/loop.py's message layout from the raw messages and check that it gives exactly the trace's
    events. Returns each event's turn (= generation), or (None, "unknown: ...") on the first missing or
    contradictory piece."""
    messages, events = trace["messages"], trace["events"]
    if len(messages) < 2 or messages[0].get("role") != "system" or messages[1].get("role") != "user":
        return None, "unknown: the messages do not start with the system prompt and the task"
    expected: list[tuple[Any, ...]] = []
    assistants: list[tuple[dict[str, Any], str]] = []  # (message, "calls" | "parse_error" | "final")
    i = 2
    while i < len(messages):
        message = messages[i]
        if message.get("role") != "assistant":
            return None, f"unknown: message {i} is a {message.get('role')} message where the loop puts an assistant message"
        if assistants and assistants[-1][1] == "final":
            return None, "unknown: messages continue after the final reply"
        turn = len(assistants) + 1
        calls = message.get("tool_calls")
        if calls:
            for j, call in enumerate(calls):
                reply = messages[i + 1 + j] if i + 1 + j < len(messages) else None
                fn = (call.get("function") or {}) if isinstance(call, dict) else {}
                if reply is None or reply.get("role") != "tool" or reply.get("name") != fn.get("name"):
                    return None, f"unknown: tool call {j + 1} of assistant message {i} has no matching tool reply"
                expected.append(("tool_call", turn, fn.get("name"), fn.get("arguments"), reply.get("content")))
            assistants.append((message, "calls"))
            i += 1 + len(calls)
        elif i + 1 < len(messages) and messages[i + 1].get("role") == "tool":
            if "invalid_tool_call" not in (messages[i + 1].get("content") or ""):
                return None, f"unknown: assistant message {i} has no tool call but is followed by a tool reply"
            expected.append(("parse_error", turn))
            assistants.append((message, "parse_error"))
            i += 2
        else:
            assistants.append((message, "final"))
            i += 1
    infra = [k for k, e in enumerate(events) if e.get("kind") == "infra_error"]
    if infra and infra != list(range(len(events) - len(infra), len(events))):
        return None, "unknown: an infra_error event is not at the end"
    body = events[:len(events) - len(infra)]
    if len(body) != len(expected):
        return None, f"unknown: {len(body)} events but the messages hold {len(expected)} tool calls and parse errors"
    for k, (event, want) in enumerate(zip(body, expected)):
        if event.get("kind") != want[0] or event.get("turn") != want[1]:
            return None, (f"unknown: event {k} ({event.get('kind')}, turn {event.get('turn')}) is not the messages' "
                          f"{want[0]} of turn {want[1]}")
        if want[0] != "tool_call":
            continue
        observation = event.get("observation")
        if event.get("tool") != want[2] or event.get("args") != want[3]:
            return None, f"unknown: event {k} is not the call the assistant message made"
        if not isinstance(observation, dict) or observation_text(observation) != want[4]:
            return None, f"unknown: event {k}'s observation is not the tool reply in the messages"
        if event.get("status") != ("error" if "error" in observation else "ok"):
            return None, f"unknown: event {k}'s status contradicts its observation"
    raw = trace.get("raw_outputs")
    if not isinstance(raw, list) or len(raw) != len(assistants):
        return None, "unknown: raw_outputs do not match the assistant messages one to one"
    for k, (text, (message, how)) in enumerate(zip(raw, assistants)):
        parsed = parse_assistant_output(text) if isinstance(text, str) else None
        if parsed is None or bool(parsed.error) != (how == "parse_error"):
            return None, f"unknown: raw output {k + 1} does not parse as its assistant message"
        made = [{"name": (c.get("function") or {}).get("name"), "arguments": (c.get("function") or {}).get("arguments")}
                for c in message.get("tool_calls") or []]
        if how != "parse_error" and parsed.calls != made:
            return None, f"unknown: raw output {k + 1} makes other calls than its assistant message"
    final = assistants[-1][0] if assistants and assistants[-1][1] == "final" else None
    if (trace.get("termination") == "final_answer") != (final is not None):
        return None, "unknown: the termination contradicts the messages"
    if final is not None and trace.get("final_message") != final.get("content"):
        return None, "unknown: final_message is not the last assistant message"
    if "turns" in trace and trace["turns"] != len(assistants):
        return None, f"unknown: turns is {trace['turns']}, the messages hold {len(assistants)} generations"
    return [e.get("turn") for e in events], "harness_turn"


def generation_ids(trace: dict[str, Any]) -> tuple[list[int | None] | None, str]:
    """The generation of every event, and where it came from; (None, reason) when it cannot be established."""
    if not isinstance(trace.get("events"), list):
        return None, "unknown: no events"
    events = trace["events"]
    calls = [e for e in events if e.get("kind") == "tool_call"]
    marked = [e for e in calls if "generation" in e]
    if _is_trl(trace):
        if not marked:
            return None, "unknown: rl/trl_env.py counts every call as a turn; one generation's calls cannot be told apart"
        if len(marked) != len(calls):
            return None, "unknown: only some tool events carry a generation"
        gens = [e["generation"] for e in calls]
        if any(not isinstance(g, int) or isinstance(g, bool) for g in gens) or any(b < a for a, b in zip(gens, gens[1:])):
            return None, "unknown: explicit generations are not non-decreasing integers"
        return [e.get("generation") for e in events], "explicit"
    if not isinstance(trace.get("messages"), list):
        return None, "unknown: no messages to check the events against"
    turns, how = _harness_turns(trace)
    if turns is None:
        return None, how
    if any("generation" in e and e["generation"] != e.get("turn") for e in events) or 0 < len(marked) < len(calls):
        return None, "unknown: explicit generations contradict the generations the messages give"
    return turns, how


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
    missing = trace_problems(trace)
    if missing:
        return _unchecked(f"unknown: the trace cannot be checked ({', '.join(missing)})", trace.get("termination"))
    events = trace["events"]
    gens, grouping = generation_ids(trace)
    init, final = trace["init_snapshot"]["reports"], trace["final_snapshot"]["reports"]
    created = set(init)  # drafts that exist before a write: the task's own, then each earlier successful write's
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
        elif record["overwrote"] and record["draft_id"] not in created:
            record.update(verdict=UNKNOWN, cause="unknown: this write overwrote a draft no earlier write created")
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
        created.add(record["draft_id"])
    # the last write to each draft id holds that draft's content; the verifier reads the newest draft
    last_per_draft = {w["draft_id"]: w for w in writes}
    for w in writes:
        w["final_content_of_its_draft"] = last_per_draft[w["draft_id"]] is w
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


def _unchecked(grouping: str, termination: Any) -> dict[str, Any]:
    return {"version": TIMING_VERSION, "grouping": grouping, "writes": [], "final_draft_id": None,
            "final_write": UNKNOWN, "final_write_cause": grouping, "every_write": UNKNOWN, "overwrites": 0,
            "final_reply": {"termination": termination, "final_answer": False, "budget_exhausted": False,
                            "reply_consistent": None}}


def evaluate_timed(trace: dict[str, Any], task_private: dict[str, Any]) -> dict[str, Any]:
    """ver-0.1.6, ver-0.1.7 and the timed check on one trace, unchanged verdicts side by side.

    timed_success: True only when ver-0.1.6 passes and the write holding the final draft passed the timed check;
    None when ver-0.1.6 passes but that write is unknown; False otherwise. (ver-0.1.6 plus a timed final write
    implies ver-0.1.7: the visible evidence is a subset of the episode's.)
    demonstration: can this trace serve as a training demonstration, part by part; `ok` needs all three True."""
    timing = timing_check(trace, task_private)
    if trace_problems(trace):  # the verifier itself needs these: nothing is scored, nothing passes
        return {"task_id": trace.get("task_id"), "v016": None, "v017": None, "timed_success": None, "timing": timing,
                "demonstration": {"final_draft": None, "every_write": None, "final_reply": False, "ok": False},
                "v016_failure": None, "v017_failure": None}
    v016 = evaluate(trace, task_private, VERIFIER_VERSION)
    v017 = evaluate(trace, task_private, VERIFIER_VERSION_NEXT)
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
