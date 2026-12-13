"""Three explicit reward modes for EvidenceLoop, one scoring path for training and evaluation.

  terminal       the verifier's task_success, 0 or 1 (ver-0.1.7 by default). Formerly "binary".
  process        terminal + the potential-based process score of rl/shaping.py (docs/rl-reward.md). Formerly "shaped".
  strict_timed   success only when ver-0.1.7 passes AND every successful save_draft wrote numbers supported by a
                 qualifying compute the model saw in an earlier generation (verify/timing.py). Then the process
                 score, except that the draft milestone is withheld when any write was not timely evidenced.
                 Save-then-compute, compute and save in one generation, and overwriting an unevidenced draft with
                 computed numbers all fail it: at most LAMBDA * 0.8 = 0.4, against 1.5 for the reference.
                 Needs the real generation of each call. Where that is unknown (rl/trl_env.py driven by TRL, which
                 does not tell the environment which calls one generation made) it raises TimingUnknown instead of
                 returning a number, so it cannot pass by accident.

Bounds for every mode: a success scores at least 1 - 3 * 0.05 = 0.85, a failure at most 0.5 (process modes) or 0.
"""

from __future__ import annotations

from typing import Any

from evidenceloop.common import VERIFIER_VERSION, VERIFIER_VERSION_NEXT
from evidenceloop.rl.shaping import LAMBDA, MILESTONES, episode_return
from evidenceloop.verify.timing import PASS, timing_check, trace_problems
from evidenceloop.verify.verifier import evaluate

MODES = ("terminal", "process", "strict_timed")
ALIASES = {"binary": "terminal", "shaped": "process"}


class TimingUnknown(RuntimeError):
    """strict_timed was asked for on a trace whose generation grouping is unknown."""


def canonical(mode: str) -> str:
    mode = ALIASES.get(mode, mode)
    if mode not in MODES:
        raise ValueError(f"reward must be one of {MODES} (or {sorted(ALIASES)})")
    return mode


def score(trace: dict[str, Any], task_private: dict[str, Any], verifier: str = VERIFIER_VERSION_NEXT) -> dict[str, Any]:
    """All three rewards and the verdicts behind them. strict_timed is None when the grouping is unknown. A trace
    missing events, messages or snapshots is refused (ValueError): no mode scores it."""
    missing = trace_problems(trace)
    if missing:
        raise ValueError(f"cannot score a trace with {', '.join(missing)}")
    verdict = evaluate(trace, task_private, verifier)
    v016 = verdict if verifier == VERIFIER_VERSION else evaluate(trace, task_private, VERIFIER_VERSION)
    v017 = verdict if verifier == VERIFIER_VERSION_NEXT else evaluate(trace, task_private, VERIFIER_VERSION_NEXT)
    ret = episode_return(trace, task_private, verdict["task_success"])
    timing = timing_check(trace, task_private)
    strict = None
    strict_success = None
    if not timing["grouping"].startswith("unknown"):
        strict_success = bool(v017["task_success"] and timing["final_write"] == PASS and timing["every_write"] == PASS)
        withheld = (ret["milestones"]["draft_cites_required"] and timing["every_write"] != PASS)
        phi = ret["phi_end"] - (MILESTONES["draft_cites_required"] if withheld else 0.0)
        strict = float(strict_success) + LAMBDA * phi - sum(ret["penalties"].values())
    return {"terminal": float(verdict["task_success"]), "process": ret["return"], "strict_timed": strict,
            "strict_success": strict_success, "verifier_version": verifier, "v016": v016["task_success"],
            "v017": v017["task_success"], "timing": timing, "verdict": verdict, "shaping": ret}


def reward(trace: dict[str, Any], task_private: dict[str, Any], mode: str, verifier: str = VERIFIER_VERSION_NEXT) -> float:
    """One scalar for one mode. strict_timed raises TimingUnknown rather than guess the grouping."""
    mode = canonical(mode)
    result = score(trace, task_private, verifier)
    if result[mode] is None:
        raise TimingUnknown(f"strict_timed needs each call's generation; {result['timing']['grouping']}")
    return result[mode]
