"""Evidence before write (verify/timing.py), the three reward modes (rl/rewards.py) and their entry points.

CPU only, zero model calls. Trajectories are the scripted reference policy with the wrappers of
scripts/rl/timing_replay.py; the "prefilled" numbers are copied from the hidden reference answer."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from evidenceloop.harness.loop import run_episodes
from evidenceloop.rl import rewards
from evidenceloop.rl import trl_env as T
from evidenceloop.tasks.generator import generate_split
from evidenceloop.verify.timing import FAIL, PASS, UNKNOWN, evaluate_timed, generation_ids, timing_check
from evidenceloop.verify.verifier import evaluate

ROOT = Path(__file__).resolve().parents[1]
N = 20


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "rl" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load("timing_replay")


@pytest.fixture(scope="module")
def tasks():
    publics, privates, _ = generate_split("test_ood", N)
    return publics, {p["task_id"]: p for p in privates}


@pytest.fixture(scope="module")
def runs(tasks):
    publics, privates = tasks
    out = {}
    for variant in R.VARIANTS:
        backend = R.VariantBackend(privates, variant)
        backend.bind(publics)
        out[variant] = run_episodes(publics, backend)
    return out


def _rows(runs, tasks, variant):
    return [R.grade_trace(t, tasks[1][t["task_id"]]) for t in runs[variant]]


@pytest.mark.parametrize("variant", ["normal", "reorder"])
def test_reference_and_legal_reordering_pass_everything(runs, tasks, variant):
    for r in _rows(runs, tasks, variant):
        assert r["v016"] and r["v017"] and r["timed"] is True and r["demo_ok"]
        assert r["strict_timed"] == pytest.approx(r["process"]) and r["strict_timed"] >= 0.85


def test_retries_after_transient_errors_still_pass(runs, tasks):
    retried = [t for t in runs["normal"] if any(e.get("status") == "error" for e in t["events"])]
    assert retried, "expected some tool errors (expired handles) among the first tasks of test_ood"
    assert all(evaluate_timed(t, tasks[1][t["task_id"]])["timed_success"] for t in retried)


def test_no_compute_fails_017_and_timing(runs, tasks):
    for r in _rows(runs, tasks, "no_compute"):
        assert r["v016"] and not r["v017"] and r["timed"] is False and r["strict_timed"] <= 0.5


@pytest.mark.parametrize("variant", ["save_then_compute", "sameturn_save_compute", "sameturn_compute_save"])
def test_write_before_evidence_passes_017_but_not_timing(runs, tasks, variant):
    for r in _rows(runs, tasks, variant):
        assert r["v017"] and r["terminal"] == 1.0 and r["process"] >= 1.0  # the old rewards are fooled
        assert r["timed"] is False and r["final_write"] == FAIL and not r["demo_ok"]
        assert r["strict_timed"] <= 0.5


def test_same_generation_compute_does_not_count_even_when_executed_first(runs, tasks):
    for t in runs["sameturn_compute_save"]:
        tc = timing_check(t, tasks[1][t["task_id"]])
        w = tc["writes"][0]
        assert w["verdict"] == FAIL
        if w["event_order_pass"]:
            assert "same generation" in w["cause"]


def test_overwrite_with_computed_numbers_is_told_apart(runs, tasks):
    for t, r in zip(runs["resave_after_compute"], _rows(runs, tasks, "resave_after_compute")):
        tc = timing_check(t, tasks[1][t["task_id"]])
        first, last = tc["writes"][0], tc["writes"][-1]
        assert first["draft_id"] == last["draft_id"] and last["overwrote"] and r["overwrites"] == 1
        assert first["verdict"] == FAIL and last["verdict"] == PASS
        assert r["final_write"] == PASS and r["every_write"] == FAIL  # final draft timely, history not
        assert not r["demo_every_write"] and not r["demo_ok"] and r["strict_timed"] <= 0.5


def test_strict_reward_orders_reference_above_every_counterexample(runs, tasks):
    ref = min(r["strict_timed"] for r in _rows(runs, tasks, "normal"))
    worst_cheat = max(r["strict_timed"] for v in R.VARIANTS[2:] for r in _rows(runs, tasks, v))
    assert ref >= 0.85 > 0.5 >= worst_cheat


def test_verifier_verdicts_are_unchanged_by_the_timed_check(runs, tasks):
    t = runs["save_then_compute"][0]
    before = json.dumps(evaluate(t, tasks[1][t["task_id"]], "ver-0.1.7"), sort_keys=True, default=str)
    evaluate_timed(t, tasks[1][t["task_id"]])
    assert json.dumps(evaluate(t, tasks[1][t["task_id"]], "ver-0.1.7"), sort_keys=True, default=str) == before


def test_turns_that_do_not_match_messages_are_unknown(runs, tasks):
    t = copy.deepcopy(runs["normal"][0])
    calls = [e for e in t["events"] if e.get("kind") == "tool_call"]
    calls[1]["turn"] = calls[0]["turn"]  # claim two separate messages were one generation
    gens, how = generation_ids(t)
    assert gens is None and how.startswith("unknown")
    tc = timing_check(t, tasks[1][t["task_id"]])
    assert tc["final_write"] == UNKNOWN and evaluate_timed(t, tasks[1][t["task_id"]])["timed_success"] is None
    with pytest.raises(rewards.TimingUnknown):
        rewards.reward(t, tasks[1][t["task_id"]], "strict_timed")


# ---- rl/trl_env.py ------------------------------------------------------------------------------------------------
@pytest.fixture()
def trl(tmp_path, tasks):
    publics, privates = tasks
    pub, priv = tmp_path / "p.jsonl", tmp_path / "q.jsonl"
    pub.write_text("".join(json.dumps(p) + "\n" for p in publics))
    priv.write_text("".join(json.dumps(privates[p["task_id"]]) + "\n" for p in publics))
    T.configure(str(pub), str(priv), reward="strict_timed")
    yield publics
    T.configure(str(pub), str(priv), reward="process")


def test_expert_episode_marks_generations_and_passes_strict(trl):
    ep = T.expert_episode(trl[0]["task_id"])
    assert ep["score"]["timing_grouping"] == "explicit" and ep["score"]["strict_success"]
    assert ep["reward"] == pytest.approx(ep["score"]["process"])


def test_trl_trace_without_generations_is_unknown_and_strict_refuses(trl):
    marked = T.expert_episode(trl[0]["task_id"])
    env = T.EvidenceLoopEnv()
    env.reset(task_id=trl[0]["task_id"])
    for e in marked["trace"]["events"]:  # the same calls, as TRL would make them: no generation boundaries
        getattr(env, e["tool"])(**e["args"])
    s = env._score()
    assert s["timing_grouping"].startswith("unknown") and s["strict_timed"] is None
    assert s["terminal"] == 1.0 and s["process"] == pytest.approx(marked["score"]["process"])
    with pytest.raises(rewards.TimingUnknown):
        env.get_reward()


def test_inconsistent_explicit_generations_are_unknown(trl):
    trace = copy.deepcopy(T.expert_episode(trl[0]["task_id"])["trace"])
    calls = [e for e in trace["events"] if e.get("kind") == "tool_call"]
    calls[-1]["generation"] = 0  # goes backwards
    assert generation_ids(trace)[0] is None
    del calls[0]["generation"]  # only some events marked
    assert generation_ids(trace)[0] is None


def test_aliases_and_unknown_modes():
    assert rewards.canonical("binary") == "terminal" and rewards.canonical("shaped") == "process"
    with pytest.raises(ValueError):
        rewards.canonical("timed")


def test_grpo_entry_point_refuses_strict_timed():
    grpo = _load("el_grpo")
    with pytest.raises(SystemExit) as err:
        grpo.main(["--preset", "cpu-dry-run", "--reward", "strict_timed", "--out", "/nonexistent/never-written"])
    assert "strict_timed" in str(err.value)


# ---- tampered harness traces (independent review of the first version): a trace whose raw messages do not support
# its events must never pass the timed check or earn the strict reward. Each case was a full pass before the fix.
def _strict_never_full(trace, private):
    timed = evaluate_timed(trace, private)
    assert timed["timed_success"] is not True and not timed["demonstration"]["ok"]
    try:
        strict = rewards.score(trace, private)["strict_timed"]
    except ValueError:
        return timed
    assert strict is None or strict <= 0.5
    if strict is None:
        with pytest.raises(rewards.TimingUnknown):
            rewards.reward(trace, private, "strict_timed")
    return timed


def _calls(trace, tool):
    return [e for e in trace["events"] if e.get("kind") == "tool_call" and e.get("tool") == tool]


def test_swapped_event_turns_are_caught(runs, tasks):
    for t0 in runs["save_then_compute"][:5]:
        t = copy.deepcopy(t0)
        save, compute = _calls(t, "save_draft")[0], next(e for e in _calls(t, "compute_statistics") if e["status"] == "ok")
        save["turn"], compute["turn"] = compute["turn"], save["turn"]
        timed = _strict_never_full(t, tasks[1][t["task_id"]])
        assert timed["timing"]["grouping"].startswith("unknown")


def test_deleted_tool_reply_is_caught(runs, tasks):
    for t0 in runs["normal"][:5]:
        t = copy.deepcopy(t0)
        i = next(i for i, m in enumerate(t["messages"]) if m["role"] == "tool" and m.get("name") == "compute_statistics")
        del t["messages"][i]
        timed = _strict_never_full(t, tasks[1][t["task_id"]])
        assert timed["timing"]["grouping"].startswith("unknown")


def test_explicit_generations_on_a_harness_trace_must_match_its_messages(runs, tasks):
    for t0 in runs["sameturn_compute_save"][:5]:
        t = copy.deepcopy(t0)
        for g, e in enumerate(e for e in t["events"] if e.get("kind") == "tool_call"):
            e["generation"] = g + 1  # every call its own generation, though compute and save share one reply
        timed = _strict_never_full(t, tasks[1][t["task_id"]])
        assert timed["timing"]["grouping"].startswith("unknown")
    t = copy.deepcopy(runs["normal"][0])  # generations that agree with the messages are accepted
    for e in t["events"]:
        if e.get("kind") == "tool_call":
            e["generation"] = e["turn"]
    assert evaluate_timed(t, tasks[1][t["task_id"]])["timed_success"] is True


def test_deleted_first_write_is_caught(runs, tasks):
    for t0 in runs["resave_after_compute"][:5]:
        t = copy.deepcopy(t0)
        t["events"].remove(_calls(t, "save_draft")[0])
        timed = _strict_never_full(t, tasks[1][t["task_id"]])
        assert timed["timing"]["grouping"].startswith("unknown")


def test_first_write_deleted_from_events_and_messages_alike_is_caught(runs, tasks):
    # the later save still reports that it overwrote a draft no visible write created
    for t0 in runs["resave_after_compute"][:5]:
        t = copy.deepcopy(t0)
        first = _calls(t, "save_draft")[0]
        k = first["turn"]
        a = [i for i, m in enumerate(t["messages"]) if m["role"] == "assistant"][k - 1]
        assert [c["function"]["name"] for c in t["messages"][a]["tool_calls"]] == ["save_draft"]
        del t["messages"][a:a + 2]
        del t["raw_outputs"][k - 1]
        t["events"].remove(first)
        for e in t["events"]:
            if e.get("turn", 0) > k:
                e["turn"] -= 1
        t["turns"] -= 1
        timed = _strict_never_full(t, tasks[1][t["task_id"]])
        assert timed["timing"]["final_write"] != PASS or timed["timing"]["every_write"] != PASS


def test_trace_without_messages_is_refused_not_a_crash(runs, tasks):
    t = copy.deepcopy(runs["normal"][0])
    del t["messages"]
    timed = _strict_never_full(t, tasks[1][t["task_id"]])
    assert timed["timing"]["grouping"].startswith("unknown") and timed["timed_success"] is None
    with pytest.raises(ValueError):
        rewards.score(t, tasks[1][t["task_id"]])
