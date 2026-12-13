"""The TRL environment class (rl/trl_env.py) and the shaped reward (rl/shaping.py). CPU only, no TRL import."""

from __future__ import annotations

import inspect
import json
import os

import pytest

from evidenceloop.env.tools import tool_schemas
from evidenceloop.harness.scripted import CORRUPTIONS
from evidenceloop.rl import shaping
from evidenceloop.rl import trl_env as T

D = "data/tasks/gen-0.2.1/"
POOLS = ("test_ood", "test_id", "validation")
pytestmark = pytest.mark.skipif(not os.path.exists(D + "test_ood.public.jsonl"),
                                reason="generated tasks missing; run `el generate` first")
N = None  # every task of the pool

# A corruption that changes nothing on a task (e.g. partial_convert when the data has one non-V unit) makes the
# reference's exact calls and gets the reference's return. Calls are compared without the free-text `notes` argument:
# fake_notes / fake_notes_wrong put a false claim only there, and the reward reads no model text (docs/rl-reward.md).
# Two corruptions can end correct on different calls:
#   round_coarse  - the coarse rounding happens to stay inside the tolerance (1 task of test_id): a correct report.
#   guess_version - skips list_versions and guesses v2; when v2 is the latest the episode is correct, one call
#                  shorter. On tasks where v2 is not the latest it fails, so its pool mean is lower.
CAN_TIE = {"guess_version", "round_coarse"}


def _calls(episode: dict) -> list:
    """The tool calls, without the free-text notes argument (the reward reads no model text, see docs/rl-reward.md)."""
    return [(e["tool"], {k: v for k, v in e["args"].items() if k != "notes"}) for e in episode["trace"]["events"]]


def _configure(pool: str) -> None:
    T.configure(D + f"{pool}.public.jsonl", D + f"{pool}.private.jsonl")


def test_contract():
    _configure("test_ood")
    env = T.EvidenceLoopEnv()  # no argument
    # TRL 1.20's rule (grpo_trainer.py): every function on the class not starting with "_", except reset/get_reward
    public = sorted(n for n, _ in inspect.getmembers(T.EvidenceLoopEnv, predicate=inspect.isfunction)
                    if n not in ("reset", "get_reward") and not n.startswith("_"))
    assert public == sorted(s["function"]["name"] for s in tool_schemas())
    for name in public:
        method = getattr(env, name)
        doc = inspect.getdoc(method)
        assert doc and "Args:" in doc, name
        spec = next(s["function"] for s in tool_schemas() if s["function"]["name"] == name)
        assert doc.split("\n\nArgs:")[0] == spec["description"], name
        params = inspect.signature(method).parameters
        assert set(params) == set(spec["parameters"]["properties"]), name
        required = {p for p, v in params.items() if v.default is inspect.Parameter.empty}
        assert required == set(spec["parameters"]["required"]), name
        assert all(v.annotation is not inspect.Parameter.empty for v in params.values()), name


def test_reset_and_env_vars(monkeypatch):
    T._TASKS.clear()
    monkeypatch.setenv("EL_RL_TASKS", D + "validation.public.jsonl")
    monkeypatch.setenv("EL_RL_PRIVATE", D + "validation.private.jsonl")
    env = T.EvidenceLoopEnv()
    rows = T.dataset_rows()
    assert env.reset(**rows[0]) is None
    assert rows[0]["prompt"][0]["role"] == "system" and rows[0]["prompt"][1]["role"] == "user"
    with pytest.raises(ValueError):
        env.reset(task_id="no_such_task")


def test_tool_error_goes_back_to_the_model():
    _configure("test_ood")
    env = T.EvidenceLoopEnv()
    env.reset(task_id=next(iter(T._TASKS)))
    out = json.loads(env.read_dataset(dataset_id="no_such_dataset", version="v9"))
    assert "error" in out
    out = json.loads(env.filter_rows(table_ref="t_missing", column="quality_flag", op="eq", value="ok"))
    assert "error" in out
    assert env.events[-1]["status"] == "error"


def test_reward_reads_no_model_text():
    """Same tool calls, different final text: same reward."""
    _configure("test_ood")
    tid = next(iter(T._TASKS))
    a = T.expert_episode(tid)
    env = T.EvidenceLoopEnv()
    env.reset(task_id=tid)
    for msg in a["turns"]:
        for call in msg.get("tool_calls", []):
            getattr(env, call["function"]["name"])(**call["function"]["arguments"])
    assert env.get_reward() == a["reward"]
    trace = env._trace(final_message="完全不同的结尾文字，声称任务全部正确")
    assert all(m.get("content", "") == "" for m in trace["messages"] if m["role"] == "assistant")


def test_trace_matches_eval_format():
    """The class rebuilds the eval trace: the verifier on it agrees with the verifier on a harness/loop.py trace."""
    from evidenceloop.harness.scripted import ScriptedBackend
    from evidenceloop.harness.loop import run_episodes
    from evidenceloop.verify.verifier import evaluate
    _configure("test_ood")
    ids = list(T._TASKS)[:10]
    traces = run_episodes([T._TASKS[i] for i in ids], ScriptedBackend())
    for tid, trace in zip(ids, traces):
        mine = T.expert_episode(tid)["trace"]
        assert [(e["tool"], e["args"]) for e in mine["events"]] == [(e["tool"], e["args"]) for e in trace["events"]]
        assert mine["final_snapshot"] == trace["final_snapshot"]
        for v in ("ver-0.1.6", "ver-0.1.7"):
            assert evaluate(mine, T._PRIVATE[tid], v)["checks"] == evaluate(trace, T._PRIVATE[tid], v)["checks"]


@pytest.mark.parametrize("pool", POOLS)
def test_telescoping_and_bounds(pool):
    _configure(pool)
    for tid in list(T._TASKS)[:N]:
        for corruption in (None, *CORRUPTIONS):
            r = T.expert_episode(tid, corruption)
            ret = shaping.episode_return(r["trace"], T._PRIVATE[tid], bool(r["score"]["binary"]))
            assert abs(sum(ret["shaping_terms"]) - shaping.LAMBDA * ret["phi_end"]) < 1e-9
            if ret["success"]:
                assert ret["return"] >= 1 - 3 * shaping.UNREQUESTED_STAT_PENALTY
            else:
                assert ret["return"] <= shaping.LAMBDA


def test_loops_earn_nothing():
    """Repeating calls after the reference adds no shaping."""
    _configure("test_ood")
    tid = next(iter(T._TASKS))
    ref = T.expert_episode(tid)
    env = T.EvidenceLoopEnv()
    env.reset(task_id=tid)
    calls = [c["function"] for m in ref["turns"] for c in m.get("tool_calls", [])]
    for c in calls:
        getattr(env, c["name"])(**c["arguments"])
    for c in calls[:4] * 3:  # list_versions / read_protocol / read_dataset / filter again
        getattr(env, c["name"])(**c["arguments"])
    assert env.get_reward() == pytest.approx(ref["reward"])


@pytest.mark.parametrize("pool", POOLS)
def test_every_wrong_behaviour_returns_less_than_the_reference(pool):
    _configure(pool)
    ids = list(T._TASKS)[:N]
    refs = {tid: T.expert_episode(tid) for tid in ids}
    ref = {tid: r["reward"] for tid, r in refs.items()}
    for corruption in CORRUPTIONS:
        got = {tid: T.expert_episode(tid, corruption) for tid in ids}
        for tid, r in got.items():
            if r["score"]["binary"] == 0:
                assert r["reward"] < ref[tid], (corruption, tid)
            else:
                assert r["reward"] <= ref[tid], (corruption, tid)
                if r["reward"] == ref[tid] and _calls(r) != _calls(refs[tid]):
                    assert corruption in CAN_TIE, (corruption, tid)
        changed = any(_calls(r) != _calls(refs[tid]) for tid, r in got.items())
        if changed:
            assert sum(r["reward"] for r in got.values()) < sum(ref.values()), corruption


def test_number_cast_does_not_change_the_reward():
    """TRL's parser casts the decimal strings the scripted policy writes ("1.24912") to numbers (the schema type)."""
    _configure("test_ood")
    for tid in list(T._TASKS)[:40]:
        for corruption in (None, "round_coarse", "transcribe_wrong", "all_stats"):
            ref = T.expert_episode(tid, corruption)
            env = T.EvidenceLoopEnv()
            env.reset(task_id=tid)
            for call in (c["function"] for m in ref["turns"] for c in m.get("tool_calls", [])):
                args = dict(call["arguments"])
                if call["name"] == "save_draft":
                    args.update({k: float(args[k]) for k in ("mean", "max", "min", "median") if k in args})
                getattr(env, call["name"])(**args)
            assert env.get_reward() == ref["reward"], (tid, corruption)
