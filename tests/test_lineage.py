"""ver-0.1.7: the table lineage check. ver-0.1.6 must stay exactly as it was."""

import copy
import itertools
from decimal import Decimal

import pytest

from evidenceloop.common import VERIFIER_VERSION, VERIFIER_VERSION_NEXT, within_tolerance
from evidenceloop.harness import scripted
from evidenceloop.harness.loop import run_episodes
from evidenceloop.harness.scripted import CORRUPTIONS, ScriptedBackend
from evidenceloop.oracle.oracle import _stats, _values
from evidenceloop.verify.verifier import evaluate

FLAGS = ("ok", "warn", "bad", "saturated", "missing", "recal")


def wrong_exclusions(private):
    """Exclusion sets that keep a different row set from the rule's, yet give every required statistic within tolerance."""
    req = private["required"]
    rows = private["dataset_rows"][req["dataset_version"]]
    rule = set(private["protocol_rules"][req["protocol_version"]]["exclude_flags"])
    want = {r["sample_id"] for r in rows if r["quality_flag"] not in rule}
    ref = {k: Decimal(v) for k, v in private["reference"].items()}
    for k in range(1, len(FLAGS) + 1):
        for subset in itertools.combinations(FLAGS, k):
            keep = {r["sample_id"] for r in rows if r["quality_flag"] not in subset}
            if keep == want or not keep:
                continue
            got = _stats(_values(rows, set(subset), "full"), req["statistics"])
            if all(within_tolerance(got[s], ref[s]) for s in ref):
                yield list(subset)


def run_with_exclusions(task, exclusions, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(scripted, "_exclusions", lambda text: exclusions)
        return run_episodes([task], ScriptedBackend())[0]


def test_default_is_still_ver_0_1_6_and_unchanged(ood_pool):
    pubs, privs, _ = ood_pool
    for trace in run_episodes(pubs[:20], ScriptedBackend(corruption="skip_filter")) + run_episodes(pubs[:20], ScriptedBackend()):
        old = evaluate(trace, privs[trace["task_id"]])
        assert old == evaluate(trace, privs[trace["task_id"]], VERIFIER_VERSION)
        assert old["verifier_version"] == "ver-0.1.6"
        assert "lineage" not in old and "lineage_pass" not in old["checks"]


def test_unknown_version_is_refused(ood_pool):
    pubs, privs, _ = ood_pool
    trace = run_episodes(pubs[:1], ScriptedBackend())[0]
    with pytest.raises(ValueError):
        evaluate(trace, privs[trace["task_id"]], "ver-9")


@pytest.mark.parametrize("order", ["filter_first", "convert_first"])
def test_reference_passes_both_versions(ood_pool, validation_pool, order):
    for pubs, privs in (ood_pool[:2], validation_pool):
        for trace in run_episodes(pubs, ScriptedBackend(order=order)):
            new = evaluate(trace, privs[trace["task_id"]], VERIFIER_VERSION_NEXT)
            assert new["task_success"], new["failure"]
            assert new["lineage"]["computes_on_rule_rows"] >= 1


def test_corruptions_get_the_same_verdict_from_both_versions(ood_pool):
    """Every scripted wrong behaviour the old version rejects, the new one rejects too; the ones the old version
    accepts are the tasks where the corruption changes nothing (e.g. no conversion needed), and stay accepted."""
    pubs, privs, _ = ood_pool
    for mode in CORRUPTIONS:
        for trace in run_episodes(pubs, ScriptedBackend(corruption=mode)):
            old = evaluate(trace, privs[trace["task_id"]])
            new = evaluate(trace, privs[trace["task_id"]], VERIFIER_VERSION_NEXT)
            assert old["task_success"] == new["task_success"], (mode, trace["task_id"], new["lineage"])


def test_wrong_rows_whose_statistic_lands_in_tolerance_pass_old_and_fail_new(ood_pool, validation_pool, monkeypatch):
    found = 0
    for pubs, privs in (ood_pool[:2], validation_pool):
        for task in pubs:
            for exclusions in wrong_exclusions(privs[task["task_id"]]):
                trace = run_with_exclusions(task, exclusions, monkeypatch)
                old = evaluate(trace, privs[task["task_id"]])
                new = evaluate(trace, privs[task["task_id"]], VERIFIER_VERSION_NEXT)
                assert old["task_success"], "the hole this version closes"
                assert not new["task_success"]
                assert new["lineage"]["cause"] == "wrong_rows"
                assert new["failure"]["primary"] == "filter_error"
                found += 1
    assert found >= 5, "the pools should hold some counterexamples"


def test_right_numbers_that_no_tool_computed_fail_new(ood_pool):
    pubs, privs, _ = ood_pool
    trace = run_episodes(pubs[:1], ScriptedBackend())[0]
    forged = copy.deepcopy(trace)
    forged["events"] = [ev for ev in forged["events"] if ev.get("tool") != "compute_statistics"]
    private = privs[trace["task_id"]]
    assert evaluate(forged, private)["task_success"]
    new = evaluate(forged, private, VERIFIER_VERSION_NEXT)
    assert not new["task_success"] and new["lineage"]["cause"] == "no_compute_on_required_dataset"


def test_replay_that_disagrees_with_the_environment_is_not_trusted(ood_pool):
    pubs, privs, _ = ood_pool
    trace = run_episodes(pubs[:1], ScriptedBackend())[0]
    tampered = copy.deepcopy(trace)
    for ev in tampered["events"]:
        if ev.get("tool") == "filter_rows" and ev["status"] == "ok":
            ev["observation"]["row_count"] += 1
    new = evaluate(tampered, privs[trace["task_id"]], VERIFIER_VERSION_NEXT)
    assert not new["task_success"]
    assert new["lineage"]["unverifiable"]
