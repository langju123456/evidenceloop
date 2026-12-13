"""D19/D20 drafts, the parts that need no torch: calib_ood is drawn exactly as test_ood is, from its own seeds;
token classes of tool-call replies; the probe sets; the chosen side as SFT data."""
import json
import random

import pytest

from evidenceloop.data import stage6
from evidenceloop.tasks.generator import OOD_TEMPLATES, SEED_BASE, generate_task, sample_knobs
from evidenceloop.train.probe import char_labels, tool_call_status


def test_calib_ood_draws_its_knobs_as_test_ood_does_from_its_own_seeds():
    for seed in range(200):
        assert sample_knobs(random.Random(seed), "calib_ood") == sample_knobs(random.Random(seed), "test_ood")
    starts = sorted(SEED_BASE.values())
    assert SEED_BASE["calib_ood"] == 70_000 and SEED_BASE["calib_hard"] < 70_000 < SEED_BASE["synth"]
    assert starts.index(70_000) + 1 < len(starts) and starts[starts.index(70_000) + 1] - 70_000 >= 10_000
    public, private = generate_task("calib_ood", 0)
    assert public["split"] == "calib_ood" and public["knobs"]["template"] in OOD_TEMPLATES
    again = generate_task("calib_ood", 0)
    assert json.dumps(again[0], sort_keys=True) == json.dumps(public, sort_keys=True)
    assert private["dedup_key"] != generate_task("test_ood", 0)[1]["dedup_key"]


def _labels(text):
    return "".join({"structure": "S", "value": "V", "other": "o"}[c] for c in char_labels(text))


def test_char_labels_split_syntax_values_and_the_rest():
    call = '<tool_call>\n{"name": "read", "arguments": {"id": "ds_1", "n": 12.5, "v": ["a", "b"]}}\n</tool_call>'
    labels = _labels(call)
    assert labels[:len("<tool_call>\n")] == "o" * len("<tool_call>\n")
    pos = call.index('"name"')
    assert labels[pos:pos + 6] == "SooooS", "the quotation marks are syntax, the key is not a value"
    pos = call.index('"read"')
    assert labels[pos:pos + 6] == "SooooS", "the tool name is not an argument value"
    pos = call.index('"ds_1"')
    assert labels[pos:pos + 6] == "SVVVVS"
    pos = call.index("12.5")
    assert labels[pos:pos + 4] == "VVVV"
    pos = call.index('["a", "b"]')
    assert labels[pos:pos + 10] == "SSVSSSSVSS"
    assert labels.endswith("o" * len("\n</tool_call>"))
    assert set(_labels("plain text, no call {1}")) == {"o"}


def test_char_labels_survive_broken_json():
    broken = '<tool_call>\n{"name": "read", "arguments": {"id": "ds_1", "n": 3,,}\n</tool_call>'
    labels = _labels(broken)
    assert len(labels) == len(broken)
    assert labels[broken.index("ds_1")] == "V" and labels[broken.index(",,")] == "S"
    unclosed = '<tool_call>\n{"name": "read", "arguments": {"id": "ds_1'
    assert _labels(unclosed).endswith("SVVVV")


def test_tool_call_status_is_the_harness_parser():
    good = '<tool_call>\n{"name": "read", "arguments": {"id": 1}}\n</tool_call>'
    assert tool_call_status(good) == "valid_call"
    assert tool_call_status(good[:-len("</tool_call>")]) == "valid_call", "the last call may lack its closing tag"
    assert tool_call_status(good.replace("}}", "}}}")) == "invalid_call"
    assert tool_call_status("报告已保存为草稿。") == "no_call"


def _pair(i):
    turn = [{"role": "user", "content": f"task {i}"}]
    call = lambda v: [{"role": "assistant", "content": "", "tool_calls": [  # noqa: E731
        {"type": "function", "function": {"name": "read", "arguments": {"v": v}}}]}]
    return {"prompt": turn, "chosen": call("v2"), "rejected": call("v1"), "tools": []}


def test_probe_sets_are_fixed_by_seed_and_disjoint():
    pairs = [_pair(i) for i in range(100)]
    sft = [{"prompt": [{"role": "user", "content": f"s{i}"}], "completion": [], "tools": []} for i in range(80)]
    a, b = stage6.select_probe(pairs, sft, 1), stage6.select_probe(pairs, sft, 1)
    assert json.dumps(a) == json.dumps(b)
    assert json.dumps(a) != json.dumps(stage6.select_probe(pairs, sft, 2))
    idx = a["indices"]
    assert [len(idx[k]) for k in ("pairs", "sft", "prompts")] == [24, 12, 20]
    assert not set(idx["sft"]) & set(idx["prompts"])
    assert a["pairs"] == [pairs[i] for i in idx["pairs"]]
    assert a["prompts"][0] == {"prompt": sft[idx["prompts"][0]]["prompt"], "tools": []}


def test_chosen_as_sft_keeps_the_prompt_and_the_good_reply():
    pairs = [_pair(i) for i in range(3)]
    sft = stage6.chosen_as_sft(pairs)
    assert [s["prompt"] for s in sft] == [p["prompt"] for p in pairs]
    assert [s["completion"] for s in sft] == [p["chosen"] for p in pairs] and all(s["tools"] == [] for s in sft)


def _evals(n_success, n_schema, n=150):
    out = []
    for i in range(n):
        ok = i < n_success
        failure = None if ok else {"primary": "schema_error" if i < n_success + n_schema else "dependency_error"}
        out.append({"task_id": f"t{i}", "task_success": ok, "failure": failure})
    return out


def test_screen_needs_c_level_success_and_an_unbroken_format():
    rows = {"C": _evals(40, 2), "lr1e6": _evals(45, 3), "nll": _evals(52, 30), "dpop": _evals(39, 0),
            "sftc": _evals(45, 7)}
    result = stage6.screen(rows)
    assert result["eligible"] == ["lr1e6"], "nll broke the format, dpop is below C, sftc is the control"
    assert result["pick"] == "lr1e6"
    tie = stage6.screen({"C": _evals(40, 2), "lr1e6": _evals(45, 3), "lr5e6": _evals(45, 2), "sftc": _evals(40, 2)})
    assert tie["pick"] == "lr1e6", "a tie goes to the arm listed first"
    assert stage6.screen({"C": _evals(40, 2), "x": _evals(39, 2)})["pick"] is None
    assert "没有一个 DPO 臂符合" in stage6.render_screen(stage6.screen({"C": _evals(40, 2), "x": _evals(39, 2)}))
    with pytest.raises(ValueError):
        stage6.screen({"C": _evals(40, 2), "x": _evals(40, 2, n=100)})


def test_arm_settings_differ_from_d16_in_one_thing():
    from evidenceloop.data import stage4, stage5

    for arm, spec in stage6.ARMS.items():
        if arm == "stop":
            assert stage6.expected_config("stop8", 1) == dict(stage6.expected_config("lr1e6", 1), lr=1e-4, stop_after=8)
            with pytest.raises(ValueError):
                stage6.parse_arm("stop7")  # only the steps written down in D20
            continue
        base = stage4.D12_TRAINING if spec["kind"] == "sft" else stage5.D16_TRAINING
        cfg = stage6.expected_config(arm, 1)
        changed = {k for k in cfg if k in base and cfg[k] != base[k]} | (set(spec["overrides"]) - set(base))
        assert changed == set(spec["overrides"]), arm
    log = {"loss": "dpo", "adapter_fingerprint": "a", "data_sha256": "d", "base_fingerprint": "b",
           "config": dict(stage6.expected_config("nll", 1), probe_every=5, probe_steps=[])}
    assert stage6.training_problems("nll", log, "d", "b", 1, "a") == []
    assert stage6.training_problems("dpop", log, "d", "b", 1, "a"), "nll's run is not dpop's"
    assert stage6.training_problems("nll", log, "d", "b", 2, "a"), "another seed"


def _reading(step, chosen, valid, sft_structure=-0.1):
    by_class = {"structure": chosen * 0.5, "value": chosen * 0.3, "other": chosen * 0.2, "all": chosen}
    return {"step": step, "loss": 0.69, "logp_chosen": by_class, "logp_rejected": dict(by_class),
            "sft_logp_per_token": {"structure": sft_structure, "value": -0.5, "other": -0.3},
            "generation": {"valid_call": valid, "invalid_call": 20 - valid, "no_call": 0}}


def _log(readings):
    return {"probe": {"pairs": 24, "tokens_by_class": {"chosen": {"structure": 600, "value": 500, "other": 400}},
                      "readings": readings}}


def test_the_d19_verdict_follows_the_written_thresholds():
    from evidenceloop.data import stage6

    first = stage6.probe_verdict(_log([_reading(0, -5, 20), _reading(5, -5.9, 20), _reading(8, -6.5, 19),
                                       _reading(12, -9, 15, sft_structure=-0.7)]))
    assert (first["t_chosen"], first["t_format"], first["order"]) == (8, 12, "chosen_first")
    assert first["worst"] == "structure" and first["sft_eroded"] == ["structure"]
    same = stage6.probe_verdict(_log([_reading(0, -5, 20), _reading(8, -6.5, 16)]))
    assert same["order"] == "format_first"
    assert stage6.probe_verdict(_log([_reading(0, -5, 20), _reading(8, -9, 18)]))["order"] == "no_break"
    assert stage6.probe_verdict(_log([_reading(0, -5, 20), _reading(8, -5.5, 10)]))["order"] == "no_drop"
    assert "chosen_first" not in stage6.render_probe({"CP1": first})  # the report says it in words
