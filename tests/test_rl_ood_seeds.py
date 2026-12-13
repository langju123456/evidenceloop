"""The RL training seed range (rl/ood_split.py): the historical overlap reproduces, the new range shares nothing.

CPU only. Every reference split is regenerated from code and checked against its recorded hashes, so these tests do
not need data/ and run even where stage6's calib_ood file does not exist."""

from __future__ import annotations

import json

import pytest

from evidenceloop.rl import ood_split as S

COUNT = 300


@pytest.fixture(scope="module")
def v1():
    return S.build(COUNT, protocol="v1")


@pytest.fixture(scope="module")
def legacy():
    return S.build(COUNT, protocol="legacy-70000")


def test_reference_splits_regenerate_to_their_records():
    refs = S.reference_splits()
    assert set(refs) == {"train_mining", "validation", "test_id", "test_ood", "test_hard", "calib_hard", "calib_ood"}
    assert refs["calib_ood"]["public_sha256"] == S.CALIB_OOD["public_sha256"]
    assert refs["calib_ood"]["seed_range"] == [70000, 70149]


def test_legacy_protocol_reproduces_the_150_of_150_overlap(legacy):
    m = legacy["manifest"]
    assert m["seed_range"][0] == 70000
    assert {"public": m["public_sha256"], "private": m["private_sha256"]} == S.recorded_hashes("legacy-70000", COUNT)
    assert m["overlap_with_reference_splits"]["calib_ood"] == {"dedup_key": 150, "prompt_resources": 150}
    calib = set(S.reference_splits()["calib_ood"]["dedup_keys"])
    assert [p["dedup_key"] for p in legacy["private"][:150]] == list(S.reference_splits()["calib_ood"]["dedup_keys"])
    assert not calib & {p["dedup_key"] for p in legacy["private"][150:]}


def test_legacy_with_the_calib_file_excluded_drops_exactly_those_150(legacy, tmp_path):
    path = tmp_path / "calib_ood.private.jsonl"
    path.write_text("".join(json.dumps({"dedup_key": p["dedup_key"]}) + "\n" for p in legacy["private"][:150]))
    m = S.build(COUNT, [str(path)], protocol="legacy-70000")["manifest"]
    assert len(m["dropped_by_dedup"]) == 150
    assert m["overlap_with_reference_splits"]["calib_ood"] == {"dedup_key": 0, "prompt_resources": 0}


def test_v1_shares_nothing_and_matches_its_record(v1):
    m = v1["manifest"]
    assert m["protocol"] == "v1" and m["seed_range"] == [80000, 80000 + COUNT - 1 + m["rejected"] + len(m["dropped_by_dedup"])]
    assert {"public": m["public_sha256"], "private": m["private_sha256"]} == S.recorded_hashes("v1", COUNT)
    assert all(v == {"dedup_key": 0, "prompt_resources": 0} for v in m["overlap_with_reference_splits"].values())
    assert "calib_ood" in m["excluded_splits"]
    assert len({p["dedup_key"] for p in v1["private"]}) == COUNT


def test_seed_ranges_do_not_overlap_under_v1_and_do_under_legacy(v1, legacy):
    rv = S.seed_ranges(v1["manifest"])
    new = rv["rl_ood_train:v1"]
    assert not any(S.ranges_overlap(new, r) for k, r in rv.items() if k != "rl_ood_train:v1")
    rl = S.seed_ranges(legacy["manifest"])
    assert S.ranges_overlap(rl["rl_ood_train:legacy-70000"], rl["calib_ood"])


def test_config_file_is_the_one_probe_mac_reads():
    cfg = json.loads((S.REPO / "configs" / "rl_ood_train.json").read_text())
    assert cfg["calib_ood"]["public_sha256"] == S.CALIB_OOD["public_sha256"]
    assert S.PROTOCOLS["v1"]["seed_base"] == 80000


def test_unknown_protocol_is_refused():
    with pytest.raises(ValueError):
        S.build(1, protocol="v0")
