"""D19/D20 drafts on the CPU with the tiny random model of test_train_smoke: probes read during a run change
nothing in it; DPO-Positive and the chosen-NLL term against hand-computed values; with every new option off, a run
is the run it was. Skipped where torch is missing."""
import json
import math

import pytest
from test_dpo_smoke import LN2, tiny  # noqa: F401  (the fixture, and the skip where torch is missing)

import torch  # noqa: E402

from evidenceloop.data.stage6 import select_probe  # noqa: E402
from evidenceloop.harness.backends import load_causal_lm  # noqa: E402
from evidenceloop.train import dpo, probe  # noqa: E402
from evidenceloop.train.sft import example_loss  # noqa: E402


def test_dpop_penalty_equals_hand_computed_values():
    t = lambda v: torch.tensor(float(v), requires_grad=True)  # noqa: E731
    # chosen at or above the reference: no penalty, the plain DPO loss
    assert dpo.dpo_loss(t(-2), t(-5), -3.0, -4.0, 0.5, dpop_lambda=50).item() == pytest.approx(
        dpo.dpo_loss(t(-2), t(-5), -3.0, -4.0, 0.5).item(), abs=1e-7)
    # chosen 1 nat below the reference, rejected 3 below: margin 2, penalty 5 * 1 -> -log sigmoid(0.5 * (2 - 5))
    loss = dpo.dpo_loss(t(-4), t(-7), -3.0, -4.0, 0.5, dpop_lambda=5)
    assert loss.item() == pytest.approx(math.log1p(math.exp(1.5)), abs=1e-6)
    # its gradient on chosen is (1 + lambda) times DPO's while the penalty is active
    chosen = t(-4)
    dpo.dpo_loss(chosen, t(-7), -3.0, -4.0, 0.5, dpop_lambda=5).backward()
    weight = 0.5 / (1 + math.exp(-1.5))  # beta * sigmoid(-beta * margin'), beta * margin' = -1.5
    assert chosen.grad.item() == pytest.approx(-(1 + 5) * weight, abs=1e-6)


def _write_probe(tiny, path):
    sft = [{"prompt": p["prompt"], "completion": p["chosen"], "tools": p["tools"]} for p in tiny["pairs"]]
    spec = select_probe(tiny["pairs"], sft, 1, {"pairs": 4, "sft": 3, "prompts": 2})
    spec["max_new_tokens"] = 16
    path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    return path


def _train(tiny, name, **options):
    cfg = dpo.DPOConfig(base=str(tiny["base"]), data=str(tiny["data"]), out=str(tiny["dir"] / name), seed=1,
                        grad_accum=4, lr=1e-3, max_len=10**6, **options)
    return dpo.train(cfg)


def _same_run(a, b):
    keys = ("loss", "grad_norm", "logp_chosen", "logp_rejected", "improved", "supervised_tokens")
    assert [[s[k] for k in keys] for s in a["steps"]] == [[s[k] for k in keys] for s in b["steps"]]
    assert a["reference"]["logps"] == b["reference"]["logps"]
    assert a["adapter_fingerprint"] == b["adapter_fingerprint"]


def test_probes_and_checkpoints_change_nothing_in_the_run(tiny):  # noqa: F811
    plain = _train(tiny, "plain")
    probed = _train(tiny, "probed", probe=str(_write_probe(tiny, tiny["dir"] / "probe.json")), probe_every=2,
                    probe_steps=[1], save_steps=[1, 3])
    _same_run(plain, probed)
    readings = probed["probe"]["readings"]
    n = probed["optimizer_steps"]
    assert [r["step"] for r in readings] == sorted({0, 1, n} | set(range(2, n + 1, 2)))
    assert readings[0]["loss"] == pytest.approx(LN2, abs=1e-9), "at step 0 the policy is the reference"
    for r in readings:
        c = r["logp_chosen"]
        assert c["all"] == pytest.approx(c["structure"] + c["value"] + c["other"], abs=1e-6)
        assert sum(r["generation"].values()) == 2
    assert readings[-1]["loss"] < LN2, "the probe pairs are training pairs: their loss falls too"
    assert set(probed["checkpoints"]) == {"1", "3"} and all(probed["checkpoints"].values())
    assert (tiny["dir"] / "probed" / "adapter_step3" / "adapter_config.json").exists()


def test_new_options_at_zero_are_the_old_run(tiny):  # noqa: F811
    _same_run(_train(tiny, "default"), _train(tiny, "zeros", sft_weight=0.0, dpop_lambda=0.0, save_steps=[]))


def test_sft_weight_adds_the_token_mean_nll_of_the_chosen_replies(tiny):  # noqa: F811
    one = _train(tiny, "nll", sft_weight=1.0, max_steps=1)
    plain = _train(tiny, "nll0", max_steps=1)
    # the forward pass is the same; only the gradient differs, and with it the update
    assert one["steps"][0]["loss"] == pytest.approx(plain["steps"][0]["loss"], abs=1e-9)
    assert one["steps"][0]["grad_norm"] != pytest.approx(plain["steps"][0]["grad_norm"], abs=1e-6)
    assert one["adapter_fingerprint"] != plain["adapter_fingerprint"]
    dpop = _train(tiny, "dpop", dpop_lambda=50.0, max_steps=1)
    # step 1: a fresh adapter, chosen equals the reference, the penalty is zero: the same update as DPO
    assert dpop["steps"][0]["grad_norm"] == pytest.approx(plain["steps"][0]["grad_norm"], rel=1e-6)


def test_per_token_logps_sum_to_minus_the_sft_loss_and_every_token_has_a_class(tiny):  # noqa: F811
    model = load_causal_lm(str(tiny["base"]), torch.float32).eval()
    tokenizer = __import__("transformers").AutoTokenizer.from_pretrained(str(tiny["base"]))
    for example in tiny["examples"][::5]:
        for side in dpo.SIDES:
            ex = example[side]
            with torch.no_grad():
                logps = probe._token_logps(model, ex, "cpu", False)
                total = -example_loss(model, ex, "cpu").item()
            assert sum(logps) == pytest.approx(total, abs=1e-3)
            classes = probe.token_classes(tokenizer, ex["input_ids"][ex["n_prompt"]:])
            assert len(classes) == ex["n_supervised"] and set(classes) <= set(probe.CLASSES)
            assert "structure" in classes and "other" in classes


def test_stop_after_is_the_saved_checkpoint_of_the_full_run(tiny):  # noqa: F811
    full = _train(tiny, "full_save", save_steps=[2])
    short = _train(tiny, "stop2", stop_after=2)
    assert len(short["steps"]) == 2
    assert [s["lr"] for s in short["steps"]] == [s["lr"] for s in full["steps"][:2]], "the schedule of the full run"
    assert short["adapter_fingerprint"] == full["checkpoints"]["2"]
