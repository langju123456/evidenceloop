"""D19 (draft): with every new option off, train/dpo.py trains exactly as it did at an earlier commit.

The same method D16 used when lora_model() moved out of train/sft.py: a tiny random model on the CPU, the same
command at both commits, and the per-step loss, gradient norm and log-probabilities, the reference values and the
adapter fingerprint compared for equality (not closeness).

  git worktree add /tmp/el_old 8c01f97
  python scripts/check_dpo_unchanged.py --old /tmp/el_old --work /tmp/el_check

Needs torch, transformers, peft and tokenizers (the tiny model is tests/test_train_smoke.py's).
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ("loss", "grad_norm", "logp_chosen", "logp_rejected", "improved", "supervised_tokens", "lr", "overflow_skipped")


def prepare(work: str) -> tuple[str, str]:
    sys.path[:0] = [os.path.join(HERE, "src"), os.path.join(HERE, "tests")]
    from test_train_smoke import _tiny_model

    from evidenceloop.data import prefs
    from evidenceloop.data.build import build_training_set

    data = build_training_set("uniform", 11, 2)
    orders = {r["task_id"]: r["demo_order"] for r in data["records"]}
    built = prefs.build_pairs(data["tasks"], data["privates"], orders, prefs.ScriptedSource())
    pairs = [prefs.to_trl(p) for p in built["pairs"]][:16]
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, "prefs.trl.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs))
    base = os.path.join(work, "tiny")
    if not os.path.exists(os.path.join(base, "config.json")):
        _tiny_model(base, [json.dumps(p, ensure_ascii=False) for p in pairs])
    return path, base


def run(repo: str, data: str, base: str, out: str) -> dict:
    cmd = [sys.executable, os.path.join(repo, "scripts", "train_dpo.py"), "--base", base, "--data", data, "--out", out,
           "--seed", "1", "--grad-accum", "4", "--lr", "1e-3", "--max-len", "1000000"]
    env = dict(os.environ, PYTHONPATH=os.path.join(repo, "src"))
    subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
    with open(os.path.join(out, "train_log.json"), encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="a checkout of the earlier commit (git worktree add ...)")
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    data, base = prepare(args.work)
    old = run(args.old, data, base, os.path.join(args.work, "old"))
    new = run(HERE, data, base, os.path.join(args.work, "new"))
    rows_old = [[s[k] for k in KEYS] for s in old["steps"]]
    rows_new = [[s[k] for k in KEYS] for s in new["steps"]]
    checks = {
        "每一步的 loss、梯度范数、对数概率": rows_old == rows_new,
        "reference 的对数概率": old["reference"]["logps"] == new["reference"]["logps"],
        "adapter 指纹": old["adapter_fingerprint"] == new["adapter_fingerprint"],
    }
    for s_old, s_new in zip(old["steps"], new["steps"]):
        print(f"step {s_old['step']}  loss {s_old['loss']!r} / {s_new['loss']!r}  "
              f"grad_norm {s_old['grad_norm']!r} / {s_new['grad_norm']!r}")
    print(f"adapter 指纹 {old['adapter_fingerprint']} / {new['adapter_fingerprint']}")
    for name, same in checks.items():
        print(f"{name}：{'完全一样' if same else '不一样'}")
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
