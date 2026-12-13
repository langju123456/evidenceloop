"""GRPO on EvidenceLoop with TRL's `environment_factory` (draft config; the GPU runs have not been made).

The recipe follows TRL's Wordle example (docs/source/openenv.md at TRL v1.20.0): start from an SFT checkpoint that
already wins part of the time, 16 generations per prompt, 64 episodes per optimizer step, lr 1e-6 constant, a
12-turn tool budget, vLLM for generation. What differs and why:

- the environment is `evidenceloop.rl.trl_env.EvidenceLoopEnv` (8 tools, reward = ver-0.1.7 verdict, shaped by
  docs/rl-reward.md (`--reward process`, the default) or not (`--reward terminal`); `strict_timed` is refused);
- prompts are rendered with the environment's own JSON tool schemas (as horizon-bench's HBGRPOTrainer did), not the
  schemas TRL derives from the methods' type hints, so the model sees the same tool text as in `el eval`;
- thinking is off (`enable_thinking=False`), as in every EvidenceLoop SFT/DPO/eval run;
- tasks come from the OOD training split (`scripts/rl/probe.py build`), disjoint from test_ood by dedup key;
- LoRA (r 16, all linear layers), as horizon-bench, so a 2xT4 run fits; Wordle trained the full model on an A100.

Presets (`--preset`):
  wordle-80gb   one 80 GB GPU, vLLM colocate, 64 episodes/step (8 x accum 8), 150 steps = 9,600 episodes
  t4x2          Kaggle 2xT4: vLLM server on GPU 0, training on GPU 1, 16 episodes/step (1 x accum 16), fp16;
                600 steps = 9,600 episodes. horizon-bench measured 320-446 s per 16-episode step on this setup.
  cpu-dry-run   no GPU, no download: a 2-layer random Qwen3 and the stand-in tokenizer, 1 step, 2 x 2 episodes,
                transformers generation, no LoRA. Checks that the trainer, the environment and the reward connect.

  python scripts/rl/el_grpo.py --preset cpu-dry-run --out runs/grpo-dry
  python scripts/rl/el_grpo.py --preset wordle-80gb --model Qwen/Qwen3-1.7B --adapter <sft-lora> --out runs/grpo
  # t4x2: start the server first:  CUDA_VISIBLE_DEVICES=0 trl vllm-serve --model Qwen/Qwen3-1.7B --dtype half ...
  CUDA_VISIBLE_DEVICES=1 python scripts/rl/el_grpo.py --preset t4x2 --model Qwen/Qwen3-1.7B --adapter <sft-lora> \
      --vllm-url http://127.0.0.1:8000 --out runs/grpo

Every step's metrics (reward, its std, the fraction of groups with zero reward std, entropy, tool calls, step time)
are written to <out>/log_history.json and the rollout wall time per step to <out>/ledger.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evidenceloop.common import VERIFIER_VERSION_NEXT  # noqa: E402
from evidenceloop.rl import trl_env  # noqa: E402

CHAT_KW = {"enable_thinking": False}

PRESETS: dict[str, dict[str, Any]] = {
    "wordle-80gb": dict(group=16, per_device=8, accum=8, steps=150, lr=1e-6, scheduler="constant",
                        max_completion=3072, max_turns=12, vllm="colocate", dtype="bf16", lora_rank=16,
                        save_every=25),
    "t4x2": dict(group=16, per_device=1, accum=16, steps=600, lr=1e-6, scheduler="constant",
                 max_completion=3072, max_turns=12, vllm="server", dtype="fp16", lora_rank=16, save_every=5),
    "cpu-dry-run": dict(group=2, per_device=2, accum=1, steps=1, lr=1e-6, scheduler="constant",
                        max_completion=256, max_turns=3, vllm=None, dtype="fp32", lora_rank=0, save_every=0),
}


def dataset(public: str, private: str, verifier: str, reward: str, limit: int | None, buckets: list[str] | None):
    from datasets import Dataset

    trl_env.configure(public, private, verifier=verifier, reward=reward)
    ids = [tid for tid, t in trl_env._TASKS.items() if not buckets or t.get("bucket") in buckets]
    if limit:
        ids = ids[:limit]
    return Dataset.from_list(trl_env.dataset_rows(ids))


def tiny_random_model_and_tokenizer():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from selfcheck import standin_tokenizer

    tok = standin_tokenizer(["<|im_start|>user\n数据 规则 换算 草稿 V mV uV<|im_end|>"] * 4)
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=8192,
                      pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return Qwen3ForCausalLM(cfg), tok


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preset", choices=sorted(PRESETS), required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B", help="HF id or local path; ignored by cpu-dry-run")
    ap.add_argument("--adapter", default=None, help="SFT LoRA to start from (merged before GRPO)")
    ap.add_argument("--tasks", default="data/rl/ood_train.public.jsonl")
    ap.add_argument("--private", default="data/rl/ood_train.private.jsonl")
    ap.add_argument("--verifier", default=VERIFIER_VERSION_NEXT)
    ap.add_argument("--reward", choices=trl_env.REWARDS, default="process",
                    help="terminal (= binary), process (= shaped) or strict_timed; strict_timed is refused here: TRL "
                         "does not report which tool calls one generation made (see rl/rewards.py)")
    ap.add_argument("--buckets", default=None, help="comma list, e.g. mixed,ood_uv; default: all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    ap.add_argument("--steps", type=int, default=None, help="override the preset")
    ap.add_argument("--stop-at", type=int, default=None, help="save and stop after this step (session boundaries)")
    ap.add_argument("--resume", default=None, help="checkpoint dir to resume from")
    ap.add_argument("--scripted-policy", action="store_true",
                    help="cpu-dry-run only: replace generation with the scripted policy (reference for even rollouts, "
                         "skip_filter for odd ones), so tool execution, rewards and a non-zero loss are exercised")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if trl_env.rewards.canonical(a.reward) == "strict_timed":
        # protective refusal: under TRL every tool call is its own event with no generation marker, so the timing of
        # every write is unknown and every get_reward() would raise TimingUnknown; refuse before loading anything
        sys.exit("--reward strict_timed is not available for GRPO: TRL does not tell the environment which tool calls "
                 "one generation made. Train with terminal or process and grade with scripts/rl/timing_replay.py grade.")
    if a.scripted_policy and a.preset != "cpu-dry-run":
        ap.error("--scripted-policy is only for the CPU dry run")
    p = dict(PRESETS[a.preset])
    if a.steps:
        p["steps"] = a.steps
    if a.scripted_policy:  # whole episodes: the full tool budget and room for every tool result
        p.update(max_completion=4096, max_turns=12)

    os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    ds = dataset(a.tasks, a.private, a.verifier, a.reward, a.limit, a.buckets.split(",") if a.buckets else None)

    class ELGRPOTrainer(GRPOTrainer):
        """Render the environment's own tool schemas (execution still calls the environment's methods), and keep a
        ledger of rollout time (generation + tool calls + reward) per step."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._env_tools = {name: list(trl_env.EvidenceLoopEnv.TOOL_SCHEMAS) for name in self._env_tools}
            self.ledger: list[dict[str, float]] = []

        def _generate_and_score_completions(self, inputs: Any) -> Any:
            t0 = time.time()
            out = super()._generate_and_score_completions(inputs)
            self.ledger.append({"step": self.state.global_step, "rollout_s": time.time() - t0})
            return out

    class ScriptedDryRun(ELGRPOTrainer):
        """CPU dry run only. Generation is replaced by the scripted policy: each prompt's token ids are decoded, matched
        to the rollout's environment (task prompt + number of tool results so far), and the policy's next turn is
        tokenized as the completion. Everything after generation (parsing, tool execution, reward, loss) is TRL's."""

        def _generate_single_turn(self, prompt_ids, images, multimodal_fields, num_generations, has_tool_images=False):
            from evidenceloop.harness.scripted import next_action

            tok = self._tokenizer
            out, used = [], set()
            for ids in prompt_ids:  # rollouts come in ascending order, so the first unused match is this rollout's
                text = tok.decode(ids)
                n_results = text.count("<tool_response>")
                envs = [(i, e) for i, e in enumerate(self.environments)
                        if i not in used and e.task is not None and e.task["prompt"] in text
                        and len(e.events) == n_results]
                if not envs:
                    raise RuntimeError("dry run: no environment matches this prompt")
                i, env = envs[0]
                used.add(i)
                reply = next_action(env.messages, None if i % 2 == 0 else "skip_filter")
                out.append(tok(reply + "<|im_end|>", add_special_tokens=False)["input_ids"])
            return out, None, None

    class StopAt(TrainerCallback):
        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if a.stop_at and state.global_step >= a.stop_at:
                control.should_save = control.should_training_stop = True
            return control

    model: Any = a.model
    processing_class = None
    peft_config = None
    if a.preset == "cpu-dry-run":
        model, processing_class = tiny_random_model_and_tokenizer()
    elif a.adapter:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        base = AutoModelForCausalLM.from_pretrained(a.model, dtype="auto")
        model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
    if p["lora_rank"]:
        from peft import LoraConfig

        peft_config = LoraConfig(r=p["lora_rank"], lora_alpha=2 * p["lora_rank"], lora_dropout=0.0,
                                 target_modules="all-linear", task_type="CAUSAL_LM")

    vllm_kwargs: dict[str, Any] = {"use_vllm": False}
    if p["vllm"] == "colocate":
        vllm_kwargs = dict(use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.35,
                           vllm_importance_sampling_mode="token_truncate")
    elif p["vllm"] == "server":
        vllm_kwargs = dict(use_vllm=True, vllm_mode="server", vllm_server_base_url=a.vllm_url,
                           vllm_importance_sampling_mode="token_truncate")

    cfg = GRPOConfig(
        output_dir=a.out, learning_rate=p["lr"], lr_scheduler_type=p["scheduler"],
        per_device_train_batch_size=p["per_device"], gradient_accumulation_steps=p["accum"],
        num_generations=p["group"], max_completion_length=p["max_completion"],
        max_tool_calling_iterations=p["max_turns"], max_steps=p["steps"], temperature=1.0, beta=0.0,
        chat_template_kwargs=CHAT_KW, bf16=p["dtype"] == "bf16", fp16=p["dtype"] == "fp16",
        gradient_checkpointing=a.preset != "cpu-dry-run", logging_steps=1,
        save_strategy="steps" if p["save_every"] else "no", save_steps=p["save_every"] or 500,
        report_to="none", seed=0, log_completions=False, use_cpu=a.preset == "cpu-dry-run", **vllm_kwargs)

    trainer_cls = ScriptedDryRun if a.scripted_policy else ELGRPOTrainer
    trainer = trainer_cls(model=model, args=cfg, train_dataset=ds, environment_factory=trl_env.EvidenceLoopEnv,
                            processing_class=processing_class, peft_config=peft_config, callbacks=[StopAt()])
    t0 = time.time()
    trainer.train(resume_from_checkpoint=a.resume)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    (out / "ledger.json").write_text(json.dumps(trainer.ledger, indent=1))
    summary = {"preset": a.preset, "scripted_policy": a.scripted_policy, "params": p, "model": "tiny-random" if a.preset == "cpu-dry-run" else a.model,
               "adapter": a.adapter, "tasks": len(ds), "reward": a.reward, "verifier": a.verifier,
               "episodes": p["steps"] * p["per_device"] * p["accum"], "wall_s": round(time.time() - t0, 1)}
    (out / "run.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
