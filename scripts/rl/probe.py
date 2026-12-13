"""Probe before GRPO: can the starting model (C) produce reward variance on the OOD training split?

GRPO learns only from groups whose rewards differ. On horizon-bench's tiny tier 45% of 8-groups had identical
rewards and policy entropy was 0.006 (reports/grpo); this measures the same things for EvidenceLoop before any
GPU time is spent on training.

  build   the OOD training split (rl/ood_split.py, protocol v1): test_ood's knob sampler, seeds 80000+, every task
          whose dedup key matches a frozen split or calib_ood dropped; hashes checked against configs/rl_ood_train.json
  run     episodes through the evaluation loop (harness/loop.py) with a sampling backend, then:
            pass@1 greedy (temperature 0), pass@8 at temperature 1.0 (8 attempts per task),
            the fraction of 8-groups whose rewards are all the same (binary and shaped reward),
            policy entropy: mean over generated tokens of H(p(. | context)) at temperature 1.0
          per bucket (ood_uv / all_mV / mixed) too. Success is graded with ver-0.1.7 and, for reference, ver-0.1.6.

Backends:
  mlx       the Mac (C = Qwen3-1.7B + LoRA adapter). Full-vocabulary entropy from mlx_lm's log-probabilities.
  vllm      a CUDA box. Entropy from the top-20 log-probabilities vLLM returns (a lower bound; labelled as such).
  hf        transformers on CPU or GPU, full-vocabulary entropy. Slow; for checks.
  scripted  CPU dry run, no model: the scripted policy, which at temperature > 0 replaces the reference with a random
            one of the 19 scripted wrong behaviours with probability --noise per episode. Its numbers say nothing
            about C; it only exercises the pipeline end to end.

--render picks the conversation format the model sees:
  eval  the format SFT data and `el eval` use (the model's own chat template; earlier assistant turns carry no
        empty <think></think>)
  trl   the format TRL 1.20 builds during GRPO (TRL's training template; every assistant turn keeps the empty
        <think></think> the generation prompt opened). scripts/rl/selfcheck.py shows the two differ.
Running both on the same model measures what that difference costs before training starts.

  python scripts/rl/probe.py build --count 300 --out data/rl
  python scripts/rl/probe.py run --backend scripted --tasks data/rl/ood_train.public.jsonl \
      --private data/rl/ood_train.private.jsonl --n-tasks 100 --out runs/probe_dry
  # on the Mac (C):
  python scripts/rl/probe.py run --backend mlx --model Qwen/Qwen3-1.7B --adapter <C adapter dir> --render trl \
      --tasks data/rl/ood_train.public.jsonl --private data/rl/ood_train.private.jsonl --n-tasks 100 --out runs/probe_C_trl
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time
from typing import Any

from evidenceloop.env.tools import tool_schemas
from evidenceloop.harness.backends import _template_messages
from evidenceloop.harness.loop import run_episodes
from evidenceloop.harness.scripted import CORRUPTIONS, next_action
from evidenceloop.rl import rewards

GROUP = 8


# ---- rendering ---------------------------------------------------------------------------------------------------
def chat_template_for(tokenizer: Any, render: str) -> str | None:
    """None: the tokenizer's own template. 'trl': the template TRL 1.20 trains with (needs `pip install trl==1.20.0`)."""
    if render == "eval":
        return None
    from trl.chat_template_utils import get_training_chat_template, is_chat_template_prefix_preserving

    return None if is_chat_template_prefix_preserving(tokenizer) else get_training_chat_template(tokenizer)


def render_text(tokenizer: Any, template: str | None, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    return tokenizer.apply_chat_template(_template_messages(messages), tools=tools, chat_template=template,
                                         add_generation_prompt=True, enable_thinking=False, tokenize=False)


def entropy_from_logprobs(logprobs: list[float]) -> float:
    return -sum(math.exp(lp) * lp for lp in logprobs if lp > -1e30)


# ---- backends ----------------------------------------------------------------------------------------------------
class _Base:
    temperature = 0.0
    seed = 0

    def set_sampling(self, temperature: float, seed: int) -> None:
        self.temperature, self.seed = temperature, seed
        self.token_entropies: list[float] = []


class NoisyScripted(_Base):
    """Dry-run stand-in. Per episode (identified by its first user message) it picks once: the reference, or with
    probability `noise` (only when temperature > 0) one of the 19 scripted wrong behaviours. No entropy."""

    def __init__(self, noise: float):
        self.noise = noise
        self.token_entropies = []
        self._choice: dict[str, str | None] = {}

    def set_sampling(self, temperature: float, seed: int) -> None:
        super().set_sampling(temperature, seed)
        self._choice = {}

    def _pick(self, key: str) -> str | None:
        if key not in self._choice:
            rng = random.Random(f"{self.seed}:{key}")
            self._choice[key] = rng.choice(CORRUPTIONS) if self.temperature > 0 and rng.random() < self.noise else None
        return self._choice[key]

    def generate_batch(self, batch, tools):
        return [next_action(m, self._pick(m[1]["content"])) for m in batch]

    def describe(self):
        return {"backend": "scripted-noisy", "noise": self.noise, "temperature": self.temperature, "seed": self.seed,
                "execution_mode": "mock"}


class MLXSampler(_Base):
    def __init__(self, model: str, adapter: str | None, render: str, max_tokens: int):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_sampler

        self.mx, self._step, self._make_sampler = mx, generate_step, make_sampler
        self.model, wrapper = load(model, adapter_path=adapter)
        # mlx_lm wraps the Hugging Face tokenizer; chat templates and TRL's template check want the original
        self.tokenizer = getattr(wrapper, "_tokenizer", wrapper)
        self.template = chat_template_for(self.tokenizer, render)
        self.model_name, self.adapter, self.render, self.max_tokens = model, adapter, render, max_tokens
        self.eos = set(getattr(wrapper, "eos_token_ids", None) or [self.tokenizer.eos_token_id])
        self.eos.add(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
        self.token_entropies = []

    def generate_batch(self, batch, tools):
        mx = self.mx
        mx.random.seed(self.seed)
        sampler = self._make_sampler(temp=self.temperature)
        outs = []
        for messages in batch:
            prompt = render_text(self.tokenizer, self.template, messages, tools)
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            toks = []
            for token, logprobs in self._step(mx.array(ids), self.model, max_tokens=self.max_tokens, sampler=sampler):
                token = int(token)
                # logprobs: the model's full log-softmax at this position (before the sampler)
                lp = logprobs.astype(mx.float32)
                self.token_entropies.append(float(-(mx.exp(lp) * lp).sum()))
                if token in self.eos:
                    break
                toks.append(token)
            outs.append(self.tokenizer.decode(toks))
        return outs

    def describe(self):
        return {"backend": "mlx", "model": self.model_name, "adapter": self.adapter, "render": self.render,
                "temperature": self.temperature, "seed": self.seed, "max_tokens": self.max_tokens,
                "entropy": "full vocabulary", "execution_mode": "real_model"}


class VLLMSampler(_Base):
    def __init__(self, model: str, adapter: str | None, render: str, max_tokens: int, dtype: str, tp: int):
        from vllm import LLM

        self.llm = LLM(model=model, dtype=dtype, tensor_parallel_size=tp, max_model_len=8192,
                       enable_lora=adapter is not None, seed=0)
        self.tokenizer = self.llm.get_tokenizer()
        self.template = chat_template_for(self.tokenizer, render)
        self.lora = None
        if adapter:
            from vllm.lora.request import LoRARequest
            self.lora = LoRARequest("adapter", 1, adapter)
        self.model_name, self.adapter, self.render, self.max_tokens = model, adapter, render, max_tokens
        self.token_entropies = []

    def generate_batch(self, batch, tools):
        from vllm import SamplingParams

        params = SamplingParams(temperature=self.temperature, top_p=1.0, top_k=-1, max_tokens=self.max_tokens,
                                seed=self.seed, logprobs=20)
        prompts = [render_text(self.tokenizer, self.template, m, tools) for m in batch]
        results = self.llm.generate(prompts, params, lora_request=self.lora, use_tqdm=False)
        for r in results:
            for pos in r.outputs[0].logprobs or []:
                # top-20 only: a lower bound on the entropy (the rest of the mass is left out)
                self.token_entropies.append(entropy_from_logprobs([lp.logprob for lp in pos.values()]))
        return [r.outputs[0].text for r in results]

    def describe(self):
        return {"backend": "vllm", "model": self.model_name, "adapter": self.adapter, "render": self.render,
                "temperature": self.temperature, "seed": self.seed, "max_tokens": self.max_tokens,
                "entropy": "top-20 lower bound", "execution_mode": "real_model"}


class HFSampler(_Base):
    def __init__(self, model: Any, tokenizer: Any, render: str, max_tokens: int, label: str):
        import torch

        self.torch, self.model, self.tokenizer = torch, model, tokenizer
        self.template = chat_template_for(tokenizer, render)
        self.render, self.max_tokens, self.label = render, max_tokens, label
        self.token_entropies = []

    @classmethod
    def load(cls, model: str, adapter: str | None, render: str, max_tokens: int) -> "HFSampler":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if model == "tiny-random":
            return cls.tiny_random(render, max_tokens)
        tok = AutoTokenizer.from_pretrained(model)
        m = AutoModelForCausalLM.from_pretrained(model)
        if adapter:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, adapter)
        return cls(m.eval(), tok, render, max_tokens, f"{model}+{adapter}" if adapter else model)

    @classmethod
    def tiny_random(cls, render: str, max_tokens: int) -> "HFSampler":
        """CPU dry run of this code path without any download: a 2-layer Qwen3 with random weights and the stand-in
        tokenizer of selfcheck.py (Qwen3's chat template as TRL ships it). Its outputs are noise."""
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from selfcheck import standin_tokenizer

        tok = standin_tokenizer(["<|im_start|>user\n数据 规则 换算 草稿 V mV uV<|im_end|>"] * 4)
        torch.manual_seed(0)
        cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=8192)
        return cls(Qwen3ForCausalLM(cfg).eval(), tok, render, max_tokens, "tiny-random (dry run)")

    def generate_batch(self, batch, tools):
        torch = self.torch
        outs = []
        for i, messages in enumerate(batch):
            torch.manual_seed(self.seed * 100003 + i)
            prompt = render_text(self.tokenizer, self.template, messages, tools)
            enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            sample = self.temperature > 0
            # a fresh GenerationConfig, so the model card's defaults (Qwen3: temperature 0.6, top_k 20, top_p 0.95)
            # do not narrow the distribution being measured
            from transformers import GenerationConfig
            gen = GenerationConfig(max_new_tokens=self.max_tokens, do_sample=sample,
                                   temperature=self.temperature if sample else 1.0, top_p=1.0, top_k=None,
                                   eos_token_id=self.tokenizer.convert_tokens_to_ids("<|im_end|>"),
                                   pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
            with torch.inference_mode():
                out = self.model.generate(**enc, generation_config=gen, output_logits=True, return_dict_in_generate=True)
            for logits in out.logits:  # raw logits, before temperature and filtering
                lp = torch.log_softmax(logits[0].float(), dim=-1)
                self.token_entropies.append(float(-(lp.exp() * lp).sum()))
            outs.append(self.tokenizer.decode(out.sequences[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        return outs

    def describe(self):
        return {"backend": "hf", "model": self.label, "render": self.render, "temperature": self.temperature,
                "seed": self.seed, "max_tokens": self.max_tokens, "entropy": "full vocabulary",
                "execution_mode": "real_model"}


# ---- metrics -----------------------------------------------------------------------------------------------------
def grade(traces: list[dict[str, Any]], privates: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for tr in traces:
        p = privates[tr["task_id"]]
        s = rewards.score(tr, p, "ver-0.1.7")  # the same scoring path as training (rl/trl_env.py)
        t = s["timing"]
        rows.append({"task_id": tr["task_id"], "bucket": tr["bucket"].split("|")[1], "success": int(s["v017"]),
                     "success_v016": int(s["v016"]), "shaped": round(s["process"], 6),
                     "strict_timed": None if s["strict_timed"] is None else round(s["strict_timed"], 6),
                     "timed_final_write": t["final_write"], "timed_every_write": t["every_write"],
                     "phi_end": s["shaping"]["phi_end"], "termination": tr["termination"], "turns": tr["turns"]})
    return rows


def summarise(greedy: list[dict[str, Any]], groups: dict[str, list[dict[str, Any]]],
              entropies: list[float]) -> dict[str, Any]:
    def part(task_ids: set[str]) -> dict[str, Any]:
        g = [r for r in greedy if r["task_id"] in task_ids]
        gs = {t: rows for t, rows in groups.items() if t in task_ids}
        n = len(gs)
        flat = [r for rows in gs.values() for r in rows]
        same_bin = sum(len({r["success"] for r in rows}) == 1 for rows in gs.values())
        same_shaped = sum(len({r["shaped"] for r in rows}) == 1 for rows in gs.values())
        all_zero = sum(all(r["success"] == 0 for r in rows) for rows in gs.values())
        return {"tasks": n,
                "pass1_greedy": sum(r["success"] for r in g) / max(len(g), 1),
                "pass1_greedy_v016": sum(r["success_v016"] for r in g) / max(len(g), 1),
                "pass1_sampled": sum(r["success"] for r in flat) / max(len(flat), 1),
                f"pass{GROUP}_sampled": sum(any(r["success"] for r in rows) for rows in gs.values()) / max(n, 1),
                "groups_identical_binary": same_bin / max(n, 1),
                "groups_identical_shaped": same_shaped / max(n, 1),
                "groups_all_fail": all_zero / max(n, 1),
                "mean_phi_end_sampled": sum(r["phi_end"] for r in flat) / max(len(flat), 1)}

    ids = set(groups)
    out = {"all": part(ids)}
    for bucket in sorted({r["bucket"] for rows in groups.values() for r in rows}):
        out[bucket] = part({t for t, rows in groups.items() if rows[0]["bucket"] == bucket})
    out["entropy"] = ({"tokens": len(entropies), "mean": sum(entropies) / len(entropies)} if entropies else None)
    return out


def summarise_greedy(greedy: list[dict[str, Any]]) -> dict[str, Any]:
    """--samples 0: greedy pass@1 only (used to compare the two renders on the same tasks)."""
    def part(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {"tasks": len(rows), "pass1_greedy": sum(r["success"] for r in rows) / max(len(rows), 1),
                "pass1_greedy_v016": sum(r["success_v016"] for r in rows) / max(len(rows), 1),
                "mean_phi_end_greedy": sum(r["phi_end"] for r in rows) / max(len(rows), 1)}
    out = {"all": part(greedy)}
    for bucket in sorted({r["bucket"] for r in greedy}):
        out[bucket] = part([r for r in greedy if r["bucket"] == bucket])
    out["entropy"] = None
    return out


def render_md(summary: dict[str, Any], meta: dict[str, Any]) -> str:
    if not meta["group"]:
        lines = [f"# 探测结果（{meta['backend']['backend']}，render={meta['render']}，只跑贪心）", "",
                 f"任务 {meta['n_tasks']} 个（{meta['tasks']}），每题贪心 1 次，最多 {meta['max_turns']} 轮。"
                 f"判分 ver-0.1.7（括号内 ver-0.1.6）。用时 {meta['seconds']:.0f} 秒。", "",
                 "| 部分 | 任务 | 贪心 pass@1 | 平均 Φ终 |", "|---|---:|---:|---:|"]
        for name, s in summary.items():
            if name != "entropy":
                lines.append(f"| {name} | {s['tasks']} | {s['pass1_greedy']:.1%}（{s['pass1_greedy_v016']:.1%}） | "
                             f"{s['mean_phi_end_greedy']:.3f} |")
        return "\n".join(lines) + "\n"
    lines = [f"# 探测结果（{meta['backend']['backend']}，render={meta['render']}）", "",
             f"任务 {meta['n_tasks']} 个（{meta['tasks']}），每题贪心 1 次 + 温度 {meta['temperature']} 采样 {GROUP} 次，"
             f"最多 {meta['max_turns']} 轮。判分 ver-0.1.7（括号内 ver-0.1.6）。用时 {meta['seconds']:.0f} 秒。", "",
             "| 部分 | 任务 | 贪心 pass@1 | 采样 pass@1 | 采样 pass@8 | 8 条 0/1 奖励全同 | 8 条过程分奖励全同 | 8 条全失败 | 平均 Φ终 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in summary.items():
        if name == "entropy":
            continue
        lines.append(f"| {name} | {s['tasks']} | {s['pass1_greedy']:.1%}（{s['pass1_greedy_v016']:.1%}） | "
                     f"{s['pass1_sampled']:.1%} | {s[f'pass{GROUP}_sampled']:.1%} | {s['groups_identical_binary']:.1%} | "
                     f"{s['groups_identical_shaped']:.1%} | {s['groups_all_fail']:.1%} | {s['mean_phi_end_sampled']:.3f} |")
    e = summary.get("entropy")
    lines += ["", f"策略熵（每个生成 token 的平均熵，温度 1.0）：{e['mean']:.4f}（{e['tokens']} 个 token，{meta['backend'].get('entropy')}）"
              if e else "策略熵：这个后端不提供（脚本策略没有概率分布）。"]
    if meta["backend"].get("execution_mode") == "mock":
        lines += ["", "注意：这是脚本策略的空跑，数字只说明流程能跑通，和 C 模型无关。"]
    return "\n".join(lines) + "\n"


# ---- commands ----------------------------------------------------------------------------------------------------
def cmd_build(a: argparse.Namespace) -> None:
    """The OOD training split. Exclusion comes from the seven reference splits regenerated in memory (six frozen +
    calib_ood, hashes checked), not from whatever files sit in data/tasks; --exclude adds more private files."""
    from evidenceloop.rl.ood_split import build, recorded_hashes

    r = build(a.count, a.exclude or [], protocol=a.protocol)
    os.makedirs(a.out, exist_ok=True)
    for kind in ("public", "private", "rejects"):
        with open(os.path.join(a.out, f"ood_train.{kind}.jsonl"), "w", encoding="utf-8") as fh:
            for row in r[kind]:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "ood_train.manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(r["manifest"], fh, ensure_ascii=False, indent=1)
    m = r["manifest"]
    print(json.dumps({k: v for k, v in m.items() if k not in ("dropped_by_dedup", "excluded_splits")}
                     | {"dropped": len(m["dropped_by_dedup"])}, ensure_ascii=False, indent=1))
    if not a.exclude:
        try:
            want = recorded_hashes(a.protocol, a.count)
        except KeyError:
            return  # no record for this count
        got = {"public": m["public_sha256"], "private": m["private_sha256"]}
        if got != want:
            sys.exit(f"{a.protocol} split hashes {got} differ from configs/rl_ood_train.json {want}")


def _read(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def make_backend(a: argparse.Namespace):
    if a.backend == "scripted":
        return NoisyScripted(a.noise)
    if a.backend == "mlx":
        return MLXSampler(a.model, a.adapter, a.render, a.max_tokens)
    if a.backend == "vllm":
        return VLLMSampler(a.model, a.adapter, a.render, a.max_tokens, a.dtype, a.tp)
    return HFSampler.load(a.model, a.adapter, a.render, a.max_tokens)


def run(a: argparse.Namespace, backend: Any = None) -> dict[str, Any]:
    tasks = _read(a.tasks)[: a.n_tasks]
    privates = {p["task_id"]: p for p in _read(a.private)}
    backend = backend or make_backend(a)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    backend.set_sampling(0.0, 0)
    greedy_traces = run_episodes(tasks, backend, max_turns=a.max_turns, attempt_seed=0)
    greedy = grade(greedy_traces, privates)
    t_greedy = time.time() - t0
    n_samples = GROUP if getattr(a, "samples", None) is None else a.samples
    print(f"[probe] greedy: {len(tasks)} episodes in {t_greedy:.0f} s ({t_greedy / max(len(tasks), 1):.1f} s each); "
          f"{n_samples} sampled rounds left, about {t_greedy * n_samples / 60:.0f} min", flush=True)
    groups: dict[str, list[dict[str, Any]]] = {t["task_id"]: [] for t in tasks} if n_samples else {}
    entropies: list[float] = []
    sampled_traces = []
    for k in range(n_samples):
        backend.set_sampling(a.temperature, 1 + k)
        traces = run_episodes(tasks, backend, max_turns=a.max_turns, attempt_seed=0)
        entropies += backend.token_entropies
        sampled_traces += traces
        for row in grade(traces, privates):
            groups[row["task_id"]].append(row)
        print(f"[probe] sampled round {k + 1}/{n_samples} done, {time.time() - t0:.0f} s so far", flush=True)
    summary = summarise(greedy, groups, entropies) if n_samples else summarise_greedy(greedy)
    meta = {"backend": backend.describe(), "render": getattr(backend, "render", "n/a"), "tasks": a.tasks,
            "n_tasks": len(tasks), "temperature": a.temperature, "max_turns": a.max_turns,
            "seconds": time.time() - t0, "group": n_samples}
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "summary": summary}, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(render_md(summary, meta))
    for name, traces in (("greedy", greedy_traces), ("sampled", sampled_traces)):
        with open(os.path.join(a.out, f"{name}.traces.jsonl"), "w", encoding="utf-8") as fh:
            for tr in traces:
                fh.write(json.dumps(tr, ensure_ascii=False, default=str) + "\n")
    print(render_md(summary, meta))
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--count", type=int, default=300)
    b.add_argument("--exclude", nargs="*", help="extra private files whose dedup keys are excluded (the six frozen "
                   "splits and calib_ood are always excluded under v1, regenerated in memory)")
    b.add_argument("--protocol", choices=("v1", "legacy-70000"), default="v1",
                   help="v1: seeds 80000+, excludes calib_ood too (default); legacy-70000: the historical split, "
                        "reproduction only (its first 150 tasks are calib_ood's)")
    b.add_argument("--out", default="data/rl")
    r = sub.add_parser("run")
    r.add_argument("--backend", required=True, choices=["scripted", "mlx", "vllm", "hf"])
    r.add_argument("--model")
    r.add_argument("--adapter")
    r.add_argument("--render", choices=["eval", "trl"], default="trl")
    r.add_argument("--tasks", default="data/rl/ood_train.public.jsonl")
    r.add_argument("--private", default="data/rl/ood_train.private.jsonl")
    r.add_argument("--n-tasks", type=int, default=100)
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--samples", type=int, default=None, help=f"sampled attempts per task (default {GROUP}; 0 = greedy only)")
    r.add_argument("--max-turns", type=int, default=12)
    r.add_argument("--max-tokens", type=int, default=512)
    r.add_argument("--noise", type=float, default=0.3, help="scripted backend only")
    r.add_argument("--dtype", default="half")
    r.add_argument("--tp", type=int, default=1)
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run" and a.backend != "scripted" and not a.model:
        sys.exit("--model is required for a model backend")
    cmd_build(a) if a.cmd == "build" else run(a)


if __name__ == "__main__":
    main()
