"""D19 (draft): fixed probes read during a DPO run, to see what moves first.

A probe file (el stage6 build) holds three fixed sets, chosen once by seed and hashed:
  pairs    preference pairs from the training file; at each probe point, log pi of the chosen and the rejected
           reply, summed over the reply tokens and split by token class (below), and the DPO loss against the
           reference values read at step 0
  sft      demonstrations from C's own SFT file; log pi per token of the demonstrated reply, by class, i.e. how
           much of what SFT taught is still there
  prompts  histories from C's SFT file; the next assistant message generated greedily, and whether its tool call
           parses as the harness parses it (harness/parser.py: valid JSON with a string name and an object
           arguments, nothing repaired)

Token classes, from the characters of each reply token (char_labels, token_classes):
  structure  every non-space character is JSON syntax inside <tool_call>...</tool_call>: { } [ ] : , and the
             quotation marks of strings
  value      touches a character of a value inside "arguments" (strings, numbers, true/false/null)
  other      the rest: tags, <|im_end|>, the tool name, the keys, text outside a call

Reading a probe changes nothing in training: no gradients, the model in eval mode (no dropout, so no random
numbers drawn), greedy decoding, the train mode restored afterwards. tests/test_dpo_probe.py checks that a run with
probes has exactly the steps and the adapter of a run without.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from evidenceloop.harness.parser import parse_assistant_output

CLASSES = ("structure", "value", "other")
_OPEN, _CLOSE = "<tool_call>", "</tool_call>"
_SYNTAX = set("{}[]:,")


def char_labels(text: str) -> list[str]:
    """A class for every character of a reply. JSON is only read between <tool_call> and </tool_call>; a call that
    is not valid JSON is still labelled as far as the scan gets, so broken output can be labelled too."""
    labels = ["other"] * len(text)
    pos = 0
    while True:
        start = text.find(_OPEN, pos)
        if start < 0:
            return labels
        begin = start + len(_OPEN)
        end = text.find(_CLOSE, begin)
        end = len(text) if end < 0 else end
        _label_json(text, begin, end, labels)
        pos = end + len(_CLOSE)


def _label_json(text: str, begin: int, end: int, labels: list[str]) -> None:
    """Label one call's JSON. Depth 1 is the call object ({"name": ..., "arguments": ...}); anything that is not
    a key at depth 2 or deeper, under "arguments", is a value."""
    stack: list[str] = []  # "{" or "["
    expect_key = False
    key_at_depth1 = None
    in_arguments = False
    i = begin
    while i < end:
        ch = text[i]
        if ch.isspace():
            labels[i] = "structure" if stack else "other"
            i += 1
            continue
        if ch in "{[":
            stack.append(ch)
            labels[i] = "structure"
            expect_key = ch == "{"
            if len(stack) == 2 and key_at_depth1 == "arguments":
                in_arguments = True
            i += 1
            continue
        if ch in "}]":
            labels[i] = "structure"
            if stack:
                stack.pop()
            if len(stack) < 2:
                in_arguments = False
            expect_key = False
            i += 1
            continue
        if ch == ",":
            labels[i] = "structure"
            expect_key = bool(stack) and stack[-1] == "{"
            i += 1
            continue
        if ch == ":":
            labels[i] = "structure"
            expect_key = False
            i += 1
            continue
        if ch == '"':
            j = i + 1
            while j < end and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            j = min(j, end)  # j == end: the string is not closed
            is_key = expect_key and bool(stack) and stack[-1] == "{"
            labels[i] = "structure"
            if j < end:
                labels[j] = "structure"
            inner = "value" if (in_arguments and not is_key) else "other"
            for k in range(i + 1, j):
                labels[k] = inner
            if is_key and len(stack) == 1:
                key_at_depth1 = text[i + 1:j]
            expect_key = False
            i = j + 1
            continue
        # a bare literal: number, true, false, null (or garbage in broken output)
        j = i
        while j < end and not text[j].isspace() and text[j] not in _SYNTAX and text[j] != '"':
            j += 1
        for k in range(i, j):
            labels[k] = "value" if in_arguments else "other"
        i = max(j, i + 1)


def token_spans(tokenizer: Any, ids: list[int]) -> tuple[str, list[tuple[int, int]]]:
    """The decoded reply and, for every token, the [start, end) of its characters, by decoding growing prefixes
    (a token that ends inside a multi-byte character gets the characters once they are complete)."""
    spans, prev = [], ""
    for k in range(len(ids)):
        text = tokenizer.decode(ids[:k + 1], skip_special_tokens=False)
        if text.endswith("�"):
            spans.append((len(prev), len(prev)))
            continue
        spans.append((len(prev), len(text)))
        prev = text
    return prev, spans


def token_classes(tokenizer: Any, ids: list[int]) -> list[str]:
    text, spans = token_spans(tokenizer, ids)
    labels = char_labels(text)
    out = []
    for start, end in spans:
        chars = [(text[k], labels[k]) for k in range(start, end)]
        if any(lab == "value" for _, lab in chars):
            out.append("value")
        elif chars and all(lab == "structure" for c, lab in chars if not c.isspace()) and any(
                not c.isspace() for c, _ in chars):
            out.append("structure")
        elif chars and all(c.isspace() for c, _ in chars):
            out.append(chars[0][1])  # whitespace: structure inside a call, other outside
        else:
            out.append("other")
    return out


def tool_call_status(text: str) -> str:
    """What the harness would make of one generated assistant message: valid_call, invalid_call (a call that does
    not parse) or no_call (a plain message)."""
    parsed = parse_assistant_output(text)
    if parsed.error:
        return "invalid_call"
    return "valid_call" if parsed.calls else "no_call"


def file_sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


class Probe:
    """The prepared probe sets for one tokenizer, and the readings taken during a run."""

    def __init__(self, tokenizer: Any, path: str, max_len: int, max_new_tokens: int | None = None, gen_batch: int = 4):
        from evidenceloop.train.dpo import prepare_pairs
        from evidenceloop.train.sft import _render, prepare

        with open(path, encoding="utf-8") as fh:
            spec = json.load(fh)
        self.path, self.sha256 = path, file_sha256(path)
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens or spec.get("max_new_tokens", 128)
        self.gen_batch = gen_batch  # 4 histories of ~3000 tokens: a KV cache well inside a T4 beside training
        self.pairs, skipped_pairs = prepare_pairs(tokenizer, spec["pairs"], max_len)
        self.sft, skipped_sft = prepare(tokenizer, spec["sft"], max_len)
        if skipped_pairs or skipped_sft:
            raise RuntimeError(f"探针里有太长的样本：{dict(skipped_pairs)} {dict(skipped_sft)}")
        render = _render(tokenizer)
        self.prompts = [tokenizer(render(p["prompt"], p["tools"], True), add_special_tokens=False)["input_ids"]
                        for p in spec["prompts"]]
        for example in [e[side] for e in self.pairs for side in ("chosen", "rejected")] + self.sft:
            example["classes"] = token_classes(tokenizer, example["input_ids"][example["n_prompt"]:])
        self.reference: list[tuple[float, float]] | None = None
        self.readings: list[dict[str, Any]] = []

    def describe(self) -> dict[str, Any]:
        def count(examples: list[dict[str, Any]]) -> dict[str, int]:
            return {c: sum(e["classes"].count(c) for e in examples) for c in CLASSES}
        return {"file": self.path, "sha256": self.sha256, "pairs": len(self.pairs), "sft": len(self.sft),
                "prompts": len(self.prompts), "max_new_tokens": self.max_new_tokens, "gen_batch": self.gen_batch,
                "tokens_by_class": {"chosen": count([e["chosen"] for e in self.pairs]),
                                    "rejected": count([e["rejected"] for e in self.pairs]),
                                    "sft": count(self.sft)}}

    def read(self, model: Any, step: int, device: str, use_fp16: bool, beta: float) -> dict[str, Any]:
        """One reading at `step` (0 = before the first update). The first reading also fixes the reference values
        of the probe pairs: a fresh adapter is the reference."""
        import torch

        causal_lm = model.get_base_model()
        was_training = model.training
        model.eval()
        with torch.no_grad():
            sums = {side: {c: 0.0 for c in CLASSES + ("all",)} for side in ("chosen", "rejected")}
            per_pair = []
            for example in self.pairs:
                got = []
                for side in ("chosen", "rejected"):
                    logps = _token_logps(causal_lm, example[side], device, use_fp16)
                    for c, lp in zip(example[side]["classes"], logps):
                        sums[side][c] += lp
                    total = sum(logps)
                    sums[side]["all"] += total
                    got.append(total)
                per_pair.append(tuple(got))
            if self.reference is None:
                self.reference = per_pair
            losses = []
            for (c, r), (rc, rr) in zip(per_pair, self.reference):
                margin = beta * ((c - rc) - (r - rr))
                losses.append(float(-torch.nn.functional.logsigmoid(torch.tensor(margin, dtype=torch.float64))))
            sft_sum = {c: 0.0 for c in CLASSES}
            sft_n = {c: 0 for c in CLASSES}
            for example in self.sft:
                for c, lp in zip(example["classes"], _token_logps(causal_lm, example, device, use_fp16)):
                    sft_sum[c] += lp
                    sft_n[c] += 1
            statuses = []
            pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
            for b in range(0, len(self.prompts), self.gen_batch):
                batch = self.prompts[b:b + self.gen_batch]
                width = max(len(ids) for ids in batch)
                # left padding, so every prompt ends where generation starts
                ids = torch.tensor([[pad] * (width - len(x)) + x for x in batch], device=device)
                mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in batch], device=device)
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_fp16):
                    out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=self.max_new_tokens,
                                         do_sample=False, pad_token_id=pad)
                for row in out[:, width:]:
                    text = self.tokenizer.decode(row, skip_special_tokens=False)
                    statuses.append(tool_call_status(text.split("<|im_end|>")[0]))
        model.train(was_training)
        n = len(self.pairs)
        reading = {
            "step": step,
            "loss": sum(losses) / n,
            "logp_chosen": {k: v / n for k, v in sums["chosen"].items()},
            "logp_rejected": {k: v / n for k, v in sums["rejected"].items()},
            "sft_logp_per_token": {c: (sft_sum[c] / sft_n[c] if sft_n[c] else None) for c in CLASSES},
            "generation": {s: statuses.count(s) for s in ("valid_call", "invalid_call", "no_call")},
        }
        self.readings.append(reading)
        return reading


def _token_logps(causal_lm: Any, example: dict[str, Any], device: str, use_fp16: bool) -> list[float]:
    """log pi of every reply token: the same positions and the same autocast as sft.example_loss, so the sum is
    minus that loss."""
    import torch

    n_prompt, n_sup = example["n_prompt"], example["n_supervised"]
    ids = torch.tensor([example["input_ids"]], device=device)
    target = torch.tensor(example["input_ids"][n_prompt:], device=device)
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_fp16):
        hidden = causal_lm.model(input_ids=ids, use_cache=False).last_hidden_state
        logits = causal_lm.lm_head(hidden[0, n_prompt - 1: n_prompt - 1 + n_sup])
    logp = torch.log_softmax(logits.float(), dim=-1).gather(1, target[:, None])[:, 0]
    return [float(v) for v in logp]
