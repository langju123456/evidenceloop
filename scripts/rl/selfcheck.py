"""Token self-check: the SFT token sequence of an expert episode against the conversation TRL builds during GRPO.

TRL 1.20 (`GRPOTrainer` with `environment_factory`) builds a multi-turn rollout by concatenation:
    prompt (rendered with the generation prompt) + each assistant turn as generated + each batch of tool results
    as the suffix `_get_tool_suffix_ids` makes,
with a training chat template swapped in when the model's own template does not preserve prefixes
(`trl.chat_template_utils.get_training_chat_template`; Qwen3's template is one of those). SFT data here is made by
rendering the whole conversation once (`harness/backends.py: render_full`). If the two token sequences differ, SFT
teaches the model a context it never sees during GRPO.

The helpers below are TRL 1.20's construction, ported from horizon-bench `scripts/rl/hbrl.py` (which checked TRL
1.19's) and re-read against TRL 1.20's `grpo_trainer.py` (`_get_tool_suffix_ids`, `_tool_call_loop`).

For every expert episode (scripted reference, run through `EvidenceLoopEnv`) it reports:
  grpo_vs_sft_original  : TRL's concatenation vs the whole conversation under the model's own template (current SFT)
  grpo_vs_sft_training  : TRL's concatenation vs the whole conversation under the template TRL trains with
  assistant_spans_equal : the supervised tokens (assistant turns) are identical in both, position by position
  parse_ok              : every expert assistant turn parses back to the same tool call with TRL's parser
                          (parse_ok_after_schema_types: after TRL's cast of decimal strings to numbers)

  # the real tokenizer (needs access to huggingface.co, e.g. on the Mac):
  python scripts/rl/selfcheck.py --model Qwen/Qwen3-1.7B --n 20 --out reports/rl/selfcheck_qwen3.json
  # no network: Qwen3's chat template as TRL ships it, with a small byte-level BPE vocabulary trained here
  python scripts/rl/selfcheck.py --standin --n 20 --out reports/rl/selfcheck_standin.json

Needs: pip install "trl==1.20.0" (pulls transformers and torch; CPU is enough).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from evidenceloop.harness.backends import _template_messages
from evidenceloop.harness.scripted import CORRUPTIONS
from evidenceloop.rl import trl_env as T

CHAT_KW = {"enable_thinking": False}
TOOLS = T.EvidenceLoopEnv.TOOL_SCHEMAS
QWEN3_SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>",
                  "<tool_response>", "</tool_response>"]


def standin_tokenizer(texts: list[str]) -> Any:
    """Qwen3's chat template (trl/chat_templates/qwen3.jinja, the template TRL matches Qwen3 models by) on a byte-level
    BPE vocabulary trained on the rendered episodes, with Qwen3's special tokens as single tokens. Same template, other
    vocabulary: a token-level result here must be confirmed with the real tokenizer."""
    import transformers
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from trl.chat_template_utils import qwen3_chat_template

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=4000, special_tokens=QWEN3_SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer)
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    fast.chat_template = qwen3_chat_template
    return fast


def load_tokenizer(model: str | None, corpus: list[str]) -> tuple[Any, str | None, str]:
    from trl.chat_template_utils import add_response_schema, get_training_chat_template, is_chat_template_prefix_preserving

    if model:
        from transformers import AutoTokenizer
        tok, label = AutoTokenizer.from_pretrained(model), model
    else:
        tok, label = standin_tokenizer(corpus), "standin: trl qwen3.jinja + byte-level BPE trained here"
    if getattr(tok, "response_template", None) is None and getattr(tok, "response_schema", None) is None:
        tok = add_response_schema(tok)
    tmpl = None if is_chat_template_prefix_preserving(tok) else get_training_chat_template(tok)
    return tok, tmpl, label


def eos_ids(tok: Any) -> set[int]:
    ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    return {i for i in ids if isinstance(i, int) and i >= 0}


def render(tok: Any, tmpl: str | None, messages: list[dict[str, Any]], tools: Any = None, gen: bool = False) -> list[int]:
    out = tok.apply_chat_template(messages, tools=tools, chat_template=tmpl, add_generation_prompt=gen, tokenize=True,
                                  return_dict=False, **CHAT_KW)
    return list(out["input_ids"] if isinstance(out, dict) else out)


def tool_suffix_ids(tok: Any, tmpl: str | None, tool_messages: list[dict[str, Any]]) -> list[int]:
    """TRL 1.20 `GRPOTrainer._get_tool_suffix_ids` (text-only branch), line for line."""
    dummy = [{"role": "user", "content": "dummy"},
             {"role": "assistant", "content": "",
              "tool_calls": [{"type": "function", "function": {"name": tool_messages[0]["name"], "arguments": {}}}]}]
    prefix = render(tok, tmpl, dummy, gen=False)
    full = render(tok, tmpl, dummy + tool_messages, gen=True)
    while not tok.decode(prefix[-1:]).strip():
        prefix = prefix[:-1]
    if full[: len(prefix)] != prefix:
        raise ValueError("Unexpected tokenization: the trimmed prefix IDs are not a prefix of the full IDs.")
    suffix = full[len(prefix):]
    if suffix and suffix[0] in eos_ids(tok):
        suffix = suffix[1:]
    return suffix


def assistant_ids(tok: Any, tmpl: str | None, message: dict[str, Any]) -> list[int]:
    """The tokens the model emits for `message` after the generation prompt, ending with <|im_end|>."""
    dummy = [{"role": "user", "content": "dummy"}]
    head = render(tok, tmpl, dummy, gen=True)
    full = render(tok, tmpl, [*dummy, message], gen=False)
    if full[: len(head)] != head:
        raise ValueError("assistant turn does not start with the generation prompt: "
                         f"{tok.decode(head[-12:])!r} vs {tok.decode(full[len(head) - 12: len(head) + 4])!r}")
    out = full[len(head):]
    while out and not tok.decode(out[-1:]).strip():
        out = out[:-1]
    if not out or out[-1] not in eos_ids(tok):
        raise ValueError(f"assistant turn does not end with an end-of-turn token: {tok.decode(out[-6:])!r}")
    return out


def grpo_tokens(tok: Any, tmpl: str | None, ep: dict[str, Any]) -> tuple[list[int], list[int]]:
    """TRL's concatenation for an episode, and its mask (1 on assistant tokens, the ones GRPO and SFT train on)."""
    ids = render(tok, tmpl, ep["prompt"], tools=TOOLS, gen=True)
    mask = [0] * len(ids)
    turns, i = ep["turns"], 0
    while i < len(turns):
        msg = turns[i]
        a = assistant_ids(tok, tmpl, msg)
        ids += a
        mask += [1] * len(a)
        i += 1
        results = []
        while i < len(turns) and turns[i]["role"] == "tool":
            results.append(turns[i])
            i += 1
        if results:
            s = tool_suffix_ids(tok, tmpl, results)
            ids += s
            mask += [0] * len(s)
    return ids, mask


def sft_tokens(tok: Any, tmpl: str | None, ep: dict[str, Any]) -> list[int]:
    """The SFT path: the whole conversation rendered once (render_full: no generation prompt, tool names dropped).
    An episode cut by the turn budget ends on a tool result; TRL has then already appended the next generation prompt
    (it comes with the tool suffix), so that one is rendered with it."""
    ends_on_tool = ep["turns"][-1]["role"] == "tool"
    out = tok.apply_chat_template(_template_messages(ep["prompt"] + ep["turns"]), tools=TOOLS, chat_template=tmpl,
                                  add_generation_prompt=ends_on_tool, enable_thinking=False, tokenize=True,
                                  return_dict=False)
    ids = list(out["input_ids"] if isinstance(out, dict) else out)
    while not ends_on_tool and ids and not tok.decode(ids[-1:]).strip():  # newline after the final <|im_end|>
        ids = ids[:-1]
    return ids


def _as_schema_types(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """TRL's parser casts arguments to the tool schema's types: the scripted policy writes statistics as decimal strings
    ("1.24912") and the schema says number, so the parsed call carries 1.24912. tests/test_rl_env.py checks that the
    verifier and the reward do not change under that cast."""
    props = next(t["function"]["parameters"]["properties"] for t in TOOLS if t["function"]["name"] == name)
    return {k: float(v) if props.get(k, {}).get("type") == "number" and isinstance(v, str) else v for k, v in args.items()}


def compare(tok: Any, a: list[int], b: list[int]) -> dict[str, Any]:
    same = 0
    while same < min(len(a), len(b)) and a[same] == b[same]:
        same += 1
    return {"equal": a == b, "grpo_len": len(a), "sft_len": len(b), "same_prefix": same,
            "grpo_at_diff": tok.decode(a[same: same + 12]) if same < len(a) else "",
            "sft_at_diff": tok.decode(b[same: same + 12]) if same < len(b) else ""}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", help="tokenizer to load, e.g. Qwen/Qwen3-1.7B")
    g.add_argument("--standin", action="store_true", help="no network: Qwen3's template on a vocabulary trained here")
    ap.add_argument("--public", default="data/tasks/gen-0.2.1/test_ood.public.jsonl")
    ap.add_argument("--private", default="data/tasks/gen-0.2.1/test_ood.private.jsonl")
    ap.add_argument("--n", type=int, default=20, help="tasks; each runs the reference and every corruption")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    from trl.chat_template_utils import parse_response

    T.configure(a.public, a.private)
    episodes = []
    for tid in list(T._TASKS)[: a.n]:
        for corruption in (None, *CORRUPTIONS):
            episodes.append((corruption, T.expert_episode(tid, corruption)))
    corpus = []
    if a.standin:
        from trl.chat_template_utils import qwen3_chat_template
        import jinja2  # noqa: F401  (pulled in by transformers)
        from transformers import PreTrainedTokenizerFast
        from tokenizers import Tokenizer, models
        probe = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.BPE()))
        probe.chat_template = qwen3_chat_template
        corpus = [probe.apply_chat_template(_template_messages(ep["prompt"] + ep["turns"]), tools=TOOLS,
                                            tokenize=False, **CHAT_KW) for _, ep in episodes[:200]]
    tok, tmpl, label = load_tokenizer(a.model, corpus)
    original = None  # the model's own template
    out: dict[str, Any] = {"tokenizer": label, "training_template_swapped": tmpl is not None, "episodes": len(episodes),
                           "trl": __import__("trl").__version__, "transformers": __import__("transformers").__version__}
    counts = {"grpo_eq_sft_original": 0, "grpo_eq_sft_training": 0, "assistant_spans_equal": 0,
              "parse_ok": 0, "parse_ok_after_schema_types": 0, "parse_total": 0}
    first_diffs, lengths = {}, []
    prompt = render(tok, tmpl, episodes[0][1]["prompt"], tools=TOOLS, gen=True)
    for corruption, ep in episodes:
        g_ids, g_mask = grpo_tokens(tok, tmpl, ep)
        s_orig = sft_tokens(tok, original, ep)
        s_train = sft_tokens(tok, tmpl, ep)
        c_orig, c_train = compare(tok, g_ids, s_orig), compare(tok, g_ids, s_train)
        counts["grpo_eq_sft_original"] += c_orig["equal"]
        counts["grpo_eq_sft_training"] += c_train["equal"]
        if c_train["equal"]:
            counts["assistant_spans_equal"] += 1
        lengths.append(len(g_ids))
        if not c_orig["equal"] and "original" not in first_diffs:
            first_diffs["original"] = {"task": ep["task_id"], "corruption": corruption, **c_orig}
        if not c_train["equal"] and "training" not in first_diffs:
            first_diffs["training"] = {"task": ep["task_id"], "corruption": corruption, **c_train}
        for msg in ep["turns"]:
            if msg["role"] != "assistant" or not msg.get("tool_calls"):
                continue
            parsed = parse_response(tok, assistant_ids(tok, tmpl, msg), prefix=prompt, tools=TOOLS)
            want = msg["tool_calls"][0]["function"]
            got = (parsed.get("tool_calls") or [{}])[0].get("function", {})
            counts["parse_total"] += 1
            counts["parse_ok"] += got.get("name") == want["name"] and got.get("arguments") == want["arguments"]
            counts["parse_ok_after_schema_types"] += got.get("name") == want["name"] and \
                got.get("arguments") == _as_schema_types(want["name"], want["arguments"])
    out.update(counts)
    out["first_diff"] = first_diffs
    out["episode_tokens"] = {"min": min(lengths), "max": max(lengths), "mean": round(sum(lengths) / len(lengths), 1)}
    out["prompt_tokens"] = len(prompt)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
    ok = counts["grpo_eq_sft_training"] == len(episodes) and counts["parse_ok_after_schema_types"] == counts["parse_total"]
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
