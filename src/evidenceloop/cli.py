"""el: the EvidenceLoop command line.

  el tasks build  --split calibration --n 60 --out data/tasks
  el run          --tasks data/tasks/calibration.public.jsonl --backend mlx --model Qwen/Qwen3-0.6B --out runs/calib_mlx
  el eval         --traces runs/calib_mlx/traces.jsonl --private data/tasks/calibration.private.jsonl --out runs/calib_mlx/evals.jsonl
  el report baseline --evals runs/calib_mlx/evals.jsonl --names base --out reports/baseline.md
  el freeze       --tasks-dir data/tasks/gen-0.2.0 --base Qwen/Qwen3-1.7B --calibration reports/calibration_x.md
  el data build   --policy targeted --seed 1 --n 200 --evals runs/mining/evals.jsonl --out data/sft/C1
  el export sft   --records data/sft/B1/records.jsonl data/sft/C1/records.jsonl data/sft/D1/records.jsonl \
                  --names B1 C1 D1 --format trl --seed 1 --out data/sft/export_seed1
  el frozen verify --tasks-dir data/tasks/gen-0.2.1
  el warmup build --tasks-dir data/tasks/gen-0.2.1 --out data/warmup
  el warmup check --evals runs/W25_train_mining/evals.jsonl --out reports/warmup_check_W25.md
  el stage4 build --evals runs/W25_train_mining/evals.jsonl --tasks-dir data/tasks/gen-0.2.1 \
                  --warmup-records data/warmup/dose100.records.jsonl
  el stage4 compare --split test_id --row W=runs/W25_stage4/evals_test_id.jsonl \
                  --row B:1=runs/B1_stage4/evals_test_id.jsonl --row C:1=runs/C1_stage4/evals_test_id.jsonl ... --out x.md
  el stage5 freeze --tasks-dir data/tasks/gen-0.2.1 \
                  --exclude-records data/warmup/dose100.records.jsonl data/stage4/B1/records.jsonl ...
  el stage5 build --evals runs/W25_train_mining/evals.jsonl --tasks-dir data/tasks/gen-0.2.1 \
                  --warmup-records data/warmup/dose100.records.jsonl
  el stage5 gate  --row C:1=runs/C1_calib/evals_calib_hard.jsonl --row C:2=... --row C:3=... --out reports/stage5_gate.md
  el stage5 compare --split test_hard --row W=runs/W25_stage5/evals_test_hard.jsonl --row C:1=... --row P:1=... \
                  --row CP:1=... --out x.md

`run` never opens a private file: the model side of the pipeline cannot see answers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

from evidenceloop.data.export import build_manifest, expand, match_budgets, supervised_size, to_format, write_jsonl


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _require(*paths: str) -> None:
    """Inputs must exist: a missing file would otherwise read as empty and give an empty result."""
    missing = [path for path in paths if not os.path.exists(path)]
    if missing:
        sys.exit(f"找不到 {', '.join(missing)}")


def _append_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def cmd_tasks_build(args: argparse.Namespace) -> None:
    from evidenceloop.tasks.generator import generate_split

    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, f"{args.split}.public.jsonl")
    if os.path.exists(target) and not args.force:
        print(f"{target} 已存在，跳过（已有轨迹依赖这些题目；确实要重新生成请加 --force，或换一个 --out 目录）")
        return
    publics, privates, rejects = generate_split(args.split, args.n)
    write_jsonl(os.path.join(args.out, f"{args.split}.public.jsonl"), publics)
    write_jsonl(os.path.join(args.out, f"{args.split}.private.jsonl"), privates)
    write_jsonl(os.path.join(args.out, f"{args.split}.rejects.jsonl"), rejects)
    print(f"{args.split}: {len(publics)} tasks, {len(rejects)} rejected")


FREEZE_SIZES = {"train_mining": 200, "validation": 50, "test_id": 150, "test_ood": 150}


def _sha256_file(path: str) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cmd_freeze(args: argparse.Namespace) -> None:
    """Build the official splits once (never overwritten), check them, and record what was frozen."""
    from datetime import date

    from evidenceloop.common import ENV_VERSION, GENERATOR_VERSION, VERIFIER_VERSION
    from evidenceloop.tasks.generator import OOD_TEMPLATES, generate_split

    sizes = dict(FREEZE_SIZES)
    for item in args.sizes or []:
        split, _, n = item.partition("=")
        if split not in sizes or not n.isdigit():
            sys.exit(f"--sizes 的写法是 split=数量，split 取 {', '.join(sizes)}")
        sizes[split] = int(n)
    missing = [path for path in args.calibration if not os.path.exists(path)]
    if missing:
        sys.exit(f"找不到校准报告 {', '.join(missing)}：冻结要写明是根据哪几份校准定的")
    os.makedirs(args.tasks_dir, exist_ok=True)

    record: dict[str, Any] = {"splits": {}}
    keys: dict[str, set[str]] = {}
    has_calibration = os.path.exists(os.path.join(args.tasks_dir, "calibration.public.jsonl"))
    for split in (("calibration",) if has_calibration else ()) + tuple(sizes):
        public = os.path.join(args.tasks_dir, f"{split}.public.jsonl")
        private = os.path.join(args.tasks_dir, f"{split}.private.jsonl")
        if split != "calibration" and not os.path.exists(public):
            publics, privates, rejects = generate_split(split, sizes[split])
            write_jsonl(public, publics)
            write_jsonl(private, privates)
            write_jsonl(os.path.join(args.tasks_dir, f"{split}.rejects.jsonl"), rejects)
        pubs, privs = _read_jsonl(public), _read_jsonl(private)
        if not pubs:
            sys.exit(f"{public} 不存在或为空")
        if split != "calibration" and len(pubs) != sizes[split]:
            sys.exit(f"{public} 里有 {len(pubs)} 道题，要求 {sizes[split]} 道；已有的划分不会被覆盖，请换一个目录")
        if {p["generator_version"] for p in pubs} != {GENERATOR_VERSION}:
            sys.exit(f"{public} 不是用当前生成器 {GENERATOR_VERSION} 生成的")
        templates = {p["knobs"]["template"] for p in pubs}
        if (split == "test_ood") != bool(templates & set(OOD_TEMPLATES)) or (split == "test_ood" and not templates <= set(OOD_TEMPLATES)):
            sys.exit(f"{split} 的提示模板没有按 OOD 规则隔离：{sorted(templates)}")
        keys[split] = {p["dedup_key"] for p in privs}
        record["splits"][split] = {
            "n": len(pubs),
            "short_tier": sum(1 for p in pubs if p["knobs"]["units"] == "all_V"),
            "public_sha256": _sha256_file(public),
            "private_sha256": _sha256_file(private),
        }
    names = list(keys)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = keys[a] & keys[b]
            if shared:
                sys.exit(f"{a} 和 {b} 有 {len(shared)} 道题内容重复，不能冻结")

    record = {
        "frozen_at": date.today().isoformat(),
        "base_model": args.base,
        "generator_version": GENERATOR_VERSION,
        "env_version": ENV_VERSION,
        "verifier_version": VERIFIER_VERSION,
        "calibration_reports": args.calibration,
        "note": args.note or "",
        "tasks_dir": args.tasks_dir,
        "checks": {"no_duplicates_across_splits": True, "ood_templates_isolated": True},
        "reproducibility": "data/ 不进版本库；题目由生成器确定性生成，重新生成后哈希应与这里一致。test_id 与 test_ood 在阶段三之前保持密封。",
        **record,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    for split, info in record["splits"].items():
        print(f"{split:13s} {info['n']:4d} 道（简单档 {info['short_tier']}）  {info['public_sha256'][:12]}")
    print(f"已冻结：基座 {args.base}，{GENERATOR_VERSION} / {ENV_VERSION} / {VERIFIER_VERSION} → {args.out}")


def cmd_frozen_verify(args: argparse.Namespace) -> None:
    """Regenerate any missing frozen split files and check them against configs/frozen.json (on Kaggle,
    or any fresh clone: data/ is not in the repo). Existing files are never overwritten."""
    from evidenceloop.common import GENERATOR_VERSION
    from evidenceloop.tasks.generator import generate_split

    with open(args.record, encoding="utf-8") as fh:
        record = json.load(fh)
    if record["generator_version"] != GENERATOR_VERSION:
        sys.exit(f"冻结记录是 {record['generator_version']}，当前生成器是 {GENERATOR_VERSION}，不能核对")
    tasks_dir = args.tasks_dir or record["tasks_dir"]
    os.makedirs(tasks_dir, exist_ok=True)
    bad = []
    for split, info in record["splits"].items():
        public = os.path.join(tasks_dir, f"{split}.public.jsonl")
        private = os.path.join(tasks_dir, f"{split}.private.jsonl")
        if not os.path.exists(public):
            publics, privates, rejects = generate_split(split, info["n"])
            write_jsonl(public, publics)
            write_jsonl(private, privates)
            write_jsonl(os.path.join(tasks_dir, f"{split}.rejects.jsonl"), rejects)
        same = _sha256_file(public) == info["public_sha256"] and _sha256_file(private) == info["private_sha256"]
        print(f"{split:13s} {'一致' if same else '不一致'}")
        if not same:
            bad.append(split)
    if bad:
        sys.exit(f"{', '.join(bad)} 和冻结记录对不上，不能继续")
    print(f"四个划分都和 {args.record} 一致")


def cmd_warmup_build(args: argparse.Namespace) -> None:
    """D11: build the warm-up doses once, record seeds and hashes; on a second machine, check them."""
    from evidenceloop.common import ENV_VERSION, GENERATOR_VERSION, VERIFIER_VERSION
    from evidenceloop.data.warmup import build_warmup

    result = build_warmup(args.tasks_dir, args.seed, tuple(args.doses))
    built = result["built"]
    os.makedirs(args.out, exist_ok=True)
    doses = {}
    for dose, records in result["doses"].items():
        samples = [s for r in records for s in expand(r)]
        write_jsonl(os.path.join(args.out, f"dose{dose}.records.jsonl"), records)
        trl_path = os.path.join(args.out, f"dose{dose}.trl.jsonl")
        write_jsonl(trl_path, [to_format(s, "trl") for s in samples])
        doses[str(dose)] = {"tasks": len(records), "samples": len(samples),
                            "supervised_chars": sum(supervised_size(s) for s in samples),
                            "trl_sha256": _sha256_file(trl_path)}
    write_jsonl(os.path.join(args.out, "rejects.jsonl"), built["rejects"])
    record = {
        "decision": "D11",
        "generator_version": GENERATOR_VERSION,
        "env_version": ENV_VERSION,
        "verifier_version": VERIFIER_VERSION,
        "policy": "uniform",
        "seed": args.seed,
        "doses": doses,
        "nested": "小档是大档的前缀：同一串题的前 N 道",
        "frozen_tasks_dir": args.tasks_dir,
        "frozen_splits_checked": result["frozen_splits"],
        "excluded_frozen_duplicates": result["excluded_frozen_duplicates"],
        "templates": result["templates"],
        "reject_counts": built["reject_counts"],
        "reproducibility": "data/ 不进版本库；预热数据由生成器和参考解法确定性生成，重新运行 el warmup build 后哈希应与这里一致。",
    }
    for dose, info in doses.items():
        print(f"dose {dose:>3s}: {info['tasks']} 道题，{info['samples']} 条样本，{info['trl_sha256'][:12]}")
    print(f"和冻结划分重复而剔除的题：{result['excluded_frozen_duplicates']}")
    if os.path.exists(args.record):
        with open(args.record, encoding="utf-8") as fh:
            old = json.load(fh)
        diffs = [d for d in old["doses"] if doses.get(d, {}).get("trl_sha256") != old["doses"][d]["trl_sha256"]]
        diffs += [k for k in ("seed", "generator_version", "env_version", "verifier_version") if old.get(k) != record[k]]
        if diffs:
            sys.exit(f"和 {args.record} 对不上：{', '.join(diffs)}（记录不会被覆盖）")
        print(f"和 {args.record} 一致")
        return
    os.makedirs(os.path.dirname(args.record) or ".", exist_ok=True)
    with open(args.record, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"记录写入 {args.record}")


def cmd_warmup_check(args: argparse.Namespace) -> None:
    from evidenceloop.data.warmup import check_warmup, render_check

    _require(args.evals)
    try:
        result = check_warmup(_read_jsonl(args.evals), expected_n=args.expected_n)
    except ValueError as err:
        sys.exit(f"不能做达标检查：{err}")
    text = render_check(result, args.title)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)


def _backend(args: argparse.Namespace):
    if args.backend == "scripted":
        from evidenceloop.harness.scripted import ScriptedBackend
        return ScriptedBackend(corruption=args.corruption, order=args.order)
    if args.backend == "mlx":
        from evidenceloop.harness.backends import MLXBackend
        return MLXBackend(args.model, adapter_path=args.adapter, max_tokens=args.max_tokens, thinking=args.thinking)
    if args.backend == "hf":
        if args.thinking:
            sys.exit("hf 后端只跑不开 thinking 的贪心解码")
        from evidenceloop.harness.backends import HFBackend
        return HFBackend(args.model, adapter_path=args.adapter, max_tokens=args.max_tokens, gen_batch=args.gen_batch)
    from evidenceloop.harness.backends import VLLMBackend
    return VLLMBackend(args.model, lora_path=args.adapter, dtype=args.dtype, max_tokens=args.max_tokens,
                       tensor_parallel_size=args.tp, thinking=args.thinking)


def cmd_run(args: argparse.Namespace) -> None:
    """Resumable: tasks already in traces.jsonl are skipped, except infra_error ones (the backend crashed,
    e.g. out of memory), which are run again; the old file is kept as a backup first."""
    from evidenceloop.harness.loop import run_episodes

    _require(args.tasks)
    # checked before the backend starts: vLLM takes minutes to start, then would fail every task as infra_error
    if args.adapter and args.backend in ("hf", "vllm") and not os.path.exists(os.path.join(args.adapter, "adapter_config.json")):
        sys.exit(f"{args.adapter} 里没有 adapter_config.json：训练没有跑完，或者 --adapter 路径写错了")
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "traces.jsonl")
    existing = _read_jsonl(out_path)
    kept = [t for t in existing if t.get("termination") != "infra_error"]
    redo = len(existing) - len(kept)
    done = {t["task_id"] for t in kept}
    tasks = [t for t in _read_jsonl(args.tasks) if t["task_id"] not in done]
    if args.limit:
        tasks = tasks[: max(0, args.limit - len(done))]
    print(f"{len(done)} already done, {len(tasks)} to run" + (f"（其中 {redo} 道上次是运行故障，重跑）" if redo else ""))
    backend = _backend(args)
    from evidenceloop.common import ENV_VERSION, content_hash
    config_hash = content_hash({"backend": backend.describe(), "max_turns": args.max_turns})
    stale = [t for t in kept if t.get("env_version") != ENV_VERSION or t.get("inference_config_hash") != config_hash]
    if stale:
        sys.exit(f"{args.out} 里有 {len(stale)} 条轨迹来自不同的环境版本或模型配置（换了模型、权重或设置），"
                 "不能接着跑。请换一个 --out 目录。")
    if redo:
        import shutil

        backup = f"{out_path}.{time.strftime('%Y%m%d-%H%M%S')}.bak"
        shutil.copyfile(out_path, backup)
        write_jsonl(out_path + ".tmp", kept)
        os.replace(out_path + ".tmp", out_path)  # atomic: an interruption leaves either the old file or the new one
        print(f"原文件备份在 {backup}")
    began = time.time()
    failed = 0
    for start in range(0, len(tasks), args.batch_size):
        batch = tasks[start:start + args.batch_size]
        traces = run_episodes(batch, backend, max_turns=args.max_turns, attempt_seed=args.attempt_seed)
        _append_jsonl(out_path, traces)  # every batch is durable: an interrupted run resumes here
        failed += sum(1 for t in traces if t["termination"] == "infra_error")
        done_now = start + len(batch)
        elapsed = time.time() - began
        eta = elapsed / done_now * (len(tasks) - done_now)
        note = backend.status() if hasattr(backend, "status") else ""
        print(f"  {done_now}/{len(tasks)}  已用 {elapsed / 60:.1f} 分钟，预计还要 {eta / 60:.1f} 分钟"
              + (f"  {note}" if note else "") + (f"  运行故障 {failed} 道" if failed else ""), flush=True)
    if failed:
        print(f"有 {failed} 道是运行故障（infra_error）。再运行同一条命令，只重跑这些题。")


def cmd_eval(args: argparse.Namespace) -> None:
    from evidenceloop.verify.verifier import evaluate

    _require(args.traces, args.private)
    privates = {p["task_id"]: p for p in _read_jsonl(args.private)}
    traces = _read_jsonl(args.traces)
    known = [t for t in traces if t["task_id"] in privates]
    if len(known) < len(traces):
        print(f"skipped {len(traces) - len(known)} traces whose tasks are not in {args.private} (older task set?)")
    results = [evaluate(t, privates[t["task_id"]]) for t in known]
    write_jsonl(args.out, results)
    print(f"{sum(r['task_success'] for r in results)}/{len(results)} succeeded")


def cmd_report(args: argparse.Namespace) -> None:
    from evidenceloop.report.baseline import render_markdown

    _require(*args.evals)
    names = args.names or [os.path.basename(os.path.dirname(p)) for p in args.evals]
    runs = {name: _read_jsonl(path) for name, path in zip(names, args.evals)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(args.title, runs))
    print(f"wrote {args.out}")


def cmd_data_build(args: argparse.Namespace) -> None:
    """Stage 3 builds pass --exclude-tasks-dir (the frozen splits) and --exclude-records (the warm-up data),
    so no training task repeats an evaluation task or a task W was already trained on."""
    from evidenceloop.data.build import build_training_set
    from evidenceloop.data.warmup import frozen_dedup_keys

    if args.evals:
        _require(args.evals)
    evals = _read_jsonl(args.evals) if args.evals else None
    if args.policy != "uniform" and not evals:
        sys.exit("targeted and unfiltered need --evals from train_mining")
    exclude: set[str] = set()
    sources: dict[str, int] = {}
    if args.exclude_tasks_dir:
        try:
            frozen = frozen_dedup_keys(args.exclude_tasks_dir)
        except FileNotFoundError as err:
            sys.exit(str(err))
        for split, keys in frozen.items():
            exclude |= keys
            sources[split] = len(keys)
    for path in args.exclude_records or []:
        if not os.path.exists(path):
            sys.exit(f"找不到 {path}")
        keys = {r["dedup_key"] for r in _read_jsonl(path) if r.get("dedup_key")}
        if not keys:
            sys.exit(f"{path} 里没有 dedup_key（用当前版本的 el warmup build / el data build 重新生成）")
        exclude |= keys
        sources[path] = len(keys)
    built = build_training_set(args.policy, args.seed, args.n, evals, exclude_keys=exclude or None)
    _write_build(built, args.out, sources)
    print(f"{args.policy}: {len(built['records'])} trajectories, rejects {built['reject_counts']}, corrupted {built['corrupted']}")


def _write_build(built: dict[str, Any], out: str, sources: dict[str, int]) -> None:
    """What el data build writes; el stage4 build writes the same files."""
    os.makedirs(out, exist_ok=True)
    write_jsonl(os.path.join(out, "records.jsonl"), built["records"])
    write_jsonl(os.path.join(out, "rejects.jsonl"), built["rejects"])
    meta = {k: built[k] for k in ("policy", "seed", "weights", "reject_counts", "corrupted")}
    meta["excluded_from"] = sources
    with open(os.path.join(out, "build.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)


def _write_export(matched: dict[str, Any], built_meta: dict[str, dict[str, Any]], fmt: str, out: str) -> None:
    """What el export sft writes; el stage4 build writes the same files."""
    os.makedirs(out, exist_ok=True)
    for name, samples in matched["samples"].items():
        write_jsonl(os.path.join(out, f"{name}.{fmt}.jsonl"), [to_format(s, fmt) for s in samples])
        manifest = build_manifest(name, built_meta[name], samples, fmt)
        with open(os.path.join(out, f"{name}.manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)


def cmd_export(args: argparse.Namespace) -> None:
    _require(*args.records)
    names = args.names or [os.path.basename(os.path.dirname(p)) for p in args.records]
    built_meta, sets = {}, {}
    for name, path in zip(names, args.records):
        records = _read_jsonl(path)
        meta_path = os.path.join(os.path.dirname(path), "build.json")
        meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
        built_meta[name] = {"policy": records[0]["policy"], "seed": meta.get("seed"), "weights": meta.get("weights", {}),
                            "reject_counts": meta.get("reject_counts", {}), "corrupted": meta.get("corrupted", 0)}
        sets[name] = [s for r in records for s in expand(r)]
    matched = match_budgets(sets, args.seed) if len(sets) > 1 else {"samples": sets, "within_tolerance": True,
                                                                       "n_per_group": len(next(iter(sets.values())))}
    _write_export(matched, built_meta, args.format, args.out)
    print(f"{matched['n_per_group']} samples per group; supervised size within 5%: {matched['within_tolerance']}")


def cmd_stage4_build(args: argparse.Namespace) -> None:
    """D14: B, C, D for every seed, aligned per seed, the evaluation task files and the W+ICL task files; recorded in
    configs/stage4.json the first time, checked against it on every later run (as el warmup build does)."""
    from evidenceloop.data import stage4
    from evidenceloop.data.warmup import frozen_dedup_keys

    if bool(args.evals) == bool(args.mining_report):
        sys.exit("--evals（W25 在 train_mining 上的评测）和 --mining-report（只用于没有 GPU 的预演）给一个")
    source = args.evals or args.mining_report
    _require(source, args.warmup_records)
    try:
        evals = _read_jsonl(args.evals) if args.evals else stage4.evals_from_check_report(args.mining_report)
        mining = stage4.mining_summary(evals)
        frozen = frozen_dedup_keys(args.tasks_dir)
    except (ValueError, FileNotFoundError) as err:
        sys.exit(f"不能构建阶段四的数据：{err}")
    warm = {r["dedup_key"] for r in _read_jsonl(args.warmup_records) if r.get("dedup_key")}
    if not warm:
        sys.exit(f"{args.warmup_records} 里没有 dedup_key")
    exclude = set().union(*frozen.values()) | warm
    sources = {**{split: len(keys) for split, keys in frozen.items()}, args.warmup_records: len(warm)}

    files: dict[str, dict[str, Any]] = {}

    def keep(rel: str, rows: list[dict[str, Any]]) -> None:
        path = os.path.join(args.out, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_jsonl(path, rows)
        files[rel] = {"tasks": len(rows), "sha256": _sha256_file(path)}

    eval_tasks = {split: _read_jsonl(os.path.join(args.tasks_dir, f"{split}.public.jsonl")) for split in stage4.EVAL_SPLITS}
    keep("eval.public.jsonl", [t for split in stage4.EVAL_SPLITS for t in eval_tasks[split]])
    keep("test.public.jsonl", eval_tasks["test_id"] + eval_tasks["test_ood"])

    seeds, icl = {}, {}
    for seed in args.seeds:
        try:
            result = stage4.build_seed(seed, args.n, evals, exclude)
        except ValueError as err:
            sys.exit(f"种子 {seed}：{err}")
        built_meta = {}
        for arm in stage4.ARMS:
            built = result["built"][arm]
            _write_build(built, os.path.join(args.out, f"{arm}{seed}"), sources)
            built_meta[f"{arm}{seed}"] = {k: built[k] for k in ("policy", "seed", "weights", "reject_counts", "corrupted")}
        _write_export(result["matched"], built_meta, "trl", os.path.join(args.out, f"export_s{seed}"))
        for name in result["matched"]["samples"]:
            rel = f"export_s{seed}/{name}.trl.jsonl"
            files[rel] = {"sha256": _sha256_file(os.path.join(args.out, rel))}
        demos = stage4.pick_demos(result["built"]["C"]["records"], [t for ts in eval_tasks.values() for t in ts])
        rel = f"icl{seed}.test_id.public.jsonl"
        keep(rel, stage4.icl_tasks(eval_tasks["test_id"], demos))
        icl[seed] = {"demo_task_ids": [d["task_id"] for d in demos], "demo_buckets": [d["bucket"] for d in demos],
                     "demo_position_in_C": [result["built"]["C"]["records"].index(d) for d in demos],
                     "tasks_sha256": files.pop(rel)["sha256"]}
        seeds[seed] = result
        counts = ", ".join(f"{a}{seed} {len(result['built'][a]['records'])} 道" for a in stage4.ARMS)
        print(f"种子 {seed}：{counts}（D 错误示范 {result['built']['D']['corrupted']} 道），"
              f"对齐后每组 {result['matched']['n_per_group']} 条样本，W+ICL 的示范 {icl[seed]['demo_task_ids'][0]}")
    excluded = {**{split: len(keys) for split, keys in frozen.items()}, "warmup": len(warm)}
    record = stage4.stage4_record(mining, seeds, excluded, files, icl, args.n)
    if os.path.exists(args.record):
        with open(args.record, encoding="utf-8") as fh:
            old = json.load(fh)
        diffs = stage4.record_diffs(old, record)
        if diffs:
            sys.exit(f"和 {args.record} 对不上：{', '.join(diffs[:8])}（记录不会被覆盖）")
        print(f"和 {args.record} 一致")
        return
    os.makedirs(os.path.dirname(args.record) or ".", exist_ok=True)
    with open(args.record, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"记录写入 {args.record}")


def _rows(specs: list[str]) -> dict[str, dict[Any, list[dict[str, Any]] | None]]:
    """--row ARM=file or ARM:SEED=file; a file that does not exist is a row that was not run (None)."""
    rows: dict[str, dict[Any, list[dict[str, Any]] | None]] = {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        arm, _, seed = name.partition(":")
        if not sep or not arm or (seed and not seed.isdigit()):
            sys.exit(f"--row 的写法是 组=文件 或 组:种子=文件，收到 {spec}")
        rows.setdefault(arm, {})[int(seed) if seed else None] = _read_jsonl(path) if os.path.exists(path) else None
    return rows


def _write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def cmd_stage4_compare(args: argparse.Namespace) -> None:
    from evidenceloop.report.compare import render

    expected = args.expected_n or FREEZE_SIZES[args.split]
    text = render(args.split, _rows(args.row), expected, args.title, args.resamples)
    _write_text(args.out, text)
    print(text)


def _check_or_write_record(path: str, record: dict[str, Any], ignore: tuple[str, ...] = ()) -> None:
    """Write the record the first time; afterwards only compare (the record is never overwritten)."""
    from evidenceloop.data.stage4 import record_diffs

    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            old = json.load(fh)
        diffs = [d for d in record_diffs(old, record) if d.split(".")[0] not in ignore]
        if diffs:
            sys.exit(f"和 {path} 对不上：{', '.join(diffs[:8])}（记录不会被覆盖）")
        print(f"和 {path} 一致")
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"记录写入 {path}")


def _record_keys(paths: list[str]) -> dict[str, set[str]]:
    """The dedup keys in records files (warm-up, stage 4): tasks that were trained on."""
    keys = {}
    for path in paths:
        if not os.path.exists(path):
            sys.exit(f"找不到 {path}")
        found = {r["dedup_key"] for r in _read_jsonl(path) if r.get("dedup_key")}
        if not found:
            sys.exit(f"{path} 里没有 dedup_key")
        keys[path] = found
    return keys


def cmd_stage5_freeze(args: argparse.Namespace) -> None:
    """D16: generate test_hard and calib_hard once (existing files are never overwritten), check them against the four
    official splits and every task already trained on, and record the hashes in configs/frozen_hard.json. A later run
    (Kaggle, a fresh clone) regenerates the files and checks them against that record."""
    from datetime import date

    from evidenceloop.data import stage4, stage5
    from evidenceloop.data.warmup import frozen_dedup_keys
    from evidenceloop.tasks.generator import HARD_SPLITS, generate_split

    try:
        keys = frozen_dedup_keys(args.tasks_dir)
    except FileNotFoundError as err:
        sys.exit(str(err))
    trained = _record_keys(args.exclude_records)
    keys.update(trained)
    checked = {name: len(found) for name, found in keys.items()}
    trained_ids = set().union(*(stage4.resource_ids(r) for path in trained for r in _read_jsonl(path)))
    splits = {}
    for split in HARD_SPLITS:
        public = os.path.join(args.tasks_dir, f"{split}.public.jsonl")
        private = os.path.join(args.tasks_dir, f"{split}.private.jsonl")
        if not os.path.exists(public):
            publics, privates, rejects = generate_split(split, stage5.HARD_SIZES[split])
            write_jsonl(public, publics)
            write_jsonl(private, privates)
            write_jsonl(os.path.join(args.tasks_dir, f"{split}.rejects.jsonl"), rejects)
        pubs, privs = _read_jsonl(public), _read_jsonl(private)
        problems = stage5.hard_problems(split, pubs, privs)
        if problems:
            sys.exit("不能冻结：" + "；".join(problems[:5]))
        keys[split] = {p["dedup_key"] for p in privs}
        splits[split] = {
            "n": len(pubs),
            "public_sha256": _sha256_file(public),
            "private_sha256": _sha256_file(private),
            "reference_turns": stage5.reference_turns(pubs),
            # not a leak of content (the rules and rows behind an id are drawn per task), recorded as it is (D16)
            "tasks_sharing_a_resource_id_with_trained_tasks": sum(1 for t in pubs if stage4.resource_ids(t) & trained_ids),
        }
    overlaps = stage5.key_overlaps(keys, HARD_SPLITS)
    if overlaps:
        sys.exit("不能冻结：" + "；".join(overlaps))
    for split, info in splits.items():
        print(f"{split:13s} {info['n']:4d} 道  {info['public_sha256'][:12]}  参考解法的轮数 {info['reference_turns']}")
    print(f"和 {len(checked)} 组题按去重键比对过，没有重复")
    _check_or_write_record(args.record, stage5.freeze_record(args.tasks_dir, splits, checked, date.today().isoformat()),
                           ignore=("frozen_at",))


def cmd_stage6_freeze(args: argparse.Namespace) -> None:
    """D20 draft: generate calib_ood once (existing files are never overwritten), check it against the six frozen
    splits and every task already trained on, and record the hashes in configs/frozen_calib_ood.json."""
    from datetime import date

    from evidenceloop.data import stage5, stage6
    from evidenceloop.data.warmup import FROZEN_SPLITS, frozen_dedup_keys
    from evidenceloop.tasks.generator import HARD_SPLITS, generate_split

    try:
        keys = frozen_dedup_keys(args.tasks_dir, FROZEN_SPLITS + HARD_SPLITS)
    except FileNotFoundError as err:
        sys.exit(str(err))
    keys.update(_record_keys(args.exclude_records))
    checked = {name: len(found) for name, found in keys.items()}
    split = stage6.CALIB_OOD
    public = os.path.join(args.tasks_dir, f"{split}.public.jsonl")
    private = os.path.join(args.tasks_dir, f"{split}.private.jsonl")
    if not os.path.exists(public):
        publics, privates, rejects = generate_split(split, args.n)
        write_jsonl(public, publics)
        write_jsonl(private, privates)
        write_jsonl(os.path.join(args.tasks_dir, f"{split}.rejects.jsonl"), rejects)
    pubs, privs = _read_jsonl(public), _read_jsonl(private)
    problems = stage6.ood_problems(pubs, privs, args.n)
    if problems:
        sys.exit("不能冻结：" + "；".join(problems[:5]))
    keys[split] = {p["dedup_key"] for p in privs}
    overlaps = stage5.key_overlaps(keys, (split,))
    if overlaps:
        sys.exit("不能冻结：" + "；".join(overlaps))
    info = {"n": len(pubs), "public_sha256": _sha256_file(public), "private_sha256": _sha256_file(private),
            "reference_turns": stage5.reference_turns(pubs), "knobs": stage6.knob_profile(pubs)}
    test_ood = stage6.knob_profile(_read_jsonl(os.path.join(args.tasks_dir, "test_ood.public.jsonl")))
    print(f"{split:13s} {info['n']:4d} 道  {info['public_sha256'][:12]}  参考解法的轮数 {info['reference_turns']}")
    for knob in ("units", "schema", "template", "error"):
        print(f"  {knob:9s} calib_ood {info['knobs'][knob]}  test_ood {test_ood[knob]}")
    print(f"和 {len(checked)} 组题按去重键比对过，没有重复")
    _check_or_write_record(args.record, stage6.freeze_record(args.tasks_dir, info, checked, test_ood,
                                                             date.today().isoformat()), ignore=("frozen_at",))


def cmd_stage6_build(args: argparse.Namespace) -> None:
    """D19/D20 drafts: per seed, the fixed probe file and the chosen side of the pairs as SFT data (the fourth arm);
    recorded in configs/stage6.json the first time, checked against it on every later run."""
    from evidenceloop.data import stage6

    with open(args.stage5_record, encoding="utf-8") as fh:
        stage5_record = json.load(fh)
    os.makedirs(args.out, exist_ok=True)
    seeds = {}
    for seed in args.seeds:
        pairs_path = os.path.join(args.stage5_dir, f"prefs_s{seed}.trl.jsonl")
        sft_path = os.path.join(args.stage4_dir, f"export_s{seed}", f"C{seed}.trl.jsonl")
        _require(pairs_path, sft_path)
        if _sha256_file(pairs_path) != stage5_record["per_seed"][str(seed)]["trl_sha256"]:
            sys.exit(f"{pairs_path} 和 {args.stage5_record} 对不上：先运行 el stage5 build")
        pairs, sft = _read_jsonl(pairs_path), _read_jsonl(sft_path)
        probe = stage6.select_probe(pairs, sft, seed)
        probe_path = os.path.join(args.out, f"probe_s{seed}.json")
        with open(probe_path, "w", encoding="utf-8") as fh:
            json.dump(probe, fh, ensure_ascii=False, indent=1)
            fh.write("\n")
        chosen_path = os.path.join(args.out, f"chosen_s{seed}.trl.jsonl")
        write_jsonl(chosen_path, stage6.chosen_as_sft(pairs))
        seeds[str(seed)] = {"pairs_sha256": _sha256_file(pairs_path), "c_sft_sha256": _sha256_file(sft_path),
                            "probe_sha256": _sha256_file(probe_path), "probe_indices": probe["indices"],
                            "chosen_sft_sha256": _sha256_file(chosen_path), "chosen_sft_samples": len(pairs)}
        print(f"种子 {seed}：探针 {_sha256_file(probe_path)[:12]}（偏好对 {len(probe['pairs'])}、SFT 示范 "
              f"{len(probe['sft'])}、生成 {len(probe['prompts'])}），chosen 当 SFT 数据 {len(pairs)} 条 "
              f"{_sha256_file(chosen_path)[:12]}")
    record = {"decision": "D19、D20（草稿）", "probe_sizes": stage6.PROBE_SIZES,
              "probe_max_new_tokens": stage6.PROBE_MAX_NEW_TOKENS, "per_seed": seeds}
    _check_or_write_record(args.record, record)


def _screen_rows(specs: list[str]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    rows, hashes = {}, {}
    for spec in specs:
        name, _, path = spec.partition("=")
        _require(path)
        if name in rows:
            sys.exit(f"--row 里 {name} 出现了两次")
        rows[name], hashes[name] = _read_jsonl(path), _sha256_file(path)
    return rows, hashes


def cmd_stage6_screen(args: argparse.Namespace) -> None:
    """D20 draft: the screening rule on calib_ood. Exit 0 with a pick, 4 when the control (sftc) has no row (then
    there is no pick at all), 3 when no DPO arm qualifies: the three-seed run must not start unless it is 0.

    --credential: removed first, written again only on exit 0, with the pick and the hash of every row file. The
    three-seed run starts only from a credential that `el stage6 check-screen` finds still true."""
    from evidenceloop.data import stage6

    if args.credential and os.path.exists(args.credential):
        os.remove(args.credential)
    rows, hashes = _screen_rows(args.row)
    try:
        result = stage6.screen(rows, args.baseline)
    except ValueError as err:
        sys.exit(f"不能筛选：{err}")
    text = stage6.render_screen(result)
    print(text)
    if args.out:
        _write_text(args.out, text)
    if result["control_missing"]:
        sys.exit(4)
    if not result["pick"]:
        sys.exit(3)
    if args.credential:
        _write_text(args.credential, json.dumps(
            {"kind": "stage6-screen", "pick": result["pick"], "baseline": args.baseline, "control": result["control"],
             "rows": hashes, "table": result["table"]}, ensure_ascii=False, indent=2) + "\n")


def cmd_stage6_check_screen(args: argparse.Namespace) -> None:
    """D20 draft: before the three-seed run, check the screening credential against the calib_ood evaluations as
    they are now (the same --row list the screen was given). Prints the pick and exits 0 only when the credential
    still stands and --arm, if given, is its pick."""
    from evidenceloop.data import stage6

    if not os.path.exists(args.credential):
        sys.exit(f"没有筛选凭据 {args.credential}：这一轮的筛选没有挑中臂（或没有跑），不能跑三种子")
    with open(args.credential, encoding="utf-8") as fh:
        credential = json.load(fh)
    rows, hashes = _screen_rows(args.row)
    problems = stage6.credential_problems(credential, rows, hashes, args.arm or None)
    if problems:
        sys.exit("筛选凭据不能用：" + "；".join(problems))
    print(credential["pick"])


def cmd_stage6_align(args: argparse.Namespace) -> None:
    """D20 draft: per seed, is the SFT control matched to the fix arm? Read from the two training logs of each seed
    (--logs SEED=DPO_LOG,SFT_LOG; for stop<k> on seed 1 the DPO log is the CP1 replay's). Exit 1 when any of
    --seeds has no logs or is not matched: then the comparison gives no main verdict."""
    from evidenceloop.data import stage6

    record, record_problem = {}, None
    if not args.record or not os.path.exists(args.record):
        record_problem = f"找不到种子记录 {args.record or '（没给 --record）'}：训练数据的哈希没有核对"
    else:
        with open(args.record, encoding="utf-8") as fh:
            record = json.load(fh).get("per_seed") or {}
    control = stage6.control_for(args.arm)
    given = {}
    for item in args.logs:
        seed, _, paths = item.partition("=")
        dpo_path, _, sft_path = paths.partition(",")
        if not (seed.isdigit() and dpo_path and sft_path):
            sys.exit(f"--logs 要写成 种子=DPO日志,SFT日志：{item}")
        given[int(seed)] = (dpo_path, sft_path)
    results = {}
    for seed in args.seeds:
        if seed not in given:
            results[seed] = {"problems": ["没有给这个种子的训练日志"], "facts": {}}
            continue
        missing = [p for p in given[seed] if not os.path.exists(p)]
        if missing:
            results[seed] = {"problems": [f"找不到训练日志：{', '.join(missing)}"], "facts": {}}
            continue
        logs = []
        for path in given[seed]:
            with open(path, encoding="utf-8") as fh:
                logs.append(json.load(fh))
        results[seed] = stage6.alignment(args.arm, seed, logs[0], logs[1], record.get(str(seed)))
        if record_problem:  # said once, with the path, in place of the generic "no record for this seed"
            results[seed]["problems"] = [record_problem] + [
                p for p in results[seed]["problems"] if not p.startswith("没有这个种子的数据记录")]
    text = stage6.render_alignment(results, args.arm, control)
    _write_text(args.out, text)
    print(text)
    aligned = not any(r["problems"] for r in results.values())
    if args.evidence:
        files = [p for seed in args.seeds if seed in given for p in given[seed]] + ([args.record] if args.record else [])
        evidence = {"kind": "stage6-alignment", "arm": args.arm, "control": control, "aligned": aligned,
                    "seeds": {str(seed): {"problems": r["problems"]} for seed, r in results.items()},
                    "files": {p: _sha256_file(p) for p in files if os.path.exists(p)}}
        _write_text(args.evidence, json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    if not aligned:
        sys.exit(1)


def cmd_stage6_probe_report(args: argparse.Namespace) -> None:
    """D19 draft: the probe readings of the replays and the verdicts written down in D19."""
    from evidenceloop.data import stage6

    verdicts = {}
    for spec in args.log:
        name, _, path = spec.partition("=")
        _require(path)
        try:
            verdicts[name] = stage6.probe_verdict(json.load(open(path, encoding="utf-8")))
        except ValueError as err:
            sys.exit(f"{path}：{err}")
    text = stage6.render_probe(verdicts)
    _write_text(args.out, text)
    print(text)


def cmd_stage6_compare(args: argparse.Namespace) -> None:
    from evidenceloop.data import stage6
    from evidenceloop.report.compare import STAGE6, render

    expected = args.expected_n or FREEZE_SIZES[args.split]
    evidence = None
    blocked = list(args.blocked)
    if args.alignment:
        if os.path.exists(args.alignment):
            with open(args.alignment, encoding="utf-8") as fh:
                evidence = json.load(fh)
        else:
            blocked.append(f"找不到对齐结果 {args.alignment}")
    if evidence is not None or not args.alignment:
        hashes = {p: _sha256_file(p) if os.path.exists(p) else None for p in ((evidence or {}).get("files") or {})}
        try:
            blocked += stage6.evidence_problems(evidence, args.arm, STAGE6.main_seeds, hashes)
        except ValueError as err:  # --arm is not a fix arm
            blocked.append(str(err))
    text = render(args.split, _rows(args.row), expected, args.title, args.resamples, design=STAGE6,
                  blocked=tuple(blocked))
    _write_text(args.out, text)
    print(text)


def cmd_stage5_build(args: argparse.Namespace) -> None:
    """D16: the preference pairs for P and CP from C's own tasks, per seed, and the evaluation task file; recorded in
    configs/stage5.json the first time, checked against it on every later run."""
    from evidenceloop.data import prefs, stage4, stage5
    from evidenceloop.data.warmup import FROZEN_SPLITS, frozen_dedup_keys
    from evidenceloop.tasks.generator import HARD_SPLITS

    if bool(args.evals) == bool(args.mining_report):
        sys.exit("--evals（W25 在 train_mining 上的评测）和 --mining-report（只用于没有 GPU 的预演）给一个")
    _require(args.evals or args.mining_report, args.warmup_records, args.stage4_record, args.hard_record)
    try:
        evals = _read_jsonl(args.evals) if args.evals else stage4.evals_from_check_report(args.mining_report)
        mining = stage4.mining_summary(evals)
        frozen = frozen_dedup_keys(args.tasks_dir, FROZEN_SPLITS + HARD_SPLITS)
    except (ValueError, FileNotFoundError) as err:
        sys.exit(f"不能构建阶段五的数据：{err}")
    warm = {r["dedup_key"] for r in _read_jsonl(args.warmup_records) if r.get("dedup_key")}
    if not warm:
        sys.exit(f"{args.warmup_records} 里没有 dedup_key")
    exclude = set().union(*frozen.values()) | warm  # every frozen split, the two hard ones included (D16)
    with open(args.stage4_record, encoding="utf-8") as fh:
        stage4_record = json.load(fh)
    with open(args.hard_record, encoding="utf-8") as fh:
        hard_record = json.load(fh)
    hard = {}
    for split in HARD_SPLITS:
        info = hard_record["splits"][split]
        same = all(_sha256_file(os.path.join(args.tasks_dir, f"{split}.{part}.jsonl")) == info[f"{part}_sha256"]
                   for part in ("public", "private"))
        if not same:
            sys.exit(f"{split} 和 {args.hard_record} 对不上：先运行 el stage5 freeze")
        hard[split] = {"n": info["n"], "public_sha256": info["public_sha256"]}

    os.makedirs(args.out, exist_ok=True)
    eval_path = os.path.join(args.out, "eval.public.jsonl")
    eval_tasks = [t for split in stage5.EVAL_SPLITS for t in _read_jsonl(os.path.join(args.tasks_dir, f"{split}.public.jsonl"))]
    write_jsonl(eval_path, eval_tasks)
    eval_files = {"eval.public.jsonl": {"tasks": len(eval_tasks), "sha256": _sha256_file(eval_path)}}

    source = prefs.ScriptedSource()
    seeds = {}
    for seed in args.seeds:
        expected = stage4_record.get("per_seed", {}).get(str(seed))
        if expected is None or stage4_record.get("n_tasks") != args.n:
            sys.exit(f"{args.stage4_record} 里没有种子 {seed}、每组 {args.n} 道题的记录")
        try:
            result = stage5.build_seed(seed, args.n, evals, exclude, source)
        except ValueError as err:
            sys.exit(f"种子 {seed}：{err}")
        if result["c_trl_sha256"] != expected["trl_sha256"][f"C{seed}"] or result["c_samples"] != expected["samples_per_arm"]:
            sys.exit(f"种子 {seed}：重新构建的 C{seed} 和 {args.stage4_record} 对不上，偏好对就不是来自 C{seed} 训练用的那批题")
        trl_path = os.path.join(args.out, f"prefs_s{seed}.trl.jsonl")
        write_jsonl(trl_path, [prefs.to_trl(p) for p in result["pairs"]])
        write_jsonl(os.path.join(args.out, f"prefs_s{seed}.records.jsonl"), result["pairs"])
        seeds[seed] = stage5.seed_summary(result, _sha256_file(trl_path))
        with open(os.path.join(args.out, f"prefs_s{seed}.manifest.json"), "w", encoding="utf-8") as fh:
            json.dump({"dataset_id": f"prefs_s{seed}", "format": "trl-dpo", "seed": seed, "source": source.describe(),
                       **seeds[seed]}, fh, ensure_ascii=False, indent=2)
        info = seeds[seed]
        print(f"种子 {seed}：C{seed} 的 {info['tasks']} 道题和阶段四一致；候选 {info['candidate_pairs']} 对，取 {info['pairs']} 对"
              f"（{info['optimizer_steps']} 步），{info['trl_sha256'][:12]}")
    excluded = {**{split: len(found) for split, found in frozen.items()}, "warmup": len(warm)}
    record = stage5.stage5_record(mining, seeds, excluded, source.describe(), hard, eval_files, args.n)
    _check_or_write_record(args.record, record)


def cmd_stage5_gate(args: argparse.Namespace) -> None:
    """D16's difficulty check. Exit 0: go on. Exit 3: the split cannot tell the arms apart, do not train."""
    from evidenceloop.data import stage5

    rows = _rows(args.row)
    if set(rows) != {"C"}:
        sys.exit("难度检查只看 C 的结果：--row C:种子=文件")
    try:
        result = stage5.gate(rows["C"], tuple(args.seeds), args.expected_n)
    except ValueError as err:
        sys.exit(f"不能做难度检查：{err}")
    text = stage5.render_gate(result)
    print(text)
    if args.out:
        _write_text(args.out, text)
    if not result["passed"]:
        sys.exit(3)


def cmd_stage5_compare(args: argparse.Namespace) -> None:
    from evidenceloop.data.stage5 import HARD_SIZES
    from evidenceloop.report.compare import STAGE5_DESIGNS, render

    expected = args.expected_n or {**FREEZE_SIZES, **HARD_SIZES}[args.split]
    design = STAGE5_DESIGNS[args.primary]
    text = render(args.split, _rows(args.row), expected, args.title, args.resamples, design=design)
    _write_text(args.out, text)
    print(text)


def main(argv: list[str] | None = None) -> None:
    from evidenceloop.data.stage4 import N_TASKS, SEEDS

    parser = argparse.ArgumentParser(prog="el")
    sub = parser.add_subparsers(dest="command", required=True)

    tasks = sub.add_parser("tasks").add_subparsers(dest="action", required=True).add_parser("build")
    tasks.add_argument("--split", required=True,
                       choices=["calibration", "train_mining", "validation", "test_id", "test_ood"])
    tasks.add_argument("--n", type=int, required=True)
    tasks.add_argument("--out", default="data/tasks")
    tasks.add_argument("--force", action="store_true")
    tasks.set_defaults(func=cmd_tasks_build)

    run = sub.add_parser("run")
    run.add_argument("--tasks", required=True)
    run.add_argument("--backend", required=True, choices=["scripted", "mlx", "vllm", "hf"])
    run.add_argument("--model")
    run.add_argument("--adapter")
    run.add_argument("--corruption")
    run.add_argument("--order", default="filter_first", choices=["filter_first", "convert_first"])
    run.add_argument("--out", required=True)
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--batch-size", type=int, default=64)
    run.add_argument("--max-turns", type=int, default=12)
    run.add_argument("--max-tokens", type=int, default=512)
    run.add_argument("--attempt-seed", type=int, default=0)
    run.add_argument("--dtype", default="half")
    run.add_argument("--tp", type=int, default=1)
    run.add_argument("--gen-batch", type=int, default=8, help="hf backend: prompts per generate call")
    run.add_argument("--thinking", action="store_true", help="Qwen3 thinking mode (sampled, larger token budget)")
    run.set_defaults(func=cmd_run)

    ev = sub.add_parser("eval")
    ev.add_argument("--traces", required=True)
    ev.add_argument("--private", required=True)
    ev.add_argument("--out", required=True)
    ev.set_defaults(func=cmd_eval)

    report = sub.add_parser("report").add_subparsers(dest="action", required=True).add_parser("baseline")
    report.add_argument("--evals", nargs="+", required=True)
    report.add_argument("--names", nargs="+")
    report.add_argument("--title", default="EvidenceLoop 基线报告")
    report.add_argument("--out", required=True)
    report.set_defaults(func=cmd_report)

    freeze = sub.add_parser("freeze")
    freeze.add_argument("--tasks-dir", required=True)
    freeze.add_argument("--base", required=True, help="the base model chosen from calibration")
    freeze.add_argument("--calibration", nargs="+", required=True, help="the calibration reports the choice was based on")
    freeze.add_argument("--note", help="anything a reader of the frozen record must know")
    freeze.add_argument("--sizes", nargs="*", help="override split sizes, e.g. train_mining=200 test_id=150")
    freeze.add_argument("--out", default="configs/frozen.json")
    freeze.set_defaults(func=cmd_freeze)

    data = sub.add_parser("data").add_subparsers(dest="action", required=True).add_parser("build")
    data.add_argument("--policy", required=True, choices=["uniform", "targeted", "unfiltered"])
    data.add_argument("--seed", type=int, required=True)
    data.add_argument("--n", type=int, required=True)
    data.add_argument("--evals")
    data.add_argument("--exclude-tasks-dir", help="drop tasks whose content matches a frozen split in this directory")
    data.add_argument("--exclude-records", nargs="+", help="drop tasks already in these records files (the warm-up data)")
    data.add_argument("--out", required=True)
    data.set_defaults(func=cmd_data_build)

    frozen = sub.add_parser("frozen").add_subparsers(dest="action", required=True).add_parser("verify")
    frozen.add_argument("--record", default="configs/frozen.json")
    frozen.add_argument("--tasks-dir", help="defaults to the tasks_dir in the record")
    frozen.set_defaults(func=cmd_frozen_verify)

    warmup = sub.add_parser("warmup").add_subparsers(dest="action", required=True)
    wbuild = warmup.add_parser("build")
    wbuild.add_argument("--tasks-dir", required=True, help="the frozen splits, used for the duplicate check")
    wbuild.add_argument("--seed", type=int, default=900)
    wbuild.add_argument("--doses", type=int, nargs="+", default=[10, 25, 50, 100])
    wbuild.add_argument("--out", default="data/warmup")
    wbuild.add_argument("--record", default="configs/warmup.json")
    wbuild.set_defaults(func=cmd_warmup_build)
    wcheck = warmup.add_parser("check")
    wcheck.add_argument("--evals", required=True, help="W's evals on all 200 train_mining tasks")
    wcheck.add_argument("--expected-n", type=int, default=FREEZE_SIZES["train_mining"])
    wcheck.add_argument("--title", default="预热达标检查（D11）")
    wcheck.add_argument("--out")
    wcheck.set_defaults(func=cmd_warmup_check)

    stage4_cmd = sub.add_parser("stage4").add_subparsers(dest="action", required=True)
    s4build = stage4_cmd.add_parser("build", help="D14: B/C/D data, alignment, evaluation and W+ICL task files")
    s4build.add_argument("--evals", help="W25's evals on all of train_mining (D13)")
    s4build.add_argument("--mining-report", help="CPU dry run only: the per-group table of a warm-up check report")
    s4build.add_argument("--tasks-dir", required=True, help="the frozen splits")
    s4build.add_argument("--warmup-records", required=True, help="every warm-up task (dose100.records.jsonl)")
    s4build.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    s4build.add_argument("--n", type=int, default=N_TASKS)
    s4build.add_argument("--out", default="data/stage4")
    s4build.add_argument("--record", default="configs/stage4.json")
    s4build.set_defaults(func=cmd_stage4_build)
    s4cmp = stage4_cmd.add_parser("compare", help="D14's paired comparisons and verdicts on one split")
    s4cmp.add_argument("--split", required=True, choices=["validation", "test_id", "test_ood"])
    s4cmp.add_argument("--row", action="append", required=True, help="ARM=evals.jsonl or ARM:SEED=evals.jsonl")
    s4cmp.add_argument("--expected-n", type=int, default=0)
    s4cmp.add_argument("--resamples", type=int, default=10_000)
    s4cmp.add_argument("--title")
    s4cmp.add_argument("--out", required=True)
    s4cmp.set_defaults(func=cmd_stage4_compare)

    stage5_cmd = sub.add_parser("stage5").add_subparsers(dest="action", required=True)
    s5freeze = stage5_cmd.add_parser("freeze", help="D16: generate, check and record test_hard and calib_hard")
    s5freeze.add_argument("--tasks-dir", required=True, help="the frozen splits; the two new ones are written next to them")
    s5freeze.add_argument("--exclude-records", nargs="+", required=True,
                          help="records of every task already trained on (warm-up, stage 4): none may match a hard task")
    s5freeze.add_argument("--record", default="configs/frozen_hard.json")
    s5freeze.set_defaults(func=cmd_stage5_freeze)
    s5build = stage5_cmd.add_parser("build", help="D16: preference pairs from C's tasks, and the evaluation task file")
    s5build.add_argument("--evals", help="W25's evals on all of train_mining (D13)")
    s5build.add_argument("--mining-report", help="CPU dry run only: the per-group table of a warm-up check report")
    s5build.add_argument("--tasks-dir", required=True, help="the frozen splits, test_hard and calib_hard included")
    s5build.add_argument("--warmup-records", required=True, help="every warm-up task (dose100.records.jsonl)")
    s5build.add_argument("--stage4-record", default="configs/stage4.json", help="C's training files must hash to this")
    s5build.add_argument("--hard-record", default="configs/frozen_hard.json")
    s5build.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    s5build.add_argument("--n", type=int, default=N_TASKS)
    s5build.add_argument("--out", default="data/stage5")
    s5build.add_argument("--record", default="configs/stage5.json")
    s5build.set_defaults(func=cmd_stage5_build)
    s5gate = stage5_cmd.add_parser("gate", help="D16: is calib_hard between the floor and the ceiling for C")
    s5gate.add_argument("--row", action="append", required=True, help="C:SEED=evals.jsonl, C's run on calib_hard")
    s5gate.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    s5gate.add_argument("--expected-n", type=int, default=50)
    s5gate.add_argument("--out")
    s5gate.set_defaults(func=cmd_stage5_gate)
    s5cmp = stage5_cmd.add_parser("compare", help="D16's paired comparisons and verdicts on one split")
    s5cmp.add_argument("--split", required=True, choices=["test_hard", "test_ood", "test_id", "calib_hard"])
    s5cmp.add_argument("--primary", default="test_hard", choices=["test_hard", "test_ood"],
                       help="the split whose verdicts count: test_hard (D16) or test_ood (D18)")
    s5cmp.add_argument("--row", action="append", required=True, help="ARM=evals.jsonl or ARM:SEED=evals.jsonl")
    s5cmp.add_argument("--expected-n", type=int, default=0)
    s5cmp.add_argument("--resamples", type=int, default=10_000)
    s5cmp.add_argument("--title")
    s5cmp.add_argument("--out", required=True)
    s5cmp.set_defaults(func=cmd_stage5_compare)

    stage6_cmd = sub.add_parser("stage6").add_subparsers(dest="action", required=True)
    s6freeze = stage6_cmd.add_parser("freeze", help="D20 draft: generate, check and record calib_ood")
    s6freeze.add_argument("--tasks-dir", required=True, help="the six frozen splits; calib_ood is written next to them")
    s6freeze.add_argument("--exclude-records", nargs="+", required=True,
                          help="records of every task already trained on (warm-up, stage 4): none may match")
    s6freeze.add_argument("--n", type=int, default=150)
    s6freeze.add_argument("--record", default="configs/frozen_calib_ood.json")
    s6freeze.set_defaults(func=cmd_stage6_freeze)

    s6build = stage6_cmd.add_parser("build", help="D19/D20 drafts: probe files and the chosen side as SFT data")
    s6build.add_argument("--stage5-dir", default="data/stage5")
    s6build.add_argument("--stage4-dir", default="data/stage4")
    s6build.add_argument("--stage5-record", default="configs/stage5.json")
    s6build.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    s6build.add_argument("--out", default="data/stage6")
    s6build.add_argument("--record", default="configs/stage6.json")
    s6build.set_defaults(func=cmd_stage6_build)
    s6screen = stage6_cmd.add_parser("screen", help="D20 draft: pick a fix arm on calib_ood")
    s6screen.add_argument("--row", action="append", required=True, help="NAME=evals.jsonl, one seed each; C is the baseline")
    s6screen.add_argument("--baseline", default="C")
    s6screen.add_argument("--out")
    s6screen.add_argument("--credential", help="written only when an arm is picked with its control present")
    s6screen.set_defaults(func=cmd_stage6_screen)
    s6check = stage6_cmd.add_parser("check-screen", help="D20 draft: does the screening credential still stand")
    s6check.add_argument("--credential", required=True)
    s6check.add_argument("--row", action="append", required=True, help="the same NAME=evals.jsonl list as the screen")
    s6check.add_argument("--arm", help="the arm about to run: must be the credential's pick")
    s6check.set_defaults(func=cmd_stage6_check_screen)
    s6align = stage6_cmd.add_parser("align", help="D20 draft: is the SFT control matched to the fix arm, seed by seed")
    s6align.add_argument("--arm", required=True, help="the fix arm F, e.g. nll or stop8")
    s6align.add_argument("--logs", action="append", default=[], help="SEED=F's train_log.json,the control's train_log.json")
    s6align.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    s6align.add_argument("--record", default="configs/stage6.json", help="per-seed data hashes from el stage6 build")
    s6align.add_argument("--out", required=True)
    s6align.add_argument("--evidence", help="also write the result as JSON for el stage6 compare --alignment")
    s6align.set_defaults(func=cmd_stage6_align)
    s6probe = stage6_cmd.add_parser("probe-report", help="D19 draft: probe readings of the replays and their verdicts")
    s6probe.add_argument("--log", action="append", required=True, help="NAME=train_log.json of a replay with probes")
    s6probe.add_argument("--out", required=True)
    s6probe.set_defaults(func=cmd_stage6_probe_report)
    s6cmp = stage6_cmd.add_parser("compare", help="D20 draft: the fix arm against its SFT control S, C and CP, paired by seed")
    s6cmp.add_argument("--split", required=True, choices=["test_ood", "test_id"])
    s6cmp.add_argument("--row", action="append", required=True, help="ARM=evals.jsonl or ARM:SEED=evals.jsonl")
    s6cmp.add_argument("--expected-n", type=int, default=0)
    s6cmp.add_argument("--resamples", type=int, default=10_000)
    s6cmp.add_argument("--title")
    s6cmp.add_argument("--arm", help="the fix arm F; with --alignment, needed for a main verdict")
    s6cmp.add_argument("--alignment", help="the JSON el stage6 align --evidence wrote; without it: description only")
    s6cmp.add_argument("--blocked", action="append", default=[],
                       help="a reason, found outside the evaluations, that withholds the main verdict (e.g. unmatched control)")
    s6cmp.add_argument("--out", required=True)
    s6cmp.set_defaults(func=cmd_stage6_compare)
    export = sub.add_parser("export").add_subparsers(dest="action", required=True).add_parser("sft")
    export.add_argument("--records", nargs="+", required=True)
    export.add_argument("--names", nargs="+")
    export.add_argument("--format", required=True, choices=["trl", "mlx"])
    export.add_argument("--seed", type=int, default=0)
    export.add_argument("--out", required=True)
    export.set_defaults(func=cmd_export)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
