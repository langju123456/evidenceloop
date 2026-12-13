#!/usr/bin/env bash
# 在 Mac 上摸底 C（不花钱，不用 GPU）：GRPO 之前，看 C 在 OOD 训练集上有没有可学的信号。
#
#   bash scripts/rl/probe_mac.sh [stage5_results.zip 的路径] [题数，默认 50]
#
# 做的事：
#   1. 两个虚拟环境。.venv-merge 只用来合并，版本钉成 Kaggle 阶段四、五那套（torch 2.13.0、transformers 5.17.0、
#      peft 0.21.2），这样重新合并的 W25 能和训练时的指纹对上；.venv-probe 装 mlx-lm 和 trl 1.20.0（GRPO 用的版本，
#      “TRL 写法”的对话模板从它来）。第一次装要几分钟；Qwen3-1.7B 没有缓存的话会下载约 3.4 GB。
#   2. 从 stage5_results.zip 取出 W25 和 C1 的 adapter，合并成 runs/C1/merged（C1 = 阶段四只做 SFT 的 C，种子 1）。
#   3. 生成 OOD 训练集（300 道，协议 v1：种子 80000 起），核对哈希和 configs/rl_ood_train.json 记录的一致。生成时在内存里
#      重建六个冻结划分和 calib_ood（核对各自记录的哈希），按内容键排除并断言零重叠，不依赖 data/tasks 里有哪些文件。
#      旧协议（种子 70000 起）的前 150 道就是 calib_ood 的题，旧文件会被识别出来并停下。
#   4. 冒烟 3 道题，算出每条轨迹的用时和预计总时长；然后
#        TRL 写法（GRPO 训练时模型看到的对话）：N 道题，每题贪心 1 次 + 温度 1.0 采样 8 次；
#        原写法（SFT 数据和 el eval 用的对话）：同样 N 道题，只跑贪心 1 次。两种写法的贪心通过率一比，就知道差多少。
#   5. 结果在 runs/probe_mac/report.md，跑完自动复制到剪贴板。
#
# 中途断了直接重跑：装好的环境、合并好的模型、跑完的阶段都会跳过。
# PROBE_DRY=1：不装、不合并、不下载，用脚本策略把流程走一遍（在没有 Mac 的机器上自测用，数字和 C 无关）。
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
ZIP=${1:-}
N=${2:-50}
OUT=runs/probe_mac
DRY=${PROBE_DRY:-0}

log() { echo "[$(date '+%H:%M:%S')] $*"; }
stop() { log "停下：$*"; exit 1; }
mkdir -p "$OUT"

pick_python() {
  local c
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
      echo "$c"; return
    fi
  done
  stop "需要 Python 3.10 以上（系统自带的通常是 3.9）。先运行：brew install python@3.12"
}

venv() {  # $1 目录；其余是 pip 要装的包
  local dir="$1"; shift
  if [ ! -f "$dir/.ready" ]; then
    log "装环境 $dir（安静模式，几分钟，没有输出是正常的）"
    "$(pick_python)" -m venv "$dir"
    "$dir/bin/pip" install -q --upgrade pip
    "$dir/bin/pip" install -q -e . "$@" || stop "在 $dir 里安装 $* 失败"
    touch "$dir/.ready"
  fi
}

# ---- 1. 环境
if [ "$DRY" = 1 ]; then
  PY_MERGE=python; PY_PROBE=python
else
  [ "$(uname -s)" = Darwin ] || stop "这个脚本是给 Mac（Apple 芯片）用的；在别的机器上自测用 PROBE_DRY=1"
  venv .venv-merge "torch==2.13.0" "transformers==5.17.0" "peft==0.21.2"
  venv .venv-probe "mlx-lm" "trl==1.20.0"
  PY_MERGE=.venv-merge/bin/python; PY_PROBE=.venv-probe/bin/python
fi

# ---- 2. C1 合并好的模型
MODEL=runs/C1/merged
if [ "$DRY" != 1 ] && [ ! -f "$MODEL/config.json" ]; then
  if [ ! -f runs/C1/adapter/adapter_config.json ] || [ ! -f runs/W25/adapter/adapter_config.json ]; then
    [ -n "$ZIP" ] || ZIP=$(ls -t "$HOME"/.mac-bridge/work/*/out/stage5_results.zip 2>/dev/null | head -n 1 || true)
    [ -n "$ZIP" ] && [ -f "$ZIP" ] || stop "找不到 stage5_results.zip：把它的路径写在命令后面"
    log "从 $ZIP 取出 W25 和 C1 的 adapter"
    unzip -l "$ZIP" | grep -q "runs/C1/adapter/adapter_config.json" || stop "$ZIP 里没有 runs/C1/adapter"
    unzip -l "$ZIP" | grep -q "runs/W25/adapter/adapter_config.json" || stop "$ZIP 里没有 runs/W25/adapter"
    unzip -o -q "$ZIP" 'runs/W25/adapter/*' runs/W25/train_log.json 'runs/C1/adapter/*' runs/C1/train_log.json -d "$ROOT"
  fi
  if [ ! -f runs/W25/merged/config.json ]; then
    log "合并 W25（Qwen3-1.7B + 预热 adapter，CPU 上几分钟）"
    "$PY_MERGE" scripts/merge_lora.py --train-log runs/W25/train_log.json --adapter runs/W25/adapter --out runs/W25/merged \
      || stop "合并 W25 失败"
  fi
  log "合并 C1（W25 + C1 adapter）"
  "$PY_MERGE" scripts/merge_lora.py --train-log runs/C1/train_log.json --adapter runs/C1/adapter --base runs/W25/merged \
    --ignore-base-fingerprint --out "$MODEL" || stop "合并 C1 失败"
fi

# ---- 3. OOD 训练集（协议 v1，哈希以 configs/rl_ood_train.json 为准）
if [ -f data/rl/ood_train.private.jsonl ]; then
  "$PY_PROBE" - <<'PY' || stop "data/rl 里是旧协议（种子 70000 起，前 150 道和 calib_ood 重复）或来历不明的 OOD 训练集：删掉 data/rl 重跑"
import json, os, sys
path = "data/rl/ood_train.manifest.json"
manifest = json.load(open(path)) if os.path.exists(path) else {}
sys.exit(0 if manifest.get("protocol") == "v1" else 1)
PY
fi
if [ ! -f data/rl/ood_train.private.jsonl ]; then
  log "生成 OOD 训练集（协议 v1）"
  "$PY_PROBE" scripts/rl/probe.py build --count 300 --protocol v1 --out data/rl >/dev/null
fi
"$PY_PROBE" - <<'PY' || stop "OOD 训练集和 configs/rl_ood_train.json 记录的不一样：删掉 data/rl 重跑；还不一样就把这段输出发回来"
import hashlib, json, sys
want = json.load(open("configs/rl_ood_train.json"))["protocols"]["v1"]
for path, key in (("data/rl/ood_train.public.jsonl", "public_sha256"), ("data/rl/ood_train.private.jsonl", "private_sha256")):
    got = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print(path, "一致" if got == want[key] else f"不一致：{got}")
    if got != want[key]:
        sys.exit(1)
PY

# ---- 4. 摸底
CAFF=(); command -v caffeinate >/dev/null 2>&1 && CAFF=(caffeinate -i)   # 跑的时候 Mac 不睡
if [ "$DRY" = 1 ]; then BACKEND=(--backend scripted); else BACKEND=(--backend mlx --model "$MODEL"); fi
probe() {  # $1 输出目录名；其余是额外参数
  local name="$1"; shift
  if [ -f "$OUT/$name/summary.json" ]; then log "$name 已跑完，跳过"; return; fi
  ${CAFF[@]+"${CAFF[@]}"} "$PY_PROBE" scripts/rl/probe.py run "${BACKEND[@]}" --out "$OUT/$name" "$@" > "$OUT/$name.log" 2>&1 \
    || { tail -n 20 "$OUT/$name.log"; stop "$name 失败，完整输出在 $OUT/$name.log"; }
}

log "冒烟：3 道题，TRL 写法，只跑贪心"
probe smoke --render trl --n-tasks 3 --samples 0
PER=$("$PY_PROBE" -c "import json; m=json.load(open('$OUT/smoke/summary.json'))['meta']; print(m['seconds'] / m['n_tasks'])")
log "$("$PY_PROBE" -c "p=$PER; n=$N; print(f'每条轨迹约 {p:.0f} 秒；接下来 {n * 10} 条，预计约 {p * n * 10 / 3600:.1f} 小时（Mac 保持开机、插电）')")"

log "TRL 写法：$N 道题，贪心 1 次 + 采样 8 次"
probe trl --render trl --n-tasks "$N"
log "原写法：$N 道题，只跑贪心"
probe eval_greedy --render eval --n-tasks "$N" --samples 0

# ---- 5. 汇总
"$PY_PROBE" - "$OUT" "$MODEL" <<'PY'
import json, os, platform, sys
from evidenceloop.harness.backends import weights_fingerprint
out, model = sys.argv[1], sys.argv[2]
trl = json.load(open(f"{out}/trl/summary.json")); ev = json.load(open(f"{out}/eval_greedy/summary.json"))
a, b = trl["summary"]["all"], ev["summary"]["all"]
lines = ["# C1 摸底结果（Mac，mlx）", "",
         f"- 模型：{model}，指纹 {weights_fingerprint(model)}；机器 {platform.platform()}",
         f"- 贪心 pass@1：TRL 写法 {a['pass1_greedy']:.1%}，原写法 {b['pass1_greedy']:.1%}（{a['tasks']} 道题）",
         f"- 采样（TRL 写法）：pass@1 {a['pass1_sampled']:.1%}，pass@8 {a['pass8_sampled']:.1%}；"
         f"8 条 0/1 奖励全同的组 {a['groups_identical_binary']:.1%}，过程分全同的组 {a['groups_identical_shaped']:.1%}，"
         f"8 条全失败的组 {a['groups_all_fail']:.1%}",
         f"- 策略熵：{trl['summary']['entropy']['mean']:.4f}" if trl["summary"].get("entropy") else "- 策略熵：无",
         f"- 用时：TRL 写法 {trl['meta']['seconds'] / 3600:.2f} 小时，原写法 {ev['meta']['seconds'] / 3600:.2f} 小时", ""]
lines += [open(f"{out}/trl/summary.md").read(), open(f"{out}/eval_greedy/summary.md").read()]
open(f"{out}/report.md", "w").write("\n".join(lines))
print("\n".join(lines[:8]))
PY
if command -v pbcopy >/dev/null 2>&1; then
  pbcopy < "$OUT/report.md"; log "完成。结果已复制到剪贴板：回到任务里粘贴发回来即可（全文在 $OUT/report.md）"
else
  log "完成。全文在 $OUT/report.md"
fi
