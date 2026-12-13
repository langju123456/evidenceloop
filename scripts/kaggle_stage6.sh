#!/usr/bin/env bash
# 阶段六在 Kaggle 上跑（D19、D20 草稿）：先诊断 CP 为什么把输出格式训坏，再在 calib_ood 上筛修复臂，最后对挑中的臂
# 跑三个种子、考一次 test_ood。规则全部来自 D12、D14、D16、D18、D19、D20，不做任何临时判断。
#
# Notebook 设置：Accelerator 选 GPU T4，Internet 打开；右侧 Add Input 加上阶段四和阶段五两个 Notebook 的输出
# （stage4_results.zip：W25、C1–C3、阶段四的评测；stage5_results.zip：P1、CP1 的训练日志和 adapter）。一格：
#   !git clone -q -b stage6-dpo-diagnosis https://github.com/langju123456/evidenceloop.git /kaggle/working/evidenceloop
#   !STAGE6_PHASE=diagnose bash /kaggle/working/evidenceloop/scripts/kaggle_stage6.sh
#
# STAGE6_PHASE（可以写几个，按顺序跑）：
#   diagnose  D19：带探针按原种子、原设置回放 CP1 和 P1（第 0、5、7、8、10、15……50、51 步读探针；CP1 另存第 5、8、12
#             步的 adapter）。回放的每一步 loss、梯度范数和 adapter 指纹要和阶段五的训练日志完全一样，不一样就停下：
#             探针改变了训练，诊断不能用。然后 C1 考 calib_ood（筛选的基线），CP1 的三个中途 adapter 考 calib_ood
#             （提前停止臂）。
#   screen    D20：STAGE6_ARMS 里的每个臂只训种子 1（从 WC1 出发），考 calib_ood，再按 D20 的筛选规则挑一个。sftc 是
#             配对对照：每次 screen 都训、都考（不管 STAGE6_ARMS 写没写），列在表里但不参加筛选、不能被挑中。
#   confirm   D20：STAGE6_ARM 指定的修复臂 F 和与它配对的 SFT 对照 S（nll、dpop 配 sftc；lr1e6、lr5e6、stop<k> 配
#             sftc_<臂>：同样的学习率、同一步停下）都训种子 1–3（已训好的不重训），逐种子核对 S 和 F 对齐（同一批 chosen、
#             同样的顺序、同一个起点、各自种子的实际步数和完整学习率曲线），考 test_ood 和 test_id，出对比报告。
#             目标增量是 F − S；S 缺一个种子、对不齐或题 ID 不一致，报告只作描述、不给主结论。
# STAGE6_ARMS：这次训练哪些臂，默认全部 "lr1e6 lr5e6 sftc nll dpop"。可以分两次跑（两个会话可以同时开），每次的筛选都
#   用已经有的全部评测（Input 里恢复的也算），所以最后跑的那一次出完整的筛选表。提前停止臂在 diagnose 里考过，自动加进来。
# STAGE6_ARM：confirm 用哪个臂（不能是 sftc）；不给就用 screen 挑中的臂。不论给不给，confirm 都先用 el stage6 check-screen
#   核对筛选凭据 runs/stage6_screen.json：它只在筛选挑中了臂、对照 sftc 也在时才写；评测文件要和筛选时一样（哈希），按现在
#   的全部评测重新筛选要挑中同一个臂，STAGE6_ARM 要等于它。凭据不在或对不上就停下，旧报告和手写的臂都绕不过去。
#   分两个会话筛选时，最后一次 screen 用全部评测重新写凭据；confirm 用的就是它。
# STAGE6_STOP_AFTER_MIN：用了这么多分钟（默认 240，同 D18）以后不再开始新的训练或评测，先打包；把输出加为 Input 再跑接着来。
# STAGE6_DRY_RUN=1：没有 GPU 的预演。不装环境、不合并、不训练（只打印命令），用脚本化参考策略代替模型跑评测和报告，
#   报告写进 reports_dryrun/。参考策略每道题都做对，所以预演里的筛选结果没有意义，只检查脚本本身。
#   mkdir -p /tmp/s6 && git clone -q . /tmp/s6/evidenceloop
#   STAGE6_DRY_RUN=1 STAGE6_PHASE="diagnose screen confirm" KAGGLE_WORK=/tmp/s6 KAGGLE_INPUT=/tmp/s6/none \
#     bash /tmp/s6/evidenceloop/scripts/kaggle_stage6.sh
set -uo pipefail

WORK="${KAGGLE_WORK:-/kaggle/working}"
INPUT="${KAGGLE_INPUT:-/kaggle/input}"
REPO="$WORK/evidenceloop"
STATUS="$WORK/STATUS.md"
ZIP="$WORK/stage6_results.zip"
DRY_RUN="${STAGE6_DRY_RUN:-0}"
STOP_AFTER_MIN="${STAGE6_STOP_AFTER_MIN:-240}"
read -r -a PHASES <<< "${STAGE6_PHASE:-diagnose}"
ALL_ARMS=(lr1e6 lr5e6 sftc nll dpop)  # D20 的顺序：筛选时一样多取先列的（sftc 是对照，不参加筛选）
read -r -a ARMS <<< "${STAGE6_ARMS:-${ALL_ARMS[*]}}"
ARM="${STAGE6_ARM:-}"
BASE=Qwen/Qwen3-1.7B
TASKS=data/tasks/gen-0.2.1
W=runs/W25/merged
SEEDS=(1 2 3)
STOP_STEPS=(5 8 12)
CALIB="$TASKS/calib_ood.public.jsonl"
START=$(date +%s)
FAILED=()
if [ "$DRY_RUN" = 1 ]; then BACKEND=scripted; REPORTS=reports_dryrun; else BACKEND=vllm; REPORTS=reports; fi
CREDENTIAL=runs/stage6_screen.json  # 筛选凭据：el stage6 screen 只在挑中臂且有对照时写，confirm 先核对它
cd "$REPO" || exit 1
for phase in "${PHASES[@]}"; do
  case "$phase" in diagnose|screen|confirm) ;; *) echo "STAGE6_PHASE 只能是 diagnose、screen、confirm" >&2; exit 1 ;; esac
done
for a in "${ARMS[@]}"; do
  case "$a" in lr1e6|lr5e6|nll|dpop|sftc) ;; *) echo "STAGE6_ARMS 里的 $a 不是 D20 列出的可训练臂" >&2; exit 1 ;; esac
done

note() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$STATUS"; }
stop() { note "停下：$*"; package; exit 1; }

package() {
  cd "$REPO" || return
  rm -rf runs/*/merged
  local files=("$REPORTS") f
  for f in "$CREDENTIAL" runs/*/train_log.json runs/*/traces.jsonl runs/*/evals*.jsonl runs/*/adapter runs/*/adapter_step* \
           runs/*/fingerprint.txt; do
    [ -e "$f" ] && files+=("$f")
  done
  rm -f "$ZIP"
  zip -qr "$ZIP" "${files[@]}" && note "已打包：$ZIP"
}

check_time() {
  local used=$(( ($(date +%s) - START) / 60 ))
  if [ "$used" -ge "$STOP_AFTER_MIN" ]; then
    note "已用 $used 分钟，到了 $STOP_AFTER_MIN 分钟的上限：不再开始新的训练或评测。把这次的输出加为 Input，用同一格再跑一次会接着跑。"
    package
    exit 0
  fi
}

# 先恢复上一次阶段六的结果（进度最新），再是阶段五、四、三的。已有的文件不覆盖。阶段五的 P1、CP1 放到 runs/stage5/ 下，
# 回放写在 runs/P1_probe、runs/CP1_probe，互不覆盖。
restore() {
  local z
  [ -d "$INPUT" ] || return 0
  while IFS= read -r z; do
    unzip -n -q "$z" -x 'reports/*' 'data/*' -d "$REPO" && note "从 $z 恢复了 runs/"
  done < <(find "$INPUT" -name 'stage6_results.zip' 2>/dev/null | sort; find "$INPUT" -name 'stage[34]_results.zip' 2>/dev/null | sort -r)
  while IFS= read -r z; do
    mkdir -p runs/stage5 && unzip -n -q "$z" 'runs/P1/*' 'runs/CP1/*' 'runs/WC1/*' 'runs/CP1_stage5/*' -d runs/stage5 \
      && note "从 $z 恢复了阶段五的 P1、CP1（runs/stage5/）"
  done < <(find "$INPUT" -name 'stage5_results.zip' 2>/dev/null | sort)
}

pending() {  # $1 题目文件 $2 traces
  python - "$1" "$2" <<'PY'
import json, os, sys
tasks = {json.loads(line)["task_id"] for line in open(sys.argv[1], encoding="utf-8") if line.strip()}
done = set()
if os.path.exists(sys.argv[2]):
    with open(sys.argv[2], encoding="utf-8") as fh:
        done = {t["task_id"] for t in map(json.loads, filter(str.strip, fh)) if t.get("termination") != "infra_error"}
print(len(tasks - done))
PY
}

fingerprint() {  # $1 目录
  python - "$1" <<'PY'
import sys
from evidenceloop.harness.backends import weights_fingerprint
print(weights_fingerprint(sys.argv[1]) or "")
PY
}

ensure_wc() {  # $1 种子：WC_s = W25 + C_s，再合并时指纹要和第一次一样（阶段五记的 WC1 是 ec4805780fd50d89）
  local s="$1" dir="runs/WC$1/merged" fp old
  if [ "$DRY_RUN" = 1 ]; then note "[预演] python scripts/merge_lora.py --train-log runs/C$s/train_log.json --out $dir"; return 0; fi
  if [ ! -f "$dir/config.json" ]; then
    rm -rf "$dir"
    python scripts/merge_lora.py --train-log "runs/C$s/train_log.json" --out "$dir" 2>&1 | tail -n 2 | tee -a "$STATUS"
    [ "${PIPESTATUS[0]}" = 0 ] || { note "合并 WC$s 失败"; return 1; }
  fi
  fp=$(fingerprint "$dir")
  old=$(cat "runs/WC$s/fingerprint.txt" 2>/dev/null || cat "runs/stage5/runs/WC$s/fingerprint.txt" 2>/dev/null)
  if [ -z "$fp" ] || { [ -n "$old" ] && [ "$fp" != "$old" ]; }; then
    note "WC$s 这次合并的指纹是 ${fp:-空}，之前是 ${old:-空}：不是同一个模型"
    return 1
  fi
  mkdir -p "runs/WC$s" && echo "$fp" > "runs/WC$s/fingerprint.txt"
  note "WC$s = W25 + C$s，指纹 $fp"
}

drop_wc() { rm -rf "runs/WC$1/merged"; }

# 一次训练是否按 D20 写的那个臂训完：日志完整、adapter 对得上、数据和起点是指定的、设置只差该臂那一项。
arm_trained() {  # $1 臂 $2 训练目录 $3 数据 $4 种子 $5 起点指纹
  [ -f "$2/train_log.json" ] && [ -f "$2/adapter/adapter_config.json" ] || return 1
  python - "$@" <<'PY'
import hashlib, json, sys
from evidenceloop.data import stage6
from evidenceloop.harness.backends import weights_fingerprint
arm, run, data, seed, base_fp = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
log = json.load(open(f"{run}/train_log.json", encoding="utf-8"))
sha = hashlib.sha256(open(data, "rb").read()).hexdigest()
problems = stage6.training_problems(arm, log, sha, base_fp, seed, weights_fingerprint(f"{run}/adapter"))
for p in problems:
    print(f"{run}：{p}")
sys.exit(1 if problems else 0)
PY
}

arm_command() {  # $1 臂 $2 种子 $3 起点：打印训练命令，一个参数一行
  local arm="$1" s="$2" base="$3" dpo=(python scripts/train_dpo.py --base "$3" --data "data/stage5/prefs_s$2.trl.jsonl"
    --beta 0.1 --grad-accum 8 --epochs 1 --seed "$2" --out "runs/${1}$2")
  case "$arm" in
    lr1e6) printf '%s\n' "${dpo[@]}" --lr 1e-6 ;;
    lr5e6) printf '%s\n' "${dpo[@]}" --lr 5e-6 ;;
    nll) printf '%s\n' "${dpo[@]}" --sft-weight 1.0 ;;
    dpop) printf '%s\n' "${dpo[@]}" --dpop-lambda 50 ;;
    stop*) printf '%s\n' "${dpo[@]}" --stop-after "${arm#stop}" ;;
    sftc*)  # sftc，或和 lr1e6 / lr5e6 / stop<k> 配对的 sftc_<臂>：同一批 chosen、同样的顺序和每步条数，学习率、停下的步数跟 F
      local sft=(python scripts/train_lora.py --base "$base" --data "data/stage6/chosen_s$s.trl.jsonl"
        --epochs 1 --grad-accum 8 --seed "$s" --out "runs/$arm$s")
      case "$arm" in
        sftc) printf '%s\n' "${sft[@]}" ;;
        sftc_lr1e6) printf '%s\n' "${sft[@]}" --lr 1e-6 ;;
        sftc_lr5e6) printf '%s\n' "${sft[@]}" --lr 5e-6 ;;
        sftc_stop*) printf '%s\n' "${sft[@]}" --stop-after "${arm#sftc_stop}" ;;
      esac ;;
  esac
}

arm_data() { [[ "$1" == sftc* ]] && echo "data/stage6/chosen_s$2.trl.jsonl" || echo "data/stage5/prefs_s$2.trl.jsonl"; }

train_arm() {  # $1 臂 $2 种子：从 WC_s 出发；失败用同一条命令再训一次，还失败记为没跑成
  local arm="$1" s="$2" fp i cmd
  mapfile -t cmd < <(arm_command "$arm" "$s" "runs/WC$s/merged")
  if [ "$DRY_RUN" = 1 ]; then note "[预演] ${cmd[*]}"; return 0; fi
  fp=$(cat "runs/WC$s/fingerprint.txt" 2>/dev/null)
  if [ -n "$fp" ] && arm_trained "$arm" "runs/$arm$s" "$(arm_data "$arm" "$s")" "$s" "$fp" >/dev/null; then
    note "$arm$s 已经训好，跳过"; return 0
  fi
  ensure_wc "$s" || { FAILED+=("$arm$s：WC$s 没合并成"); return 1; }
  fp=$(cat "runs/WC$s/fingerprint.txt")
  for i in 1 2; do
    check_time
    rm -rf "runs/$arm$s"
    note "训练 $arm$s（第 $i 次）"
    "${cmd[@]}"
    if arm_trained "$arm" "runs/$arm$s" "$(arm_data "$arm" "$s")" "$s" "$fp" 2>&1 | tee -a "$STATUS"; [ "${PIPESTATUS[0]}" = 0 ]; then
      note "$arm$s 训练完成"; return 0
    fi
  done
  FAILED+=("$arm$s：训练两次都没成")
  return 1
}

eval_row() {  # $1 行名 $2 题目文件 $3 模型 $4 adapter（空 = 不用）；后面是要评分的划分
  local row="$1" tasks="$2" model="$3" adapter="$4" out="runs/${1}_stage6" i left split
  shift 4
  if [ -n "$adapter" ] && [ "$DRY_RUN" != 1 ] && [ ! -f "$adapter/adapter_config.json" ]; then
    FAILED+=("$row：没有 adapter"); note "$row 没有 adapter，不考"; return 1
  fi
  for i in 1 2 3; do
    left=$(pending "$tasks" "$out/traces.jsonl")
    [ "$left" = 0 ] && break
    check_time
    note "评测 $row：还有 $left 道（第 $i 次）"
    el run --backend "$BACKEND" --model "$model" ${adapter:+--adapter "$adapter"} --tasks "$tasks" --out "$out" \
      || note "el run 返回非零（$row，第 $i 次）"
  done
  left=$(pending "$tasks" "$out/traces.jsonl")
  if [ "$left" != 0 ]; then FAILED+=("$row：重跑三次仍有 $left 道没跑成"); return 1; fi
  for split in "$@"; do
    el eval --traces "$out/traces.jsonl" --private "$TASKS/$split.private.jsonl" --out "$out/evals_$split.jsonl" \
      | tail -n 1 | sed "s#^#  $row $split：#" | tee -a "$STATUS"
    [ "${PIPESTATUS[0]}" = 0 ] || stop "el eval 失败：$out $split"
  done
}

screen_rows() {  # 筛选用的 calib_ood 评测：现在有的全部（Input 里恢复的也算），写进 ROWS
  local k a
  ROWS=(--row "C=runs/C1cal_stage6/evals_calib_ood.jsonl")
  for k in "${STOP_STEPS[@]}"; do [ -f "runs/stop${k}_stage6/evals_calib_ood.jsonl" ] && ROWS+=(--row "stop$k=runs/stop${k}_stage6/evals_calib_ood.jsonl"); done
  for a in "${ALL_ARMS[@]}"; do [ -f "runs/${a}1cal_stage6/evals_calib_ood.jsonl" ] && ROWS+=(--row "$a=runs/${a}1cal_stage6/evals_calib_ood.jsonl"); done
}

# D19：回放要和阶段五的那次训练逐步一样（同一台 T4、同一套版本下，同一条命令重训，loss 和 adapter 指纹完全一样，D12）
replay_matches() {  # $1 回放目录 $2 阶段五的训练目录
  python - "$1" "$2" <<'PY'
import json, sys
new, old = (json.load(open(f"{d}/train_log.json", encoding="utf-8")) for d in sys.argv[1:3])
keys = ("loss", "grad_norm", "logp_chosen", "logp_rejected", "improved")
same_steps = [[s[k] for k in keys] for s in new["steps"]] == [[s[k] for k in keys] for s in old["steps"]]
same_adapter = new.get("adapter_fingerprint") == old.get("adapter_fingerprint")
print(f"{sys.argv[1]}：每一步{'一样' if same_steps else '不一样'}，adapter 指纹{'一样' if same_adapter else '不一样'}")
sys.exit(0 if same_steps and same_adapter else 1)
PY
}

replay() {  # $1 P 或 CP
  local row="$1" base out="runs/${1}1_probe" extra=() cmd
  if [ "$row" = CP ]; then base=runs/WC1/merged; extra=(--save-steps "${STOP_STEPS[@]}"); else base="$W"; fi
  cmd=(python scripts/train_dpo.py --base "$base" --data data/stage5/prefs_s1.trl.jsonl --beta 0.1 --grad-accum 8
       --epochs 1 --seed 1 --out "$out" --probe data/stage6/probe_s1.json --probe-steps 7 8 "${extra[@]}")
  if [ "$DRY_RUN" = 1 ]; then note "[预演] ${cmd[*]}"; return 0; fi
  if [ -f "$out/train_log.json" ] && [ -f "$out/adapter/adapter_config.json" ]; then
    note "$out 已经回放过，跳过"
  else
    [ "$row" = CP ] && { ensure_wc 1 || stop "WC1 没合并成，不能回放 CP1"; }
    check_time
    rm -rf "$out"; note "回放 ${row}1（带探针）"
    "${cmd[@]}" || { FAILED+=("${row}1 回放没跑完"); return 1; }
  fi
  if [ -f "runs/stage5/runs/${row}1/train_log.json" ]; then
    replay_matches "$out" "runs/stage5/runs/${row}1" 2>&1 | tee -a "$STATUS"
    [ "${PIPESTATUS[0]}" = 0 ] || stop "${row}1 的回放和阶段五的训练不一样：探针改变了训练（或环境变了），D19 的读数不能用"
  else
    stop "没有阶段五的 ${row}1 训练日志：右侧 Add Input 加上阶段五 Notebook 的输出（stage5_results.zip）"
  fi
}

echo "# 阶段六运行状态" > "$STATUS"
note "开始，代码 $(git rev-parse --short HEAD 2>/dev/null || echo '?')，阶段：${PHASES[*]}$([ "$DRY_RUN" = 1 ] && echo '（预演）')；时间上限 $STOP_AFTER_MIN 分钟"
mkdir -p "$REPORTS"
restore

# ---- 1. 环境和核对：和阶段五同一套（D13 钉住的版本；冻结划分、预热、阶段四、阶段五的数据），外加 calib_ood 和阶段六的探针
if [ "$DRY_RUN" != 1 ]; then
  pip install -q -e ".[kaggle]" || stop "pip install 失败"
  pip install -q vllm==0.31.0 transformers==5.17.0 peft==0.21.2 || stop "安装 vllm、transformers、peft 失败"
  pip uninstall -y -q torchaudio torchao >/dev/null 2>&1
  python - <<'PY' 2>&1 | tee -a "$STATUS"; [ "${PIPESTATUS[0]}" = 0 ] || stop "环境检查没通过（见上一行）"
import torch, transformers, peft, vllm
want = {"torch": "2.13.0+cu130", "transformers": "5.17.0", "peft": "0.21.2", "vllm": "0.31.0"}  # D13
got = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__, "vllm": vllm.__version__}
print("环境", got, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "没有 GPU")
assert torch.cuda.is_available(), "没有 GPU：Accelerator 选 GPU T4"
assert torch.cuda.get_device_capability(0) >= (7, 0), "vLLM 要求算力 7.0 以上：Accelerator 选 GPU T4"
assert got == want, f"和 D13 的环境不一样（回放要逐位一样，环境必须相同）：{ {k: v for k, v in got.items() if v != want[k]} }"
PY
else
  pip install -q -e . >/dev/null 2>&1 || export PYTHONPATH="$REPO/src"
  command -v el >/dev/null || el() { python -m evidenceloop.cli "$@"; }
fi
el frozen verify 2>&1 | tee -a "$STATUS"; [ "${PIPESTATUS[0]}" = 0 ] || stop "冻结划分的哈希对不上"
el warmup build --tasks-dir "$TASKS" 2>&1 | tail -n 1 | tee -a "$STATUS"; [ "${PIPESTATUS[0]}" = 0 ] || stop "预热数据对不上"
MINING=(--mining-report reports/warmup_check_W25.md)  # 只用来重建阶段四、五的数据（哈希要和记录一样），不用模型
el stage4 build "${MINING[@]}" --tasks-dir "$TASKS" --warmup-records data/warmup/dose100.records.jsonl 2>&1 | tail -n 1 | tee -a "$STATUS"
[ "${PIPESTATUS[0]}" = 0 ] || stop "阶段四的数据和 configs/stage4.json 对不上"
TRAINED=(data/warmup/dose100.records.jsonl)
for s in "${SEEDS[@]}"; do for a in B C D; do TRAINED+=("data/stage4/$a$s/records.jsonl"); done; done
el stage5 freeze --tasks-dir "$TASKS" --exclude-records "${TRAINED[@]}" 2>&1 | tail -n 1 | tee -a "$STATUS"
[ "${PIPESTATUS[0]}" = 0 ] || stop "test_hard、calib_hard 和 configs/frozen_hard.json 对不上"
el stage5 build "${MINING[@]}" --tasks-dir "$TASKS" --warmup-records data/warmup/dose100.records.jsonl 2>&1 | tail -n 1 | tee -a "$STATUS"
[ "${PIPESTATUS[0]}" = 0 ] || stop "阶段五的偏好对和 configs/stage5.json 对不上"
el stage6 freeze --tasks-dir "$TASKS" --exclude-records "${TRAINED[@]}" 2>&1 | tail -n 1 | tee -a "$STATUS"
[ "${PIPESTATUS[0]}" = 0 ] || stop "calib_ood 和 configs/frozen_calib_ood.json 对不上"
el stage6 build 2>&1 | tail -n 1 | tee -a "$STATUS"
[ "${PIPESTATUS[0]}" = 0 ] || stop "探针和 chosen 数据和 configs/stage6.json 对不上"
if [ "$DRY_RUN" != 1 ]; then
  for f in runs/W25/train_log.json runs/C1/train_log.json runs/C1/adapter/adapter_config.json; do
    [ -e "$f" ] || stop "找不到 $f：右侧 Add Input 加上阶段四 Notebook 的输出（stage4_results.zip）"
  done
  [ -f "$W/config.json" ] || python scripts/merge_lora.py --train-log runs/W25/train_log.json --out "$W" 2>&1 | tail -n 1 | tee -a "$STATUS"
  W_FP=$(fingerprint "$W")
  [ "$W_FP" = "$(python -c 'import json; print(json.load(open("runs/W25/train_log.json"))["merged_fingerprint"])')" ] \
    || stop "重新合并出的 W25 和训练时的指纹不一样"
  note "W25 指纹 $W_FP，和训练时一致"
fi

for phase in "${PHASES[@]}"; do
  case "$phase" in
  diagnose)
    # ---- D19：回放 CP1、P1（带探针），C1 和提前停止臂考 calib_ood
    replay CP
    replay P
    eval_row C1cal "$CALIB" "$W" runs/C1/adapter calib_ood
    for k in "${STOP_STEPS[@]}"; do
      ensure_wc 1 && eval_row "stop$k" "$CALIB" runs/WC1/merged "runs/CP1_probe/adapter_step$k" calib_ood
    done
    drop_wc 1
    [ "$DRY_RUN" = 1 ] || el stage6 probe-report --log CP1=runs/CP1_probe/train_log.json --log P1=runs/P1_probe/train_log.json \
      --out "$REPORTS/stage6_probe.md" 2>&1 | grep '判定' | tee -a "$STATUS"
    ;;
  screen)
    # ---- D20：每个臂只训种子 1，考 calib_ood；再按规则挑一个（先列便宜的，一样多取先列的）
    eval_row C1cal "$CALIB" "$W" runs/C1/adapter calib_ood  # 基线；diagnose 里考过就直接恢复
    SCREEN_ARMS=("${ARMS[@]}")
    [[ " ${ARMS[*]} " == *" sftc "* ]] || SCREEN_ARMS+=(sftc)  # 对照必跑；已经训好、考过的会跳过
    for a in "${SCREEN_ARMS[@]}"; do train_arm "$a" 1; done
    for a in "${SCREEN_ARMS[@]}"; do
      ensure_wc 1 && eval_row "${a}1cal" "$CALIB" runs/WC1/merged "runs/${a}1/adapter" calib_ood
    done
    drop_wc 1
    screen_rows
    el stage6 screen "${ROWS[@]}" --out "$REPORTS/stage6_screen.md" --credential "$CREDENTIAL" 2>&1 | tail -n 3 | tee -a "$STATUS"
    case "${PIPESTATUS[0]}" in
      0) note "筛选挑中 $(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["pick"])' "$CREDENTIAL")，凭据写在 $CREDENTIAL" ;;
      3) stop "筛选没有挑中任何 DPO 臂：按 D20 不跑三种子" ;;
      4) stop "对照 sftc 没有 calib_ood 的评测：不挑臂，三种子阶段不能开始（先补跑 sftc，再重新筛选）" ;;
      *) stop "筛选做不了（见上一行）：不跑三种子" ;;
    esac
    ;;
  confirm)
    # ---- D20：挑中的臂跑三个种子，考 test_ood 和 test_id；W25、C 用阶段四的评测，CP1 用阶段五的评测
    # 筛选凭据要还成立：评测文件和筛选时一样，重新筛选挑中同一个臂，STAGE6_ARM（如果给了）就是它
    screen_rows
    PICK=$(el stage6 check-screen --credential "$CREDENTIAL" "${ROWS[@]}" ${ARM:+--arm "$ARM"} 2>&1)
    [ $? = 0 ] || stop "$PICK"
    ARM="$PICK"
    case "$ARM" in lr1e6|lr5e6|nll|dpop|stop5|stop8|stop12) ;; sftc*) stop "sftc 是对照，不是修复臂" ;; *) stop "$ARM 不是 D20 列出的臂" ;; esac
    CONTROL=$(python -c 'import sys; from evidenceloop.data import stage6; print(stage6.control_for(sys.argv[1]))' "$ARM") \
      || stop "算不出 $ARM 的配对对照"
    note "修复臂 $ARM，配对对照 $CONTROL（目标增量 F − S）"
    EVAL_TASKS=data/stage6/eval_ood.public.jsonl
    cat "$TASKS/test_ood.public.jsonl" "$TASKS/test_id.public.jsonl" > "$EVAL_TASKS" || stop "写不出 $EVAL_TASKS"
    # 提前停止臂：种子 1 就是 CP1 回放在第 k 步存下的 adapter（D19 的回放核对证明探针不改变训练）；种子 2、3 用
    # --stop-after k 训到第 k 步停下，学习率仍按这个种子整轮的安排（步数由该种子的偏好对数决定，从日志读，不写死）
    adapter_of() {
      if [[ "$ARM" == stop* ]] && [ "$1" = 1 ]; then echo "runs/CP1_probe/adapter_step${ARM#stop}"; else echo "runs/$ARM$1/adapter"; fi
    }
    for s in "${SEEDS[@]}"; do
      [[ "$ARM" == stop* ]] && [ "$s" = 1 ] || train_arm "$ARM" "$s"
      train_arm "$CONTROL" "$s"
    done
    if [[ "$ARM" == stop* ]] && [ "$DRY_RUN" != 1 ]; then
      python - "${ARM#stop}" <<'PY' 2>&1 | tee -a "$STATUS"; [ "${PIPESTATUS[0]}" = 0 ] || stop "CP1 回放的中途 adapter 和训练日志对不上"
import json, sys
from evidenceloop.harness.backends import weights_fingerprint
k = sys.argv[1]
log = json.load(open("runs/CP1_probe/train_log.json", encoding="utf-8"))
ok = weights_fingerprint(f"runs/CP1_probe/adapter_step{k}") == log.get("checkpoints", {}).get(k)
print(f"CP1 回放第 {k} 步的 adapter：{'和日志一致' if ok else '和日志不一致'}")
sys.exit(0 if ok else 1)
PY
    fi
    # S 和 F 逐种子对齐：同一批 chosen、同样的顺序、同一个起点、该种子实际的步数、尾批和完整学习率曲线；对不齐就不给主结论
    BLOCKED=()
    LOGS=()
    EVIDENCE="$REPORTS/stage6_alignment.json"
    rm -f "$EVIDENCE"  # 只认这一次 align 写的结果
    for s in "${SEEDS[@]}"; do
      if [[ "$ARM" == stop* ]] && [ "$s" = 1 ]; then dlog=runs/CP1_probe/train_log.json; else dlog="runs/$ARM$s/train_log.json"; fi
      LOGS+=(--logs "$s=$dlog,runs/$CONTROL$s/train_log.json")
    done
    if [ "$DRY_RUN" = 1 ]; then
      note "[预演] el stage6 align --arm $ARM ${LOGS[*]} --out $REPORTS/stage6_alignment.md --evidence $EVIDENCE"
      BLOCKED=(--blocked "预演：没有训练日志，对照的对齐没有核对")
    else
      el stage6 align --arm "$ARM" "${LOGS[@]}" --out "$REPORTS/stage6_alignment.md" --evidence "$EVIDENCE" 2>&1 | grep -E '^\| [0-9]|^- 种子' | tee -a "$STATUS"
      [ "${PIPESTATUS[0]}" = 0 ] || BLOCKED=(--blocked "对照 $CONTROL 和 $ARM 没有逐种子对齐（见 stage6_alignment.md）")
    fi
    # F、S 的评测目录带臂名：换一个臂重跑时，不会拿上一个臂的评测来用
    for s in "${SEEDS[@]}"; do
      ensure_wc "$s" && {
        eval_row "F_${ARM}_$s" "$EVAL_TASKS" "runs/WC$s/merged" "$(adapter_of "$s")" test_ood test_id
        eval_row "S_${CONTROL}_$s" "$EVAL_TASKS" "runs/WC$s/merged" "runs/$CONTROL$s/adapter" test_ood test_id
      }
      drop_wc "$s"
    done
    for split in test_ood test_id; do
      ROWS=(--row "W=runs/W25_stage4/evals_$split.jsonl" --row "CP:1=runs/stage5/runs/CP1_stage5/evals_$split.jsonl")
      for s in "${SEEDS[@]}"; do
        ROWS+=(--row "C:$s=runs/C${s}_stage4/evals_$split.jsonl" --row "S:$s=runs/S_${CONTROL}_${s}_stage6/evals_$split.jsonl"
               --row "F:$s=runs/F_${ARM}_${s}_stage6/evals_$split.jsonl")
      done
      el stage6 compare --split "$split" "${ROWS[@]}" "${BLOCKED[@]}" --arm "$ARM" --alignment "$EVIDENCE" --title "阶段六：$split 上的对比（修复臂 $ARM，对照 $CONTROL）" \
        --out "$REPORTS/stage6_compare_$split.md" >/dev/null || note "对比报告没写成：$split"
    done
    ;;
  esac
done

if [ ${#FAILED[@]} -gt 0 ]; then
  note "没跑成的（如实列出，不补跑、不换设置）："
  for f in "${FAILED[@]}"; do note "  - $f"; done
fi
note "完成"
package
