# EvidenceLoop GRPO 配置草稿与算力表

状态：草稿。GPU 还没跑过。本文所有数字分两类，逐条标出：
- **实测**：在某台机器上真的跑出来的，写明出处文件；
- **外推**：用实测数字按比例算出来的，写明怎么算的。

脚本：`scripts/rl/el_grpo.py`。环境：`evidenceloop.rl.trl_env.EvidenceLoopEnv`（见 docs/rl-reward.md）。

## 1. 依据的开源实现

| 来源 | 版本 / 发布时间 | 用到什么 |
|---|---|---|
| TRL `docs/source/openenv.md`（Wordle 例子），https://raw.githubusercontent.com/huggingface/trl/v1.20.0/docs/source/openenv.md | TRL 1.20.0，PyPI 发布 2026-12-09 | 训练配方：从 SFT 检查点出发、每题 16 条、每步 64 条、lr 1e-6 常数、12 轮工具、vLLM 生成；耗时 “150 steps took about 2 hours 15 minutes on one A100 80GB” |
| TRL `GRPOTrainer(environment_factory=...)` 源码 | TRL 1.20.0 | 多轮工具调用、`max_completion_length` 管整段多轮回答（含工具结果）、`max_tool_calling_iterations` |
| horizon-bench `grpo-formal-dec04` 分支，reports/grpo 与 reports/grpo-r2 的 log_history | 2026-12-04 至 12-06（你自己的实测） | 2×T4 上每步耗时、熵、同组奖励相同比例 |

## 2. 三个预设（`--preset`）

| 参数 | wordle-80gb | t4x2 | cpu-dry-run |
|---|---|---|---|
| 每题条数（num_generations） | 16 | 16 | 2 |
| 每卡批（per_device） × 累积（accum） | 8 × 8 = 64 条/步 | 1 × 16 = 16 条/步 | 2 × 1 |
| 步数（到 9,600 条） | 150 | 600 | 1（`--steps` 可改） |
| 学习率 | 1e-6 常数 | 1e-6 常数 | 1e-6 |
| 整段回答上限（max_completion_length） | 3072 | 3072 | 256（脚本策略时 4096） |
| 工具轮数上限（max_tool_calling_iterations） | 12 | 12 | 3（脚本策略时 12） |
| 生成 | vLLM colocate，显存 0.35，token_truncate | vLLM server（GPU 0 生成，GPU 1 训练） | transformers |
| 精度 | bf16 | fp16 | fp32 |
| LoRA | r 16，所有线性层 | r 16 | 无 |
| KL（beta） | 0 | 0 | 0 |
| 采样温度 | 1.0 | 1.0 | 1.0 |
| 思考（enable_thinking） | 关 | 关 | 关 |
| 存档间隔 | 25 步 | 5 步 | 不存 |

和 TRL Wordle 的不同处，以及原因：
1. **LoRA 而不是全量**。Wordle 在 A100 80GB 上全量训练；2×T4 放不下全量，horizon-bench 也用 LoRA r 16。为了两台机器结果可比，80GB 预设也用 LoRA。
2. **思考关掉**。EvidenceLoop 的 SFT、DPO、评测都关着思考；开了训练时的对话就和评测对不上。
3. **回答上限 3072 而不是 4096**。干跑测得一条完整轨迹 1215–2876 个 token（替身分词器（stand-in tokenizer），见 reports/rl/selfcheck_standin.json），其中提示 1128；整段回答最长约 1750，3072 有富余。真分词器的数字要在你的 Mac 上补（见第 6 节）。
4. **工具说明用环境自己的 JSON 结构**（覆盖 TRL 的 `_env_tools`），保证训练时模型看到的工具文字和 `el eval` 一样。TRL 只拿 `_env_tools` 渲染提示和解析，执行仍走环境实例的方法，所以覆盖是安全的。
5. **任务来自 OOD 训练集**（`scripts/rl/probe.py build`，协议 v1：300 题，种子 80000 起，记录在 `configs/rl_ood_train.json`），和 frozen 六个划分以及 stage6 的 calib_ood 按去重键（dedup key）都不重叠。旧协议（种子 70000 起）的前 150 题就是 calib_ood，见 `tests/test_rl_ood_seeds.py`。

奖励：默认 `shaped`（终局成功 + 基于势函数的过程分（potential-based shaping），见 docs/rl-reward.md），`--reward binary` 只用终局成功。判分版本默认 ver-0.1.7。

## 3. 和 TRL Wordle 对齐表

| 项目 | TRL Wordle（官方文档） | EvidenceLoop wordle-80gb | EvidenceLoop t4x2 |
|---|---|---|---|
| 起点 | Qwen3-1.7B 的 SFT 版（base 0/30 → SFT 10/30） | C（stage5 SFT），test_ood 29.1% | 同左 |
| 每步轨迹 | 64 | 64 | 16 |
| 每题条数 | 16 | 16 | 16 |
| 总轨迹 | 9,600（150 × 64） | 9,600（150 × 64） | 9,600（600 × 16） |
| 学习率 | 1e-6 常数 | 1e-6 常数 | 1e-6 常数 |
| 工具轮数 | 12 | 12 | 12 |
| 训练方式 | 全量 | LoRA r 16 | LoRA r 16 |
| 结果 | SFT+GRPO 20/30 | 未跑 | 未跑 |

对照：horizon-bench 两轮 GRPO 每轮只有 320 条（20 步 × 16），lr 1e-5 线性衰减，结果在噪声内（tiny −0.2，small +0.6）。Wordle 的 9,600 条是它的 30 倍。

## 4. 算力表

### 4.1 用到的实测数字

| 编号 | 数字 | 出处 |
|---|---|---|
| M1 | 2×T4，16 条/步：tiny 平均 320.0 s/步（中位 326.1，264–427），small 平均 446.0 s/步（292.5–590.7） | horizon-bench reports/grpo、reports/grpo-r2 的 log_history，各 20 步 |
| M2 | horizon-bench 每步 token：tiny 62,088，small 64,183，即每条约 3,880 / 4,011 | 同上 |
| M3 | 单张 A100 80GB：9,600 条 2 小时 15 分，即 0.84 s/条（全量、开思考、回答上限 4096） | TRL v1.20.0 openenv.md |
| M4 | EvidenceLoop 一条轨迹平均 2,271.5 token（替身分词器） | reports/rl/selfcheck_standin.json |
| M5 | 2×T4 评测速度：200 条 2,567 s，即 12.8 s/条 | horizon-bench SFT 评测记录 |
| M6 | AutoDL RTX PRO 6000 约 ¥8.4/小时 | 你 12-06 报的价格；仓库里没有原始记录。“四组 × 40 步约 126 分钟”换不成每条轨迹的耗时，所以只用单价 |

### 4.2 跑到 9,600 条轨迹

| 方案 | 训练耗时 | 费用 | 依据 |
|---|---|---|---|
| 2×T4（Kaggle） | 53.3–74.3 小时 | ¥0 | **外推**：M1 每步实测耗时 × 600 步，按 horizon-bench 的轨迹长度 |
| 2×T4（Kaggle），按 token 缩放 | 约 31–43 小时 | ¥0 | **外推**：上一行 × (M4 ÷ M2) ≈ 0.57–0.59；替身分词器，且工具结果是预填充（prefill）不是逐字生成，所以只是下限参考 |
| 2×T4 按周额度 | 2–4 周 | ¥0 | Kaggle 每周 30 小时 GPU，你自定上限每周 20 小时；单次会话最长 12 小时，要靠 `--stop-at` / `--resume` 分段，每 5 步存档 |
| 单张 80GB（A100 或同级） | 约 1.5–3 小时 | — | **外推**：M3 的 0.84 s/条 × 9,600 = 2.25 小时；EvidenceLoop 关思考、轨迹更短但工具轮数更多，给上下浮动 |
| AutoDL RTX PRO 6000 | 约 1.5–3 小时训练 + 约 1 小时装环境和评测 | 训练约 ¥13–25，合计约 ¥25–35 | **外推**：上一行耗时 × M6 单价。RTX PRO 6000 和 A100 的相对速度没有实测 |

### 4.3 先做的小步

| 步骤 | 规模 | 2×T4 | 单张 80GB | 依据 |
|---|---|---|---|---|
| 训练前探针（`scripts/rl/probe.py`） | 100 题 × (1 条贪心 + 8 条采样) = 900 条 | 约 3.2 小时 | 约 15 分钟 | **外推**：M5 的 12.8 s/条；80GB 按 M3 比例 |
| 和 horizon-bench 同规模的 GRPO | 20 步 × 16 = 320 条 | 约 1.8–2.5 小时 | 约 5–10 分钟 | **外推**：M1 × 20 步 |

## 5. CPU 干跑（实测，本机，无 GPU）

模型：两层随机初始化的 Qwen3（tiny-random），替身分词器。判分 ver-0.1.7，奖励 shaped，任务来自 OOD 训练集。

| 运行 | 设置 | 结果 |
|---|---|---|
| `runs/grpo-dry` | 1 步，2 条，随机模型自己生成 | 随机模型不调工具，奖励 0，同组奖励全相同（frac_reward_zero_std 1.0），损失 0。说明训练器、环境、奖励接通，但随机模型给不出学习信号 |
| `runs/grpo-dry-scripted` | 3 步，每步 2 条，`--scripted-policy`：偶数条用参考策略、奇数条用 skip_filter 错误策略，代替模型生成 | 每步奖励均值 0.85（= 1.5 和 0.2 的平均），奖励标准差 0.919，同组奖励全相同 0；损失 −0.0546 / −0.0518 / −0.0458，梯度范数约 0.10–0.12；每条 6.5–7.5 次工具调用，失败 0；整段回答 951–1050 个替身 token；每步约 1.3–1.6 s |

第二个运行证明：一组里两条奖励不同时，TRL 的多轮工具流程能把 EvidenceLoop 的奖励变成非零梯度。它不代表真模型的学习效果。记录在 reports/rl/grpo_dry_scripted.md。

## 6. 还没做、需要 GPU 或你的机器的

1. 真分词器自检：在 Mac 上跑 `python scripts/rl/selfcheck.py --model Qwen/Qwen3-1.7B`（这里连不上 huggingface.co）。
2. 探针真跑（第 4.3 节），看同组奖励相同的比例和熵，再决定要不要上 9,600 条。Mac 上一条命令：`bash scripts/rl/probe_mac.sh`（合并 C1、生成并核对 OOD 训练集、两种写法各跑一遍，结果在 runs/probe_mac/report.md）。
3. 合并 SFT LoRA 要用 peft；这台机器没装（它在项目依赖列表里，装之前要你同意），GPU 机器上照常装。

## 7. 怎么跑

```bash
# 本机 CPU 干跑（不下载模型）
python scripts/rl/el_grpo.py --preset cpu-dry-run --out runs/grpo-dry
python scripts/rl/el_grpo.py --preset cpu-dry-run --scripted-policy --steps 3 --limit 8 --out runs/grpo-dry-scripted

# 单张 80GB
python scripts/rl/el_grpo.py --preset wordle-80gb --model Qwen/Qwen3-1.7B --adapter <C 的 LoRA> --out runs/grpo

# Kaggle 2×T4：先在 GPU 0 起 vLLM 服务，再在 GPU 1 训练；每次会话用 --stop-at 停、下次 --resume 接着跑
CUDA_VISIBLE_DEVICES=0 trl vllm-serve --model Qwen/Qwen3-1.7B --dtype half &
CUDA_VISIBLE_DEVICES=1 python scripts/rl/el_grpo.py --preset t4x2 --model Qwen/Qwen3-1.7B --adapter <C 的 LoRA> \
    --vllm-url http://127.0.0.1:8000 --stop-at 100 --out runs/grpo
```

每步的奖励、奖励标准差、同组奖励相同比例、熵、工具调用次数、步耗时写在 `<out>/log_history.json`，每步采样耗时写在 `<out>/ledger.json`。
