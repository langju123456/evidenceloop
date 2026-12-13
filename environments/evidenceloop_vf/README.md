# evidenceloop_vf：用 verifiers 0.5.1 封装的同一套 EvidenceLoop

只在本地用，不发布到 Environments Hub。

## 和原环境是同一套东西

- **同一批任务**：读 `data/tasks/gen-0.2.1/<split>.{public,private}.jsonl`，默认 `test_ood`；系统提示和题面原样用任务自己的。
- **同一套工具**：`evidenceloop_vf/servers/tools.py` 把 8 个工具做成一个 MCP 工具服务器（每次推演一个进程），每次调用都落在 TRL 训练用的那个 `EvidenceLoopEnv` 上；工具名不加前缀，说明文字和 TRL 类逐字相同；`filter_rows.op` 的可选值进了参数结构（schema）。工具出错时把环境自己的错误观察原样返回给模型。
- **同一套判分**：奖励 `success` = `evaluate(轨迹, 私有记录, "ver-0.1.7")["task_success"]`，轨迹由记录下来的调用重放得到；`shaped_return`（docs/rl-reward.md 的分段奖励）和 `success_v016`（旧判分）记成指标（metric）。和 TRL 一样，判分只看工具调用和环境记录，不看模型最后那段文字。
- **同一个调用上限**：12 次工具调用就停（`@vf.stop budget`）。

## 安装（在已有的 Python 3.11+ 虚拟环境里）

```bash
pip install verifiers==0.5.1
pip install -e .                                   # evidenceloop 本体
pip install -e environments/evidenceloop_vf
```

## 不用模型的检查

```bash
# 金标检查（gold）：脚本参考策略走同一个环境类，必须通过 ver-0.1.7
vf-validate evidenceloop_vf --only-gold true --runtime.type subprocess
# 空跑检查（noop）：一次工具都不调，必须拿 0 分
vf-validate evidenceloop_vf --only-noop true --runtime.type subprocess
# 和 TRL 类逐项比：工具名、说明、参数、空跑 0 分、参考策略得分
python environments/evidenceloop_vf/scripts/check_parity.py --split test_ood
```

`--runtime.type subprocess` 必须带：verifiers 默认的运行环境是 Prime 云沙盒，要登录。

## 用评测命令 vf-run 跑脚本策略

`scripts/scripted_openai_server.py` 是一个只监听 127.0.0.1 的 OpenAI 兼容接口，背后是脚本策略（不是模型）。`vf-run` 的工具服务器、对话程序（null harness）和判分都照常运行：

```bash
python environments/evidenceloop_vf/scripts/scripted_openai_server.py --port 8765            # 参考策略
#   --corruption partial_convert  任一种 harness/scripted.py 里的错误行为
#   --corruption wrong_rows       错的排除集合但统计量落在容差内（ver-0.1.7 补的漏洞）
EL_DUMMY_KEY=x vf-run evidenceloop_vf -m scripted \
    --client.base-url http://127.0.0.1:8765/v1 --client.api-key-var EL_DUMMY_KEY \
    --env.agent.runtime.type subprocess --env.agent.harness.id null -n 150 -c 16 -o outputs --run.name ref150
python environments/evidenceloop_vf/scripts/compare_with_el.py outputs/ref150/traces.jsonl
```

null harness 第一次运行会用 uv 装它自己的对话程序依赖（从 PyPI）。

## 已跑出的结果（test_ood 150 题，CPU）

| 策略 | vf-run 成功（ver-0.1.7） | 旧判分 ver-0.1.6 | 平均分段奖励 | 与原环境逐题一致 |
|---|---|---|---|---|
| 参考策略 | 150/150 | 150/150 | 1.5000 | 调用、成功、奖励 150/150 |
| partial_convert | 75/150 | 75/150 | 0.9000 | 150/150 |
| wrong_rows | 110/150 | 150/150 | 1.1533 | 150/150 |

wrong_rows 那一行：40 道题有“错的排除集合但统计量在容差内”，旧判分全放过，ver-0.1.7 全判错，和 `el regrade` 的结果一致。

“调用一致”是在把脚本策略写成字符串的统计值（如 `"1.2986"`）按参数结构转成数字以后比的：MCP 和 TRL 的解析器都会做这一步，奖励不受影响（TRL 那边已对 1400 个回合验证过）。逐字比较是 0/150，原因只有这一处。

## 已知限制

- verifiers 每次工具调用整块替换推演状态，同一轮里并行的多个调用会互相覆盖；这里给每个工具服务器加了锁，按顺序执行。
- 工具服务器每次推演起一个进程；并发 16 时每次推演的准备阶段约 10–12 秒，wrong_rows 那轮 150 题共用时 3 分 8 秒（本机 CPU）。
