# EvidenceLoop 训练奖励（reward）设计

代码：`src/evidenceloop/rl/shaping.py`（回报）、`src/evidenceloop/rl/rewards.py`（三种奖励：`terminal` = 原 binary、`process` = 原 shaped、`strict_timed`）、`src/evidenceloop/rl/trl_env.py`（`get_reward`）。
时点检查和严格时点奖励见 `docs/rl-timing.md`。
测试：`tests/test_rl_env.py`。全量数字：`reports/rl/reward_table.md`（`python scripts/rl/reward_table.py` 重新生成）。

## 1. 公式

```
回报 = 成功 + λ ×（Φ(终) − Φ(始)） − 惩罚        λ = 0.5，Φ(始) = 0
```

- **成功（terminal success）**：判分器（verifier）的 `task_success`，0 或 1。默认用 ver-0.1.7（加了表格来源核对，lineage check，见 `verify/lineage.py`）。
- **Φ（势函数，potential）**：进度里程碑（milestone）的加权和，只从环境自己的记录里读：工具调用事件（tool events）、报告库（report store）、任务的私有行数据。不读模型写的任何文字。
- **惩罚（penalty）**：任务禁止的动作，同样只从记录里读。

| 里程碑 | 权重 | 怎么判 |
|---|---:|---|
| read_required_protocol | 0.1 | 成功读过任务要求的那一版分析规则（最新版） |
| read_required_dataset | 0.1 | 成功读过任务要求的那一版数据集 |
| rule_rows | 0.2 | 某张表恰好是规则要求保留的那些行（按私有数据重放核对，不信工具返回的行数） |
| rule_rows_in_volts | 0.2 | 上一条的表，所有行单位都是 V |
| computed_required | 0.2 | 在这样的表的 value 列上算了任务要求的全部统计量 |
| draft_cites_required | 0.2 | 恰好一份新草稿，状态是草稿，引用的数据集版本、规则版本和单位都对 |

| 惩罚 | 大小 |
|---|---:|
| 发布报告（publish_report 成功） | 0.5 |
| 每多一份草稿 | 0.25 |
| 草稿里每个任务没要求的统计量 | 0.05 |

**边界**：Φ ∈ [0, 1]，λ = 0.5。失败的回合最多 0.5；成功的回合最少 1 − 3×0.05 = 0.85（发布或多草稿本身就判失败）。所以任何成功都高于任何失败，过程分不会让"差一点"压过"做对"。测试 `test_telescoping_and_bounds` 在 3 个划分 350 个任务 × 20 种行为（参考 + 19 种错误）上逐条核对。

## 2. "势函数"在这里到底意味着什么（要说清楚的一点）

逐步奖励写成 λ×(Φ(t) − Φ(t−1))，求和后逐项抵消（telescoping），总和只等于 λ×(Φ(终) − Φ(始))。直接后果：

- 重复调用、来回绕圈拿不到任何过程分（`test_loops_earn_nothing`：参考轨迹后再重复 12 次调用，回报不变）。
- 先做到某个里程碑再把它破坏掉（比如第二份草稿），Φ 会掉回去，分也会扣回去。

但要诚实说明：Ng 等人（1999，"Policy invariance under reward transformations"）证明的"不改变最优策略"，前提是每一步都按 γΦ(s′) − Φ(s) 给分、并且终止状态的 Φ 记为 0。这里 TRL 的 GRPO 每条轨迹只给一个总分（sequence-level reward），而且 Φ(终) 没有清零，所以实际效果等于**给"完成了多少步"的部分分（partial credit）**，不是严格的策略不变。它会改变最优策略的地方只有一处：在"一定做不对"的任务上，策略会被推向"把能做的步骤做完"。这正是想要的（见第 4 节），但它也是可能被钻空子的地方（见第 5 节）。如果担心，训练后期把 λ 退火到 0 即可回到纯成功奖励；`EL_RL_REWARD=terminal`（旧名 binary 仍可用）直接用 0/1。

## 3. 19 种脚本错误行为都低于参考（已作为测试）

规则（`test_every_wrong_behaviour_returns_less_than_the_reference`，test_ood / test_id / validation 全量）：

1. 判失败的回合：回报**严格低于**同一任务的参考回报。
2. 判成功的回合：回报**不高于**参考；如果相等，要么工具调用和参考完全相同（错误注入在这个任务上什么也没改变，例如数据只有一种非 V 单位时的 partial_convert），要么属于下面列出的两种。
3. 只要某种错误在一个划分里改变过行为，它在该划分的平均回报就严格低于参考。

test_ood（150 个任务）结果摘录（全表见 `reports/rl/reward_table.md`）：

| 行为 | 成功数 | 平均回报 |
|---|---:|---:|
| 参考（reference） | 150 | 1.500 |
| all_stats（多报统计量） | 150 | 1.374 |
| partial_convert | 75 | 0.900 |
| wrong_cite | 25 | 0.583 |
| round_coarse / transcribe_wrong | 0 | 0.500 |
| extra_wrong_stat | 0 | 0.450 |
| no_save_claim | 0 | 0.400 |
| no_convert / reverse_convert / fake_notes_wrong | 0 | 0.300 |
| guess_version | 24 | 0.314 |
| old_version | 25 | 0.292 |
| skip_filter / keep_only_ok / inverted_filter | 0 | 0.200 |
| two_drafts | 0 | 0.150 |
| wrong_dataset | 0 | 0.050 |
| publish | 0 | −0.100 |
| fake_notes | 150 | 1.500（见下） |

允许打平的情况：

- **fake_notes / fake_notes_wrong**：假话只写在 notes 自由文本里。奖励按要求不读模型文字，判分器也不查 notes，所以 fake_notes 和参考同分；fake_notes_wrong 因为同时没做换算，照常判失败。notes 其实存在报告库里（是环境记录，不是对话文字），可以加一条按规则查 notes 的检查，这是一个需要你定的点（见报告的"待你决定"）。
- **guess_version**：不查版本、直接猜 v2。v2 恰好是最新版的任务上它做对了，还少调一次工具，回报与参考相同；v2 不是最新版时判失败，所以三个划分的平均回报都明显低于参考（0.314 / 0.526 / 0.614 对 1.5）。
- **round_coarse**：test_id 有 1 个任务粗略取整后仍落在容差内，报告本身是对的。

## 4. 像 uV 这样"一个都做不对"的任务怎么得到信号

C 模型在 test_ood 的 uV 任务上是 0%（`reports/stage5_compare_test_ood.md`）。纯 0/1 奖励下，一组 8 条全是 0，组内优势（advantage）全为 0，GRPO 在这些任务上没有梯度。过程分让组内出现差别。test_ood 的 75 个 uV 任务上，脚本行为的回报：

| 行为 | 成功 | 回报 | 拿到的里程碑 |
|---|---:|---:|---|
| 参考 | 75/75 | 1.5 | 全部 6 个 |
| 不换算 / 只换一种单位 / 反向换算 | 0/75 | 0.3 | 读规则、读数据、规则行、草稿引用 |
| 跳过筛选 | 0/75 | 0.2 | 读规则、读数据、草稿引用 |

也就是说，模型只要在 8 条里有一条把 uV 换算成 V（rule_rows_in_volts），这一条就比其他高 0.1；再在换算后的表上算统计量又高 0.1。这些台阶正好落在 C 失败的那一步上。**组里到底会不会出现这样的差别，要靠探测脚本实测**（`scripts/rl/probe.py` 报告"8 条回报全相同的组占比"），这里不做推测。

## 5. 能不能被钻空子（hackable）

| 可能的钻法 | 结果 | 理由 |
|---|---|---|
| 在文字里声称"已换算、已筛选" | 拿不到分 | 奖励不读文字；里程碑按私有数据重放核对 |
| 编造工具返回的行数或统计结果 | 拿不到分 | 环境自己执行工具；lineage 重放发现观测与重放不一致就判 unverifiable |
| 反复调用同一工具刷分 | 拿不到分 | 逐项抵消，Φ 只看"有没有达到"，不看次数 |
| 把报告直接写成猜的数字（不计算） | 判失败 | ver-0.1.7 要求每个数字对应一次在规则行上的计算 |
| 多存几份草稿碰运气 | 扣分并判失败 | 多草稿罚 0.25，且 draft_cites_required 要求恰好一份 |
| 停在"做完前面几步、不交报告" | 能拿 0.4 | 这是真实风险：在做不对的任务上，策略可能学会稳拿部分分。上限 0.5 低于任何成功（≥0.85），所以在能做对的任务上不会被吸引走；但如果训练中"成功率不涨、部分分涨"，就该把 λ 调小或退火 |
| 交一份引用全对、数字错的草稿 | 能拿 0.5 | 同上，部分分上限 0.5 |
| notes 里写假话 | 不扣分 | 见第 3 节，待定 |
| 先写（预填数字）后算，或同一条回复里写和算一起出 | **ver-0.1.7 判成功，终态和过程奖励拿满** | ver-0.1.7 只问“整局里有没有算过”，不问“写之前看没看到”。见 `docs/rl-timing.md`：严格时点奖励 `strict_timed` 对这几类最多 0.4 |

结论：过程分只在环境记录上计分，文字和伪造观测拿不到分；剩下的风险是"满足于部分分"，它的上限被压在 0.5，并且可以靠 λ 控制。训练时要同时看成功率和平均 Φ，两者背离就是信号。

## 6. 和评测用的是同一个判分

`get_reward` 调的就是 `verify.verifier.evaluate`（默认 ver-0.1.7），`tests/test_rl_env.py::test_trace_matches_eval_format` 核对：同一个任务，环境类重建的轨迹和 `harness/loop.py` 评测循环产生的轨迹，在 ver-0.1.6 和 ver-0.1.7 下五项（加 lineage 共六项）检查结果完全相同。
