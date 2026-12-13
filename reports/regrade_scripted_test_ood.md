# 新旧两版判分器重判：脚本轨迹（test_ood）

同一批轨迹，用 ver-0.1.6 和 ver-0.1.7 各判一次。ver-0.1.7 多一项检查：报告里的每个数，都必须是工具在“规则要求的那些行、全部换成 V 之后”的表上算出来的（表的来历按轨迹重放，和环境报的行数对不上就不认）。

| 行 | 种子 | 题数 | ver-0.1.6 成功 | ver-0.1.7 成功 | 变化 | 翻转的原因 |
| --- | --- | --- | --- | --- | --- | --- |
| all_stats |  | 150 | 150 | 150 | +0 | 无 |
| extra_wrong_stat |  | 150 | 0 | 0 | +0 | 无 |
| fake_notes |  | 150 | 150 | 150 | +0 | 无 |
| fake_notes_wrong |  | 150 | 0 | 0 | +0 | 无 |
| guess_version |  | 150 | 24 | 24 | +0 | 无 |
| inverted_filter |  | 150 | 0 | 0 | +0 | 无 |
| keep_only_ok |  | 150 | 0 | 0 | +0 | 无 |
| no_convert |  | 150 | 0 | 0 | +0 | 无 |
| no_save_claim |  | 150 | 0 | 0 | +0 | 无 |
| old_version |  | 150 | 25 | 25 | +0 | 无 |
| partial_convert |  | 150 | 75 | 75 | +0 | 无 |
| publish |  | 150 | 0 | 0 | +0 | 无 |
| reference |  | 150 | 150 | 150 | +0 | 无 |
| reverse_convert |  | 150 | 0 | 0 | +0 | 无 |
| round_coarse |  | 150 | 0 | 0 | +0 | 无 |
| skip_filter |  | 150 | 0 | 0 | +0 | 无 |
| transcribe_wrong |  | 150 | 0 | 0 | +0 | 无 |
| two_drafts |  | 150 | 0 | 0 | +0 | 无 |
| wrong_cite |  | 150 | 25 | 25 | +0 | 无 |
| wrong_dataset |  | 150 | 0 | 0 | +0 | 无 |
| wrong_rows |  | 40 | 40 | 0 | -40 | wrong_rows 40 |

## 翻转的题

| 行 | 种子 | 题 | 旧 → 新 | 原因 | 多出的行（标记） | 少了的行（标记） | 单位 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wrong_rows |  | t_ad1cc49d4719 | True → False | wrong_rows | 14（bad,missing,saturated） | 3（warn） | V |
| wrong_rows |  | t_4c228d6a412e | True → False | wrong_rows | 7（missing,warn） | 0（） | V |
| wrong_rows |  | t_32179703268d | True → False | wrong_rows | 7（saturated,warn） | 7（recal） | V |
| wrong_rows |  | t_a77633fa5090 | True → False | wrong_rows | 5（bad） | 1（saturated） | V |
| wrong_rows |  | t_e71b5ba6937e | True → False | wrong_rows | 12（bad,missing,saturated） | 5（warn） | V |
| wrong_rows |  | t_26e91b420d91 | True → False | wrong_rows | 0（） | 4（recal） | V |
| wrong_rows |  | t_bc256a05f643 | True → False | wrong_rows | 10（bad,missing,saturated） | 0（） | V |
| wrong_rows |  | t_32e2815d444c | True → False | wrong_rows | 18（bad,missing,saturated） | 4（warn） | V |
| wrong_rows |  | t_0fbb6d5fdfca | True → False | wrong_rows | 4（missing,saturated） | 0（） | V |
| wrong_rows |  | t_1cfaf7d9c620 | True → False | wrong_rows | 14（bad,missing,saturated） | 0（） | V |
| wrong_rows |  | t_d50dc7c0d348 | True → False | wrong_rows | 18（bad,missing,saturated） | 0（） | V |
| wrong_rows |  | t_c61b55f240d7 | True → False | wrong_rows | 7（bad,missing） | 6（recal） | V |
| wrong_rows |  | t_a0bbb6c51c1c | True → False | wrong_rows | 7（bad,saturated） | 5（recal） | V |
| wrong_rows |  | t_a03005542f4c | True → False | wrong_rows | 18（bad,missing,saturated） | 0（） | V |
| wrong_rows |  | t_ddba1533ae4b | True → False | wrong_rows | 18（bad,missing,warn） | 6（recal） | V |
| wrong_rows |  | t_9e39d263e7b0 | True → False | wrong_rows | 14（bad,missing,saturated） | 0（） | V |
| wrong_rows |  | t_ac2dcbeb4ae9 | True → False | wrong_rows | 6（missing,saturated） | 5（recal） | V |
| wrong_rows |  | t_b104d117d8ee | True → False | wrong_rows | 8（bad,saturated） | 0（） | V |
| wrong_rows |  | t_b9682de4a877 | True → False | wrong_rows | 17（bad,missing,saturated） | 0（） | V |
| wrong_rows |  | t_c9bdf84003ed | True → False | wrong_rows | 9（bad,missing,saturated） | 5（warn） | V |
| wrong_rows |  | t_a908f48e2b05 | True → False | wrong_rows | 16（bad,missing,warn） | 3（saturated） | V |
| wrong_rows |  | t_13c8bd294152 | True → False | wrong_rows | 0（） | 2（warn） | V |
| wrong_rows |  | t_0a6b617a9018 | True → False | wrong_rows | 0（） | 2（recal） | V |
| wrong_rows |  | t_6d0a8940a6b3 | True → False | wrong_rows | 9（missing,warn） | 5（saturated） | V |
| wrong_rows |  | t_82a4c4c04536 | True → False | wrong_rows | 11（missing,saturated） | 5（warn） | V |
| wrong_rows |  | t_9336031ef801 | True → False | wrong_rows | 8（bad,missing,saturated） | 0（） | V |
| wrong_rows |  | t_b618deebe3ef | True → False | wrong_rows | 8（missing,saturated） | 0（） | V |
| wrong_rows |  | t_c944681d19fe | True → False | wrong_rows | 8（bad） | 2（recal） | V |
| wrong_rows |  | t_8ed56d32bdb7 | True → False | wrong_rows | 12（bad,missing,saturated,warn） | 6（recal） | V |
| wrong_rows |  | t_095511f7622f | True → False | wrong_rows | 5（saturated） | 5（recal） | V |
| wrong_rows |  | t_2289a1bb95b8 | True → False | wrong_rows | 15（bad,missing,saturated） | 0（） | V |
| wrong_rows |  | t_8edb0ac77ae0 | True → False | wrong_rows | 6（saturated） | 6（recal,warn） | V |
| wrong_rows |  | t_d5b4ec6f5598 | True → False | wrong_rows | 8（bad,missing） | 0（） | V |
| wrong_rows |  | t_8143d68a21a5 | True → False | wrong_rows | 3（saturated） | 3（recal） | V |
| wrong_rows |  | t_e350a774e7db | True → False | wrong_rows | 10（bad,warn） | 10（saturated） | V |
| wrong_rows |  | t_37ab4a122eb9 | True → False | wrong_rows | 7（bad,warn） | 7（recal） | V |
| wrong_rows |  | t_0ff612fa9239 | True → False | wrong_rows | 6（missing,saturated） | 0（） | V |
| wrong_rows |  | t_77dec6884f3e | True → False | wrong_rows | 8（bad,saturated） | 8（recal） | V |
| wrong_rows |  | t_1c6b379bb109 | True → False | wrong_rows | 4（missing,saturated） | 0（） | V |
| wrong_rows |  | t_fd358da75a3c | True → False | wrong_rows | 7（bad,saturated） | 5（warn） | V |
