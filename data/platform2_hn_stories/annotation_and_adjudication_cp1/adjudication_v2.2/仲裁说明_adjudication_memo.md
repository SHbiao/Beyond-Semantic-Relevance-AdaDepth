# 30 条双标分歧仲裁说明（Protocol v2.1 / Event Cards v1.0 frozen）

- 仲裁对象：`adjudication_30_disagreements.csv` / `.xlsx`（A=主标注员 320 条主线，B=独立双标 160 条，合并后 level 或 path 不一致的 30 条）
- 参考规则：`annotation_packages_v2.2_stories/shared/标注员快速指南_v2.1.md`、`Event_Cards_and_Incremental_Assertions_v1.0.xlsx`（3 张卡表）、`event_cards_v1_frozen/*.csv`
- 判断依据仅限：`text_clean`（标题正文）、`created_at`、冻结事件卡。未补充外部背景。

## 一、裁决所依据的规则优先级

1. **指南四步流程**：`eligibility` → 是否落在 3 条 storyline → `episode_only` / `atomic_exact` 停止深度（逐字对照 `incremental_assertion` Δ(e,a) 与 `disqualifying_parent_framing`）。
2. **事件卡文本**：Δ 要求“明确断言”，只是顺带提及、宏观影响总结、揣测或情绪反应一律停父层；卡片 `disqualifying_parent_framing` 已点名的内容类型（如 EP25_06 的“潜在买家/合资揣测”）即判 `episode_only`。
3. **单标注员内部一致性**：最终 gold = A 的 320 条 + 本次 30 条覆盖。若此处偏离 A 已稳定执行的惯例，会让 290 条未争议条目中出现“同类条目异判”（例如 A 对 4 条 RedNote 迁移、4 条 Starliner 异响、6 条出售/买家揣测均给 `episode_only`）。因此除协议或卡片文本明确否决外，跟随 A 的已成型惯例。
4. **时间戳**：用于排除与卡片窗口/子事件不符的条目（如 2024-08-01 的“尚无返回日期”不能断言 8/24 决定）。

## 二、裁决结果统计

| 项 | 分布 |
| :--- | :--- |
| `final_eligibility` | include 30 |
| `final_assignment_level` | episode_only 23、storyline_only 6、none 1、atomic_exact 0 |
| `adjudication_source` | follow_A 25、follow_B 5 |
| `final_parent_framing_cue` | background_mention 17、speculation_or_opinion 5、broad_reaction 1、N/A 7（none/ storyline_only） |
| 最终 Episode 落点 | EP25_05 6、EP24_07 5、EP25_01 5、EP25_06 4、EP24_08 2、EP25_03 1、N/A 6、NONE 1 |

三类分歧的落点：`level` 分歧 26 条（23 条维持“落在域内但停父层”，3 条降为 storyline，1 条降为 none）；`path:diff_episode` 3 条（HNS_0016→A 的 EP24_07、HNS_0184→B 的 EP25_06、HNS_0311→A 的 EP25_05）；`level:atomic_exact__vs__episode_only` 1 条（HNS_0291→B）。

## 三、改判 B 的 5 条（A 的标签未被采纳）

| candidate | A | 最终 | 理由要点 |
| :--- | :--- | :--- | :--- |
| HNS_0035 | episode_only EP24_07 | **storyline_only** | “What Went Wrong”是横跨整个 CFT 的事后归因，无发射对接、无推进器故障、无 8/24 决定、无 9/7 着陆，属“泛谈整个大事件进程”。 |
| HNS_0184 | episode_only EP25_04 | **episode_only EP25_06** | 标题只给 PAFACA 的适用，未断言裁决；1/21 时点落在执行暂缓窗口，SCOTUS 裁决 Episode 已于 1/17 结束。 |
| HNS_0235 | episode_only EP24_08 | **storyline_only** | “NASA Has Some Bad News”为悬念式表述，未指明任何事件；8/17 亦早于 8/24 决定。 |
| HNS_0251 | episode_only EP24_07 | **storyline_only** | “宇航员能否在 ISS 投票”是人身/程序类人情报道，参考表无对应 Episode 事件。 |
| HNS_0291 | atomic_exact AE24_08A | **episode_only EP24_08** | 主句主语是宇航员“planned”搭乘 SpaceX，只覆盖 Δ 的“改乘 Crew-9”一半；未断言 8/24 的正式决定，也未断言 Starliner 不载人返航，不满足“明确断言 Δ”。 |

## 四、仅调整停层原因的 2 条（level/path 仍跟 A）

- **HNS_0001**：`broad_reaction` → `background_mention`。与 A 对同类“在轨异响”条目（HNS_0148/0199/0245）的 cue 一致；停层原因是子事件未被断言，而非泛泛反应。
- **HNS_0255**：“Starliner launch rescheduled for June 5”的 `speculation_or_opinion` → `background_mention`。改期是事实性日程陈述，不属揣测；停层原因是发射（AE24_07A）仅被前瞻性提及。

## 五、需要留痕的边界案例

1. **HNS_0291（唯一原子层分歧）**：本批对 `atomic_exact` 的判定口径是“Δ 必须被明确断言”（含‘正式决定’与‘不载人返航’两个成分）。A 给出的证据串 `planned to hitch a SpaceX ride home` 属于 Crew-9 改乘计划，且 A 自评 `medium`、备注已承认是“phrased as a plan”。这一条与 A 对 HNS_0283（`NASA picks SpaceX to bring back astronauts`，high）的处理不同源：后者以 NASA 为决定主体，满足 Δ。若后续希望放宽到“计划性表述也算断言”，此条是首个需要回滚的条目。
2. **DeepSeek 生态衍生条目（HNS_0009/0129/0138/0270/0310）**：B 判 `none`、A 判 `episode_only EP25_01`。裁决维持 A，依据是 A 在未争议条目上的稳定惯例（HNS_0096/0236/0277 教程类、HNS_0091/0132/0217 同类模型对比或训练路径、HNS_0201/0298 行为探查均为 EP25_01；而 V3/Janus/DeepGEMM 等“其他产品”才判 none）。这批是 A/B 两套口径分歧最集中的地方，若论文要报告 `none` 的判定边界，应以此区分为例说明。
3. **RedNote 迁移与“出售进程”两类**：分别维持 `episode_only EP25_05`（指南把“用户反应”写进 Episode 范围）与 `episode_only EP25_06`（EP25_06 卡的 `disqualifying_parent_framing` 明列“潜在买家/合资揣测”停父层）。B 对这两类统一给 `storyline_only`。

## 六、一致性校验（0 错误）

按 `finalize_adjudicated_gold.py` 的断言逐条复算通过：

- `episode_id` 必须属于所选 `storyline_id`，`atomic_event_id` 必须属于所选 `episode_id`；
- 字段矩阵：`episode_only` → `supports=no` + `span=NONE` + cue∈{5 类}；`storyline_only`/`none` → `supports=N/A` + `span=NONE` + cue=N/A；`atomic_exact` → `supports=yes` + `span` 为 `text_clean` 子串；
- `final_assignment_level` 30/30 已填，无空值；
- 30 条均带 `adjudication_source` 与 `adjudication_rationale`。

XLSX 侧的 8 组下拉校验、冻结窗格（D2）与列宽在写入后保持不变。

## 七、未做的事

- **未运行** `finalize_adjudicated_gold.py`：该脚本会生成 `gold_v1.0_frozen/` 并触发两轮盲评，属于冻结动作，需你确认后再执行。
- 未改动 A/B 原始标注文件、未改动冻结事件卡。
