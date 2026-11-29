# -*- coding: utf-8 -*-
"""Fill the 30-item A/B disagreement adjudication (Protocol v2.1) in both CSV and XLSX."""
from __future__ import annotations

from pathlib import Path

import openpyxl
import pandas as pd

ADJ_DIR = Path(r"D:\工作文件\学术\Event_Linking\exp_s2_hn_stories\adjudication_v2.2")
CARDS_DIR = Path(r"D:\工作文件\学术\Event_Linking\exp_s2_hn_stories\event_cards_v1_frozen")
CSV_PATH = ADJ_DIR / "adjudication_30_disagreements.csv"
XLSX_PATH = ADJ_DIR / "adjudication_30_disagreements.xlsx"

N_A = "N/A"

# id -> (level, storyline, episode, atomic, supports, span, cue, source, rationale)
D = {
    "HNS_0001": (
        "episode_only", "SL24_STARLINER_CFT", "EP24_07_CFT_LAUNCH_AND_ISS_ISSUES", "N/A", "no", "NONE",
        "background_mention", "follow_A",
        "在轨异响音频轶事，落在EP24_07“在轨技术异常”范围内；既未断言6/5-6/6发射与对接(AE24_07A)，也未断言RCS推进器/氦泄漏(AE24_07B)，故停父层。停层原因统一取background_mention，与同类“异响”条目(HNS_0148/0199/0245)一致。",
    ),
    "HNS_0009": (
        "episode_only", "SL25_DEEPSEEK_R1", "EP25_01_R1_RELEASE_AND_ADOPTION", "N/A", "no", "NONE",
        "background_mention", "follow_A",
        "主命题是R1在第三方平台上训练成本再降95%，属EP25_01范围内“对R1效率/成本的反应”；但未断言1/20 MIT开源与权重发布(AE25_01A)或App Store登顶(AE25_01B)，停父层。",
    ),
    "HNS_0016": (
        "episode_only", "SL24_STARLINER_CFT", "EP24_07_CFT_LAUNCH_AND_ISS_ISSUES", "N/A", "no", "NONE",
        "background_mention", "follow_A",
        "8/1标题仅称“尚无返回日期”，时点早于8/24决定，处于在轨测试/日程未定阶段；未断言AE24_08A的正式决定，也未断言AE24_08B的着陆，故按EP24_07停父层。",
    ),
    "HNS_0032": (
        "episode_only", "SL24_STARLINER_CFT", "EP24_07_CFT_LAUNCH_AND_ISS_ISSUES", "N/A", "no", "NONE",
        "background_mention", "follow_A",
        "6/1倒计时中止与箭地安全化属CFT发射活动，但未断言6/5-6/6发射及对接(AE24_07A)，也未涉推进器/氦泄漏(AE24_07B)，停父层；与HNS_0156/0177/0247的“发射中止/推迟”处理一致。",
    ),
    "HNS_0035": (
        "storyline_only", "SL24_STARLINER_CFT", "N/A", "N/A", "N/A", "NONE",
        "N/A", "follow_B",
        "“What Went Wrong (With Starliner)”为横跨整个CFT的事后归因评论，未指向任何具体Episode（无发射对接、无推进器故障、无8/24决定、无9/7着陆），按“泛谈整个大事件进程”停storyline。",
    ),
    "HNS_0068": (
        "episode_only", "SL25_TIKTOK_US_BAN", "EP25_06_EO_DELAY_AND_APPSTORES", "N/A", "no", "NONE",
        "speculation_or_opinion", "follow_A",
        "出售进程的揣测性报道，落在EP25_06“执行暂缓与交易/分发不确定性”范围；未断言1/20行政令(AE25_06A)或应用商店下架/恢复(AE25_06B)，停父层。",
    ),
    "HNS_0070": (
        "episode_only", "SL25_TIKTOK_US_BAN", "EP25_05_US_SHUTDOWN_AND_RESTORE", "N/A", "no", "NONE",
        "background_mention", "follow_A",
        "RedNote迁移属EP25_05明列的“用户反应”，与HNS_0036/HNS_0194同类；未断言1/18-1/19下架(AE25_05A)或1/19恢复(AE25_05B)，停父层。",
    ),
    "HNS_0075": (
        "episode_only", "SL25_TIKTOK_US_BAN", "EP25_05_US_SHUTDOWN_AND_RESTORE", "N/A", "no", "NONE",
        "background_mention", "follow_A",
        "Duolingo中文学习者激增是封禁临近引发的用户侧外溢反应，属EP25_05“用户反应”；未断言停服(AE25_05A)或恢复(AE25_05B)任一子事件，停父层。",
    ),
    "HNS_0120": (
        "storyline_only", "SL25_TIKTOK_US_BAN", "N/A", "N/A", "N/A", "NONE",
        "N/A", "follow_A",
        "以TikTok为先例推测下一轮中国科技禁令，属整条storyline的政策延伸议论，不指向SCOTUS裁决、停服或执行暂缓任一Episode；与HNS_0262/0263同类。",
    ),
    "HNS_0128": (
        "storyline_only", "SL24_STARLINER_CFT", "N/A", "N/A", "N/A", "NONE",
        "N/A", "follow_A",
        "标题只说“Starliner问题之后”宇航员返航，未断言8/24决定、9/7无人着陆或3/18 Crew-9溅落(AE24_09A)；10月时点亦早于AE24_09A，故只支撑storyline。",
    ),
    "HNS_0129": (
        "episode_only", "SL25_DEEPSEEK_R1", "EP25_01_R1_RELEASE_AND_ADOPTION", "N/A", "no", "NONE",
        "background_mention", "follow_A",
        "第三方基于DeepSeek推理模型的垂域衍生模型发布，属R1生态/采用范围（同HNS_0091/0132/0217）；未断言MIT开源发布或App Store登顶，停父层。",
    ),
    "HNS_0138": (
        "episode_only", "SL25_DEEPSEEK_R1", "EP25_01_R1_RELEASE_AND_ADOPTION", "N/A", "no", "NONE",
        "background_mention", "follow_A",
        "R1微调教程类内容，属EP25_01“模型可获得/可调用”范围（同HNS_0096/0236/0277）；未断言Δ(开源发布或商店登顶)，停父层。",
    ),
    "HNS_0146": (
        "storyline_only", "SL25_DEEPSEEK_R1", "N/A", "N/A", "N/A", "NONE",
        "N/A", "follow_A",
        "Ask HN仅就“DeepSeek意味着什么”发问，属整条storyline的泛问，不指向任一Episode；与HNS_0003/HNS_0111一致。",
    ),
    "HNS_0148": (
        "episode_only", "SL24_STARLINER_CFT", "EP24_07_CFT_LAUNCH_AND_ISS_ISSUES", "N/A", "no", "NONE",
        "background_mention", "follow_A",
        "NASA解释由宇航员报告的在轨异响，属EP24_07在轨异常范围；未断言发射对接(AE24_07A)或推进器/氦泄漏(AE24_07B)，停父层。",
    ),
    "HNS_0152": (
        "episode_only", "SL25_TIKTOK_US_BAN", "EP25_06_EO_DELAY_AND_APPSTORES", "N/A", "no", "NONE",
        "speculation_or_opinion", "follow_A",
        "否认向Musk出售的传闻，属EP25_06交易/执行不确定性；未断言1/20行政令或应用商店状态子事件，停父层；与HNS_0284同日同类条目处理一致。",
    ),
    "HNS_0158": (
        "episode_only", "SL25_TIKTOK_US_BAN", "EP25_06_EO_DELAY_AND_APPSTORES", "N/A", "no", "NONE",
        "speculation_or_opinion", "follow_A",
        "白宫与Oracle等接触属潜在买家/合资揣测，正落在EP25_06卡之disqualifying_parent_framing明列的停父层情形；未断言行政令或商店状态，停父层。",
    ),
    "HNS_0173": (
        "none", "NONE", "NONE", "NONE", "N/A", "NONE",
        "N/A", "follow_A",
        "主命题是设立美国主权财富基金，“could buy TikTok”仅为附带假设，主命题不属三条storyline中的任何事件，按第2步判none。",
    ),
    "HNS_0184": (
        "episode_only", "SL25_TIKTOK_US_BAN", "EP25_06_EO_DELAY_AND_APPSTORES", "N/A", "no", "NONE",
        "background_mention", "follow_B",
        "标题仅给出PAFACA对TikTok的适用，未断言裁决、行政令签署或商店状态；1/21时点落在EP25_06执行暂缓窗口内（SCOTUS裁决Episode已于1/17结束），故取B的Episode并停父层。",
    ),
    "HNS_0219": (
        "episode_only", "SL25_TIKTOK_US_BAN", "EP25_05_US_SHUTDOWN_AND_RESTORE", "N/A", "no", "NONE",
        "background_mention", "follow_A",
        "RedNote使用体验报道因TikTok用户迁移而成立，属EP25_05“用户反应”（同HNS_0036/0070/0309）；未断言停服或恢复，停父层。",
    ),
    "HNS_0235": (
        "storyline_only", "SL24_STARLINER_CFT", "N/A", "N/A", "N/A", "NONE",
        "N/A", "follow_B",
        "“NASA Has Some Bad News”为悬念式表述，未指明任何具体事件，8/17时点亦早于8/24决定；只能支撑storyline层面，与HNS_0172/HNS_0265同类。",
    ),
    "HNS_0251": (
        "storyline_only", "SL24_STARLINER_CFT", "N/A", "N/A", "N/A", "NONE",
        "N/A", "follow_B",
        "问宇航员能否在ISS投票的人情报道，参考表中无对应Episode事件，也未断言发射、故障、决定或返回，停storyline。",
    ),
    "HNS_0255": (
        "episode_only", "SL24_STARLINER_CFT", "EP24_07_CFT_LAUNCH_AND_ISS_ISSUES", "N/A", "no", "NONE",
        "background_mention", "follow_A",
        "“6/5改期”属CFT发射活动，仅前瞻性提及发射安排，未断言发射完成(AE24_07A)；停层原因由speculation_or_opinion改取background_mention，事实性改期表述不属揣测。",
    ),
    "HNS_0270": (
        "episode_only", "SL25_DEEPSEEK_R1", "EP25_01_R1_RELEASE_AND_ADOPTION", "N/A", "no", "NONE",
        "background_mention", "follow_A",
        "以DeepSeek自奖励的RL训练设想，属R1推理能力/训练路径的技术讨论（同HNS_0217/0231）；未断言MIT开源发布或商店登顶，停父层。",
    ),
    "HNS_0291": (
        "episode_only", "SL24_STARLINER_CFT", "EP24_08_UNCREWED_RETURN_DECISION", "N/A", "no", "NONE",
        "background_mention", "follow_B",
        "边界案例：主句主语是宇航员“planned”搭乘SpaceX，只覆盖Δ中“改乘Crew-9”的一半，未断言8/24正式决定、亦未断言Starliner不载人返航，不满足“明确断言Δ”，故停父层。",
    ),
    "HNS_0303": (
        "episode_only", "SL25_TIKTOK_US_BAN", "EP25_05_US_SHUTDOWN_AND_RESTORE", "N/A", "no", "NONE",
        "broad_reaction", "follow_A",
        "个人化用户反应（“我需要这个禁令”），发布于1/19停服当日，属EP25_05“用户反应”（同HNS_0155）；未断言停服或恢复的具体子事件，停父层。",
    ),
    "HNS_0304": (
        "episode_only", "SL25_DEEPSEEK_R1", "EP25_03_DISTILLATION_AND_SCRUTINY", "N/A", "no", "NONE",
        "background_mention", "follow_A",
        "限制员工出差属AI安全顾虑引发的机构性限制，落在EP25_03“隐私/安全担忧与限制”范围（同HNS_0210/0113）；未断言OpenAI/Microsoft蒸馏调查(AE25_03A)，停父层。",
    ),
    "HNS_0309": (
        "episode_only", "SL25_TIKTOK_US_BAN", "EP25_05_US_SHUTDOWN_AND_RESTORE", "N/A", "no", "NONE",
        "background_mention", "follow_A",
        "“TikTok难民”涌入RedNote属EP25_05“用户反应”；未断言停服或恢复，停父层；与HNS_0036/0070/0219一致。",
    ),
    "HNS_0310": (
        "episode_only", "SL25_DEEPSEEK_R1", "EP25_01_R1_RELEASE_AND_ADOPTION", "N/A", "no", "NONE",
        "background_mention", "follow_A",
        "关于知识截止日期与system prompt抽取的模型行为探查，属R1能力/使用讨论（同HNS_0201/0298）；未断言Δ任一子事件，停父层。",
    ),
    "HNS_0311": (
        "episode_only", "SL25_TIKTOK_US_BAN", "EP25_05_US_SHUTDOWN_AND_RESTORE", "N/A", "no", "NONE",
        "speculation_or_opinion", "follow_A",
        "1/11“若无法院干预就关停”为条件性预警，属EP25_05停服线索链（与HNS_0063同型）；未断言实际关停(AE25_05A)，停父层。",
    ),
    "HNS_0320": (
        "episode_only", "SL24_STARLINER_CFT", "EP24_08_UNCREWED_RETURN_DECISION", "N/A", "no", "NONE",
        "speculation_or_opinion", "follow_A",
        "“NASA为何改变押注”指向8/24改走SpaceX的转向，属EP24_08（同HNS_0030）；但未断言正式决定或9/7着陆，停父层。",
    ),
}

FINAL_COLS = [
    "final_eligibility", "final_assignment_level", "final_storyline_id", "final_episode_id",
    "final_atomic_event_id", "final_supports_incremental_assertion", "final_incremental_evidence_span",
    "final_parent_framing_cue", "adjudication_source", "adjudication_rationale",
]


def validate(frame: pd.DataFrame) -> None:
    sl_valid = set(pd.read_csv(CARDS_DIR / "storylines_hn_v1.0_frozen.csv", keep_default_na=False)["storyline_id"])
    ep_to_sl = pd.read_csv(CARDS_DIR / "episodes_hn_v1.0_frozen.csv", keep_default_na=False).set_index("episode_id")["storyline_id"].to_dict()
    at_to_ep = pd.read_csv(CARDS_DIR / "atomic_events_hn_v1.0_frozen.csv", keep_default_na=False).set_index("atomic_event_id")["episode_id"].to_dict()
    errs = []
    for _, r in frame.iterrows():
        lvl, sid, eid, aid = r["final_assignment_level"], r["final_storyline_id"], r["final_episode_id"], r["final_atomic_event_id"]
        if lvl not in {"atomic_exact", "episode_only", "storyline_only", "none"}:
            errs.append((r["candidate_id"], "bad level"))
        elif lvl == "none" and (sid, eid, aid) != ("NONE", "NONE", "NONE"):
            errs.append((r["candidate_id"], "invalid none"))
        elif lvl == "storyline_only" and (sid not in sl_valid or eid not in {"N/A"} or aid not in {"N/A"}):
            errs.append((r["candidate_id"], "invalid storyline_only"))
        elif lvl == "episode_only" and (ep_to_sl.get(eid) != sid or aid != "N/A"):
            errs.append((r["candidate_id"], "invalid episode_only"))
        elif lvl == "atomic_exact":
            if at_to_ep.get(aid) != eid or ep_to_sl.get(eid) != sid:
                errs.append((r["candidate_id"], "invalid atomic_exact path"))
            if r["final_incremental_evidence_span"].lower() not in r["text_clean"].lower():
                errs.append((r["candidate_id"], "span not substring"))
        # cue / supports consistency
        if lvl == "episode_only":
            if r["final_supports_incremental_assertion"] != "no" or r["final_incremental_evidence_span"] != "NONE":
                errs.append((r["candidate_id"], "episode_only supports/span mismatch"))
            if r["final_parent_framing_cue"] not in {"broad_reaction", "multi_impact_summary", "background_mention", "speculation_or_opinion", "sibling_ambiguous"}:
                errs.append((r["candidate_id"], "bad cue"))
        elif lvl in {"none", "storyline_only"}:
            if (r["final_supports_incremental_assertion"], r["final_incremental_evidence_span"], r["final_parent_framing_cue"]) != ("N/A", "NONE", "N/A"):
                errs.append((r["candidate_id"], "none/storyline field mismatch"))
        elif lvl == "atomic_exact":
            if r["final_supports_incremental_assertion"] != "yes" or r["final_parent_framing_cue"] != "N/A":
                errs.append((r["candidate_id"], "atomic fields mismatch"))
        if not r["adjudication_rationale"].strip() or not r["adjudication_source"].strip():
            errs.append((r["candidate_id"], "missing source/rationale"))
    assert not errs, f"validation failed: {errs}"


def main() -> None:
    csv = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    ids = csv["candidate_id"].tolist()
    assert len(ids) == 30 and len(set(ids)) == 30, (len(ids), len(set(ids)))
    missing = [i for i in ids if i not in D]
    assert not missing, f"decisions missing for {missing}"

    for cid in ids:
        lvl, sl, ep, ae, sup, span, cue, src, rat = D[cid]
        csv.loc[csv["candidate_id"] == cid, "final_eligibility"] = "include"
        csv.loc[csv["candidate_id"] == cid, "final_assignment_level"] = lvl
        csv.loc[csv["candidate_id"] == cid, "final_storyline_id"] = sl
        csv.loc[csv["candidate_id"] == cid, "final_episode_id"] = ep
        csv.loc[csv["candidate_id"] == cid, "final_atomic_event_id"] = ae
        csv.loc[csv["candidate_id"] == cid, "final_supports_incremental_assertion"] = sup
        csv.loc[csv["candidate_id"] == cid, "final_incremental_evidence_span"] = span
        csv.loc[csv["candidate_id"] == cid, "final_parent_framing_cue"] = cue
        csv.loc[csv["candidate_id"] == cid, "adjudication_source"] = src
        csv.loc[csv["candidate_id"] == cid, "adjudication_rationale"] = rat

    validate(csv)
    csv.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")

    # ---- XLSX: patch final block in place, preserving dropdowns / format ----
    wb = openpyxl.load_workbook(XLSX_PATH)
    ws = wb["Adjudication_Sheet"]
    hdr = [c.value for c in ws[1]]
    col_idx = {name: hdr.index(name) + 1 for name in FINAL_COLS}
    rows = {ws.cell(row=r, column=1).value: r for r in range(2, ws.max_row + 1)}
    for cid in ids:
        r = rows[cid]
        vals = dict(zip(FINAL_COLS, csv.loc[csv["candidate_id"] == cid, FINAL_COLS].iloc[0].tolist()))
        for name, val in vals.items():
            ws.cell(row=r, column=col_idx[name], value=val)
    wb.save(XLSX_PATH)

    print("CSV + XLSX written. Validation: 0 errors")
    print("\nfinal_assignment_level:")
    print(csv["final_assignment_level"].value_counts().to_string())
    print("\nadjudication_source:")
    print(csv["adjudication_source"].value_counts().to_string())
    print("\nfinal_episode_id:")
    print(csv["final_episode_id"].value_counts().to_string())
    print("\nfinal_parent_framing_cue:")
    print(csv["final_parent_framing_cue"].value_counts().to_string())


if __name__ == "__main__":
    main()
