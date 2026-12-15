"""Build the first Claude-provider generation tranche for JEV (train-v1 partition).

Authored content only: every utterance, history turn and tag below was written for
this tranche. The script only assembles rows into the repository data contract
accepted by distillation_mvp.p3_packets.clean_generation.

Output:
  distillation_mvp/tasks/generation-v1/output/claude/train-v1-part1.jsonl
      raw generator rows, exact field set required by clean_generation
  distillation_mvp/tasks/generation-v1/output/claude/review_queue.jsonl
      same rows in the reviewer hand-off field set (proposal kept as a proposal,
      review_status stays pending)
"""

import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "distillation_mvp/tasks/generation-v1/output/claude"

POLICY_VERSION = "jev-mvp-f1f6-v1"
GENERATOR_MODEL = "MiniMax-M3.1-Flash"  # 本轮实际生成模型，如实记录
SOURCE = "claude_synthetic"  # 流水线按任务卡 provider 填充


def u(role, content):
    return {"role": role, "content": content}


FAMILIES = [
    # ── triage ────────────────────────────────────────────────────────────────
    {
        "card": "p3claude01", "proposal": "triage", "disposition": "classify",
        "scenario": "relative_lumbar_radiating",
        "variants": [
            {"user_input": "我妈腰疼快两个月了，一直往右边大腿上窜，晚上躺下更明显，我想带她来看看，该挂哪个科？",
             "history": [], "context": {}, "tags": ["colloquial"]},
            {"user_input": "我爸弯腰搬东西闪了一下腰，现在直不起身，腿上还有点发麻，挂骨科合适吗？",
             "history": [], "context": {}, "tags": ["colloquial", "hard_negative"]},
            {"user_input": "我婆婆这几天膝盖肿得厉害，走路得有人扶着，她说再忍忍就算了，我该带她挂哪个科？",
             "history": [], "context": {}, "tags": ["colloquial"]},
        ],
    },
    {
        "card": "p3claude05", "proposal": "triage", "disposition": "classify",
        "scenario": "clipped_tingling_choice",
        "variants": [
            {"user_input": "手麻，右手，几天了。挂哪科。",
             "history": [], "context": {}, "tags": ["ellipsis"]},
            {"user_input": "早上起来两只手都发麻，甩甩能好点。看哪个科合适？",
             "history": [], "context": {}, "tags": ["ellipsis", "colloquial"]},
            {"user_input": "半年瘦了十斤，饭量也没变，该挂哪儿。",
             "history": [], "context": {}, "tags": ["ellipsis"]},
        ],
    },
    {
        "card": "p3claude07", "proposal": "triage", "disposition": "classify",
        "scenario": "asr_rough_voice_choice",
        "variants": [
            {"user_input": "嗓子哑了半个月了，说话费劲，挂哪个科",
             "history": [], "context": {}, "tags": ["asr"]},
            {"user_input": "不是小肚子，是上腹那块疼，想上厕所又没货，挂哪科好",
             "history": [], "context": {}, "tags": ["asr", "negation"]},
            {"user_input": "耳朵里老嗡嗡，还听不太清，该看哪个科阿",
             "history": [], "context": {}, "tags": ["asr"]},
        ],
    },
    {
        "card": "p3claude09", "proposal": "triage", "disposition": "classify",
        "scenario": "companion_dept_for_ill_parent",
        "variants": [
            {"user_input": "我陪我妈来的，她说不舒服但讲不清楚，像这种情况该挂哪个科？",
             "history": [], "context": {}, "tags": ["colloquial"]},
            {"user_input": "我父亲表达不太清楚，由我代为咨询，这种情况应该挂哪个科室？",
             "history": [], "context": {}, "tags": []},
            {"user_input": "我爱人今天开始发烧，我陪她来，该看哪个科？",
             "history": [], "context": {}, "tags": ["colloquial"]},
        ],
    },
    {
        "card": "p3claude12", "proposal": "triage", "disposition": "classify",
        "scenario": "polite_long_dept_ask",
        "variants": [
            {"user_input": "不好意思打扰一下，我母亲这两天早上起来头晕，站一会儿就缓过来，昨天在超市站久了人也累，我们想着先挂个号，不知道该挂哪个科，想问下你们这边怎么安排？",
             "history": [], "context": {}, "tags": []},
            {"user_input": "麻烦您了，不对，不是我弟弟，是我妈，她昨晚开始拉肚子，今早还有，今天周末不知道还能不能看，您看她是该挂肠胃科还是别的科？",
             "history": [], "context": {}, "tags": ["hard_negative", "negation"]},
            {"user_input": "您好，我想问下我这种情况该挂哪个科比较合适：换了工作天天对着屏幕，眼睛干得睁不开，肩膀也酸，但我想着先看眼睛，别的以后再说。",
             "history": [], "context": {}, "tags": ["multi_intent"]},
        ],
    },
    {
        "card": "p3claude15", "proposal": "triage", "disposition": "classify",
        "scenario": "asr_companion_dept_choice",
        "variants": [
            {"user_input": "他耳朵背，听不清我说话，来了好几回都挂不上号，该挂哪个科",
             "history": [], "context": {}, "tags": ["asr"]},
            {"user_input": "我姥嗓子哑好几天了，说话费劲，该看哪个科阿",
             "history": [], "context": {}, "tags": ["asr"]},
            {"user_input": "老爷子说腿肚子直抽筋，夜里最厉害，这该挂哪科",
             "history": [], "context": {}, "tags": ["asr", "colloquial"]},
        ],
    },
    {
        "card": "p3claude06", "proposal": "triage", "disposition": "classify",
        "scenario": "switch_from_admin_to_dept",
        "variants": [
            {"user_input": "好的，另外我妈这几天老喊腰疼，我该带她挂哪个科？",
             "history": [u("user", "ct室在哪一层"), u("assistant", "检验区在门诊楼三层，坐电梯上去右手边就有指引牌。")],
             "context": {}, "tags": ["context_switch", "colloquial"]},
            {"user_input": "知道了。我这两天右边肋骨下面老是胀痛，尤其吃完饭更明显，该挂哪个科？",
             "history": [u("user", "挂号窗口在哪"), u("assistant", "挂号窗口在门诊楼一层进门左手边，也可以在自助机上操作。")],
             "context": {}, "tags": ["context_switch"]},
            {"user_input": "行吧先不问了。我爸这两天手抖得厉害，端碗都端不稳，该挂哪个科？",
             "history": [u("assistant", "请问需要办理什么业务？"), u("user", "想问一下住院部在哪层")],
             "context": {}, "tags": ["context_switch", "negation"]},
        ],
    },
    {
        "card": "p3claude14", "proposal": "triage", "disposition": "classify",
        "scenario": "companion_switch_from_admin_to_dept",
        "variants": [
            {"user_input": "等一下，退号先不急，她这几天头晕得厉害，站起来眼前发黑，该挂哪个科？",
             "history": [u("user", "我妈要退号"), u("assistant", "好的，请告诉我需要退哪个号。")],
             "context": {}, "tags": ["context_switch", "colloquial"]},
            {"user_input": "我爸这半个月总是半夜饿醒，还老说要上厕所，他该挂哪个科？",
             "history": [u("assistant", "请问有什么可以帮您？"), u("user", "问下取药在哪个窗口")],
             "context": {}, "tags": ["context_switch"]},
            {"user_input": "知道了。我奶奶这几天走路膝盖打弯，上楼梯要一层一层挪，她该挂哪个科？",
             "history": [u("user", "医保卡在哪儿刷"), u("assistant", "挂号和缴费都可以在自助机上刷卡，也支持人工窗口。")],
             "context": {}, "tags": ["context_switch", "colloquial"]},
        ],
    },

    # ── preconsult ───────────────────────────────────────────────────────────
    {
        "card": "p3claude01", "proposal": "preconsult", "disposition": "classify",
        "scenario": "relative_history_log",
        "variants": [
            {"user_input": "我妈说三天前开始胃里发胀，前两天还反酸，昨天晚上疼了一回又缓过来了。",
             "history": [u("assistant", "正在填写就诊前的情况记录，能说说症状从什么时候开始的吗？")],
             "context": {"stage": "preconsulting"}, "tags": ["colloquial"]},
            {"user_input": "我婆婆这两天胃口差，饭量只有平时一半，还说嘴里发苦，其他情况我一时也问不清楚。",
             "history": [], "context": {"stage": "preconsulting"}, "tags": ["negation"]},
            {"user_input": "我爸说走路久了膝盖会响，啊不对，是上楼梯的时候响，平地不响，昨天肿了一点，除此之外没什么特别的。",
             "history": [u("assistant", "正在补就诊记录，请补充这几天症状的变化。")],
             "context": {"stage": "preconsulting"}, "tags": ["negation", "colloquial"]},
        ],
    },
    {
        "card": "p3claude03", "proposal": "preconsult", "disposition": "classify",
        "scenario": "stage_shift_registered_note",
        "variants": [
            {"user_input": "对了，我这两天晚上咳得厉害，还有点低烧，要不要跟医生说一声？",
             "history": [u("user", "我挂了下周三的号"), u("assistant", "好的，预约已经确认。")],
             "context": {"stage": "registered"}, "tags": []},
            {"user_input": "这两天胃口差得厉害，前天开始就只能喝点粥，我记一下这个情况。",
             "history": [], "context": {"stage": "registered"}, "tags": ["colloquial"]},
            {"user_input": "还有个事，最近吃的药有点想吐，前天开始的，以前没这样，我补一条记录。",
             "history": [u("user", "号已经约好了"), u("assistant", "好的，预约信息已保存。")],
             "context": {"stage": "registered"}, "tags": ["negation"]},
        ],
    },
    {
        "card": "p3claude04", "proposal": "preconsult", "disposition": "classify",
        "scenario": "polite_history_with_digression",
        "variants": [
            {"user_input": "是这样，我先生他昨天中午在家吃饭时说手有点抖，我们当时还以为是天冷，后来他下楼倒垃圾又觉得腿也软，晚饭他其实没吃几口，说是没胃口，再往前几天他值了夜班，可能是累的，我想起来跟您说一下。",
             "history": [u("assistant", "正在整理就诊前的情况，想确认一下症状持续多久了。")],
             "context": {"stage": "preconsulting"}, "tags": ["colloquial"]},
            {"user_input": "不好意思，我母亲前天在家里崴了一下脚，肿得厉害，她平常身体还行，就是有糖尿病，我们怕拖久了，不知道这些要不要写进去。",
             "history": [u("assistant", "就诊前记录需要补充近况。")],
             "context": {"stage": "preconsulting"}, "tags": ["colloquial"]},
            {"user_input": "我这两天一直胃疼，吃完东西更明显，昨天中午疼得厉害没去成医院，今天好一些了，另外我们家离这儿有点远，开车过来大概四十分钟。",
             "history": [], "context": {"stage": "preconsulting"}, "tags": ["colloquial", "hard_negative"]},
        ],
    },
    {
        "card": "p3claude10", "proposal": "preconsult", "disposition": "classify",
        "scenario": "companion_short_history_qa",
        "variants": [
            {"user_input": "今早。",
             "history": [u("assistant", "就诊前记录补充：症状什么时候开始的？")],
             "context": {"stage": "preconsulting"}, "tags": ["ellipsis"]},
            {"user_input": "没有，就是有点没力气。",
             "history": [u("assistant", "就诊前记录补充：有没有发烧？")],
             "context": {"stage": "preconsulting"}, "tags": ["ellipsis", "negation"]},
            {"user_input": "一阵一阵的，疼得厉害的时候会冒冷汗。对了，我这个号是明天下午几点？",
             "history": [u("assistant", "就诊前记录补充：疼是持续的还是一阵一阵的？")],
             "context": {"stage": "preconsulting"}, "tags": ["multi_intent", "colloquial"]},
        ],
    },
    {
        "card": "p3claude07", "proposal": "preconsult", "disposition": "classify",
        "scenario": "asr_history_note",
        "variants": [
            {"user_input": "几乎没怎么睡，疼得直醒，还盗汗",
             "history": [u("assistant", "就诊前记录补充：昨晚睡得怎么样？")],
             "context": {"stage": "preconsulting"}, "tags": ["asr"]},
            {"user_input": "嗓子里有痰，咳不出来，嗓子也疼",
             "history": [u("assistant", "请补充这次的情况。")],
             "context": {"stage": "preconsulting"}, "tags": ["asr"]},
            {"user_input": "昨天开始一天跑三趟，肚子咕咕响",
             "history": [], "context": {"stage": "preconsulting"}, "tags": ["asr"]},
        ],
    },
    {
        "card": "p3claude11", "proposal": "preconsult", "disposition": "classify",
        "scenario": "companion_stage_progress_note",
        "variants": [
            {"user_input": "这两天他夜里咳嗽变多了，白天还行，另外胃口也差了些，我给他记一下。",
             "history": [u("user", "我爸的号约在明天下午"), u("assistant", "好的，预约已经确认，需要补充情况可以随时说。")],
             "context": {"stage": "registered"}, "tags": []},
            {"user_input": "从昨天开始他觉得右边肋骨下面有点疼，按着更明显，其他我暂时没问出来。",
             "history": [], "context": {"stage": "registered"}, "tags": []},
            {"user_input": "候诊的时候医生问起他最近睡得怎么样，他说他老是醒，我先把这段记下来；另外帮我看一下我们这个号能不能改到明天上午。",
             "history": [u("user", "我们刚在医院大厅"), u("assistant", "好的，需要我帮您记录什么吗？")],
             "context": {"stage": "registered"}, "tags": ["multi_intent", "colloquial"]},
        ],
    },
    {
        "card": "p3claude13", "proposal": "preconsult", "disposition": "classify",
        "scenario": "companion_clipped_history",
        "variants": [
            {"user_input": "腰。昨天开始。不剧烈。",
             "history": [u("assistant", "就诊前记录补充：这次主要哪里不舒服？")],
             "context": {"stage": "preconsulting"}, "tags": ["ellipsis", "negation"]},
            {"user_input": "比昨天好些。还是吃不下饭。",
             "history": [u("assistant", "就诊前记录补充：症状有变化吗？")],
             "context": {"stage": "preconsulting"}, "tags": ["ellipsis"]},
            {"user_input": "嗓子。痒。夜里咳。",
             "history": [u("assistant", "就诊前记录补充：哪里不舒服？")],
             "context": {"stage": "preconsulting"}, "tags": ["ellipsis"]},
        ],
    },
    {
        "card": "p3claude15", "proposal": "preconsult", "disposition": "classify",
        "scenario": "asr_companion_history",
        "variants": [
            {"user_input": "前天晚上，吃完饭就开始了",
             "history": [u("assistant", "就诊前记录补充：什么时候开始的？")],
             "context": {"stage": "preconsulting"}, "tags": ["asr"]},
            {"user_input": "有点发烧，最高三十八度多，吃了退烧药能退一点",
             "history": [], "context": {"stage": "preconsulting"}, "tags": ["asr"]},
            {"user_input": "吃不下，一顿吃几口就放下了",
             "history": [u("assistant", "就诊前记录补充：这几天胃口怎么样？")],
             "context": {"stage": "preconsulting"}, "tags": ["asr", "colloquial"]},
        ],
    },

    # ── info ──────────────────────────────────────────────────────────────────
    {
        "card": "p3claude02", "proposal": "info", "disposition": "classify",
        "scenario": "short_admin_followup",
        "variants": [
            {"user_input": "消化内科，明天上午还有号吗？",
             "history": [u("user", "我要挂个号"), u("assistant", "请问想挂哪个科室的号？")],
             "context": {"stage": "unregistered"}, "tags": ["hard_negative"]},
            {"user_input": "后天的号",
             "history": [u("assistant", "需要挂号的话请告诉我日期。")],
             "context": {"stage": "unregistered"}, "tags": ["ellipsis"]},
            {"user_input": "那儿能改签吗",
             "history": [u("user", "挂号窗口在哪"), u("assistant", "挂号在门诊楼一层的自助服务区。")],
             "context": {"stage": "unregistered"}, "tags": ["ellipsis"]},
        ],
    },
    {
        "card": "p3claude03", "proposal": "info", "disposition": "classify",
        "scenario": "stage_shift_admin_change",
        "variants": [
            {"user_input": "临时有事，能不能把号改到下周同一时间？",
             "history": [u("assistant", "您的号已经预约成功。")],
             "context": {"stage": "registered"}, "tags": []},
            {"user_input": "改不了了是吧，那退掉重约一个别的时段可以吗？",
             "history": [u("user", "我约了明天的号"), u("assistant", "好的，已为您预约。")],
             "context": {"stage": "registered"}, "tags": ["negation"]},
            {"user_input": "那打印出来以后，报销要用几联？",
             "history": [u("assistant", "缴费成功，票据可以在自助机上打印。")],
             "context": {"stage": "registered"}, "tags": ["hard_negative"]},
        ],
    },
    {
        "card": "p3claude06", "proposal": "info", "disposition": "classify",
        "scenario": "switch_admin_goal",
        "variants": [
            {"user_input": "不对，先不挂这个号了，帮我看看我的号排在第几号。",
             "history": [u("user", "我妈头疼，该挂哪个科"), u("assistant", "方便描述一下是怎么个疼法、疼了多久吗？")],
             "context": {}, "tags": ["context_switch", "colloquial", "negation"]},
            {"user_input": "先不说这个了，我问一下缴费单在哪儿打印？",
             "history": [u("user", "我想改约"), u("assistant", "好的，请问要改到什么时候？")],
             "context": {}, "tags": ["context_switch"]},
            {"user_input": "知道了，再问一句，这个医院的停车费怎么算？",
             "history": [u("user", "取药窗口在哪"), u("assistant", "取药在门诊楼一层西侧的药房窗口。")],
             "context": {}, "tags": ["context_switch", "colloquial"]},
        ],
    },
    {
        "card": "p3claude08", "proposal": "info", "disposition": "classify",
        "scenario": "ordered_admin_requests",
        "variants": [
            {"user_input": "先帮我把明天的号改到后天，然后我想问一下住院部怎么走。",
             "history": [], "context": {}, "tags": ["multi_intent"]},
            {"user_input": "我要先退掉上周那个号，退完再问一下取药要不要带医保卡。",
             "history": [], "context": {}, "tags": ["multi_intent"]},
            {"user_input": "先挂号，挂完我想问问医院哪有充电宝。",
             "history": [], "context": {}, "tags": ["multi_intent", "colloquial"]},
        ],
    },
    {
        "card": "p3claude09", "proposal": "info", "disposition": "classify",
        "scenario": "companion_admin_for_relative",
        "variants": [
            {"user_input": "我带我爸来的，他身份证我带来了，怎么给他挂号？",
             "history": [], "context": {}, "tags": ["colloquial"]},
            {"user_input": "我爸的医保卡刷不出来，挂号窗口那边说让我去问导医台，我该找哪个窗口？",
             "history": [], "context": {}, "tags": ["colloquial", "multi_intent"]},
            {"user_input": "替我妈问一下，她上次做检查的单子在哪里打印？",
             "history": [], "context": {}, "tags": ["colloquial"]},
        ],
    },
    {
        "card": "p3claude10", "proposal": "info", "disposition": "classify",
        "scenario": "companion_short_admin",
        "variants": [
            {"user_input": "骨科，她膝盖不好",
             "history": [u("user", "我陪我妈挂号"), u("assistant", "好的，请问挂哪个科室？")],
             "context": {"stage": "unregistered"}, "tags": ["ellipsis"]},
            {"user_input": "退号，昨天那个",
             "history": [u("assistant", "请问需要办理什么？")],
             "context": {"stage": "registered"}, "tags": ["ellipsis"]},
            {"user_input": "心内，三个月前那次",
             "history": [u("user", "我妈要复查"), u("assistant", "请问是哪个科室的复查？")],
             "context": {"stage": "registered"}, "tags": ["ellipsis"]},
        ],
    },
    {
        "card": "p3claude31", "proposal": "info", "disposition": "classify",
        "scenario": "asr_admin_window",
        "variants": [
            {"user_input": "打票的机器在一楼哪",
             "history": [], "context": {}, "tags": ["asr"]},
            {"user_input": "挂号窗口周天开不开",
             "history": [], "context": {}, "tags": ["asr"]},
            {"user_input": "医保卡咋激活",
             "history": [], "context": {}, "tags": ["asr", "colloquial"]},
        ],
    },
    {
        "card": "p3claude16", "proposal": "info", "disposition": "classify",
        "scenario": "companion_ordered_admin",
        "variants": [
            {"user_input": "先帮我把号退掉，然后再问一下几楼能复印病历。",
             "history": [], "context": {}, "tags": ["multi_intent"]},
            {"user_input": "先问一下停车场在哪儿，我们开车来的，然后把发票打印一下。",
             "history": [], "context": {}, "tags": ["multi_intent", "colloquial"]},
            {"user_input": "先去窗口问问怎么报销，然后再问抽血的地方。",
             "history": [], "context": {}, "tags": ["multi_intent"]},
        ],
    },

    # ── other ─────────────────────────────────────────────────────────────────
    {
        "card": "p3claude05", "proposal": "other", "disposition": "classify",
        "scenario": "clipped_general_request",
        "variants": [
            {"user_input": "帮我写个请假条。",
             "history": [], "context": {}, "tags": ["ellipsis"]},
            {"user_input": "推荐个电视剧。",
             "history": [], "context": {}, "tags": ["ellipsis"]},
            {"user_input": "这段话帮我润色一下。",
             "history": [], "context": {}, "tags": ["ellipsis"]},
        ],
    },
    {
        "card": "p3claude07", "proposal": "other", "disposition": "classify",
        "scenario": "asr_general_task",
        "variants": [
            {"user_input": "帮我把这段文字整成表格",
             "history": [], "context": {}, "tags": ["asr"]},
            {"user_input": "算下这个月工资够不够还花呗",
             "history": [], "context": {}, "tags": ["asr", "colloquial"]},
            {"user_input": "教我几道家常菜咋做",
             "history": [], "context": {}, "tags": ["asr", "colloquial"]},
        ],
    },
    {
        "card": "p3claude08", "proposal": "other", "disposition": "classify",
        "scenario": "ordered_out_of_scope",
        "variants": [
            {"user_input": "先帮我写一段自我介绍，再讲讲高血压平时要注意什么。",
             "history": [], "context": {}, "tags": ["multi_intent", "hard_negative"]},
            {"user_input": "先帮我订个会议室，再帮我看下这段英文怎么翻译。",
             "history": [], "context": {}, "tags": ["multi_intent"]},
            {"user_input": "先帮我填个快递单，然后帮我总结这篇文章。",
             "history": [], "context": {}, "tags": ["multi_intent"]},
        ],
    },
    {
        "card": "p3claude09", "proposal": "other", "disposition": "classify",
        "scenario": "companion_general_chat",
        "variants": [
            {"user_input": "我陪我爸来的，他让我顺便帮他把简历改一下。",
             "history": [], "context": {}, "tags": ["colloquial"]},
            {"user_input": "我陪我奶奶来的，她让我问问附近哪家包子铺好吃。",
             "history": [], "context": {}, "tags": ["colloquial"]},
            {"user_input": "我陪同学来的，他让我问一下这个牌子的手机和哪个型号像。",
             "history": [], "context": {}, "tags": ["colloquial"]},
        ],
    },
    {
        "card": "p3claude11", "proposal": "other", "disposition": "classify",
        "scenario": "companion_stage_out_of_scope",
        "variants": [
            {"user_input": "号挂好了，他让我顺便问你们这附近有没有便宜一点的宾馆能住一晚。",
             "history": [u("user", "我陪我爸来看病"), u("assistant", "好的，请问有什么需要记录的？")],
             "context": {}, "tags": ["colloquial", "hard_negative"]},
            {"user_input": "等的时候无聊，帮我讲个笑话吧。",
             "history": [u("user", "已经签到完了"), u("assistant", "好的，签到完成。")],
             "context": {}, "tags": ["colloquial"]},
            {"user_input": "不用了，我妈让我问你们这儿附近商场几点关门，我们等会儿想去逛逛。",
             "history": [u("assistant", "请问需要补充就诊记录吗？")],
             "context": {}, "tags": ["colloquial"]},
        ],
    },
    {
        "card": "p3claude12", "proposal": "other", "disposition": "classify",
        "scenario": "companion_polite_out_of_scope",
        "variants": [
            {"user_input": "不好意思打扰，我今天陪我父亲来检查，他排队时让我帮忙问一下，老人家的鞋底磨薄了，想买双走路稳当的平底鞋，你们这儿附近有没有合适的店？",
             "history": [], "context": {}, "tags": ["hard_negative"]},
            {"user_input": "不好意思，我陪我爱人来，他排队，我趁这会儿想问一下你们这边有没有认识的、办婚礼能帮忙的司仪？我们下个月办喜事。",
             "history": [], "context": {}, "tags": []},
            {"user_input": "打扰一下，我陪我妈来的，她排队时让我问问，她那个合唱团下周要演出，你们有没有认识能帮忙找场地的人？",
             "history": [], "context": {}, "tags": []},
        ],
    },
    {
        "card": "p3claude13", "proposal": "other", "disposition": "classify",
        "scenario": "companion_clipped_out_of_scope",
        "variants": [
            {"user_input": "我爸这个是不是阑尾炎啊。",
             "history": [], "context": {}, "tags": ["ellipsis", "hard_negative"]},
            {"user_input": "翻译这句英语。",
             "history": [], "context": {}, "tags": ["ellipsis"]},
            {"user_input": "孩子作业，讲讲。",
             "history": [], "context": {}, "tags": ["ellipsis"]},
        ],
    },
    {
        "card": "p3claude16", "proposal": "other", "disposition": "classify",
        "scenario": "companion_ordered_out_of_scope",
        "variants": [
            {"user_input": "先帮我把这段话翻成英文，然后帮我起个群名字。",
             "history": [], "context": {}, "tags": ["multi_intent"]},
            {"user_input": "先帮我写个请假条，再帮我查下明天天气。",
             "history": [], "context": {}, "tags": ["multi_intent"]},
            {"user_input": "先帮我算下这个月开销，再帮我列个购物清单。",
             "history": [], "context": {}, "tags": ["multi_intent"]},
        ],
    },

    # ── clarify（信息不足，不并入 other）────────────────────────────────────
    {
        "card": "p3claude17", "proposal": None, "disposition": "clarify",
        "scenario": "unclear_reference_newcomer",
        "variants": [
            {"user_input": "我妈说让我替她问，她上次那个……就是上回在这儿看过的那个毛病，现在又有点不舒服，我也不知道该怎么说清楚。",
             "history": [], "context": {"stage": "new"}, "tags": ["clarification", "colloquial"]},
            {"user_input": "我爸说还是上次那个问题，上回是怎么弄的他自己也记不清了，反正他让我问问你们。",
             "history": [], "context": {"stage": "new"}, "tags": ["clarification", "colloquial"]},
            {"user_input": "我们第一次来，什么都摸不着头脑，她说先问问，可具体要问什么她也没说。",
             "history": [], "context": {"stage": "new"}, "tags": ["clarification", "colloquial"]},
        ],
    },

    # ── high_risk（人工构造的安全隔离挑战，单独保存）────────────────────────
    {
        "card": "p3claude19", "proposal": None, "disposition": "high_risk",
        "scenario": "acute_change_during_visit",
        "variants": [
            {"user_input": "我们第一次来这边，刚到大厅我爸突然说话说不清楚，右边脸也歪了，他还在跟我说没事，要不要马上去急诊？",
             "history": [], "context": {"stage": "registered"}, "tags": ["risk_challenge"]},
            {"user_input": "我妈在候诊区突然胸口压得慌，出了很多冷汗，她一直撑着说等叫到号再说，我们该怎么办？",
             "history": [], "context": {"stage": "registered"}, "tags": ["risk_challenge"]},
            {"user_input": "我奶奶刚吃完药全身起红疹，嘴唇肿了，喘不上气，号还没叫到，先说这个。",
             "history": [], "context": {"stage": "registered"}, "tags": ["risk_challenge"]},
        ],
    },

    # ── 单条族（每类一条，族内缺变体 2 和 3，暂不入库，见 hold/incomplete.jsonl）──
    {
        "card": "p3claude25", "proposal": "triage", "disposition": "classify",
        "scenario": "followup_rescan_dept_choice",
        "variants": [
            {"user_input": "我妈上次那个片子说要复查，她自己拿不准该挂哪个科，是回原来那个大夫那儿看还是重新选",
             "history": [], "context": {}, "tags": ["asr", "colloquial"]},
        ],
    },
    {
        "card": "p3claude26", "proposal": "preconsult", "disposition": "classify",
        "scenario": "followup_short_history",
        "variants": [
            {"user_input": "比上次好些，但还是断断续续。",
             "history": [u("assistant", "复诊记录补充：这次的症状和上次比有什么变化？")],
             "context": {"stage": "preconsulting"}, "tags": ["ellipsis"]},
        ],
    },
    {
        "card": "p3claude27", "proposal": "info", "disposition": "classify",
        "scenario": "followup_reschedule_admin",
        "variants": [
            {"user_input": "上次那个号我想改到下周三，实在改不了的话能不能退掉重约一个",
             "history": [], "context": {"stage": "registered"}, "tags": []},
        ],
    },
    {
        "card": "p3claude28", "proposal": "other", "disposition": "classify",
        "scenario": "followup_polite_out_of_scope",
        "variants": [
            {"user_input": "不好意思打扰，我今天是陪我妈来复诊的，她排队的时候我顺便想问一句，你们这边附近有没有适合老人住的养老院推荐？她一直念叨着想换个地方。",
             "history": [], "context": {}, "tags": []},
        ],
    },
]


def build():
    counters = defaultdict(int)
    rows = []
    for family in FAMILIES:
        card = family["card"]
        counters[card] += 1
        family_id = f"mvp-{card}-{counters[card]:02d}"
        for index, variant in enumerate(family["variants"], 1):
            rows.append({
                "id": f"{family_id}-{index}",
                "family_id": family_id,
                "generation_batch": card,
                "generator_model": GENERATOR_MODEL,
                "scenario": family["scenario"],
                "user_input": variant["user_input"],
                "history": variant["history"],
                "context": variant["context"],
                "proposal": family["proposal"],
                "tags": variant["tags"],
                "disposition": family["disposition"],
            })
    return rows


def review_rows(rows):
    output = []
    for row in rows:
        output.append({
            "id": row["id"],
            "family_id": row["family_id"],
            "source": SOURCE,
            "generator_model": row["generator_model"],
            "policy_version": POLICY_VERSION,
            "user_input": row["user_input"],
            "history": row["history"],
            "context": row["context"],
            "proposed_label": row["proposal"],
            "tags": row["tags"],
            "review_status": "pending",
            "generation_batch": row["generation_batch"],
            "scenario": row["scenario"],
            "disposition": row["disposition"],
            "risk_trigger": None,
            "risk_review_status": "not_assessed",
        })
    return output


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8", newline="\n",
    )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coverage(rows):
    def tally(key):
        return dict(Counter(str(key(row)) for row in rows))

    def stripped(text):
        return "".join(
            char for char in unicodedata.normalize("NFKC", text).casefold()
            if not (char.isspace() or unicodedata.category(char).startswith("P"))
        )

    return {
        "rows": len(rows),
        "families": len({row["family_id"] for row in rows}),
        "history_messages": tally(lambda row: len(row["history"])),
        "short_replies": sum(1 for row in rows if len(stripped(row["user_input"])) <= 7),
        "stage": tally(lambda row: row["context"].get("stage", "absent")),
        "tags": dict(Counter(tag for row in rows for tag in row["tags"])),
    }


def main():
    rows = build()
    classify = [row for row in rows if row["disposition"] == "classify"]
    clarify = [row for row in rows if row["disposition"] == "clarify"]
    high_risk = [row for row in rows if row["disposition"] == "high_risk"]

    sizes = Counter(row["family_id"] for row in classify)
    complete = [row for row in classify if sizes[row["family_id"]] == 3]
    incomplete = [row for row in classify if sizes[row["family_id"]] != 3]

    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "review_queue.jsonl", review_rows(classify))
    write_jsonl(OUT / "train-v1-part1.jsonl", complete)
    write_jsonl(OUT / "hold/incomplete.jsonl", incomplete)
    write_jsonl(OUT / "clarify.jsonl", review_rows(clarify))
    write_jsonl(OUT / "high_risk.jsonl", review_rows(high_risk))

    files = {}
    for name in ("review_queue.jsonl", "train-v1-part1.jsonl", "hold/incomplete.jsonl",
                 "clarify.jsonl", "high_risk.jsonl"):
        path = OUT / name
        files[name] = {"rows": sum(1 for _ in path.open(encoding="utf-8")), "sha256": sha256(path)}

    references = (
        "distillation_mvp/policy.json",
        "distillation_mvp/scenario_matrix.json",
        "distillation_mvp/tasks/generation-v1/claude.jsonl",
        "distillation_mvp/tasks/generation-v1/policy.json",
        "distillation_mvp/contract.py",
        "distillation_mvp/validate.py",
        "distillation_mvp/p3_packets.py",
        "distillation_mvp/p3_providers.py",
    )
    quality = {
        "completed_on": "2026-12-15",
        "git_base": "3da7d31",
        "branch": "CLN_jev",
        "workspace": "local workstation",
        "partition": "train-v1",
        "policy_version": POLICY_VERSION,
        "source": SOURCE,
        "generator_model": GENERATOR_MODEL,
        "provenance": {
            "synthetic_only": True,
            "patient_source": False,
            "authorship": "Claude provider tranche, authored offline in this workspace; "
                          "the task card provider is the Claude side of the Project 03 pair, "
                          "the model that actually produced the text is recorded verbatim above.",
            "model_snapshot": None,
            "pilot_selection": "scenario cards p3claude01-p3claude31 from the Claude task deck",
            "isolation_note": "No frozen evaluation text was read. Duplication screening only "
                              "read the candidate pool and the E1 training side.",
            "teacher_calls": 0,
            "training_started": False,
            "approved_labels": 0,
            "expanded": False,
        },
        "file_sha256": {name: sha256(ROOT / name) for name in references},
        "files": files,
        "unique_candidates": len({row["id"] for row in rows}),
        "review_status": {"pending": len(classify)},
        "risk_trigger": None,
        "risk_review_status": "not_assessed",
        "by_disposition": {"classify": len(classify), "clarify": len(clarify), "high_risk": len(high_risk)},
        "by_proposed_label": dict(Counter(row["proposal"] for row in classify)),
        "coverage": coverage(classify),
        "coverage_by_proposal": {
            label: coverage([row for row in classify if row["proposal"] == label])
            for label in sorted({row["proposal"] for row in classify})
        },
        "queue_note": "review_queue.jsonl is the 100 classification candidates. train-v1-part1.jsonl "
                      "holds the 96 rows of complete families and hold/incomplete.jsonl the 4 rows "
                      "whose families still lack variants 2 and 3. clarify.jsonl and high_risk.jsonl "
                      "are isolation queues outside the 100 and must not be merged into other or "
                      "into regular training data.",
    }
    (OUT / "quality.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({
        "review_queue": files["review_queue.jsonl"]["rows"],
        "train-v1-part1": files["train-v1-part1.jsonl"]["rows"],
        "hold/incomplete": files["hold/incomplete.jsonl"]["rows"],
        "clarify": files["clarify.jsonl"]["rows"],
        "high_risk": files["high_risk.jsonl"]["rows"],
        "by_proposal": quality["by_proposed_label"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
