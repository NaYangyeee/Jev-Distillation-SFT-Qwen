"""Build the Claude-side correction bundle in the format p3_revision expects.

Codex's revision intake requires one generator_model per corrected family, so
variant 1 is regenerated under the current model as well. Every corrected
family therefore carries MiniMax-M3 for all three variants, and the original
first-tranche text is preserved in the change log and diff.

The bundle is written to Codex's inbox and a record copy is kept under
tasks/generation-v1/revisions/claude-v2/.

    python scripts/build_claude_v2_correction.py
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distillation_mvp import p3_intake as intake  # noqa: E402
from distillation_mvp import p3_revision as revision  # noqa: E402
from distillation_mvp.contract import input_fingerprint  # noqa: E402

FIRST = ROOT / "distillation_mvp/tasks/generation-v1/output/claude"
RECORD = ROOT / "distillation_mvp/tasks/generation-v1/revisions/claude-v2"
INBOX = ROOT / "distillation_mvp/runs/project-03/inbox/claude"

POLICY_VERSION = "jev-mvp-f1f6-v1"
SOURCE = "claude_synthetic"
AUTHOR = "Claude-side data quality owner (MiniMax-M3)"
MODEL = intake.SUPPLEMENT  # MiniMax-M3

# The raw projection's key order is pinned here rather than taken from
# intake.as_raw, so the bundle stays byte-identical to the copy Codex
# certified and the archive digest keeps matching. p3_revision compares the
# projection by value, so the order is free to fix here.
RAW_KEYS = ("family_id", "generation_batch", "id", "context", "disposition", "history",
            "tags", "user_input", "generator_model", "scenario", "proposal")

# family_id -> (variant 1, variant 2, variant 3)
# Each tuple is one business situation expressed three ways: same subject,
# same current request, same key facts, same constraints.
FAMILIES = {
    "mvp-p3claude01-01": (
        "我妈讲是腰疼，已经快两个月了，一直往右边大腿上窜，晚上平躺着反而更明显些，我想带她来挂号，该看哪个科？",
        "腰疼这个情况得带我妈来看看。她疼了快两个月，而且一直往右边大腿上窜，晚上平躺着反而更明显些，像这种情况要看哪个科呢？",
        "我妈腰疼已经有小两个月了，除了腰本身，疼还顺着往右侧大腿窜，晚上一平躺就加重，打算带她来挂号，去哪一科合适？",
    ),
    "mvp-p3claude05-01": (
        "右手麻，有几天了。看哪个科？",
        "右手发麻，有几天了。去看什么科？",
        "几天了，右手一直麻着，该挂哪一科？",
    ),
    "mvp-p3claude06-01": (
        "知道了。另外我妈这几天总说腰疼，我带她来该挂哪个科？",
        "明白了。顺便问一句，我妈这几天总说腰疼，我带她来该挂哪一科？",
        "好的。还有个事，我妈这几天老是喊腰疼，像这种情况该挂哪儿？",
    ),
    "mvp-p3claude07-01": (
        "嗓子哑了半个月，说话费劲，该挂哪个科",
        "嗓子哑半个月，说话费劲，问下要去哪个科看",
        "我这嗓子哑了半个月，说话费劲得很，看哪个科阿",
    ),
    "mvp-p3claude09-01": (
        "我陪我妈来的，她讲不清楚自己哪儿不舒服，就说不舒服，像这样该挂哪个科？",
        "我陪我妈来的，她自己说不清楚哪儿不舒服，就知道不舒服，这种该挂哪一科？",
        "陪我妈看病呢，她讲不太清自己怎么了，我也不确定该挂哪个科？",
    ),
    "mvp-p3claude12-01": (
        "不好意思打扰，我母亲这两天早上起来头晕，站一会儿就缓过来，昨天在超市站久了人也累。我们想先挂个号，不知道该挂哪个科，您这边怎么安排？",
        "麻烦您了。我母亲这两天早上起来会头晕，站一会儿就好点了，昨天在超市站久了人也累着。我们想先挂个号，不知道该挂哪儿，您这边是怎么安排的？",
        "打扰一下。我母亲最近早上起来就头晕，站一会儿能缓过来，昨天在超市站久了人也累。想先给她挂个号，可我们不知道挂哪儿，想问问你们这边怎么安排。",
    ),
    "mvp-p3claude14-01": (
        "我妈这个号先不退了。她这几天头晕得厉害，站起来眼前发黑，这种情况该挂哪个科？",
        "等等，退号先放一放。她这几天头晕得厉害，一站起来眼前发黑，我该带她挂哪个科？",
        "稍等，退号不急。她这几天一站起来就头晕，眼前发黑，这种情况您看挂哪儿合适？",
    ),
    "mvp-p3claude15-01": (
        "他耳朵背，我说话他老是听不清，来了好几回都挂不上号，该挂哪个科阿",
        "他耳朵背，跟他说话老是听不清，来过好几回都挂不上号，要去哪个科看阿",
        "他耳朵背，我说话他听不太清，来了几回都没挂上号，看哪个科好",
    ),
    "mvp-p3claude01-02": (
        "我妈讲是三天前开始胃里发胀的，前两天还反酸，昨天晚上疼过一回就缓过来了。",
        "补一下就诊前的记录。我妈那边的情况是三天前开始胃里发胀，中间前两天还反酸，昨天晚上疼过一回就缓过来了。",
        "我妈说三天前开始胃胀，前两天有反酸，昨天晚上疼了一阵，缓过来之后没再疼。",
    ),
    "mvp-p3claude03-01": (
        "对了，我这两天夜里咳得厉害，还有点低烧，要不要跟医生说一声？",
        "对了，最近两晚我咳得挺厉害，还有点低烧，这个要不要跟医生讲一下？",
        "还有个事想问一下：我这两天夜里咳得厉害，还带点低烧，不是今天才开始的，需要跟医生说吗？",
    ),
    "mvp-p3claude03-02": (
        "我临时有事，能不能把这个号挪到下周同一时间？",
        "我这儿改不到下周同一时间了吧？要是不能改，退掉重约一个别的时段行不行？",
        "下周同一时间那个号，我能改成那天吗？临时有事走不开。",
    ),
    "mvp-p3claude04-01": (
        "要说的是我先生的情况。昨天中午在家吃饭的时候他手抖了一下，我们还当是天冷；后来他下楼倒垃圾，腿也软；晚饭基本没吃，说没胃口；再早几天他刚值完夜班。我看这些得跟医生说一声。",
        "我先生昨天中午在家吃饭的时候手抖了一下，当时我们都以为天冷；后来他下楼倒垃圾，腿又发软，晚饭也只吃了几口说是没胃口；再往前他刚值过夜班，也许就是累着了。这几句您先记上吧。",
        "想起来跟我先生有关的几件事：昨天中午吃饭那会儿他手抖，我们还当是天冷；之后他下楼倒垃圾腿也软；晚饭基本没怎么吃，说没胃口；再早几天他值夜班，可能就是累的。我补充到就诊说明里行吗？",
    ),
    "mvp-p3claude07-02": (
        "几乎没怎么睡，疼得直醒，还盗汗",
        "基本上没怎么睡，疼醒好几回，还盗汗",
        "睡不成，疼醒的，还盗汗了",
    ),
    "mvp-p3claude10-01": (
        "今早。",
        "今天早上。",
        "就今儿早上。",
    ),
    "mvp-p3claude11-01": (
        "这两天他夜里咳嗽变多了，白天还行，另外胃口也差了些，我给他记一下。",
        "这两天他晚上咳得比之前多，白天还好点，饭量也小了，我记一笔。",
        "我爸这两天夜里咳得厉害些了，白天倒还行，胃口也差了，这个我帮他记上。对了，我们这个号能不能改到明天上午？",
    ),
    "mvp-p3claude13-01": (
        "腰。昨天开始。不剧烈。",
        "腰。昨天起的。不算厉害。",
        "腰。不是今天才有的，昨天开始的。不算太疼。",
    ),
    "mvp-p3claude15-02": (
        "前天晚上，吃完饭就开始了",
        "前天晚上开始的，吃完饭那阵子就不对了",
        "是前天晚上，吃完饭以后起来的",
    ),
    "mvp-p3claude02-01": (
        "消化内科，明天上午还有号吗？",
        "消化内科那科，明天上午还有没有号子？",
        "明天上午消化内科还有位置吗？",
    ),
    "mvp-p3claude06-02": (
        "不对，先不挂这个号了，帮我看看我的号排在第几号。",
        "先等等，我不挂这个了。我自己的号现在排到第几了？",
        "那个先放一放。我要看的不是我妈的号，是我自己的号，排在第几号了？",
    ),
    "mvp-p3claude08-01": (
        "先帮我把明天的号改到后天，然后我想问一下住院部怎么走。",
        "头一件事，把明天的号挪到后天。第二件事，住院部怎么走？",
        "我要办两件事，顺序是：先改号，明天那个改到后天；然后住院部在哪儿，怎么过去？",
    ),
    "mvp-p3claude09-02": (
        "我带我爸来的，他身份证我带来了，怎么给他挂号？",
        "我替我爸挂号，证件我都带着了，怎么操作？",
        "我爸的号我陪着挂，身份证在我手上，要怎么办？",
    ),
    "mvp-p3claude10-02": (
        "骨科，她膝盖不好",
        "骨科，她膝盖这两天不行",
        "她膝盖不好，挂骨科吧",
    ),
    "mvp-p3claude16-01": (
        "先帮我把号退掉，然后再问一下几楼能复印病历。",
        "第一件，把号退了。第二件，病历复印在几楼？",
        "我要办两件事：先把号退掉，然后问问复印病历在几层。",
    ),
    "mvp-p3claude31-01": (
        "打票的机器在一楼哪",
        "那个打票机在一楼哪儿啊",
        "打票的机器在哪一层啊",
    ),
    "mvp-p3claude05-02": (
        "帮我写个请假条。",
        "能帮我写张请假条不？",
        "请假条帮我起个草。",
    ),
    "mvp-p3claude07-03": (
        "帮我把这段文字整成表格",
        "帮我把这几行字弄成表格",
        "能帮我弄个表格出来吗？照着这段文字的",
    ),
    "mvp-p3claude08-02": (
        "先帮我写一段自我介绍，再讲讲高血压平时要注意什么。",
        "第一件事，写段自我介绍。第二件事，高血压平时要注意些什么？",
        "帮我干两样：先写自我介绍，之后再说说高血压平时该注意什么。",
    ),
    "mvp-p3claude09-03": (
        "我陪我爸来的，他让我顺便帮他把简历改一下。",
        "陪我爸来医院，他让我顺手把他的简历弄一下。",
        "我陪我爸来的，他让我顺便把简历给改了。",
    ),
    "mvp-p3claude11-02": (
        "号挂好了，他让我顺便问你们这附近有没有便宜一点的宾馆能住一晚。",
        "号已经挂好了。他让我顺嘴问一下，你们附近有没有便宜些的宾馆，能住一晚上那种。",
        "号挂完了。我爸让我顺便问问这附近哪儿有便宜宾馆住一晚。",
    ),
    "mvp-p3claude12-02": (
        "不好意思打扰，我今天陪我父亲来检查，他排队时让我帮忙问一下，老人家的鞋底磨薄了，想买双走路稳当的平底鞋，你们这儿附近有没有合适的店？",
        "打扰一下。我陪父亲来做检查，排队的功夫他让我帮他问问：老人家的鞋底磨薄了，想配双走路稳当的平底鞋，你们附近有合适的店吗？",
        "不好意思，陪我父亲来做检查，他排队时让我顺便问问：老人鞋底磨薄了，想买双平底鞋，你们附近有合适的店吗？",
    ),
    "mvp-p3claude13-02": (
        "我爸这个是不是阑尾炎啊。",
        "我爸这情况会不会是阑尾炎啊？",
        "我爸这个，不会是阑尾炎吧？",
    ),
    "mvp-p3claude16-02": (
        "先帮我把这段话翻成英文，然后帮我起个群名字。",
        "第一件，把这段话译成英文。第二件，帮我起个群名。",
        "帮我干两样：先翻译这段话成英文，之后再起个群名字。",
    ),
}

HISTORY = {
    "mvp-p3claude06-01": {
        1: [{"role": "user", "content": "ct室在哪一层"},
            {"role": "assistant", "content": "检验区在门诊楼三层，坐电梯上去右手边就有指引牌。"}],
        2: [{"role": "user", "content": "检验科在几楼"},
            {"role": "assistant", "content": "检验区在门诊楼三层，坐电梯上去右手边有指引牌。"}],
        3: [{"role": "user", "content": "ct室在哪个楼层"},
            {"role": "assistant", "content": "检验区在门诊楼三层，电梯上去右手边就是指引牌。"}],
    },
    "mvp-p3claude14-01": {
        1: [{"role": "user", "content": "我妈要退号"},
            {"role": "assistant", "content": "好的，请告诉我需要退哪个号。"}],
        2: [{"role": "user", "content": "我妈要退号"},
            {"role": "assistant", "content": "好的，请告诉我需要退哪个号。"}],
        3: [{"role": "user", "content": "我妈要退号"},
            {"role": "assistant", "content": "好的，请告诉我需要退哪个号。"}],
    },
    "mvp-p3claude01-02": {
        1: [{"role": "assistant", "content": "正在填写就诊前的情况记录，能说说症状从什么时候开始的吗？"}],
        2: [{"role": "assistant", "content": "正在补就诊前记录，能说说这次的情况吗？"}],
        3: [{"role": "assistant", "content": "就诊前的情况记录，能补充一下吗？"}],
    },
    "mvp-p3claude03-01": {
        1: [{"role": "user", "content": "我挂了下周三的号"},
             {"role": "assistant", "content": "好的，预约已经确认。"}],
        2: [{"role": "user", "content": "号约在下周三了"},
             {"role": "assistant", "content": "好的，预约已确认。"}],
        3: [{"role": "user", "content": "我已经约了下周三"},
             {"role": "assistant", "content": "好的，预约已经确认。"}],
    },
    "mvp-p3claude03-02": {
        1: [{"role": "assistant", "content": "您的号已经预约成功。"}],
        2: [{"role": "assistant", "content": "您的号已经预约成功。"}],
        3: [{"role": "assistant", "content": "预约已经成功。"}],
    },
    "mvp-p3claude04-01": {
        1: [{"role": "assistant", "content": "正在整理就诊前的情况，想确认一下症状持续多久了。"}],
        2: [{"role": "assistant", "content": "正在整理就诊前的情况，想确认一下症状持续多久了。"}],
        3: [{"role": "assistant", "content": "正在整理就诊前的情况，想确认一下症状持续多久了。"}],
    },
    "mvp-p3claude07-02": {
        1: [{"role": "assistant", "content": "就诊前记录补充：昨晚睡得怎么样？"}],
        2: [{"role": "assistant", "content": "就诊前记录补充：昨晚睡得怎么样？"}],
        3: [],
    },
    "mvp-p3claude10-01": {
        1: [{"role": "assistant", "content": "就诊前记录补充：症状什么时候开始的？"}],
        2: [{"role": "assistant", "content": "就诊前记录补充：这症状是什么时候开始的？"}],
        3: [{"role": "assistant", "content": "症状是从什么时候开始的？"}],
    },
    "mvp-p3claude11-01": {
        1: [{"role": "user", "content": "我爸的号约在明天下午"},
             {"role": "assistant", "content": "好的，预约已经确认，需要补充情况可以随时说。"}],
        2: [{"role": "user", "content": "我爸的号约在明天下午"},
             {"role": "assistant", "content": "好的，预约已确认，有情况随时补充。"}],
        3: [{"role": "user", "content": "我爸约的是明天下午"},
             {"role": "assistant", "content": "好的，预约确认了，需要补充随时说。"}],
    },
    "mvp-p3claude13-01": {
        1: [{"role": "assistant", "content": "就诊前记录补充：这次主要哪里不舒服？"}],
        2: [{"role": "assistant", "content": "就诊前记录补充：主要哪里不舒服？"}],
        3: [{"role": "assistant", "content": "这次主要哪里不舒服？"}],
    },
    "mvp-p3claude15-02": {
        1: [{"role": "assistant", "content": "就诊前记录补充：什么时候开始的？"}],
        2: [{"role": "assistant", "content": "就诊前记录补充：什么时候开始的？"}],
        3: [],
    },
    "mvp-p3claude02-01": {
        1: [{"role": "user", "content": "我要挂个号"},
             {"role": "assistant", "content": "请问想挂哪个科室的号？"}],
        2: [{"role": "user", "content": "我想挂号"},
             {"role": "assistant", "content": "请问挂哪个科？"}],
        3: [{"role": "user", "content": "帮我挂个号"},
             {"role": "assistant", "content": "您想挂哪个科室？"}],
    },
    "mvp-p3claude06-02": {
        1: [{"role": "user", "content": "我妈头疼，该挂哪个科"},
             {"role": "assistant", "content": "方便描述一下是怎么个疼法、疼了多久吗？"}],
        2: [{"role": "user", "content": "我妈头疼，该挂哪个科"},
             {"role": "assistant", "content": "方便描述一下是怎么个疼法、疼了多久吗？"}],
        3: [{"role": "user", "content": "我妈头疼，挂哪个科合适"},
             {"role": "assistant", "content": "能说说怎么个疼法、疼了多久吗？"}],
    },
    "mvp-p3claude10-02": {
        1: [{"role": "user", "content": "我陪我妈挂号"},
             {"role": "assistant", "content": "好的，请问挂哪个科室？"}],
        2: [{"role": "user", "content": "我给我妈挂号"},
             {"role": "assistant", "content": "好的，请问挂哪个科？"}],
        3: [{"role": "user", "content": "我陪我妈挂号"},
             {"role": "assistant", "content": "请问挂哪个科室？"}],
    },
    "mvp-p3claude11-02": {
        1: [{"role": "user", "content": "我陪我爸来看病"},
             {"role": "assistant", "content": "好的，请问有什么需要记录的？"}],
        2: [{"role": "user", "content": "我陪我爸来看病"},
             {"role": "assistant", "content": "好的，请问有什么需要记录的？"}],
        3: [{"role": "user", "content": "我陪我爸来看病"},
             {"role": "assistant", "content": "好的，请问有什么需要记录的？"}],
    },
}

CONTEXT = {
    "mvp-p3claude01-02": {"stage": "preconsulting"},
    "mvp-p3claude03-01": {"stage": "registered"},
    "mvp-p3claude03-02": {"stage": "registered"},
    "mvp-p3claude04-01": {"stage": "preconsulting"},
    "mvp-p3claude07-02": {"stage": "preconsulting"},
    "mvp-p3claude10-01": {"stage": "preconsulting"},
    "mvp-p3claude11-01": {"stage": "registered"},
    "mvp-p3claude13-01": {"stage": "preconsulting"},
    "mvp-p3claude15-02": {"stage": "preconsulting"},
    "mvp-p3claude02-01": {"stage": "unregistered"},
    "mvp-p3claude10-02": {"stage": "unregistered"},
}

TAGS = {
    "mvp-p3claude01-01": {1: ["colloquial"], 2: ["colloquial"], 3: ["colloquial"]},
    "mvp-p3claude05-01": {1: ["ellipsis"], 2: ["ellipsis"], 3: ["ellipsis"]},
    "mvp-p3claude06-01": {1: ["context_switch", "colloquial"], 2: ["context_switch", "colloquial"],
                          3: ["context_switch", "colloquial", "negation"]},
    "mvp-p3claude07-01": {1: ["asr"], 2: ["asr"], 3: ["asr"]},
    "mvp-p3claude09-01": {1: ["colloquial"], 2: ["colloquial"], 3: ["colloquial"]},
    "mvp-p3claude12-01": {1: [], 2: [], 3: []},
    "mvp-p3claude14-01": {1: ["context_switch", "colloquial"], 2: ["context_switch", "colloquial"],
                          3: ["context_switch", "colloquial"]},
    "mvp-p3claude15-01": {1: ["asr"], 2: ["asr"], 3: ["asr"]},
    "mvp-p3claude01-02": {1: ["colloquial"], 2: ["colloquial"], 3: []},
    "mvp-p3claude03-01": {1: [], 2: [], 3: ["negation"]},
    "mvp-p3claude03-02": {1: [], 2: ["negation"], 3: []},
    "mvp-p3claude04-01": {1: ["colloquial"], 2: ["colloquial"], 3: ["colloquial"]},
    "mvp-p3claude07-02": {1: ["asr"], 2: ["asr"], 3: ["asr"]},
    "mvp-p3claude10-01": {1: ["ellipsis"], 2: ["ellipsis"], 3: ["ellipsis", "multi_intent"]},
    "mvp-p3claude11-01": {1: [], 2: [], 3: ["multi_intent", "colloquial"]},
    "mvp-p3claude13-01": {1: ["ellipsis", "negation"], 2: ["ellipsis", "negation"],
                          3: ["ellipsis", "negation"]},
    "mvp-p3claude15-02": {1: ["asr"], 2: ["asr"], 3: ["asr"]},
    "mvp-p3claude02-01": {1: ["hard_negative"], 2: ["hard_negative"], 3: ["hard_negative"]},
    "mvp-p3claude06-02": {1: ["context_switch", "colloquial", "negation"],
                          2: ["context_switch", "colloquial", "negation"],
                          3: ["context_switch", "negation"]},
    "mvp-p3claude08-01": {1: ["multi_intent"], 2: ["multi_intent"], 3: ["multi_intent", "colloquial"]},
    "mvp-p3claude09-02": {1: ["colloquial"], 2: ["colloquial"], 3: ["colloquial"]},
    "mvp-p3claude10-02": {1: ["ellipsis"], 2: ["ellipsis"], 3: ["ellipsis"]},
    "mvp-p3claude16-01": {1: ["multi_intent"], 2: ["multi_intent"], 3: ["multi_intent"]},
    "mvp-p3claude31-01": {1: ["asr"], 2: ["asr"], 3: ["asr"]},
    "mvp-p3claude05-02": {1: ["ellipsis"], 2: ["ellipsis"], 3: ["ellipsis"]},
    "mvp-p3claude07-03": {1: ["asr"], 2: ["asr"], 3: ["asr"]},
    "mvp-p3claude08-02": {1: ["multi_intent", "hard_negative"], 2: ["multi_intent", "hard_negative"],
                          3: ["multi_intent", "hard_negative"]},
    "mvp-p3claude09-03": {1: ["colloquial"], 2: ["colloquial"], 3: ["colloquial"]},
    "mvp-p3claude11-02": {1: ["colloquial", "hard_negative"], 2: ["colloquial", "hard_negative"],
                          3: ["colloquial", "hard_negative"]},
    "mvp-p3claude12-02": {1: ["hard_negative"], 2: ["hard_negative"], 3: ["hard_negative"]},
    "mvp-p3claude13-02": {1: ["ellipsis", "hard_negative"], 2: ["ellipsis", "hard_negative"],
                          3: ["ellipsis", "hard_negative"]},
    "mvp-p3claude16-02": {1: ["multi_intent"], 2: ["multi_intent"], 3: ["multi_intent"]},
}

REASON = {
    "mvp-p3claude06-01": "情景漂移：三变体分别讲腰疼、CT 楼层与手抖。已统一为同一段问路后转问母亲腰疼选科，并修正变体 3 的历史顺序。",
    "mvp-p3claude14-01": "情景漂移：三变体分别讲头晕、夜间症状与膝部。已统一为同一段退号对话后转问母亲头晕选科，并修正变体 2 的历史顺序。",
}
DEFAULT_REASON = ("情景漂移：三变体讲的不是同一件业务事。已按同一主体、同一诉求、"
                  "同一关键事实与约束重写三个变体，只改表达。")


def reason_for(family_id):
    return REASON.get(family_id, DEFAULT_REASON)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_jsonl(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in data),
        encoding="utf-8", newline="\n")


def main():
    request, old = revision._prior()
    prior = {row["id"]: row for row in old}
    if set(FAMILIES) != {row["family_id"] for row in old}:
        raise SystemExit("correction set does not match the quarantined families")
    if set(prior) != {f"{family}-{n}" for family in FAMILIES for n in (1, 2, 3)}:
        raise SystemExit("quarantined rows are not exactly the corrected families")

    candidates, raw_rows, changes, log = [], [], [], []
    for family_id in sorted(FAMILIES):
        texts = FAMILIES[family_id]
        head = prior[f"{family_id}-1"]
        for number in (1, 2, 3):
            item_id = f"{family_id}-{number}"
            before = prior[item_id]
            history = HISTORY.get(family_id, {}).get(number, [])
            row = {
                "id": item_id, "family_id": family_id, "source": SOURCE,
                "generator_model": MODEL, "policy_version": POLICY_VERSION,
                "user_input": texts[number - 1], "history": history,
                "context": CONTEXT.get(family_id, {}),
                "proposed_label": head["proposed_label"], "tags": TAGS[family_id][number],
                "review_status": "pending", "generation_batch": head["generation_batch"],
                "scenario": head["scenario"], "disposition": head["disposition"],
                "risk_trigger": None, "risk_review_status": "not_assessed",
            }
            candidates.append(row)
            raw_rows.append({key: (row["proposed_label"] if key == "proposal" else row[key])
                             for key in RAW_KEYS})
            log.append({
                "id": item_id, "family_id": family_id, "variant": number, "action": "rewritten",
                "reason": reason_for(family_id), "scenario": head["scenario"],
                "proposed_label": head["proposed_label"],
                "before": before["user_input"], "after": row["user_input"],
                "history_before": before["history"], "history_after": history,
                "generator_model_before": before["generator_model"], "generator_model_after": MODEL,
                "review_status": "pending",
            })
        group = [row for row in candidates if row["family_id"] == family_id]
        record = next(item for item in request["families"] if item["family_id"] == family_id)
        changes.append({
            "family_id": family_id,
            "previous_inputs": record["previous_inputs"],
            "revised_inputs": {row["id"]: input_fingerprint(row) for row in group},
            "reason": reason_for(family_id),
        })

    bundle = INBOX / "claude-r1"
    if bundle.exists():
        for path in sorted(bundle.iterdir()):
            path.unlink()
        bundle.rmdir()
    bundle.mkdir(parents=True)
    write_jsonl(bundle / "review_queue.jsonl", candidates)
    write_jsonl(bundle / "train-v1.jsonl", raw_rows)
    write_jsonl(bundle / "changes.jsonl", changes)
    (bundle / "provenance.json").write_text(json.dumps({
        "author": AUTHOR, "generator_model": MODEL,
        "evidence": "Every variant was rewritten in this revision so the corrected family holds one "
                    "business situation with one truthful generator model. The original first-tranche "
                    "text is preserved in the change log and diff. Variant 1 was regenerated for the "
                    "same reason: p3_revision requires one generator_model per corrected family.",
        "model_snapshot": None,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (bundle / "manifest.json").write_text(json.dumps({
        "version": "claude-r1", "source": SOURCE, "policy_version": POLICY_VERSION,
        "partition": "train-v1",
        "request_sha256": hashlib.sha256(revision._request_bytes(request)).hexdigest(),
        "files": {name: sha256(bundle / name) for name in sorted(revision.PAYLOAD)},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    RECORD.mkdir(parents=True, exist_ok=True)
    write_jsonl(RECORD / "review_queue.jsonl", candidates)
    write_jsonl(RECORD / "train-v1.jsonl", raw_rows)
    write_jsonl(RECORD / "changes.jsonl", changes)
    write_jsonl(RECORD / "revision_log.jsonl", log)
    for name in ("provenance.json", "manifest.json"):
        (RECORD / name).write_bytes((bundle / name).read_bytes())

    print(json.dumps({
        "bundle": bundle.relative_to(ROOT).as_posix(),
        "families": len(FAMILIES), "rows": len(candidates),
        "by_proposal": dict(Counter(row["proposed_label"] for row in candidates)),
        "generator_model": MODEL,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
