"""Build the Dev-v2 refinement as a separate file.

The signed matrix at reports/project03_20261215/dev_v2_scenario_matrix.json is
pinned by SHA-256 inside distillation_mvp/p3_dev_v2.py, so it must not change.
This script derives the refinement from the signed matrix and writes it next
to it, keeping every key p3_dev_v2 reads (family, class, topic, covers) so the
refinement is a drop-in replacement once the pin is updated.

    python scripts/build_devv2_refine.py
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIGNED = ROOT / "distillation_mvp/reports/project03_20261215/dev_v2_scenario_matrix.json"
# Codex owns dev_v2_scenario_matrix_r2.json; this refinement writes its own file so
# the two never collide.
OUT = ROOT / "distillation_mvp/reports/project03_20261217/dev_v2_scenario_matrix_refined.json"
PIN = "a30f1a92cfb576b071e4be4656cc4c075a1fc5069f787fffff517aeaee17cc04"

# family -> (subject, request, facts, constraints, variant_axis)
SITUATIONS = {
    "triage_consultation_purpose": (
        "本人", "没有症状，只说想做一项检查或评估，想知道该挂哪个科",
        "就医目的是某项检查或评估，无症状描述", "没有已挂号记录",
        "变体 1 直接问；变体 2 先说生活背景再问；变体 3 说清目的并问该挂哪一科"),
    "triage_specialty_split": (
        "本人", "同一个发现可能归两个科室，问该挂哪个",
        "同一项检查发现，科室归属有争议", "已拿到报告",
        "变体 1 列出两个科室问；变体 2 先说报告结论再问；变体 3 转述医生说法再问"),
    "triage_age_band_route": (
        "本人或家属", "同一不适在不同年龄段走不同通道，想知道怎么挂",
        "患者年龄与该年龄段的通道规定", "带患者本人或代问",
        "变体 1 说年龄问；变体 2 先说碰到的情况再问；变体 3 转述家人的情况问"),
    "triage_second_opinion_route": (
        "本人", "拿着外院的报告，想在本院重新选一个科",
        "外院报告在手，原先看的科不合适", "尚未在本院挂号",
        "变体 1 说有报告问挂哪科；变体 2 说外院建议再问本院；变体 3 说跑了两个地方问"),
    "triage_dental_vs_ent": (
        "本人", "同一处不适可能属于口腔或耳鼻喉，问该看哪个",
        "咀嚼或张口时出现的响声与不适，位置在耳前或颌下", "尚未挂号",
        "变体 1 描述动作后问；变体 2 说自己分不清问；变体 3 转述家人说法问"),
    "triage_symptom_negation_route": (
        "本人", "先否定一个症状再给出真实症状，问挂哪个科",
        "先排除一个症状，随后描述真正的症状", "尚未挂号",
        "变体 1 先否定再问；变体 2 纠正自己说错再问；变体 3 口误后改正再问"),
    "triage_purpose_switch_route": (
        "本人", "先说要挂号，随后改成要问该挂哪个科",
        "挂号念头被自己放弃，问题转为选科", "还没有挂号动作",
        "变体 1 直接改口；变体 2 说算了再问；变体 3 说先不挂问别的"),
    "triage_companion_symptom_route": (
        "陪诊家属", "替患者转述症状去选科",
        "患者说不清或说不全，家属代述症状", "患者本人在场但不主导",
        "变体 1 家属直接转述问；变体 2 家属说患者讲不清问；变体 3 家属边说边解释问"),
    "triage_rare_dept_route": (
        "本人", "想去一个冷门专病门诊，问该挂哪个",
        "长期困扰的少见问题，对应专病门诊", "需要长期随访",
        "变体 1 报病名问；变体 2 描述困扰问；变体 3 说跑过别的科问"),
    "preconsult_outside_report_import": (
        "本人", "把外院的报告或影像登记进就诊记录",
        "手上有外院资料，想让接诊医生看到", "已在本院挂号",
        "变体 1 说有资料要导入；变体 2 描述资料种类问怎么填；变体 3 说怕医生看不到问"),
    "preconsult_medication_list": (
        "本人", "把在吃的药列成清单放进就诊记录",
        "长期在用的几种药，含外院开的", "已挂号",
        "变体 1 直接报药名请记录；变体 2 说记不下请帮忙列；变体 3 说怕漏说请记全"),
    "preconsult_family_history_add": (
        "本人", "补充家族史到就诊记录",
        "直系亲属有同病史", "已挂号",
        "变体 1 直接补一句；变体 2 说家里人也有请加上；变体 3 补充完问要不要加"),
    "preconsult_pregnancy_context": (
        "本人", "补充妊娠或哺乳情况到就诊记录",
        "当前处于妊娠或哺乳期", "已挂号",
        "变体 1 直接说明；变体 2 说家里不知道要不要写；变体 3 说完问医生会不会影响用药"),
    "preconsult_timeline_contradiction": (
        "本人", "发现自己记的时间线前后矛盾，要改",
        "同一症状的起病时间在两次记录里不一致", "已挂号",
        "变体 1 直接说记错了改；变体 2 说越想越不对；变体 3 说和医生说过的不一样"),
    "preconsult_short_admin_answer": (
        "本人", "回答就诊前记录里夹带的行政提问，然后继续补病情",
        "助手先问了取药或报到之类的事，用户答完再补症状", "处于预问诊流程",
        "变体 1 只答行政问题；变体 2 答完顺带说症状；变体 3 答完问要不要记"),
    "preconsult_switch_to_admin": (
        "本人", "补到一半改问一件行政事",
        "就诊前记录已经填了一部分", "处于预问诊流程",
        "变体 1 说等一下先问一件事；变体 2 说这个先记着问别的；变体 3 说先不管那个问号"),
    "preconsult_photo_evidence_log": (
        "本人", "把照片或录音登记成就诊记录的一部分",
        "手上有能说明症状的照片或录像", "已挂号",
        "变体 1 说有照片要登记；变体 2 说照片能不能给医生看；变体 3 说照片怎么标日期"),
    "preconsult_form_correction": (
        "本人", "更正就诊前表单里填错的字段",
        "某一栏填错或填反了", "处于预问诊流程",
        "变体 1 指名哪栏填错；变体 2 说手滑填到别的栏；变体 3 说当时记错了"),
    "info_specialty_booking_route": (
        "本人", "了解专病门诊的预约方式与前置条件",
        "专病门诊需要转诊单或有配额限制", "尚未挂号",
        "变体 1 问怎么约；变体 2 说被告知要转诊单问；变体 3 问有没有名额"),
    "info_insurance_filing": (
        "本人", "了解异地就医备案或门诊特殊病备案怎么办",
        "涉及异地或特殊病种，参保地不同", "准备就诊",
        "变体 1 问备案怎么办；变体 2 说跑了窗口没弄成问；变体 3 问带什么材料"),
    "info_companion_credential": (
        "陪诊家属", "问代办需要哪些证件和证明",
        "替亲属办理，证件在本人手上", "患者本人不能来",
        "变体 1 问带什么；变体 2 说上次被退回来问；变体 3 问监护关系证明怎么开"),
    "info_ward_visit_pass": (
        "本人或家属", "问探视凭证或陪护登记怎么办",
        "要进住院部探视或陪护", "住院部与门诊流程不同",
        "变体 1 问要不要登记；变体 2 问在哪办；变体 3 问一次能进几个人"),
    "info_auxiliary_service": (
        "本人或家属", "打听院内的便民服务（轮椅借用、翻译、志愿者引导）",
        "需要轮椅或语言协助等具体服务", "人在院内",
        "变体 1 直接问服务处；变体 2 说找不到问在哪；变体 3 说需要帮忙问下"),
    "info_payment_exception": (
        "本人", "处理退费、押金或票据补打等异常分支",
        "存在一笔未走完的支付或缺失的票据", "已完成部分缴费",
        "变体 1 说钱没退回来问；变体 2 说票据丢了问；变体 3 说押金怎么退问"),
    "info_no_administrative_word": (
        "本人", "用不含行政词汇的方式表达行政诉求",
        "要去办一件院内的事，但不说挂号缴费窗口这些词", "人在院内或准备到院",
        "变体 1 用位置问法；变体 2 用保管问法；变体 3 用经手问法"),
    "info_cross_campus_process": (
        "本人", "问院区之间的流程差异",
        "有两个院区，流程不完全一样", "去的是非本人常去的院区",
        "变体 1 问另一院区怎么办；变体 2 说上次跑错地方问；变体 3 问能不能在另一个院区办"),
    "other_medical_term_explain": (
        "本人", "要求解释一个医疗术语",
        "在单据或报告上看到一个不认识的词", "没有就诊安排",
        "变体 1 问词义；变体 2 问在报告里什么意思；变体 3 说看着别扭问"),
    "other_self_diagnosis": (
        "本人或家属", "描述自己的情况后问是不是某个病",
        "描述了一个具体部位的不适，拿它去套某个病名", "没有就诊安排",
        "变体 1 直接问是不是；变体 2 先描述再问；变体 3 说像不像"),
    "other_dosage_question": (
        "本人", "问某个药怎么吃、吃多少",
        "手里有药名或药盒", "没有就诊安排",
        "变体 1 问一天几次；变体 2 问饭前还是饭后；变体 3 问漏了要不要补"),
    "other_treatment_decision": (
        "本人或家属", "问要不要做某个治疗或怎么选方案",
        "面临一个治疗选择，心里犹豫", "没有就诊安排",
        "变体 1 直接问要不要做；变体 2 问两个做法怎么挑；变体 3 说家里人意见不一问"),
    "other_lab_value_reading": (
        "本人", "拿一张化验单问某个数值高意味着什么",
        "手里有一张单子，某个箭头或数字异常", "没有就诊安排",
        "变体 1 问这个数高不高；变体 2 问箭头什么意思；变体 3 问严重吗"),
    "other_non_clinical_writing": (
        "本人", "写一件与医院无关的文本",
        "要写的东西和看病完全无关", "在医院但不涉及就诊",
        "变体 1 直接说写什么；变体 2 说不写正文只起个标题；变体 3 说写完再帮我改"),
    "other_negated_scope": (
        "本人", "先排除医院的事，再提一个范围外请求",
        "先说不是看病的事，后面才说真正想问的", "在医院",
        "变体 1 先否定再问；变体 2 说医院的事先放放；变体 3 说我不问这个了问别的"),
    "other_nested_clinic_question": (
        "本人", "问一个用了医院词但不在医院业务内的问题",
        "门诊、挂号一类词出现在非就诊语境里", "与就诊无关",
        "变体 1 问词义用法；变体 2 问小说里怎么写；变体 3 问宠物诊所在算什么"),
}


def main():
    signed = json.loads(SIGNED.read_text(encoding="utf-8"))
    families = []
    for entry in signed["families"]:
        name = entry["family"]
        if name not in SITUATIONS:
            raise SystemExit("missing situation spec for " + name)
        subject, request, facts, constraints, axis = SITUATIONS[name]
        families.append({**entry, "subject": subject, "request": request, "facts": facts,
                         "constraints": constraints, "variant_axis": axis})

    refined = {
        **signed,
        "families": families,
        "design_version": "dev-v2-r2",
        "design_date": "2026-12-16",
        "supersedes": "dev_v2_scenario_matrix.json (r1, 2026-12-15), which stays pinned and unchanged",
        "revision_basis": "The Claude tranche-1 correction on 2026-12-16 showed that a family must hold "
                          "one business situation. The r1 design named a scenario per family but left "
                          "the variant axis open, which is how 32 families drifted. Every family here "
                          "fixes the subject, the request, the key facts, the constraints and the "
                          "variant axis. Keys read by p3_dev_v2 (family, class, topic, covers) are kept.",
        "family_rule": {
            "one_situation_per_family": "All three variants describe the same business situation: same "
                                        "subject, same current request, same key business facts, same "
                                        "constraints.",
            "variant_axis_only": "Variants may differ in register, sentence shape, length, ordering of "
                                  "facts, how much the speaker narrates, and whether the same request "
                                  "is volunteered or asked.",
            "forbidden": [
                "swapping the symptom or the department between variants",
                "adding a second intent that belongs to a different situation",
                "changing the constraint that decides the intent",
            ],
            "near_duplicate_ceiling": 0.80,
            "near_duplicate_measure": "character bigram Dice on turn and dialogue, the repository threshold",
            "tags": "Tags describe what a row actually contains. A tag is never added to balance a class.",
        },
        "gates": [
            # the signed matrix already uses G1..G4; the family-situation gate is G5
            *signed.get("gates", []),
            {"id": "G5", "name": "family_situation",
             "pass": "every family holds one situation across its three variants; no variant swaps "
                     "symptom, department, request or constraint",
             "note": "This is the gate the Claude tranche-1 data failed. It has to be checked by "
                     "reading, not by script."},
        ],
        "adoption_note": "p3_dev_v2.py pins the signed matrix by SHA-256 in MATRIX_SHA256 and reads "
                          "family/class/topic/covers. Adopting this refinement needs the pin updated "
                          "and the path pointed here. The signed matrix was not modified.",
    }
    OUT.write_text(json.dumps(refined, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")

    digest = hashlib.sha256(SIGNED.read_bytes()).hexdigest()
    print(json.dumps({
        "signed_sha256": digest,
        "signed_unchanged": digest == PIN,
        "refined": OUT.relative_to(ROOT).as_posix(),
        "refined_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "families": len(families),
        "rows": sum(entry.get("rows", 3) for entry in families),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
