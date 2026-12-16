# Technical handoff for Nayang's Claude / Codex

## Project 03 joint intake · 2026-12-16

Start with the [joint report](../distillation_mvp/reports/project03_20261216/README.md), [commands](PROJECT03_JOINT.md), [reviewed file list](../distillation_mvp/reports/project03_20261216/CHANGES.md) and [task board](paper/任务分工表_下一轮.md). Prior sections below describe older cohorts.

- The CLN_jev release builds on fba0e47 and the supplier correction b1aa8c9. Publication of this engineering snapshot was authorized separately. Keep local blind-review materials and unrelated edits out of Git.
- Current replay is `distillation_mvp/runs/project-03/replay-r1-20261216`. Run `python -B -S -X utf8 -m distillation_mvp.p3_offline --current --output distillation_mvp/runs/project-03/next-replay` in a new directory. The verified overlay and log are in sibling `clean-publish-20261216`. 26 deterministic artifacts matched, 65 clean tests passed. All 139 distinct local CPU tests have passing evidence including two successful standalone checkpoint retries after an exit fault.
- GPT 108 and Claude-side 36 entered the offline queue. 72 remain quarantined by family. No new training labels. The corrected bundle is internally claude-r1. Recompute the v2 request, verify the supplier log and v3 evidence. 20 variant-1 inputs were attributed to another model with identical fingerprints. Preserve all historical receipts. Use [followup.json](../distillation_mvp/reports/project03_20261216/followup.json) for the 24 unresolved families, including one awaiting risk review.
- Active blind issuance lives under `distillation_mvp/runs/project-03/joint-r1-20261216`. The 36 GPT agent reviews of MiniMax rows are in a0d3/results. GPT 108 same-model reviews revalidated from acceptance-20261216/9d6f appear in supplementary. For GPT 108 cross-model review e5c4/public has three unsent handouts. Only one anonymous child folder per fresh reviewer. Keep private mappings and old reports out of reviewer contexts. Never mix returns from different issuances. Replay directories are for verification only.
- No paid calls, formal training or changes to held-out data. Nayang must authorize future pushes, review routing, campaign budget, generation, training or final evaluation. Dev-v2 is plan only. R2 lacks five situation fields for every family and duplicates G2. Keep the 100-singleton legacy packager separate.

Handoff date: 2026-11-24. Repository owner: terrense. Nayang is the incoming project lead.

## Track A continuation point — 2026-12-07

Track A is the immediate delivery path. Use the [MVP runbook](../distillation_mvp/README.md), frozen policy and evaluation files. Codex or Claude authors synthetic queries. JEV predictions become single-teacher pseudo-labels after checks. Use Qwen3-8B QLoRA for E1–E3 and the original short-prompt model for E0. Nayang authorizes the five-request JEV smoke test, scale-up budgets and GPU use separately.

Track B owns independent human references, external sites, calibration, the research protocol, the manuscript and clinical review. Track A engineering and teacher-agreement evaluation proceed with their own inputs and gates. Earlier runs and approvals keep their original scopes.

## Track B annotation continuation recorded in December 2026

- The [local annotation platform guide](ANNOTATION_PLATFORM_ZH.md) covers the browser-based blind labeling workflow, SQLite recovery, packet intake, verification, and follow-up tasks. Launch `start_annotation.bat` from the repository root and load the current 156-record blind packet.
- [2026-12-03 annotation intake progress](paper/进度报告_20261203_标注接收.md) records the CLI hardening and current packet check. No eligible second-side return or receipt was found in this checkout. M.1 still needs actual return evidence. The intake diagnostic can use an eligible subset without waiting for the 22 new scenes.
- [2026-12-02 progress](paper/进度报告_20261202.md) and [lead-side decisions](../实验准备/reports/lead_decisions_20261202.md) record the latest data preparation. The [task table](paper/任务分工表_下一轮.md) owns live dependencies and assignments. Recheck working files and authorizations when resuming.
- The lead-side packet contains 156 pending Agent suggestions from `agent-as-nayang-primary-2026-12-02` and 22 new scenarios. The second-side packet had no returned labels on 2026-12-02. Canonical contains 156 synthetic candidates, all pending and unassigned. Human gold remains zero on the dated evidence. The first-pass 156/156 agreement is with proposals. It is not an independent validation. The manuscript is v0.3.
- The rules-only [second annotator briefing](../实验准备/SECOND_ANNOTATOR_BRIEFING_ZH.md) is the only briefing to pair with the second-side packet. The former briefing and the full internal guide contained verbatim packet examples and answer material. Prior recipient exposure is unknown. Nayang records exposure before a blind-agreement denominator is accepted. Never infer exposure or independence from a file timestamp alone.
- The current merge CLI separates diagnosis from human approval. Unknown, Agent or mixed provenance and `--partial-diagnostic` cannot emit approved records. Formal merges require both human source declarations, explicit distinct identities, and any existing packet identities to agree. Declarations record verified provenance and do not replace receipts or independent human judgement. Escalation remains separately reviewed.
- F1–F6 and the semantic-cluster decision were recorded on 2026-12-02. The older protocol's open scope field is a dated preparation snapshot. The approved working rubric and group decisions are in the guide and decision log. Changing the protocol or a formal split requires explicit authorization.
- Start from [jev-project-advance](../.agents/skills/jev-project-advance/SKILL.md) for routine work. Until both real labeling and source requirements are met, packet quality checks, local regressions, and evidence-backed documentation remain available.

## Goal and scope

Build a small, reliable Chinese hospital intent router. The four labels select workflows, not diagnoses. Build a traceable distillation dataset, then evaluate whether Qwen3-8B SFT improves on short prompting and compact classifiers. Do not assume 8B or a sophisticated KD objective must win.

The current work is data/experiment preparation. The owner previously reserved actual training/deployment for later; do not start either just because training scripts are present.

## Directory map

| Path | What it contains |
|---|---|
| root Python files | First working annotation/prediction/splitting/export pipeline and optional future QLoRA runner |
| config/ | Root hospital-intent-v0.2-draft policy and candidate-generation prompt |
| data/handoff_v0.2/ | 156 candidates, teacher references, old blind review packets, manifest |
| data/pilot_* and reports/ | Frozen v0.1 development runs, raw probabilities, provisional scores, format fixtures |
| 实验准备/ | Newer research schema, action-aware annotation, calibration, statistics, acquisition and CPU baseline entry point |
| 实验准备/data/annotation_*.v1.jsonl | Preferred new human-review packets, opaque ids, no teacher answers |
| 实验准备/sources/ | User-provided research material and visible shared-chat snapshot |
| business_context/hgdoctor_intent_snapshot/ | 13-file read-only snapshot of the original intent module/API/config |
| archive/originals/ | Exact user-supplied ZIP and review |
| archive/prior_deliveries/ | Historical ZIP deliveries, not the current working instructions |
| audit/ | Upload scope, hashes and restored binary provenance |

## Policy versions and their scope

- `jev-mvp-f1f6-v1`: frozen Track A hard-label policy, with separate clarification and risk challenges. [Policy file](../distillation_mvp/policy.json)

- `hospital-intent-v0.1-draft`: frozen pilot. It incorrectly treated isolated fragments asother; retain only as history.
- `hospital-intent-v0.2-draft`: root pipeline; isolated fragments are kept in a clarification pool instead ofother.
- `care-prep-v1`: research records. Labels remain triage/preconsult/info/other, with separate secondary intents, action, evidence and review state. Imported teacher labels are references; human labels remain null until review.

`GUIDANCE/PRECONSULT/SERVICE/OTHER` in the manuscript map to `triage/preconsult/info/other`. Do not interpret physical directions to a named clinic as triage.

## Known state on 2026-11-24

156 candidates at handoff; zero approved human gold. 153 associated Jev vectors pass structural validation; none is independently calibrated/approved for soft KD. 97 reported vectors are exact one-hot; add hard-label and entropy/smoothing controls before claiming dark-knowledge gains.

The 2026-11-18 Jev endpoint returned `jev-1.14.0`. An immutable upstream revision was not verified. The last recorded balance11844 is historical. Do not claim current key health or credit balance without a new explicit bounded call.

The existing local model used for pilot comparisons was Qwen3-VL-8B-Instruct. The desired student is text Qwen3-8B. The generator self-label, local classifier vote and ChatGPT-authored proposal are distinct provenance signals, not three independent gold annotators.

The 32-example comparison was assistant-authored development data. Original system matched25/32, short classifier32/32, Jev32/32; all are provisional and must not become headline evaluation. Old/new paths also differ in supplied workflow state and output responsibility.

## Resume plan recorded on 2026-11-24

1. Run both offline suites and data validation; preserve outputs under a new run id rather than overwriting historical reports.
2. Help Nayang and a second human label156 examples, add44 independent cases, adjudicate200 and freeze scope. Agent suggestions must not be represented as human labels.
3. Resolve personal-medication/general-medical-QA scope, external site, real time cutoff and professional escalation review. Keep unavailable test partitions empty and explicitly blocked.
4. Create a training-only candidate pool and source/semantic-family ledger. Existing60 generated records are quarantined, not accepted volume.
5. Measure teacher quality on training-side human gold, then scale bounded labeling. Separate candidate counts, accepted pseudo labels, human labels, judgment counts and money.
6. Once Nayang requests model experiments, use the run matrix and fixed data/teacher budgets. Supply complete class probabilities and checkpoint fingerprints for calibration; raw generated labels alone do not support soft KL or risk-coverage analysis.

## Credential handoff

The live key must not be in Git history. Repository Actions Secret name: `JEVSTATION_API_KEY`. `docs/CREDENTIALS.md` explains the manual workflow and local setup. Secrets are not readable back from GitHub; do not invent a retrieval mechanism or print them into an artifact. No automatic workflow spends credits.

The old generator can use an existing hgdoctor Docker service, but Nayang does not need that service for offline checks. For new generation use her own configured compatible model. No GPT key is included.

## Model and material caveats

- Original hgdoctor code bundled classification, symptom extraction, question splitting and reply generation in ~11,968-character prompts. A short classifier is a baseline; deleting old downstream extraction without adapters would break the product.
- The source `.docx` on the original workstation was protected/opaque. A valid58343-byte Word file was recovered directly from the owner's original ZIP. Keep the protected copy only for provenance; do not replace the restored Git object with a `%TSD` file.
- Original manifests describe historical snapshots. `audit/UPLOAD_MANIFEST.json` describes this handoff. A changed restored Word binary can legitimately differ from a historical snapshot hash.
- No repository-wide license was inferred from public visibility. Keep source attribution and do not add a blanket license over third-party research material without an owner decision.

## Progress after this handoff

2026-12-01, one session of offline preparation work was completed. The offline suites were re-run and still pass (8 root pipeline checks, 35 preparation checks, clean data validation), recorded under a new run identifier without overwriting earlier reports. The source and semantic-family ledger named in the historical resume plan item 4 now exists, together with a training-side candidate pool and a human duplicate-review queue. The ledger found that the 156 candidates cover 128 scenario families and that one utterance occurs in five records across two families, which blocks a partition freeze until a human confirms the shared semantic cluster. A read-only audit of the historical teacher references was added; 153 complete class vectors exist, 97 are exactly one-hot, none is calibrated on human gold, and the two historical policy batches do not overlap. The manuscript draft was updated to v0.2 with these findings.

Read `docs/paper/进度报告_20261201.md` for the status board and the open blockers, `docs/paper/任务分工表_下一轮.md` for the current task split, and `docs/ENVIRONMENT_NOTES.md` for the workspace's transparent document encryption behavior.

2026-12-02, a second session closed the four P0 decisions the project lead had held: the shared semantic cluster for the utterance "三天了" is confirmed, the single teacher-versus-proposal disagreement is adjudicated, and the personal medical question boundary is now written as rule F1. The rubric is frozen in `实验准备/ANNOTATION_GUIDE.md`, a first pass of Agent suggestions for all 156 candidates was completed on the lead side and stored per decision in `实验准备/decisions/first_pass_nayang.v1.json`, and 22 new scenarios restore the class balance. The second annotator works from `实验准备/SECOND_ANNOTATOR_BRIEFING_ZH.md` and has not returned yet, so no record is human approved and no annotator agreement figure exists. The first pass was produced by an AI agent under the owner's direction and must never be described as an independent human reference. The manuscript is at v0.3.

Read `docs/paper/进度报告_20261202.md` for the current board, `实验准备/reports/lead_decisions_20261202.md` for the reasoning behind each decision, and `docs/paper/任务分工表_下一轮.md` for the current task split.


## Historical evidence moved out of standing instructions

| Date and scope | Recorded fact | Evidence |
|---|---|---|
| 2026-11-18 Jev usage | 155 historical data labels plus one connectivity test, 156 credits. Last recorded balance 11,844 on 2026-11-18, with no live balance claim | [Dated snapshot](HANDOFF_STATUS_20261124.json), [original results](../reports/RESULTS.md) |
| 2026-11-18 development | 32-case development comparison and 119-case candidate consistency are development or teacher-agreement evidence. 78 v0.1 teacher-consensus samples are weak-label pre-screening | [Original results](../reports/RESULTS.md), [Dec 1 evidence table](paper/进度报告_20261201.md) |
| 2026-11-24 handoff | 156 synthetic candidates, zero human gold, 153 linked full vectors with 97 exact one-hot and no human-gold calibration. Eight root checks and 35 research checks had passed then | [Dated snapshot](HANDOFF_STATUS_20261124.json), [upload manifest](../audit/UPLOAD_MANIFEST.json) |
| 2026-11 handoff and 2026-12-01 review | Legacy local model was `Qwen3-VL-8B-Instruct`. The planned student is text `Qwen3-8B`. No configured GPT batch API is recorded in the preparation protocol. The Qwen3-8B SFT, clinical validation and production deployment had not run. All 25 planned run metrics were empty | Protocol and registry in [experiment preparation](../实验准备/), [Dec 1 progress](paper/进度报告_20261201.md) |
| 2026-12-01 and 2026-12-02 work | Preparation reruns, candidate deduplication and teacher audit, adopted rubric, first-pass Agent provenance and open human dependencies | [Dec 1 progress](paper/进度报告_20261201.md), [Dec 2 progress](paper/进度报告_20261202.md) |

`TASKS_你和娜样.md`, `WORKFLOW_你和娜样.md` and [the research design matrix](../实验准备/TASK_MATRIX.md) preserve historical plans or experimental requirements. Use the current task table for people and queues. Older progress reports keep their original as-of state. The Dec 2 description of the second-side return as the only blocker applies to the next diagnosis step. Formal evaluation still requires human provenance, adjudication and split approval.

## Collaboration validation on 2026-12-03

Eight root and 35 research tests passed. Candidate contract validation reported zero schema errors and zero cross-split findings on the current unassigned data. Canonical, both annotation packets and the official results registry retained their SHA-256 fingerprints. The separate briefing contains no normalized packet utterance of six or more characters. The evidence is in `reports/local_runs/20261203-collaboration/verification.json` on the working machine.

A fresh-context subagent independently read the workflow. With a hypothetical returned 156-record human packet, source receipt, missing 22 new scenarios and one changed fingerprint, it identified M.0 and the eligible portion of M.1–M.3, kept formal data gated by actual provenance, and left P.1/P.2 gated. No actual annotation or experiment data was changed by the scenario.

Official isolated skill validator exit code 0. Isolated application discovery result `discovered`. Workspace discovery recheck `not_discovered`. The local app server found the intended skill path but could not register the working file. The recheck and raw header are recorded in the verification JSON. The cold-start test used a direct read of the skill. Use the direct path until the managed environment presents the file as readable UTF-8.

## Annotation intake verification on 2026-12-03

Working-tree base was `90dc5a8`. Root tests passed (8), research tests passed (38), and both the synthetic roleplay and context ablation entrypoints ran successfully. Candidate validation was clean. The live-file diagnostic returned 0 paired votes, 0 approvals and 156 pending records. Canonical, both annotation packets and the formal results registry retained their SHA-256 fingerprints. Run evidence is in `reports/local_runs/20261203-annotation-intake/20261203T022953703656Z/verification.json` on the working machine. No formal experiment result was added.

## First-pass review and second-annotator handover on 2026-12-04

Working-tree base was `8f80e61`. The project lead's first annotation pass had been produced from
scenario-family templates, so the review re-read all 156 records individually instead of taking the
20-sample spot check the task table allowed, and recorded a reason for every label. The review found
no label change, but it rewrote the evidence from whole-utterance citations to 201 minimal spans that
point at the deciding text, and it marked 22 boundary records for the second annotator to judge
independently. Two of those records settled a policy reading: "我已经挂号了，肚子疼了三天" and
"我挂好号了，近一个月老是反酸" are not "only a symptom", so the triage default does not apply and the
preconsult label definition does.

`review_status` stays `pending` on all 156 records. A review performed by the same side that produced
the first pass cannot supply the second independent human judgment the protocol requires, so human gold
remains zero and the packet records both agent identities.

The second annotator's handover package is in `实验准备/handover/`: their own packet, byte-identical
to `data/annotation_you.v1.jsonl` and to the 2026-11-24 handoff version, plus the answer-free rule
briefing. A machine check found zero candidate utterances of eight or more characters and zero history
turns of ten or more characters in the briefing, and no sample-adjudication table. `DELIVERY_RECORD.md`
records the file sizes, hashes, the un-delivered materials and why, and the source flags the receiving
merge must declare.

The hardened intake diagnostic over the two real packets returned 156 records, 0 approvals, 0 paired
votes and every record unresolved as `incomplete_or_disagreement`, which is expected while the second
side is empty. Declaring the lead side as `agent` keeps the two passes from ever counting as two
independent human judgments. Root tests passed (8), research tests passed (38), candidate validation was
clean, and the two synthetic regressions reproduced the same model fingerprints and calibrated metrics.
Canonical candidates, the second-side packet and the formal results registry retained their SHA-256
fingerprints. No teacher call, no training run, no deployment.

Read [the 2026-12-04 progress report](paper/进度报告_20261204_首遍复核与交付.md) for the full record.

## Owner source declaration, label freeze and first gold baseline on 2026-12-04

The project owner ruled that the project lead is the accountable annotator for the Nayang-side work and that both passes
are submitted as human source. The ruling is stored as a written declaration at
`实验准备/decisions/human_source_declaration.v1.json`, which also records how each pass was actually produced and states
the independence limit: two procedures under one accountable annotator, where the second knew the first, is an intra-rater
test-retest figure and not inter-rater agreement.

The merge gained a `--test-retest` mode for this case. It requires both sides declared human and a written declaration
file, refuses to run without one, and embeds the declaration hash plus the independence statement into every approved
record. With both sides declared agent the guard still holds: zero approvals and null agreement statistics.

The 156 approved records were frozen and split by scenario family with the one confirmed semantic cluster kept
indivisible. Every fold carries an exact per-class quota, no family spans a fold and the cross-fold leakage audit is
empty. The folds are train_gold 96, dev_calibration 22, dev_policy 19 and test_iid 19, which is far below the protocol
budget of 2,000 and 600; the deviation is recorded with its consequence.

The first gold-label CPU baseline ran through the protocol chain: fit on the training fold, temperature on the calibration
fold, routing threshold on the policy fold, score the held-out fold once. The held-out fold gives accuracy 0.579, macro
F1 0.568, action and workflow accuracy 0.421 on 19 records, with a fitted temperature of 0.250 and NLL falling from 1.080
to 0.839. These are small-sample first measurements on a 19-record fold. They locate the starting point and show which
errors the lexical model makes; they cannot rank methods, support a claim about distillation, or say anything about
clinical behaviour, an external hospital, a later time period, or safety. There are no clinician-reviewed safety labels,
so the safety columns are absent rather than zero.

Root tests passed (8), research tests passed (38), candidate validation was clean, and both synthetic regressions
reproduced the same model fingerprints and calibrated metrics. No teacher call, no training run, no deployment.

Read [the 2026-12-04 progress report](paper/进度报告_20261204_首遍复核与交付.md) for the full record.
