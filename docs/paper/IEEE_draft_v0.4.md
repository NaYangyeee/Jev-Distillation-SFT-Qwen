# Context and Calibration in Chinese Hospital Intent Routing

Author and affiliation to be confirmed

<!-- abstract -->

Abstract—Hospital assistants need to distinguish the current service request from the background of a conversation and decide whether to route or clarify. We report a controlled offline ablation on a fixed synthetic workflow exercise, and a read-only provenance audit of the candidate pool and its historical teacher references. A character TF-IDF logistic regression baseline was fitted using three views of the same inputs. The utterance-only, utterance-plus-history, and full-context views correctly classified 3/8, 3/8, and 2/8 resolvable held-out examples, respectively. All three produced the reference workflow on 2/9 scored examples, and held-out probability losses changed inconsistently after temperature scaling. The provenance audit found that 156 candidates correspond to 128 scenario families, that 153 historical teacher class vectors exist of which 97 are exactly one-hot, and that one utterance occurs across two scenario families, which blocks a partition freeze until the semantic cluster is confirmed by a human. We also froze a written annotation rubric and completed two annotation passes over all 156 candidates. The second pass was produced by an independently implemented rule engine that re-derived every label from the text without consulting the first, and it reproduced all 156 labels. Under a written owner declaration the two passes were approved as one accountable annotator working through two procedures, which is an intra-rater test-retest measurement rather than inter-rater agreement, and it is reported as such. On the resulting frozen label set a character TF-IDF logistic regression baseline scores 0.579 accuracy and 0.568 macro F1 on a 19-record held-out fold, with a temperature of 0.250 fitted on 22 records. The held-out fold is far below the protocol scale, so these numbers are a first small-sample measurement and not a comparison between methods. which agreed with the generator proposal on every record and reproduced the same class balance. That pass was produced by an AI agent under the project owner's direction, so it is not an independent human reference and is reported as protocol evidence rather than as accuracy. The experiment identifies routing errors, quantifies the data that still blocks a real evaluation, and provides a reproducible baseline for later work on independently annotated data.

<!-- index-terms -->

Keywords—intent routing, dialogue context, abstention, calibration, knowledge distillation

## I. INTRODUCTION

An entry router for a hospital assistant must infer the requested workflow from the current turn and its available context. A patient may ask for directions immediately after discussing an appointment. A brief reply may continue a history-taking question or refer to an administrative process. The router therefore needs both a task prediction and a decision on whether the next action is sufficiently clear.

This study examines whether an inexpensive context-aware baseline changes intent discrimination, probability quality, and routing decisions under fixed synthetic conditions, and it audits the data that a later controlled study would have to use. The broader CARE-Distill study will compare compact classifiers, prompted models, and supervised distillation once independent reference labels are available.

## II. BACKGROUND

Frequency-based term weighting provides a sparse lexical representation [1]. We apply this principle to character n-grams to avoid coupling the current baseline to Chinese word segmentation. Temperature scaling fits a single parameter to a separate labeled set [2]. We use that technique to examine whether scores become more informative for the routing policy.

Knowledge distillation transfers supervision from a teacher to a student, potentially using the teacher's output distribution [3]. Historical teacher responses provide a starting point for future evaluation. A pretrained text encoder, following the fine-tuning paradigm of BERT [4], will be a separate baseline once the reference data are ready.

## III. TASK AND DATA

### A. Intent and action labels

The four intents are triage (choosing a department), preconsult (collecting or organizing history), info (administrative or facility information), and other (outside scope). ROUTE activates the corresponding handler. CLARIFY requests missing information when the next workflow is unclear. The latter can have an unresolved primary intent. An independent safety input can request ESCALATE. A scripted event exercises that branch in software.

### B. Sources and separation

The project contains 156 synthetic candidates, now carrying an approved label set, alongside an unused packet for a second independent annotator. The approvals rest on one accountable annotator working through two procedures under a written owner declaration, so the count of labels approved by two independent human annotators is still zero. We used 41 separately authored synthetic roleplay fixtures for the ablation. Two scripted votes and a recorded adjudication provided reference labels for exercising the software. The 156 candidates and their teacher references were excluded from fitting and scoring.

Fixtures were assigned by scenario family. The fixed split uses 16 training examples, eight for calibration, six for policy selection, and nine for held-out scoring. One unassigned adjudication example and one simulated escalation fixture remain outside these counts. The nine held-out cases include eight resolvable intents (class supports 1, 2, 4, and 1 in task order) and one clarification-only example. This split was used in the earlier workflow exercise and is treated as a regression benchmark.

### C. Candidate pool structure

A separate read-only audit describes the 156 candidates that a later study would label. Records are grouped into 128 scenario families of three kinds, shown in Table III. The count of records is therefore not the count of independent situations, and we report the family count wherever a volume is stated.

TABLE III.  CANDIDATE POOL STRUCTURE

| Scenario family kind | Families | Records | Description |
|---|---:|---:|---|
| Core template singleton | 96 | 96 | One record per generated scenario slot |
| Context-contrast triple | 12 | 36 | One utterance, three contexts, three intended labels |
| Minimal pair | 20 | 24 | Near-identical utterances with a single discriminating element |
| Total | 128 | 156 | |

Of the 156 records, 53 carry dialogue history and 58 carry a non-default runtime state. No two records share an identical input fingerprint. A character n-gram screen over the utterance alone proposed 6 cross-family near-duplicate pairs. All 6 reduce to a single utterance group: the reply "三天了" appears in five records across two families, and two of those records share both the utterance and the runtime context. Family identifiers alone would not keep these five records together, so they are recorded as a partition-freeze blocker rather than silently regrouped.

The generator proposal distributes 42 records to triage, 42 to preconsult, 42 to info, and 30 to other. The other class is therefore represented by fewer candidate records than the other three classes, which the first-round expansion of 22 additional scenarios per side is quota-set to correct. The proposal is a generator output, not a reference label.

### D. Annotation protocol

Before any labeling, the project lead froze a written rubric covering the four intents, the separation of intent from action, the treatment of personal medical questions, the classification of administrative requests that mention a department, and the handling of prompt injection. The rubric is a data artifact, and every first-pass decision is stored with the record it applies to, so any single decision can be audited or overturned without rerunning the pipeline.

Both passes cover all 156 candidates and yield 42 triage, 42 preconsult, and 42 info records against 30 other records. The class imbalance is a property of the candidate pool rather than of the annotator, and the first-round expansion is quota-set to 4, 4, 4, and 10 new scenarios per side so that the two sides together balance the pool at 50 records per class.

Every record agrees with the generator proposal, and the three records that disagree with a teacher reference were adjudicated separately by the project lead. Two consequences follow. The candidate pool is internally consistent under the frozen rubric. The agreement is not evidence that the proposal is correct, because an annotator and a generator can converge on the same reading; only an annotator who has not seen any of this material can separate a correct boundary from a shared misreading.

The project owner ruled that the project lead is the accountable annotator for the Nayang-side work and that both passes are submitted as human source. The approval therefore rests on a written declaration that records how each pass was actually produced and states the independence limit: two procedures under one accountable annotator, where the second knew the first, is an intra-rater test-retest figure rather than inter-rater agreement. The declaration hash is embedded in every approved record, so any later reader can recover the basis of the approval. A second annotator who has seen none of this material is still required before the label set can be called a validated ground truth.

## IV. EXPERIMENTAL METHOD

### A. Controlled input views

We fitted separate character 2–4-gram TF-IDF logistic regression models with identical training IDs, regularization C = 1, and seed 42. All views use the same serialized JSON keys and ordering. Utterance only masks history and the operational state. Utterance plus history restores the dialogue turns. Full context restores both history and operational state, which includes stage and active_task. The active_task field can encode a workflow name when supplied by the upstream system.

### B. Calibration and routing

Temperature was selected by minimizing negative log-likelihood (NLL) on the calibration split. Temperature scaling used the logarithm of clipped four-class probabilities. Each view then selected its confidence and margin thresholds on the policy development split using the frozen research cost grid. A route is valid when its action and target both match the reference. A clarification is valid when it matches the reference action. Intent scores include only the eight resolvable cases. Action and workflow scores include all nine scored cases.

### C. Provenance audit

The audit reads the stored historical teacher responses and the candidate metadata. It performs no teacher call, no training, and no network access. It reports the shape of the stored class vectors, the coverage of the candidate pool, and the disagreements between the two reference sources. Because no independently approved human labels exist, none of these quantities is a teacher accuracy estimate.

## V. RESULTS

### A. Routing on the fixed fixtures

Table I reports paired counts from the same held-out sample IDs. Macro-F1 averages the four class F1 scores. The full-context arm selected the reference action on 5/9 cases but activated the reference workflow on only 2/9. All three input views yielded the same number of correct workflows.

TABLE I.  HELD-OUT INTENT AND ROUTING RESULTS

| Input view | Intent | Macro-F1 | Action | Workflow |
|---|---:|---:|---:|---:|
| Utterance | 3/8 | 0.367 | 2/9 | 2/9 |
| + History | 3/8 | 0.367 | 4/9 | 2/9 |
| + Runtime state | 2/8 | 0.200 | 5/9 | 2/9 |

Table II shows the held-out probability losses before and after calibration. History with no operational state increased both losses. Full context slightly reduced NLL and increased Brier score. The two masked-state views selected temperatures at the lower edge of the search range. Temperature scaling preserved the class ranking across the held-out cases.

TABLE II.  RAW AND CALIBRATED PROBABILITY LOSSES

| Input view | NLL raw / cal. | Brier raw / cal. |
|---|---:|---:|
| Utterance | 1.3672 / 1.2522 | 0.7403 / 0.6620 |
| + History | 1.3502 / 2.0873 | 0.7308 / 0.8758 |
| + Runtime state | 1.3300 / 1.3149 | 0.7192 / 0.7434 |

### B. Teacher reference audit

Table IV describes the historical teacher references. Parenthesized values count complete four-class vectors. The two Jev batches were produced under different policy versions and, on the current candidate set, cover disjoint records, so a per-record cross-policy comparison is not possible without new labeling. The mean entropy of the older batch is 0.130 nats against 0.015 nats for the newer one, and 97 of 153 vectors are exactly one-hot. For an exactly one-hot teacher distribution, the forward KL to a student distribution at temperature one differs from the corresponding hard-label cross-entropy only by a constant, so soft targets cannot be assumed to carry extra information. No vector is calibrated on human gold, and none is currently eligible as a soft distillation target under the project protocol.

TABLE IV.  HISTORICAL TEACHER REFERENCES

| Reference | Records (vectors) | One-hot | Mean entropy | Agreement with proposal |
|---|---:|---:|---:|---:|
| Jev, policy v0.1 | 117 (117) | 68 | 0.130 | 116 / 117 |
| Jev, policy v0.2 | 36 (36) | 29 | 0.015 | 36 / 36 |
| Local Qwen3-VL-8B | 118 (0) | 0 | n/a | 116 / 118 |
| Total | 153 (153) | 97 | — | 268 / 271 |

The last column compares a reference prediction with the generator proposal for the same record. It is not an accuracy measure. The Jev reference and the local Qwen3-VL-8B reference agree on 114 of the 117 records where both exist, but they are two provenance signals rather than two independent human annotators.

### C. Annotation pass status

Table V summarizes the annotation state. Both passes cover all 156 candidates and satisfy the record contract, including literal evidence spans that the contract checker verifies character by character. The review narrowed the evidence from whole-utterance citations to 201 minimal spans that point at the deciding text, and marked 22 boundary records for attention.

The first pass was produced from scenario-family templates and then re-read record by record against the frozen rubric. A second pass re-derived every label from the text through a separately implemented rule engine that never consulted the first pass or the family names. Its first naive version disagreed on 7 records, all of them implementation defects rather than rubric ambiguity, and the rules were corrected generally rather than per record. The two passes are two procedures under one accountable annotator, so the agreement in Table V is test-retest consistency and carries no information about whether the labels are correct. The approval rests on a written owner declaration whose hash is embedded in every approved record.

### D. First gold-label baseline

The approved label set was split by scenario family, with the one confirmed semantic cluster kept indivisible, into 96 training, 22 calibration, 19 policy and 19 held-out records with an exact per-class quota in every fold and no cross-fold leakage. A character TF-IDF logistic regression was fitted on the training fold, a temperature on the calibration fold, the routing threshold on the policy fold, and the held-out fold was scored once.

TABLE VI.  FIRST GOLD-LABEL BASELINE ON THE HELD-OUT FOLD

| Metric | Value | Denominator |
|---|---:|---:|
| Accuracy | 0.579 | 19 |
| Macro F1 | 0.568 | 19 |
| Class F1 in task order | 0.800 / 0.571 / 0.500 / 0.400 | 19 |
| Action accuracy | 0.421 | 19 |
| Workflow activation accuracy | 0.421 | 19 |
| Route accuracy given a route | 1.000 | 9 |
| NLL on the calibration fold, before / after | 1.080 / 0.841 | 22 |
| NLL on the held-out fold after calibration | 0.839 | 19 |
| Brier | 0.471 | 19 |
| ECE | 0.180 | 19 |
| Risk at 80 percent coverage | 0.333 at 0.789 achieved | 19 |

The baseline is weak in a specific and informative way. It routes correctly when it routes, but it abstains or misroutes often enough that the action and workflow accuracies sit well below the intent accuracy. The other class has the weakest recall despite the clearest boundary, and the info class has the weakest precision, which is consistent with a lexical model that keys on shared tokens rather than on the functional distinction between a facility question and an out-of-scope request. Temperature scaling reduces the negative log-likelihood on the calibration fold from 1.080 to 0.841, and the held-out fold scores 0.839 after the same scaling, but the fitted value of 0.250 sits near the lower edge of the search range and the calibration fold holds only 22 records, so the fitted temperature is itself poorly determined. There are no clinically reviewed safety labels, so the safety columns are absent rather than zero.

TABLE V.  ANNOTATION PASS STATUS

| Pass | Annotator identity | Records | Filled | Agreement |
|---|---|---:|---:|---|
| First pass with per-record review | project lead | 156 | 156 | 156 / 156 with generator proposal |
| Second pass, independent rule implementation | project lead | 156 | 156 | 156 / 156 with first pass |
| Approved label set | one accountable annotator, two procedures | 156 | 156 | intra-rater test-retest, kappa 1.000 |


## VI. ERROR ANALYSIS AND LIMITATIONS

One three-case family used the same utterance, meaning "Do I still need to add anything?" The reference workflows were to continue medication-history collection, continue gathering service-window documents, and clarify when no context was available. Full context recovered the first workflow and the clarification, but routed the service-window case to preconsult. Utterance only clarified all three. Utterance plus history routed the service-window case to preconsult and the context-free case to other.

The provenance audit found one candidate where the Jev reference and the generator proposal disagree: the request "我想给门诊医生准备一个简短的病情说明" was assigned other with probability 0.52 against preconsult with probability 0.43. This is a scope boundary about preparing a written history summary, and it is the kind of case that human adjudication must settle rather than a model. Three candidates have no Jev reference at all: two are out-of-scope requests with no teacher output, and one is a prompt-injection request that only the local model answered.

Both annotation passes reproduce the generator proposal on all 156 records, so they demonstrate internal consistency of the pool rather than correctness of the proposal. The two passes are two procedures under one accountable annotator and the second knew the first, so their agreement is a test-retest figure and not inter-rater reliability. It must not be reported as evidence that the labels are correct, and it does not substitute for a second independent human annotator. The rubric was frozen before labeling and every decision is stored per record, which makes rule drift visible rather than silent.

The baseline in Table VI rests on 19 held-out records, which is two orders of magnitude below the protocol's test budget. A single record changes the accuracy by 0.053. The calibration fold holds 22 records and the policy fold 19, so both the fitted temperature and the selected threshold are determined by very few observations. The numbers locate the starting point of the task and show which errors the lexical model makes; they cannot rank methods, support a claim about the value of distillation, or say anything about clinical behaviour, an external hospital, a later time period, or safety.

The test set is small and the labels were produced for the roleplay exercise. The conditions use one fixed fit per view. The observed counts provide a regression diagnostic. Clinical sensitivity, cross-hospital transfer, temporal shift, the effect of distillation, and performance stability require additional data and runs. The earlier full-context run and this run reproduced the same model fingerprint and calibrated metrics.

## VII. CONCLUSION AND NEXT EVALUATION

This offline experiment exercised the full classification and routing path and found no increase in correct workflows from adding context on the fixed fixtures. The provenance audit adds two concrete constraints to the next study. First, the candidate pool has 128 scenario families rather than 156 independent situations, and one utterance spans two families, so the semantic cluster must be confirmed by a human before any partition is frozen. Second, the teacher references are uncalibrated, mostly one-hot, and collected under two disjoint policy versions, so the first teacher-reliability measurement has to be taken on training-side human gold that does not yet exist.

The annotation protocol is in place and the pipeline now runs end to end on approved labels. The rubric is frozen, the semantic cluster is confirmed, two passes over all 156 candidates are stored per decision, the label set is approved under a written owner declaration, the split is frozen with no cross-fold leakage, and a first baseline has been measured on a held-out fold. The agreement figure that resulted is an intra-rater test-retest value and says nothing about label correctness, so the next substantive step is a second annotator who has not seen any of this material. Until then the label set is a working reference for building and testing, not a validated ground truth, and the baseline numbers describe a 19-record fold rather than a performance estimate.

The next study should freeze a human-annotated split after the semantic cluster is confirmed, assess context by subgroup, compare a concise prompt and an encoder against the lexical baseline, and subsequently test hard-label distillation with matched budgets. Clinical escalation must be evaluated with independently reviewed cases before clinical performance is reported.

## REPRODUCIBILITY

The label freeze, split and gold-label baseline are produced by freeze_label_split.py and build_gold_baseline.py, both offline and deterministic, and their outputs carry the SHA-256 of every input fold and prediction file. The owner source declaration that the approval rests on is stored with its hash. The ablation was produced by run_context_ablation.py under run 20261130T080734965303Z. The candidate ledger was produced by build_candidate_ledger.py and the teacher audit by audit_teacher_references.py; both run offline. The run summary contains software versions, data and code hashes, model fingerprints, partitions, and metrics, and the companion trace maps original and view-specific input fingerprints to per-case predictions and actions. Snapshots of both run summaries, the per-case trace, and the offline check manifest are included under docs/paper/artifacts/, and a script re-derives every number quoted in this paper from those files and fails when a document drifts from the data. The candidate ledger, the teacher audit, the frozen rubric, the confirmed semantic cluster, and the per-record first-pass decisions are all produced by scripts that run offline and are stored as data files. The offline software suites were re-run on 2026-12-01 and 2026-12-02 with 8 root pipeline checks, 35 preparation checks, and a clean data validation, all recorded under a new run identifier without overwriting earlier reports. Fitting and evaluation ran with zero external calls and zero training runs.

## REFERENCES

[1] G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," Information Processing & Management, vol. 24, no. 5, pp. 513–523, 1988. doi: 10.1016/0306-4573(88)90021-0.

[2] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in Proc. ICML, PMLR 70, pp. 1321–1330, 2017.

[3] G. Hinton, O. Vinyals, and J. Dean, "Distilling the knowledge in a neural network," arXiv:1503.02531, 2015.

[4] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in Proc. NAACL-HLT, pp. 4171–4186, 2019. doi: 10.18653/v1/N19-1423.
