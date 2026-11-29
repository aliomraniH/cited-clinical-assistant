# Primary / secondary and referral review, all conditions (2026-11-28)

Ali asked for a full review of every condition the project covers: can the agent tell the primary condition from a secondary one, and does it say when a psychiatrist (or urgent care) is needed?

## Audit before this change

| Condition | Role | Primary vs secondary | Referral note | Gap |
|---|---|---|---|---|
| GAD | core | only "top" by score; alert says "about equally" | none | no ordering, no referral |
| Depression | core | same | none | no mania/psychosis caution |
| PTSD | core | same | none | no "did it start after the event" question |
| OCD | core | ED/OCD pair only (PR #11) | ED/OCD pair only | other pairs (OCD vs GAD, PTSD) not ordered |
| ADHD | consider | suggestion only | none | no "since childhood" check, no assessment note |
| Substance use | consider | suggestion only | none | no withdrawal safety, no "which came first" |
| Eating disorder | consider | ED/OCD pair (PR #11) | yes | covered for OCD only, not depression |
| Suicide / self-harm | gate | n/a | 988 crisis message | covered |

## What changed
`src/cca/triage.py` + `config/triage.json`, returned as `result.triage` for every analysis.
- **Evidence per condition:** symptoms specific to it, plus one point for context cues (trauma words for PTSD, "since childhood" for ADHD, drinking for substance use, weight for ED). Negated cues are skipped.
- **Primary:** the scorer's top condition stands unless another condition has clearly more evidence (lead of 2). For ED vs OCD it defers to the function-based pair resolver (ED is not a core condition, so the scorer can never put it on top). Body-image cases get no primary, only the out-of-scope note.
- **Co-occurring** (clear evidence) and **check also** (one symptom: never dropped, but a cue word alone is not enough).
- **"Which came first" questions** for 14 pairs (for example depression/substance use: does the low mood continue after weeks without using?).
- **Referral note for every condition**, plus "more than one condition may be present: a psychiatric evaluation can sort out which is primary" when two or more are clear. Notes say who could assess, never what to prescribe.
- **Red flags** that skip the routine path: alcohol/sedative withdrawal (urgent medical), psychotic features (prompt psychiatry), manic features (psychiatry before any antidepressant), medical risk with eating changes (same-day medical check). The suicide gate is unchanged.

## Results: core 120 vignettes
Same extraction (Qwen3.5-9B), matching (SapBERT) and params as the baseline. Cue lists were written before looking at test; small fixes were made on dev only.

| | Dev before | Dev after | **Test before** | **Test after** |
|---|---|---|---|---|
| Primary correct | 83% | 85% | 83% | **88%** |
| Comorbid: both conditions surfaced | 87% | 100% | 60% | **87%** |
| Single: extra condition as clear co-occurring (false secondary) | 22% | 13% | 24% | **16%** |
| Single: any extra condition, including "check also" | 22% | 42% | 24% | 53% |

Most "check also" extras are expected: of the test cases with one, 17 of 19 come from a shared symptom that really is in the text (for example "drinks to calm the worry" asks about substance use). Two are not (one ED, one OCD).

ED/OCD held-out set through the same layer: primary correct in all ED-primary, OCD-primary and mixed cases, both conditions surfaced in all "both" cases, and no primary plus the boundary note on all 8 body-image cases.

## Limits
- **Split quirk:** because conditions rotate in order, the test half's single-condition cases are only depression and OCD (GAD and PTSD singles are in dev). A per-condition check on fresh vignettes is the next step.
- **"Distinguishing" vignettes** (shared symptoms only) are where most primary errors remain; that's by design hard.
- **Red flags** are unit-tested but none of the 120 vignettes contain one; they need their own test set.
- **Wording** (cues, referral notes, red flags, sequence questions) is our draft and needs clinician review before anything is live.
