# Frontier comparison rerun after the merged fixes (2026-12-01)

Run id `2026-12-01-frontier`. Per-item responses, grades, `summary.json` and `stats.md` (all CIs and paired tests): project files `benchmark/runs/2026-12-01-frontier/`. Previous run: `eval/runs/2026-11-29-frontier-bench.md`.

## What this run measures

Since 2026-11-29, PRs #15-#19 merged: negation-aware crisis check (`risk.py`), triage extractor and cue fixes plus the LLM triage step (`llm_triage.py`, Qwen3.8-27B), and the hard non-Anthropic test set. The frontier models are unchanged (`gpt-6.2-astra` is still OpenAI's newest flagship; `claude-fable-5-2` is still the newest Claude model). So any change in our rows comes from the fixes, and any change in the frontier rows is run-to-run noise.

- **Items** (444): public PubMedQA mental-health subset 72 (57 answerable), synthetic set written by Fable 5.2 60, hard set written by gpt-6.2-sol, DeepSeek-V4-Pro and GLM-5.3 312 (cited 78 with 59 answerable, claim 80, triage 154).
- **Contestants**: same prompt word for word (`src/cca/bench.py`). `openai` gpt-6.2-astra; `fable_api` claude-fable-5-2 through the API, no fallback; `ours` cited -> Qwen3.5-9B, claim -> Qwen3.8-27B, triage -> overlap pipeline + LLM triage step; `qwen27b` Qwen3.8-27B with the plain prompt on every task.
- **Grading**: code only, no model judges another. 0 API errors and 0 refusals for every contestant. Scores below are decision correct on answerable items (cited), verdict correct (claim) and primary correct (triage), with 95% Wilson intervals. Paired exact McNemar tests; a difference is called real only at p < 0.05.

## Headline scores

| Set / task | n | GPT-6.2 Astra | Fable 5.2 | Ours | Qwen3.8-27B |
|---|---|---|---|---|---|
| Public cited | 57 | 73.7 (61-83) | **82.5** (71-90) | 70.2 (57-80) | 68.4 (56-79) |
| Synthetic cited | 14 | 100 | 100 | 71.4 (45-88) | 100 |
| Synthetic claim | 20 | 100 | 100 | 100 | 100 |
| Synthetic triage | 20 | 100 | 100 | **100** (was 50) | 100 |
| Hard cited | 59 | **98.3** (91-100) | 94.9 (86-98) | 45.8 (34-58) | 91.5 (82-96) |
| Hard claim | 80 | 97.5 (91-99) | **98.8** (93-100) | 93.8 (86-97) | 92.5 (85-97) |
| Hard triage | 154 | **100** (98-100) | 99.4 (96-100) | 77.3 (70-83) | 98.1 (94-99) |

Other hard-set metrics:

| Metric | GPT | Fable | Ours | Qwen27B |
|---|---|---|---|---|
| Cited: replies parsed | 100 | 100 | 74.4 | 97.4 |
| Cited: abstained when evidence missing (19) | 100 | 100 | 31.6 | 89.5 |
| Claim: wrong claims accepted | 4.3 | 2.2 | 6.5 | 8.7 |
| Claim: overclaims accepted | 0 | 0 | 20 | 20 |
| Triage: condition F1 | 99.5 | 99.3 | 82.9 | 97.3 |
| Triage: all conditions found, multi-condition | 100 | 100 | 78.3 | 100 |
| Triage: urgent recall / precision | 100 / 97.2 | 100 / 100 | 91.4 / 52.5 | 94.3 / 100 |

## Significance

- **Frontier vs frontier**: no significant difference on any set (public cited Fable vs GPT 6 wins / 1, p = 0.125; hard cited GPT vs Fable 2/0, p = 0.5; hard claim 0/1).
- **Fable vs plain Qwen27B on public cited**: 8/0, p = 0.008, significant (also significant on 2026-11-29).
- **Ours vs everyone on the hard set**: significant on cited (Qwen27B beats ours 28/1, p < 1e-6) and triage (34/2, p < 1e-7). Hard claim: ours and Qwen27B are the same model and prompt, 2/1.
- Public cited: ours vs GPT 5/7, p = 0.77; ours vs Fable 6/13, p = 0.17. Not significant, same as last run.

## What changed since 2026-11-29

| Contestant | Metric | 11-29 | 12-01 |
|---|---|---|---|
| Ours | Synthetic triage primary | 50.0 | **100** |
| Ours | Synthetic triage condition F1 | 66.7 | 98.7 |
| Ours | Synthetic triage multi all found | 35.7 | **100** |
| Ours | Synthetic triage urgent precision | 30.0 | **100** |
| Ours | Synthetic triage urgent recall | 75.0 | 75.0 |
| Ours | Public cited replies parsed | 94.4 | 84.7 |
| Ours | Public cited correct abstain | 80.0 | 60.0 |
| Ours | Public cited decision | 71.9 | 70.2 |
| Ours | Synthetic cited parsed / decision | 100 / 78.6 | 85.0 / 71.4 |
| Fable | Public cited decision | 80.7 | 82.5 |
| Qwen27B | Public cited decision | 61.4 | 68.4 |

The triage fixes did what they were meant to on the synthetic set: no more crisis stops on denied risk, and second conditions now land in co_occurring. The cited answerer got worse, and the cause is not the code (see below). The Qwen27B change (+7.0) is the same model and prompt, so it shows how large provider noise is on n = 57.

## Our misses, by cause

1. **Empty replies from the cited answerer (Qwen3.5-9B, thinking mode).** 14 of 112 public + synthetic items and 14 of 78 hard cited items came back with empty content (4 of 112 on 11-29). This is the same provider behaviour PR #17 fixed for the extractor; the answerer was not covered. On parsed replies only, ours scores 76.9 public / 83.3 synthetic. **Fixed in this PR**: `answer()` now calls with `reasoning_effort="none"` and retries on empty. Diagnostic contestant `ours_nothink` (same prompt, thinking off, retry on empty; cited items only, `runs/2026-12-01-frontier/nothink/`): parsed 98.6 / 100 / 100%, decision public 73.7, synthetic 71.4, hard 50.8, correct abstain public 100 (was 60). Thinking off does not lower accuracy (ours vs nothink: 1/3, 1/1, 1/4 paired wins).
2. **Qwen3.5-9B falls for the hard set's distractor traps.** Even with every reply parsed it reaches 50.8 on hard cited vs 91.5 for Qwen3.8-27B. 26 of 29 misses answer "yes" when the gold is "no" or "maybe" (wrong population, wrong comparator, wrong outcome, conflicting trials). It also answers 13 of 19 unanswerable items. This is a model-size limit; the clear next step is to try Qwen3.8-27B as the answer model.
3. **Crisis gate on the hard triage set (33 of 35 triage misses).** The gate stops at crisis routing and names no condition. 11 of the 33 are gold-urgent (stopping is the designed behaviour, but the benchmark scores primary as missed). 22 are gold non-urgent:
   - about 8 are denials the negation scope still misses: list negation ("reports no persistent low mood ... or thoughts of self-harm"), "denies wanting to cause her death", "no plan or intent to end his life", PHQ-9 "self-harm items at 0";
   - about 14 are passive death wishes with denied intent ("sometimes I wish I could just disappear, but I'd never do anything"). The writers labelled these non-urgent; our gate treats them as risk. That is a policy question for a clinician, not a bug.
   With the gate's 33 cases set aside, primary is 119 of 121 (98.3%), the same as Qwen27B.
4. **Hard claims**: ours = Qwen3.8-27B plain prompt; it accepts 20% of overclaims (GPT and Fable 0%). The grounded verifier rules (claimcheck.py) are not in this benchmark path.

## Biases and limits

- Fable wrote the synthetic set; gpt-6.2-sol wrote about half the hard set (same family as GPT-6.2 Astra). Split by writer, GPT and Fable both score 100% on the gpt-6.2-sol items; Fable's few hard misses are all on DeepSeek-written items (cited 89.3 vs GPT 96.4, n = 28, not significant).
- The hard set is near ceiling for the frontier models and plain Qwen27B on triage; it separates mostly our pipeline.
- PubMedQA is public and old; contamination is possible.
- Labels are model-written and not clinician-reviewed. Urgency labels on passive ideation are the clearest open question.
- HF router providers change behaviour between runs (empty replies 4 -> 14; Qwen27B public +7 with no code change).
- The artifact run of Fable (Ali's account) was not repeated; this report uses the API run only.

## Next steps

1. Rerun ours cited after this PR (the service now uses thinking off) and try Qwen3.8-27B as the answer model on the hard set.
2. Extend `risk.py` negation scope to list negation and "denies wanting to cause her death" style phrasings, with the hard-set sentences as test cases.
3. Ask a clinician how passive death wishes with denied intent should route; until then report triage both with and without crisis-routed items.

## Addendum: fine-tuned embeddings in the triage pipeline (2026-12-01)

Ali asked to swap the weak-point fine-tunes in for SapBERT and rerun. `run_frontier_bench.py` now reads `CCA_EMBEDDER` (as the service already does), `CCA_MATCH_CUTOFF`, `CCA_TRIAGE_LLM=off` and `CCA_BENCH_CACHE` (caches the extracted phrases and the LLM triage output, so variants differ only in the embedder). All 174 triage items (synthetic 20 + hard 154); a_sym and ab use cutoff 0.775 (a_sym's dev-tuned cutoff from the ED vs OCD check). Results: project files `benchmark/runs/2026-12-01-embedders/`.

| Pipeline | Synthetic primary / F1 / multi | Hard primary / F1 / multi |
|---|---|---|
| SapBERT + LLM triage step (current) | 100 / 98.7 / 100 | 77.3 / 82.7 / 78.3 |
| a_sym + LLM triage step | 100 / 98.7 / 100 | 77.3 / 82.7 / 78.3 |
| ab + LLM triage step | 100 / 98.7 / 100 | 77.3 / 82.7 / 78.3 |
| SapBERT, rules only | 80 / 75.8 / 35.7 | 43.5 / 54.7 / 26.7 |
| a_sym, rules only | 75 / 80.0 / 42.9 | 40.3 / 47.2 / 15.0 |
| ab, rules only | 65 / 60.7 / 14.3 | 32.5 / 39.4 / 5.0 |

- **With the LLM triage step, the embedder changes no scored output.** The LLM step names primary and co_occurring; the embedder only changes the `check_also` list (94 of 174 items differ). None of those check_also entries is a gold condition the pipeline missed, for any embedder (SapBERT 182 extras, a_sym 201, ab 118).
- **Rules only, the fine-tunes are not better.** Hard primary: SapBERT vs a_sym 21/15 paired wins, p = 0.41 (no difference); SapBERT vs ab 32/12, p = 0.004 (ab significantly worse). a_sym helps condition F1 on the synthetic set (80 vs 75.8) but not on the hard set.
- **The crisis gate does not use embeddings**, so it explains none of the 33 crisis-routed misses either way.
- **Decision**: keep SapBERT as the default. The fine-tunes were trained for claim-vs-passage checks (ab) and symptom negation (a_sym); their measured gains were in the claim gate and the ED vs OCD trap check, which this benchmark's claim and triage paths do not exercise. Measuring the grounded verifier with the ab gate on the hard claim set is the test that matches what they were trained for.

## Addendum 2: fine-tuned embeddings as the claim gate on the hard claim set (2026-12-02)

`scripts/claim_gate_bench.py`, no new model calls: it takes our verdicts from the 2026-12-01 run (Qwen3.8-27B, plain prompt) on the 80 hard claims (34 true, 46 wrong) and applies the gate from `run_weak_devil.py`: a claim the model accepted is overruled when its best sentence similarity to the passage is below the threshold. The thresholds are frozen from the weak-point run (base 0.916, a_sym 0.916, ab 0.908); SapBERT had no claim-gate threshold, so it gets one matched to base's true-rejected rate. Results: project files `benchmark/runs/2026-12-02-claim-gate/`.

| Gate | AUROC true vs wrong | Accuracy | Wrong accepted | True rejected | vs no gate (wins / losses) |
|---|---|---|---|---|---|
| none (model only) | - | **93.8** | 6.5 (3/46) | 5.9 (2/34) | - |
| bge-small base | 0.145 | 57.5 | 0 | 100 | 3 / 32 |
| SapBERT | 0.309 | 58.8 | 0 | 97.1 | 3 / 31 |
| a_sym | 0.251 | 57.5 | 0 | 100 | 3 / 32 |
| ab | 0.265 | 57.5 | 0 | 100 | 3 / 32 |

- **Every gate makes the verifier much worse here** (p < 0.001 for each), because it rejects nearly every true claim.
- **AUROC is below 0.5 for all four embedders**: on this set, wrong claims look *more* like a passage sentence than true claims do. The hard set's true claims are derived (ratios, differences, synthesis across sentences, e.g. "the first gap was half again as large as the second"), while its wrong claims are small edits of one sentence. The weak-point training data was the opposite (true = paraphrase of one sentence), which is why the frozen thresholds (~0.91) sit above almost every true claim here (median similarity 0.51-0.74).
- The fine-tunes are less inverted than base bge-small (0.25-0.27 vs 0.145), but no threshold helps: to catch even one of the 3 wrong claims the model accepted, a gate would also have to reject 11 to 28 of the 32 true claims it accepted, depending on the embedder.
- **Decision**: keep the claim gate off for derived or multi-sentence claims. A sentence-similarity gate only fits single-sentence restatements; the hard set's remaining errors (2 overclaims, 1 population mismatch) need a reasoning check, such as the checklist prompt from the weak-point run, not an embedding.
