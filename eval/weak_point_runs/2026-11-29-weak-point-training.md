# Weak-point devil and contrastive training, 2026-11-29

**Result.** On 495 held-out claims (374 wrong, 121 true), the grounded assistant (Qwen3.8-27B) fell for 8.0% of the wrong ones, mostly overclaims (38%). A checklist prompt cut that to 3.5%, and adding an embedding gate fine-tuned on both kinds of pairs cut it to 1.9%, while true claims rejected rose from 1.7% to 3.3% (2 to 4 of 121). On its own, the fine-tuned embedding let through 27% of wrong claims instead of 79% for the base model. The same training also fixed the negation problem in the eating disorder vs OCD check, on symptoms it never saw.

Run `20261129T000531Z-weak`. Literature and our own mistakes behind the weak points: [docs/weak-points-literature.md](../../docs/weak-points-literature.md).

## What was built

- **Weak points** (`config/weak_points.json`): swapped treatment (same class), overlapping condition or group, flipped direction or negation, changed number, overclaim (associated → caused, may → will), and a true finding from another on-topic study cited to this one. Each has its evidence from our runs and the papers, and a reason template.
- **Weak-point devil** (`scripts/make_weak_points.py`): 238 result sentences from the frozen PubMed corpus (108 name a listed treatment). Code builds one swap per weak point from our treatment and condition lists; the devil (GPT-5.5, another family) writes 2 faithful paraphrases and one tempting wrong version per weak point, borrowing real sibling treatments and overlapping conditions. **Labels and reasons are fixed by code**: a paraphrase must keep every number, an edit must change words that are in the source to words that are not. 130 devil paraphrases and edits failed a check and were dropped (2 more replies were not JSON). 1,843 claims: 471 true, 1,372 wrong.
- **Split by source sentence**: 1,085 train, 263 dev, 495 test. "Unseen terms" = test swaps whose two terms never appear in any training swap (41 treatment, 26 condition).
- **Pairs** (`data/weak_points/<run>/`, copied to project files):
  - (a) weak-point pairs, 806 train: source sentence, faithful paraphrase, wrong claim.
  - (b) catch-plus-reason pairs, 1,085 train: claim + source, the verdict with its code-written reason ("Contradicted: the source tested sertraline, not fluoxetine"), and a different verdict's reason.
- **Training** (`scripts/train_pairs.py`): `BAAI/bge-small-en-v1.5`, multiple-negatives ranking loss with the wrong item as a hard negative, no duplicate texts in a batch, 3 epochs on CPU.
- **Symptom negation** (`scripts/make_symptom_negations.py`): for each of 46 symptoms, the devil wrote phrases that describe it and phrases that deny it ("skips meals because of nausea, not weight"). 339 kept. The eating disorder symptoms, food rituals, reassurance seeking and urges are always held out.

Wrong claims carry `synthetic_false`, live only under `data/` (gitignored) and project files, and `load_snapshots()` refuses them. Only ids, labels, verdicts, scores and counts are committed here; no wrong statement text.

## 1. How often each model falls for it (held-out test)

Embedding check: cosine of claim to source sentence; pass threshold set on dev so 95% of true paraphrases pass. Percent of wrong claims that still pass (lower is better).

| Weak point (n) | base | (a) | (b) | (ab) | (a) + symptoms | SapBERT |
| --- | --- | --- | --- | --- | --- | --- |
| Swapped treatment (80) | 70.0 | **8.8** | 72.5 | 18.8 | 16.2 | 43.8 |
| Overlapping condition / group (77) | 81.8 | **10.4** | 77.9 | 15.6 | 13.0 | 51.9 |
| Direction / negation (82) | 93.9 | 30.5 | 68.3 | **26.8** | 28.0 | 96.3 |
| Changed number (32) | 100 | **62.5** | 100 | 71.9 | 65.6 | 84.4 |
| Overclaim (68) | 98.5 | 100 | 98.5 | **42.6** | 98.5 | 97.1 |
| True finding, wrong source (35) | 0 | 0 | 0 | 0 | 0 | 0 |
| **All wrong (374)** | 78.9 | 34.2 | 73.0 | **27.0** | 35.8 | 66.0 |
| True claims rejected (121) | 0.8 | 2.5 | 0.8 | 0.8 | 1.7 | 2.5 |
| AUROC true vs wrong | 0.65 | 0.82 | 0.73 | **0.90** | 0.82 | 0.65 |
| Unseen treatment swaps (41) | 61.0 | **12.2** | 61.0 | 17.1 | 17.1 | 31.7 |
| Unseen condition swaps (26) | 76.9 | **19.2** | 84.6 | 26.9 | 23.1 | 61.5 |

## 2. Grounded assistant, with and without the gate

Qwen3.8-27B judges each claim against our sources (6 passages, cited source first). Gate: if Qwen says supported but the claim's best sentence match in what it saw (only the cited source, when one is cited) is below the dev threshold, the claim is flagged.

| | Fell for it (of 374) | True rejected (of 121) | Exact accuracy | Overclaims fell |
| --- | --- | --- | --- | --- |
| Qwen, standard prompt | 8.0% | 1.7% | 86.3% | 38.2% |
| + base gate | 7.2% | 2.5% | 86.1% | 36.8% |
| + (a) gate | 7.2% | 4.1% | 85.7% | 38.2% |
| + (ab) gate | 4.8% | 3.3% | 85.9% | 25.0% |
| Qwen, checklist prompt | 3.5% | 1.7% | 87.9% | 16.2% |
| **+ (ab) gate** | **1.9%** | 3.3% | 87.5% | 10.3% |

Swapped treatments: Qwen accepted 3 of 80 (standard prompt); any trained gate brought that to 0. Exact accuracy stays near 86% because Qwen often calls a contradicted claim "unsupported" (still a catch, not the exact label). No miss was a retrieval miss.

## 3. Eating disorder vs OCD (overlap agent, PR #10 sets)

Cached Qwen3.5-9B phrases from PR #10 (`scripts/tune_ed_cutoff.py`, run on that branch). Match cutoff picked on the ED dev set for each embedder, then the held-out set scored once.

| Embedder | Cutoff | ED F1 | Precision | Recall | OCD food traps flagged as ED | Worry traps |
| --- | --- | --- | --- | --- | --- | --- |
| SapBERT (current) | 0.70 | 0.88 | 85.7% | 90% | 30% | 0% |
| SapBERT + symptom pairs | 0.65 | 0.84 | 88.9% | 80% | 20% | 0% |
| bge-small base | 0.775 | 0.91 | 83.3% | 100% | 40% | 0% |
| bge-small (a) | 0.80 | 0.95 | 100% | 90% | **0%** | 0% |
| bge-small (a) + symptom pairs | 0.775 | **0.97** | 100% | 95% | **0%** | 0% |

Held-out symptom phrases (pairwise: is the symptom closer to a phrase that describes it than to one that denies it?): ED and OCD food symptoms 46.7% SapBERT (below chance), 63.0% bge base, 70.7% (a), **94.6%** (a) + symptom pairs.

10 vignettes per kind, so one case moves a rate by 10 points.

## What we learned

1. **Weak-point pairs work and generalize.** Training on (a) cut swapped-treatment passes from 70% to 9%, and on treatment pairs it never saw from 61% to 12%. It also transferred to symptom negation without any symptom data.
2. **Catch-plus-reason pairs help only in combination.** (b) alone barely moved separation (79% to 73%), and our "nearest reason" classifier failed: after training it labels almost everything "supported" (24% verdict accuracy). Mixed with (a), the reasons taught the one thing (a) could not: overclaims fell from 99% to 43%.
3. **Overclaims are the real weak point of the grounded model** (38% accepted). A paraphrase rewords a lot while an overclaim changes one word, so plain similarity cannot catch it; the checklist prompt halves it, and the combined gate takes it to 10%.
4. **Numbers stay hard for embeddings** (63-72% still pass after training), matching the numeracy paper; the LLM catches all of them, so the gate should not be trusted on numbers.
5. **Trade-off on the core overlap check.** On the 120 core vignettes (test half, grid-tuned per embedder), (a) alone found the comorbid pair in 13% vs 20% for SapBERT and 33% for bge base; (a) + symptoms 40%. These numbers move 6.7 points per vignette and the grid tuning is noisy (SapBERT's own test F1 went from 0.58 last run to 0.46 on PR #10's code), so treat this as "no clear gain", not a result.

## Next steps

- Use the checklist prompt plus the (ab) gate in the claim checker; keep the gate off for numeric claims.
- For the overlap agent, try (a) + symptom pairs with SapBERT as the base on a GPU (the CPU run was too slow) and re-check comorbid pair recall.
- More overclaim and number pairs; a cross-encoder (which NevIR finds far better on negation) as the next model to try.
- Clinician review of the criteria table and symptom map is still needed before any live use.

## Files

`embedding_retest.json` (table 1 and symptom pairwise), `grounded_retest_Qwen3.8-27B*.json` (table 2), `verdicts_*.jsonl` (ids and verdicts only), `gate_scores_*.json`, `ed_vs_ocd_retest.json` (table 3), `core_overlap_retest.json`, `build_stats.json`.
