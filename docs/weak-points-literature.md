# Weak points: what the literature says and what our own runs showed

Read for the weak-point devil (2026-11-29). Each weak point in `config/weak_points.json` points back here.
Numbers are the papers' own; where we read only the abstract, that is said.

## Retrieval and embeddings

| Paper | Finding that matters for us |
| --- | --- |
| Weller et al., *NevIR: Negation in Neural Information Retrieval* (arXiv 2305.07614, EACL 2024) | 2,556 document pairs that differ only by a negation. Random ranking scores 25% pairwise accuracy; bi-encoders score 5-12%, below random; ColBERT 13-20%; cross-encoders up to 50.6% (MonoT5-3B). Fine-tuning on negation pairs helps but leaves a large gap. |
| Deng et al., *Revealing the Numeracy Gap* (arXiv 2509.05691, EACL Findings 2026) | 13 embedding models choosing between texts that differ only in a number score about 50-56%, barely above chance. |
| Nishikawa et al., *EASE: Entity-Aware Contrastive Learning* (arXiv 2205.04260) | Sentences that share entities look alike to encoders. Same-type entity hard negatives help; removing them drops STS from 76.9 to 75.3 (BERT). |
| Robinson et al., *Contrastive Learning with Hard Negative Samples* (ICLR 2021) | Weighting training toward hard negatives (close in embedding space) improves contrastive representations, e.g. +7.3% on STL10. Our weak-point pairs are hand-built hard negatives. |
| Gardner et al., *Contrast Sets* (arXiv 2004.02709, Findings of EMNLP 2020) | Small, meaningful edits that flip the label cut model accuracy by up to 25%. Our held-out weak-point claims are contrast sets for our checker. |
| Barnett et al., *Seven Failure Points When Engineering a RAG System* (CAIN 2024) | Failure points include missing content, missed top-ranked documents, not extracted, wrong specificity and incomplete answers. No rates; an experience report. |
| Liu et al., *Lost in the Middle* (TACL 2024) | Models use passages at the start or end of the context best; with 20-30 documents, a passage in the middle can score below no retrieval at all. We show 6 passages and put the cited source first. |

## Medical claims, citations and categorization

| Paper | Finding that matters for us |
| --- | --- |
| Wu et al., *How well do LLMs cite relevant medical references?* (SourceCheckup, arXiv 2402.02008) | 50-90% of LLM answers are not fully supported by the sources they cite; with retrieval (GPT-4 RAG) about 30% of statements are still unsupported. (Abstract.) |
| Wadden et al., *SciFact* (arXiv 2004.14974, EMNLP 2020) | 1.4K expert claims with supporting or refuting abstracts; domain adaptation helps claim verification. (Abstract.) |
| Pandit et al., *MedHallu* (arXiv 2502.14302, EMNLP 2025) | 10,000 PubMedQA-based items. Best F1 is 0.625 on "hard" hallucinations, and the hardest are the ones semantically closest to the truth. Domain knowledge plus a "not sure" option raised F1 by up to 38%. (Abstract.) |
| Peters and Chin-Yee, *Generalization Bias in LLM Summarization of Scientific Research* (arXiv 2504.00025, Royal Society Open Science) | LLM summaries overgeneralized in 26-73% of cases, about 5 times as often as human expert summaries (OR 4.85). Asking for accuracy made it worse (OR 1.90); temperature 0 helped. |
| Hengle et al., *Still Not Quite There! LLMs for Comorbid Mental Health Diagnosis* (ANGST, arXiv 2410.03908, EMNLP 2024) | 2,876 expert-labelled posts for depression-anxiety comorbidity. No model above 72% F1; anxiety over-called. |
| Song et al., *MentalBench* (arXiv 2602.12871) | 24,750 synthetic DSM-5 cases. Models under-call ambiguous cases (recall about 0.58-0.69) and open models over-call clear ones (precision about 0.50-0.57). Partly read; treat as indicative. |

A press release on drug-name sycophancy (Mass General Brigham, 2025) could not be fetched from the cloud (redirect). Not used.

## Our own mistakes (audit)

| Where | What went wrong | Weak point |
| --- | --- | --- |
| Devil pilot 2026-11-28 (`eval/devil_runs/2026-11-28-devil-pilot.md`) | Swapped treatments were the weakest kind: 78.9% (PubMed) and 68.4% (wide corpus) correct; 2 accepted as true. | intervention_swap |
| Devil pilot | One population edit and one direction edit called "unsupported" instead of "contradicted". | population_overlap, direction_negation |
| Devil pilot | Our own builder wrote "at least 1 month" for PTSD where the table says "more than"; a one-word strength change with a real meaning. | overclaim (wording strength) |
| Overlap baseline 2026-11-27 | 26.7% of overlap-trap vignettes still raised a comorbidity alert. | population_overlap |
| Eating disorder vs OCD check 2026-11-28 (PR #10) | "Not linked to weight concerns" matched weight-driven restriction; most of the remaining 30% of OCD food-ritual traps flagged as ED. Food rituals plus reassurance seeking alone once triggered ED (fixed). | symptom_negation |
| Role-play baseline 2026-11-27 | BM25 matched poorly on reworded questions (15 of 21 answer sections abstained). | retrieval wording (not trained here) |

## What this told us to build

1. Wrong claims should be **near copies** of a true sentence: one treatment, condition, direction word, number or strength word changed, plus true findings from other on-topic studies. Those are the cases the papers say embeddings and LLM checkers miss.
2. Use **real facts** to make them tempting: sibling treatments from the same class, conditions that overlap in symptoms, and real sentences from other studies.
3. Train with **hard negatives** (the wrong near copy) next to a faithful paraphrase, and test on **held-out sources and unseen terms**, so the score shows the pattern was learned and not the word list.
