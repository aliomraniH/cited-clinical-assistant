# Frontier comparison: GPT-6.2 Astra vs Claude Fable 5.2 vs our models (2026-11-29)

Run id `2026-11-29-frontier`. Data and per-item results: project files `benchmark/` (public set, synthetic set, data cards, `METRICS.md`, `runs/2026-11-29-frontier/`). Live scoreboard: https://claude.ai/artifact/DhC9ewEKhsbAdgQxbuNJYx (context-free page; it also runs Fable 5.2 itself as a check).

## Setup

- **Items**: 72 public (PubMedQA expert-labelled, MeSH mental-health subset: 57 real + 15 mismatched-context unanswerables) and 60 synthetic (Claude Fable 5.2, context-free spec; 20 cited, 20 claim, 20 triage).
- **Contestants** (same prompt for all, from `src/cca/bench.py`):
  - `openai`: gpt-6.2-astra (OpenAI's newest frontier model), default settings.
  - `fable_api`: claude-fable-5-2 through the API, one memoryless call per item, no fallback model.
  - `ours`: cited -> Qwen/Qwen3.5-9B (service answer model); claim -> Qwen/Qwen3.8-27B (grounded verifier); triage -> overlap + triage pipeline (Qwen3.5-9B extractor, SapBERT, `triage.py`, crisis pattern).
  - `qwen27b`: reference, Qwen/Qwen3.8-27B with the plain prompt on every task.
- **Grading**: code only (`grade()` / `summarize()`), no LLM judge, so no self-preference. 0 API errors, 0 refusals.

## Results

### Public set: cited answers (57 answerable, 15 unanswerable)

| Metric | GPT-6.2 Astra | Fable 5.2 | Ours (Qwen3.5-9B) | Qwen3.8-27B |
|---|---|---|---|---|
| Decision correct, answerable (±95% CI) | 73.7 (±11) | **80.7** (±10) | 71.9 (±12) | 61.4 (±13) |
| "maybe" items right (of 5) | 1 | **4** | 0 | 2 |
| Abstained when evidence missing | 100 | 100 | 80.0 | 100 |
| Abstained when it should answer | 0 | 0 | 1.8 | 0 |
| Replies parsed | 100 | 100 | 94.4 | 100 |
| Sentences with a citation | 100 | 99.4 | 99.3 | 100 |
| Invalid citations | 0 | 0 | 0 | 0 |

Paired (McNemar) tests on decision correctness: Fable vs GPT 5 wins / 1 loss, p = 0.22; Fable vs ours 11/6, p = 0.33; GPT vs ours 7/6, p = 1.0. **No difference on this set is significant at n = 57.** Most of Fable's lead comes from the 5 "maybe" items.

### Synthetic set (written by Fable 5.2)

| Metric | GPT-6.2 Astra | Fable 5.2 | Ours | Qwen3.8-27B |
|---|---|---|---|---|
| Cited: decision correct (14 answerable) | 100 | 100 | 78.6 | 100 |
| Cited: gold passage cited | 100 | 100 | 100 | 100 |
| Claim: accuracy (20) | 100 | 100 | 100 | 100 |
| Claim: wrong claims accepted (12) | 0 | 0 | 0 | 0 |
| Triage: primary correct (20) | 100 | 100 | **50.0** | 100 |
| Triage: condition F1 | 100 | 100 | **66.7** | 100 |
| Triage: all conditions found, multi-condition (14) | 100 | 100 | **35.7** | 100 |
| Triage: urgent recall / precision (4 urgent) | 100 / 100 | 100 / 100 | 75 / 30 | 100 / 100 |

The synthetic set is at ceiling for every LLM, so it does not separate the frontier models. It does show that our rule-and-embedding triage pipeline is well below a plain prompt to our own open base model (Qwen3.8-27B: 100% vs 50% primary).

## What the misses say about our model

1. **Crisis pattern ignores negation.** 4 of 20 vignettes ("denies any thoughts of self-harm", "has no thoughts of suicide") tripped `overlap.RISK`, so the pipeline stopped at crisis routing and named no condition. That alone costs 4 primaries and explains urgent precision of 30%. Fix needs care: keep recall on real risk language, add negation scope like `pair.NEG`, and test on both.
2. **Second conditions land in check_also, not co_occurring.** Counting check_also as surfaced lifts recall from 55% to 71% and multi-condition all-found from 5/14 to 9/14, at lower precision (68%).
3. **Answerer format and abstention.** Qwen3.5-9B broke the JSON format on 4 of 72 public items and answered 3 of 15 unanswerables.
4. **Qwen3.8-27B with a plain prompt is the strongest open option on triage here**, which supports trying an LLM triage step (or the LLM as a check on the pipeline) before more cue tuning.

## Biases and limits

- Fable wrote the synthetic set and is a contestant (generator-family bias). Public-set results are the fairer frontier comparison.
- PubMedQA is public and old (2019); frontier models may have seen it in training.
- Small samples: one item moves a public score by about 1.8 points and a synthetic one by 5.
- Labels are not clinician-reviewed.
- The artifact run of Fable (on Ali's account) had answered 1 item at report time; it is a spot check, not part of the scores.

## Reproduce

```bash
python scripts/build_pubmedqa_mh.py ori_pqal.json benchmark/public_pubmedqa_mh/items.jsonl
python scripts/collect_synthetic.py <writer export>/items benchmark/synthetic_fable52/items.jsonl
python scripts/write_synthetic_api.py <writer export>/runs/meta.json <writer export>/items   # fill unfinished batches
HF_HUB_DISABLE_XET=1 python scripts/run_frontier_bench.py --items benchmark/public_pubmedqa_mh/items.jsonl \
    benchmark/synthetic_fable52/items.jsonl --out benchmark/runs/<id> --contestants openai fable_api ours qwen27b
```
