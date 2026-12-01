# Why the triage pipeline trailed plain Qwen3.8-27B (2026-11-30)

On the 2026-11-29 frontier benchmark our triage pipeline named the right primary condition in
10 of 20 synthetic cases; Qwen3.8-27B with a plain prompt named all 20. This is the per-failure
analysis, the fixes, and a check on cases nobody tuned against.

The crisis gate firing on negated self-harm ("denies thoughts of self-harm") is fixed in a separate
thread. All triage numbers below turn the gate off to score the triage layer itself; the
end-to-end numbers at the bottom keep it on.

## The 10 benchmark misses

| Case | Gold primary | Pipeline said | Root cause | Rules-only fix? | With LLM step |
|---|---|---|---|---|---|
| b1-4, b3-4, b4-3, b4-4 | ocd, adhd, gad, eating_disorder | crisis routing, no condition | Crisis regex ignores negation (other thread) | n/a | n/a |
| b1-1 | gad | eating_disorder | Absent features extracted as symptoms ("does not exercise to compensate" -> driven exercise) and weak matches ("worries about work mistakes" -> driven exercise) counted at the ED/OCD resolver's looser cutoff | yes | yes |
| b1-5 | substance_use (withdrawal) | none | Nothing matched: "drunk a bottle of spirits", "hands shake", "drenched in sweat", "saw insects" all fall below SapBERT's cutoff; the withdrawal red-flag regex misses this wording | no | yes |
| b2-1 | adhd | depression | Normal findings matched as symptoms: "sleeps soundly" -> trouble sleeping, "eats normally" -> appetite change, "one or two beers a week" -> using more than intended | yes | yes |
| b2-2 | eating_disorder | ocd | Purging, 14 kg loss, stopped periods and pulse 42 matched nothing (lay wording and missing symptoms); only "checking" matched | no | yes |
| b3-2 | eating_disorder | ocd | "denies thoughts of harming himself" counted as an OCD harm obsession and an OCD harm cue | yes | yes |
| b4-2 | ocd | depression | "checks the cooker and door" matched below cutoff; depression's shared sleep and appetite symptoms carried the score; onset order ("separately, over the past two months") is invisible to phrase matching | yes | yes |

## Root causes, biggest first

1. **The extractor silently failed on about a third of cases.** Qwen3.5-9B on the Hugging Face router is served by
   several providers. Some (Together, Parasail) run it in thinking mode, spend the whole 2,048-token budget
   thinking and return empty content. `llm_extract` then fell back to the clause splitter without saying so, and
   SapBERT matches long clauses poorly. In the phrase caches made before this fix, 131 of 376 extractions (35%)
   are exact clause-splitter output; for the benchmark's triage items it was 9 and 15 of 20 on two runs. Fix:
   `reasoning_effort="none"` (works on all three providers we hit), retry on an empty reply, a warning when the
   fallback is used, and reading the nested `[[...]]` arrays Qwen sometimes returns.
2. **Absent and normal features were extracted as symptoms.** The prompt said "list every symptom or behaviour
   described", so "does not vomit", "sleeps soundly" and "eats normally" were matched as symptoms. The benchmark
   and held-out cases are full of pertinent negatives; the in-house vignette sets have almost none, so this never
   showed. Fix: the prompt now lists only features the text says are present (`EXTRACT_VERSION = "present-v2"`).
3. **Self-harm denials counted as OCD evidence.** "harm\w*" in the OCD cue and the ED/OCD resolver matched
   "denies thoughts of harming himself", and the negation list had no "denies". Fix: "denies/denied/free of" added
   to the negation list; "harm/hurt ... himself/herself" and "self-harm" no longer count as OCD harm cues.
4. **The ED/OCD resolver could pick the overall primary when neither led.** When the weighted scorer had no top
   condition, the resolver's ED-vs-OCD lead became the primary even if substance use led on evidence. Fix: it
   decides only when OCD or ED leads.
5. **Structural limit of phrase matching.** SapBERT was trained on medical concept names; lay wording ("felt flat
   and empty", "stopped going to football he used to love", "makes herself vomit") often lands below the 0.7
   cutoff while unrelated phrases land above it ("eats little" -> reassurance seeking, 0.75). Phrase-by-phrase
   scoring also cannot weigh onset order or what brought the person in. Rules can't close this gap, so:
6. **Fix: an LLM triage step** (`src/cca/llm_triage.py`). Qwen3.8-27B reads the whole case and names primary and
   co-occurring conditions. The pipeline stays as the evidence layer: every condition it found that the LLM did not
   name is kept as `check_also` (never dropped), and red flags, "which came first" questions and referral notes are
   recomputed over the merged result. If the LLM call fails, the pipeline's own answer stands.
   `evidence.llm.agreed_with_pipeline` records disagreements for review.

Tried and dropped: making the ED/OCD resolver's evidence use the scorer's stricter cutoff inside triage. It cut
ED-set primary accuracy from 100% to 88-90%, so the resolver's looser cutoff is doing real work there.

## Results (crisis gate off; `scripts/run_triage_regression.py`)

Primary correct, %. bench20 = the benchmark's 20 triage cases (written by Claude Fable 5.2). gpt40 = 40 new cases
written by gpt-6.2-astra for this check (`eval/triage_heldout_gpt.jsonl`), not used for tuning.

| Configuration | core120 | ed40 | ed40 held-out | pair48 | pair48 held-out | bench20 | gpt40 |
|---|---|---|---|---|---|---|---|
| As benchmarked (old extractor runs, old code) | 86.7 | 97.5 | 100 | 97.5 | 100 | 60 | 40 |
| + thinking off, retry | 86.7 | 97.5 | 100 | 97.5 | 100 | 65 | 47.5 |
| + present-only extraction | 83.3 | 100 | 100 | 95 | 100 | 80 | 55 |
| + self-harm cue and resolver fixes (rules final) | 83.3 | 100 | 100 | 95 | 100 | 80 | 57.5 |
| + LLM triage step (default) | **98.3** | **100** | **100** | **100** | **100** | **100** | **100** |
| + LLM step, `backed_only` | 98.3 | 100 | 100 | 100 | 100 | 100 | 100 |
| Plain Qwen3.8-27B (benchmark prompt) | | | | | | 100 | 100 |

Other metrics with the LLM step (default / `backed_only`):

| Set | Condition F1 | Gold conditions named (primary or co-occurring) | Gold conditions surfaced (incl. check_also) | Extra conditions named per case |
|---|---|---|---|---|
| core120 | 84.9 / 89.5 | 97.5 / 97.1 | 100 / 100 | 0.40 / 0.24 |
| pair48 | 87.6 / 90.1 | 95.0 / 93.8 | 98.8 / 98.8 | 0.27 / 0.17 |
| bench20 | 98.7 / 94.6 | 100 / 93.3 | 100 / 100 | 0.05 / 0.05 |
| gpt40 | 99.1 / 100 | 100 / 100 | 100 / 100 | 0.03 / 0.00 |

`backed_only` moves an LLM co-occurring condition with no pipeline evidence at all into check_also. It names fewer
extra conditions on the in-house sets but misses real co-occurring ADHD on the benchmark, where SapBERT found no
ADHD evidence. Default is off, because a missed co-occurring condition is the costly error; nothing is dropped
either way.

Note on noise: in-house sets moved by a few points between extractor prompts (core120 86.7 -> 83.3) with no
pattern in which cases flipped; one changed word in an extracted phrase can flip a vague case. Those sets were
written without pertinent negatives and are close to the rules they were tuned with.

## End to end, crisis gate on (`run_frontier_bench.ours_triage`, now with the LLM step)

| Set | Primary | Condition F1 | All conditions found (multi) | Urgent recall / precision |
|---|---|---|---|---|
| bench20 | 80 (was 50) | 88.2 (was 66.7) | 78.6 (was 35.7) | 75 / 30 |
| gpt40 | 55 | 67.4 | 33.3 | 66.7 / 28.6 |

Every remaining bench20 miss is a crisis-gate case. On gpt40, 17 of 40 cases trip the gate (only 5 are truly
urgent), because the held-out writer was asked for realistic pertinent negatives such as "denies self-harm"; of the
23 that reach triage, 22 get the right primary. The negation fix in the other thread is now the whole gap.

## Limits

- The LLM step makes the triage primary mostly the LLM's call; the pipeline's value is now the evidence, the
  never-dropped check_also list, red flags, sequence questions and referrals. Both test sets are LLM-written and at
  ceiling for a 27B model, so they show the gap closed, not how the hybrid does on real intake notes.
- One extra model call per case (Qwen3.8-27B, about 1-3 s on the router).
- Labels are not clinician-reviewed.

## Reproduce

```bash
python scripts/write_triage_heldout.py eval/triage_heldout_gpt.jsonl        # already in the repo
python scripts/run_triage_regression.py --bench-items <project files>/benchmark/synthetic_fable52/items.jsonl \
    [--extract-version v1|v1-nothink|present-v2] [--llm Qwen/Qwen3.8-27B [--backed-only]] --out items.jsonl
```

Phrase and LLM caches for the repo's sets are in `eval/overlap_runs/`; those for the benchmark items stay beside
the items in project files (`benchmark/synthetic_fable52/cache/`), because the benchmark set is not in this public
repo. Per-item outputs: `eval/overlap_runs/20261130-triage-root-cause/`.
