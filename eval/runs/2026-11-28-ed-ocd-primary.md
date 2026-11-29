# Eating disorder / OCD: primary, both, or body-image boundary (2026-11-28)

Goal (Ali): name the primary condition correctly, or say clearly when both are present. The costly errors are spotting one and missing the other, especially missing OCD that may need a psychiatry referral. Body image concerns sit between the two and are out of scope: recognise them, don't diagnose them.

## What changed
`src/cca/pair.py`, run inside `OverlapAgent.analyze` and returned as `result.pair`:
- **What the behaviour is for** (functional analysis from Ali's earlier ED work). Cue words for weight/shape/food versus harm, contamination, checking or "just right" decide shared behaviours like food rules and reassurance. Cues after a negation in the same sentence ("not about weight") are ignored, and negated phrases don't count as symptom evidence.
- **Outputs:** `primary` (ED or OCD), `both`, or `unclear` with questions. A single piece of evidence for the other condition is kept as `check_also` with a question, never dropped.
- **Body image boundary:** a perceived flaw in appearance with no weight/shape cue raises `boundary` with an out-of-scope note, and mirror checking then doesn't count toward ED.
- **Referral notes:** OCD gets "consider a psychiatrist or OCD specialist (ERP, may include medication)". ED gets "medical check and ED specialist; psychiatrist if mood, anxiety or OCD features too". Drafts for clinician review.
- The resolver accepts symptom matches at similarity 0.62 (`Params.pair_cutoff`) instead of the scorer's 0.7, so a weaker mention of the second condition still counts.

Core scoring, alerts and the 120 core vignettes are untouched.

## Results
Sets: `eval/vignettes_pair.jsonl` (dev, used to write the cue lists) and `eval/vignettes_pair_heldout.jsonl` (written after, fair number). 8 each of: ED primary, OCD primary, ED plus one OCD feature, OCD plus one ED feature, both, body image. "Before" = the agent without the resolver (ED found if suggested, OCD found if top or alert condition).

| Held-out (48) | Before | After |
|---|---|---|
| Primary correct | 84% | **100%** |
| Both conditions surfaced (when both present) | 33% | **92%** |
| "Both" cases labelled both | 38% | **100%** |
| **OCD missed when present** | **50%** | **6%** |
| ED missed when present | 6% | 0% |
| ED raised on OCD-primary cases | 0% | 25% (as a check-also question) |
| Body image: boundary flagged | n/a | 100% |
| Body image: ED raised | 25% | 0% |

Dev set: primary 100%, both surfaced 96%, OCD missed 3%, body image ED 0%.

## Remaining errors (held-out)
- **2 of 8 OCD-primary cases get an ED check-also question** ("strict steps around meals because any change could cause trouble" matched fear-based food avoidance). This is the cautious direction Ali asked for, but it's a false prompt.
- **2 "ED plus one OCD feature" cases miss OCD**, because the writer turned "repeated checking" into body checking, so the text has no OCD feature. That's a real ambiguity worth a question in the product: is the checking about the body or about locks and harm?
- One held-out vignette was a writer refusal and was rewritten; the writer now rejects refusals.

## Limits
- The cue lists are hand-written and English-only; the dev set shaped them. A model-based "what is this for?" step is the natural next version, checked against these lists.
- n = 8 per kind (each case is 12.5 points). Synthetic text, one writer model.
- Referral wording and the ED/OCD cue lists need clinician review before anything is live.
