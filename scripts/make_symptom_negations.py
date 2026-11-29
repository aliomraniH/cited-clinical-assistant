"""Symptom-level weak point: a phrase that names a behaviour but explicitly denies the symptom's
meaning ("food rules that have nothing to do with weight") still matches the symptom, because
embeddings ignore "not". Seen in the eating disorder vs OCD check (eval/runs/2026-11-28-ed-vs-ocd.md).

For every symptom in config/symptom_map.json the devil (another model family) writes plain-language
phrases that DO describe the symptom and phrases that describe the same surface behaviour while saying
it is NOT this symptom (negated, or driven by a different reason). Labels come from which list a phrase
was asked for, and code keeps a "not this symptom" phrase only if it carries a negation or a reason cue.

Split by symptom. The eating disorder symptoms and the shared food-ritual and reassurance symptoms are
always held out, so the ED vs OCD problem is never trained on.

Usage:
  python scripts/make_symptom_negations.py --devil openai:gpt-5.5
Writes data/weak_points/symptom_negations/pairs.jsonl and phrases.jsonl (gitignored).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cca.devil import parse_json  # noqa: E402
from cca.roleplay import make_client  # noqa: E402
from cca.weakpoints import split_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HELD_OUT = {"food_rituals", "reassurance_seeking", "restrict_weight", "body_checking", "driven_exercise",
            "food_fear_avoidance", "urges_rituals"}
NEG_CUE = re.compile(r"\b(not|no|never|nothing|without|isn't|aren't|doesn't|don't|didn't|wasn't|rather than|"
                     r"instead|only because|because|unrelated|has nothing|other than)\b|n't\b", re.I)

PROMPT = """You help test a symptom matcher in a mental-health research tool. You get one symptom.
Write JSON only: {"is": ["...", "...", "...", "..."], "is_not": ["...", "...", "...", "..."]}
- "is": 4 short phrases (3-12 words) in the way a clinician's note or a person might say it, that clearly describe this symptom.
- "is_not": 4 short phrases that mention the same surface behaviour or words but clearly say it is NOT this symptom:
  either negate it ("not worried about weight") or give a different reason for the behaviour
  ("cuts food into pieces because of germs, not weight"). Each must contain an explicit negation or reason.
No numbers. No names."""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symptom-map", type=Path, default=ROOT / "config" / "symptom_map.json")
    ap.add_argument("--devil", default="openai:gpt-5.5")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "weak_points" / "symptom_negations")
    a = ap.parse_args()
    smap = json.loads(a.symptom_map.read_text())
    devil = make_client(a.devil)

    def ask(s):
        raw = devil.complete([{"role": "system", "content": PROMPT},
                              {"role": "user", "content": f"Symptom: {s['label']}\nExamples: {'; '.join(s['variants'])}"}],
                             max_tokens=800)
        return s, parse_json(raw) or {}

    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(ask, smap["symptoms"]))
    a.out.mkdir(parents=True, exist_ok=True)
    phrases, pairs, dropped = [], [], 0
    for s, d in got:
        split = "test" if s["id"] in HELD_OUT else ("train" if split_of(s["id"], dev=0.0, test=0.2) == "train" else "test")
        pos = [p for p in d.get("is", []) if isinstance(p, str) and 2 <= len(p.split()) <= 15]
        neg = [p for p in d.get("is_not", []) if isinstance(p, str) and NEG_CUE.search(p)]
        dropped += len(d.get("is_not", [])) - len(neg)
        for p in pos:
            phrases.append({"symptom": s["id"], "text": p, "label": "is", "split": split})
        for n in neg:
            phrases.append({"symptom": s["id"], "text": n, "label": "is_not", "split": split, "synthetic_false": True})
        for i, n in enumerate(neg):
            if pos:
                pairs.append({"anchor": s["label"], "positive": pos[i % len(pos)], "negative": n,
                              "weak_point": "symptom_negation", "source_id": s["id"], "split": split})
    for name, rows in (("phrases", phrases), ("pairs", pairs)):
        with open(a.out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"symptoms": len(got), "phrases": len(phrases), "pairs": len(pairs), "dropped_no_cue": dropped,
                      "test_symptoms": sorted({p["symptom"] for p in phrases if p["split"] == "test"})}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
