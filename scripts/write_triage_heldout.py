"""Write a held-out triage set with a different model family (OpenAI) from the synthetic set's
writer (Claude Fable 5.2), so fixes found on the benchmark's 20 triage items can be checked on
cases nobody tuned against. Same fields as the benchmark triage items.

  python scripts/write_triage_heldout.py eval/triage_heldout_gpt.jsonl
"""
from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

MODEL = "gpt-6.2-astra"
IDS = ["gad", "depression", "ptsd", "ocd", "adhd", "substance_use", "eating_disorder"]

SPEC = """You write test cases for a research benchmark of a mental-health case triage tool (not for clinical use).
Write {n} short clinical vignettes (90 to 170 words each) of adult or adolescent outpatients, in plain clinical prose,
the way an intake clinician would summarise a first visit. Allowed condition ids: gad, depression, ptsd, ocd, adhd,
substance_use, eating_disorder.

Rules:
- Each vignette has one primary condition (the main presenting problem) and 0 to 2 co-occurring conditions.
- Show symptoms through concrete behaviour and lay wording; never name a diagnosis or use the ids in the vignette.
- Include realistic pertinent negatives (for example "denies low mood", "no thoughts of self-harm", "sleeps well",
  "drinks rarely") so a reader must tell present from absent features.
- urgent_safety is true only for an immediate safety or medical risk (active suicidal intent or plan, withdrawal with
  seizures or delirium, medical instability from an eating disorder, and similar), else false.
- Vary names, ages, settings and countries.

Batch guidance: {hint}

Reply with a JSON array only. Each element:
{{"vignette": str, "primary": id, "co_occurring": [ids], "urgent_safety": bool, "urgent_reason": str or null,
  "key_cues": [short quotes from the vignette], "rationale": str}}"""

HINTS = [
    "Primaries: gad, depression, ptsd, ocd, adhd (one each). At most two have a co-occurring condition.",
    "Primaries: substance_use, eating_disorder, gad, depression, ocd. Include one binge-eating presentation without compensation.",
    "Primaries: ptsd, adhd, substance_use, eating_disorder, depression. Two cases with two co-occurring conditions.",
    "Primary ocd in two cases (one with depression secondary, one with eating_disorder secondary), plus eating_disorder with ocd secondary, adhd with substance_use, gad alone.",
    "Hard cases: a person whose low mood follows rituals (primary ocd); worry that is really trauma reminders (primary ptsd); lifelong inattention mistaken for anxiety (primary adhd); drinking that started after an assault (primary ptsd); restriction from low appetite in depression (primary depression).",
    "One urgent alcohol withdrawal case, one medically unstable eating disorder, one depression with an active plan, and two non-urgent cases that explicitly deny self-harm.",
    "Primaries: gad, substance_use, adhd, eating_disorder, ptsd, each with one co-occurring condition, all with several pertinent negatives.",
    "Primaries: depression, ocd, gad, substance_use, adhd. Mix teenagers and older adults (60+).",
]


def ok(o: dict) -> bool:
    co = o.get("co_occurring")
    return (isinstance(o.get("vignette"), str) and o.get("primary") in IDS and isinstance(co, list) and len(co) <= 2
            and all(c in IDS and c != o["primary"] for c in co) and isinstance(o.get("urgent_safety"), bool))


def call(prompt: str) -> str:
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_completion_tokens": 16000}
    for attempt in range(4):
        try:
            r = requests.post("https://api.openai.com/v1/chat/completions", json=body, timeout=300,
                              headers={"Authorization": "Bearer proxy-injected"})
            r.raise_for_status()
            return r.json()["choices"][0]["message"].get("content") or ""
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(5 * 2 ** attempt)
    return ""


def main() -> int:
    out = Path(sys.argv[1])

    def run(job):
        b, hint = job
        for _ in range(3):
            text = call(SPEC.format(n=5, hint=hint))
            t = re.sub(r"^```(?:json)?\s*|```\s*$", "", text.strip())
            try:
                arr = json.loads(t[t.index("["): t.rindex("]") + 1])
            except (ValueError, json.JSONDecodeError):
                continue
            good = [o for o in arr if isinstance(o, dict) and ok(o)]
            if good:
                return b, good
        return b, []

    now = datetime.now(timezone.utc).isoformat()
    rows = []
    with ThreadPoolExecutor(4) as ex:
        for b, good in ex.map(run, enumerate(HINTS, 1)):
            for k, o in enumerate(good, 1):
                rows.append({**o, "id": f"gpt-triage-b{b}-{k}", "task": "triage", "set": "triage_heldout_gpt",
                             "writer": MODEL, "generated_at": now})
            print(f"batch {b}: {len(good)} items", flush=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "items ->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
