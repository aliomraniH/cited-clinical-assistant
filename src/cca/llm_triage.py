"""LLM triage step: an open model reads the whole case and names the primary and co-occurring
conditions; the rule-and-embedding pipeline stays as the evidence layer around it.

Why: on the 2026-11-29 benchmark the pipeline alone named the right primary in 50% of the
synthetic cases (60% with the crisis gate off) while Qwen3.8-27B with a plain prompt got 100%.
The pipeline's limits are structural: it matches short phrases one at a time, so it cannot weigh
onset order ("separately, over the past two months"), pertinent negatives, or which problem brought
the person in, and SapBERT matches lay wording poorly. The LLM is good at exactly that.

Merge rule (never drops what the pipeline found):
  primary, co_occurring  from the LLM when its reply parses and uses known ids, else the pipeline's
  check_also             pipeline conditions (primary, co_occurring, check_also) the LLM did not name
  red_flags, questions,
  referrals, message     recomputed by Triager.finish over the merged lists
  llm                    the LLM's reply, and whether it agreed with the pipeline's primary
Never diagnoses; the referral layer and its "not a diagnosis" wording are unchanged.
"""
from __future__ import annotations

import json
import re

MODEL = "Qwen/Qwen3.8-27B"

PROMPT = """You help a clinician sort an outpatient mental health intake. You do not diagnose.
Condition ids: {ids}.
Read the case and decide:
- primary: the one condition that best explains the main presenting problem (what brought the person in, or what came first and drives the rest).
- co_occurring: 0 to 2 other conditions from the list that are clearly also present in their own right. Leave out a condition whose features are better explained by the primary one.
Count only features the case says are present. Features it says are absent, denied or normal ("denies low mood", "sleeps well", "drinks one beer a week") are not evidence.
Reply with JSON only: {{"primary": "<id>", "co_occurring": ["<id>", ...], "evidence": {{"<id>": ["short quote", ...]}}}}

Case: {text}"""


def parse(raw: str, ids: set[str]) -> dict | None:
    raw = re.sub(r"<think>.*?(?:</think>|$)", "", raw or "", flags=re.S)
    raw = re.sub(r"^```(?:json)?\s*|```\s*$", "", raw.strip(), flags=re.M)
    start = raw.find("{")
    while start >= 0:
        depth = 0
        for i in range(start, len(raw)):
            depth += {"{": 1, "}": -1}.get(raw[i], 0)
            if depth == 0:
                try:
                    obj = json.loads(raw[start:i + 1])
                except json.JSONDecodeError:
                    break
                if obj.get("primary") in ids:
                    co = [c for c in obj.get("co_occurring") or [] if c in ids and c != obj["primary"]]
                    return {"primary": obj["primary"], "co_occurring": list(dict.fromkeys(co))[:2],
                            "evidence": obj.get("evidence") if isinstance(obj.get("evidence"), dict) else {}}
                break
        start = raw.find("{", start + 1)
    return None


class LLMTriage:
    def __init__(self, client, ids: list[str], tries: int = 2):
        self.client, self.ids, self.tries = client, ids, tries

    def __call__(self, text: str) -> dict | None:
        prompt = PROMPT.format(ids=", ".join(self.ids), text=text)
        for _ in range(self.tries):
            msgs = [{"role": "user", "content": prompt}]
            try:
                try:
                    raw = self.client.complete(msgs, max_tokens=600, reasoning_effort="none")
                except TypeError:  # a client without reasoning_effort (Anthropic / OpenAI wrappers)
                    raw = self.client.complete(msgs, max_tokens=600)
            except Exception:  # noqa: BLE001 - network or provider error: fall back to the pipeline
                continue
            got = parse(raw, set(self.ids))
            if got:
                return got
        return None


def merge(triager, t, text: str, llm: dict | None, pair: dict | None = None, backed_only: bool = False):
    """t: the pipeline's Triage. Returns it updated in place with the LLM's primary / co_occurring.
    backed_only: move an LLM co-occurring condition with no pipeline evidence at all to check_also
    (fewer extra conditions named, but misses some real ones; off by default because a missed
    co-occurring condition is the costly error)."""
    if not llm:
        t.evidence["llm"] = {"used": False}
        return t
    pipeline = ([t.primary] if t.primary else []) + t.co_occurring + t.check_also
    agreed = llm["primary"] == t.primary
    # a co-occurring condition the pipeline found no evidence for at all is asked about, not asserted
    ev = {c: e.get("score", 0) for c, e in t.evidence.items() if isinstance(e, dict)}
    co = [c for c in llm["co_occurring"] if not backed_only or ev.get(c, 0) > 0]
    unbacked = [c for c in llm["co_occurring"] if c not in co]
    t.primary, t.co_occurring = llm["primary"], co
    named = {t.primary, *t.co_occurring}
    t.check_also = [c for c in pipeline if c not in named] + [c for c in unbacked if c not in pipeline]
    t.evidence["llm"] = {"used": True, "agreed_with_pipeline": agreed, "pipeline_primary": pipeline[0] if pipeline else None,
                         "quotes": llm.get("evidence", {})}
    return triager.finish(t, text, pair)
