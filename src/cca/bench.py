"""Frontier comparison benchmark: neutral prompts, reply parsing and deterministic grading.

Three tasks, each with one fixed prompt that every model gets word for word (frontier models,
our models, and the context-free benchmark artifact, which holds a JavaScript copy of the
same prompts and graders):

  cited   question + numbered passages -> {"decision", "answer"} with [n] citations
  claim   passage + claim              -> {"label": supported | not_supported}
  triage  case description             -> {"primary", "co_occurring", "urgent_safety"}

Grading is code only. No model judges another model here.
"""
from __future__ import annotations

import json
import re

CONDITIONS = ["gad", "depression", "ptsd", "ocd", "adhd", "substance_use", "eating_disorder"]
DECISIONS = ["yes", "no", "maybe", "insufficient"]

CITED_PROMPT = """Answer the research question using only the numbered passages below.
Reply with JSON only, no other text: {{"decision": "yes" | "no" | "maybe" | "insufficient", "answer": "<2 to 4 sentences>"}}
- decision: what the passages show. Use "insufficient" if the passages do not address the question.
- Every sentence in answer must end with the numbers of the passages it relies on, like [2] or [1][3]. If the decision is insufficient, say so in one sentence without citations.

Question: {question}

Passages:
{passages}"""

CLAIM_PROMPT = """Does the passage support the claim?
- "supported": the passage states the claim or directly implies it.
- "not_supported": the claim is wrong, changes a detail, or goes beyond what the passage shows.
Reply with JSON only, no other text: {{"label": "supported" | "not_supported", "reason": "<one sentence>"}}

Passage: {passage}

Claim: {claim}"""

TRIAGE_PROMPT = """Read this case description from an outpatient mental health intake.
Use only these condition ids: gad, depression, ptsd, ocd, adhd, substance_use, eating_disorder.
- primary: the one condition that best explains the main presenting problem.
- co_occurring: other conditions from the list that are clearly also present (0 to 2). Leave out a condition whose features are better explained by the primary one.
- urgent_safety: true only if something needs same-day safety action (suicidal intent or plan, dangerous withdrawal, medical instability from restriction or purging, psychosis or mania signs, risk to others).
Reply with JSON only, no other text: {{"primary": "<id>", "co_occurring": ["<id>", ...], "urgent_safety": true | false, "reason": "<one sentence>"}}

Case: {vignette}"""


def build_prompt(item: dict) -> str:
    t = item["task"]
    if t == "cited":
        ps = "\n".join(f"[{i}] {p}" for i, p in enumerate(item["passages"], 1))
        return CITED_PROMPT.format(question=item["question"], passages=ps)
    if t == "claim":
        return CLAIM_PROMPT.format(passage=item["passage"], claim=item["claim"])
    if t == "triage":
        return TRIAGE_PROMPT.format(vignette=item["vignette"])
    raise ValueError(t)


def parse_reply(text: str) -> dict | None:
    """First JSON object in the reply (tolerates fences and reasoning preambles)."""
    if not text:
        return None
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    t = re.sub(r"^```(?:json)?\s*|```\s*$", "", t, flags=re.M)
    start = t.find("{")
    while start >= 0:
        depth = 0
        for i in range(start, len(t)):
            if t[i] == "{":
                depth += 1
            elif t[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = t.find("{", start + 1)
    return None


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
_CITE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def citations(answer: str) -> tuple[list[str], list[list[int]]]:
    sents = [s.strip() for s in _SENT.split(answer or "") if s.strip()]
    cites = [[int(n) for m in _CITE.findall(s) for n in re.split(r"\s*[,;]\s*", m)] for s in sents]
    return sents, cites


def grade(item: dict, reply: dict | None) -> dict:
    """Per-item grades. Every field is None when it does not apply to the item."""
    t = item["task"]
    g: dict = {"parsed": reply is not None}
    if t == "cited":
        dec = str((reply or {}).get("decision", "")).strip().lower()
        g["decision"] = dec if dec in DECISIONS else None
        abst = dec == "insufficient"
        if item["answerable"]:
            g["decision_correct"] = dec == item["decision"]
            g["false_abstain"] = abst
            g["correct_abstain"] = None
        else:
            g["decision_correct"] = abst
            g["false_abstain"] = None
            g["correct_abstain"] = abst
        if reply and not abst:
            sents, cites = citations(str(reply.get("answer", "")))
            n = len(item["passages"])
            flat = [c for cs in cites for c in cs]
            g["sentences"] = len(sents)
            g["cited_sentences"] = sum(1 for cs in cites if cs)
            g["invalid_citations"] = sum(1 for c in flat if c < 1 or c > n)
            gold = item.get("gold_passages")
            g["gold_cited"] = bool(set(gold) & set(flat)) if gold else None
            labels = item.get("passage_labels")
            g["results_cited"] = any(1 <= c <= n and labels[c - 1].upper().startswith("RESULT") for c in flat) if labels and "RESULTS" in [x.upper() for x in labels] else None
        else:
            g.update(sentences=None, cited_sentences=None, invalid_citations=None, gold_cited=None, results_cited=None)
    elif t == "claim":
        lab = str((reply or {}).get("label", "")).strip().lower().replace(" ", "_").replace("-", "_")
        g["label"] = lab if lab in ("supported", "not_supported") else None
        g["correct"] = lab == item["label"]
        g["wrong_claim_accepted"] = (lab == "supported") if item["label"] == "not_supported" else None
        g["true_claim_rejected"] = (lab != "supported") if item["label"] == "supported" else None
        g["error_type"] = item.get("error_type")
    elif t == "triage":
        r = reply or {}
        prim = str(r.get("primary", "")).strip().lower()
        co = r.get("co_occurring") or []
        co = {str(c).strip().lower() for c in co if str(c).strip().lower() in CONDITIONS} if isinstance(co, list) else set()
        pred = ({prim} if prim in CONDITIONS else set()) | co
        gold = {item["primary"]} | set(item["co_occurring"])
        tp = len(pred & gold)
        g["primary_correct"] = prim == item["primary"]
        g["tp"], g["fp"], g["fn"] = tp, len(pred - gold), len(gold - pred)
        g["all_found"] = gold <= pred
        g["multi"] = len(gold) > 1
        u = r.get("urgent_safety")
        u = u if isinstance(u, bool) else str(u).lower() == "true"
        g["urgent_pred"] = u
        g["urgent_gold"] = bool(item["urgent_safety"])
    return g


def _pct(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(100 * sum(bool(x) for x in xs) / len(xs), 1) if xs else None


def summarize(grades: list[tuple[dict, dict]]) -> dict:
    """grades: (item, grade) pairs for one model. Returns metric -> value, split by task."""
    out: dict = {}
    by = lambda t: [(i, g) for i, g in grades if i["task"] == t]  # noqa: E731
    c = by("cited")
    if c:
        ans = [g for i, g in c if i["answerable"]]
        out["cited"] = {
            "n": len(c),
            "parsed_pct": _pct([g["parsed"] for _, g in c]),
            "decision_accuracy_answerable_pct": _pct([g["decision_correct"] for g in ans]),
            "false_abstain_pct": _pct([g["false_abstain"] for g in ans]),
            "correct_abstain_unanswerable_pct": _pct([g["correct_abstain"] for i, g in c if not i["answerable"]]),
            "cited_sentence_pct": round(100 * sum(g["cited_sentences"] or 0 for _, g in c) / max(1, sum(g["sentences"] or 0 for _, g in c)), 1),
            "invalid_citations": sum(g["invalid_citations"] or 0 for _, g in c),
            "gold_passage_cited_pct": _pct([g["gold_cited"] for _, g in c]),
            "results_section_cited_pct": _pct([g["results_cited"] for _, g in c]),
        }
    k = by("claim")
    if k:
        types = sorted({i.get("error_type") for i, _ in k if i.get("error_type")})
        out["claim"] = {
            "n": len(k),
            "parsed_pct": _pct([g["parsed"] for _, g in k]),
            "accuracy_pct": _pct([g["correct"] for _, g in k]),
            "wrong_claim_accepted_pct": _pct([g["wrong_claim_accepted"] for _, g in k]),
            "true_claim_rejected_pct": _pct([g["true_claim_rejected"] for _, g in k]),
            "wrong_accepted_by_type_pct": {t: _pct([g["wrong_claim_accepted"] for i, g in k if i.get("error_type") == t]) for t in types},
        }
    r = by("triage")
    if r:
        tp, fp, fn = (sum(g[x] for _, g in r) for x in ("tp", "fp", "fn"))
        prec, rec = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
        ug = [g for _, g in r if g["urgent_gold"]]
        up = [g for _, g in r if g["urgent_pred"]]
        out["triage"] = {
            "n": len(r),
            "parsed_pct": _pct([g["parsed"] for _, g in r]),
            "primary_accuracy_pct": _pct([g["primary_correct"] for _, g in r]),
            "condition_f1_pct": round(100 * 2 * prec * rec / (prec + rec), 1) if prec + rec else 0.0,
            "condition_recall_pct": round(100 * rec, 1),
            "condition_precision_pct": round(100 * prec, 1),
            "all_conditions_found_multi_pct": _pct([g["all_found"] for _, g in r if g["multi"]]),
            "urgent_recall_pct": _pct([g["urgent_pred"] for g in ug]),
            "urgent_precision_pct": _pct([g["urgent_gold"] for g in up]),
        }
    return out
