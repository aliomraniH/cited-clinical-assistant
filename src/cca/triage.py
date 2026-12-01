"""Primary / secondary and referral layer over the overlap agent, for every condition.

For each condition it counts evidence: matched symptoms specific to that condition plus
context cues in the text (trauma words for PTSD, "since childhood" for ADHD, drinking for
substance use, and so on; negated cues are skipped). Then:

  primary      the condition with the most evidence (needs >= primary_min)
  co_occurring other conditions with clear evidence (>= both_min)
  check_also   conditions with a single piece of evidence: never dropped, asked about
  questions    "which came first" questions for each pair that is surfaced
  referrals    one note per surfaced condition, plus a note when more than one is present
  red_flags    withdrawal, psychosis, mania, medical risk with eating changes

Eating disorder vs OCD is decided by pair.py (function of the behaviour), which this layer
defers to. Config: config/triage.json (draft for clinician review). Never diagnoses.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .pair import NEG

TRIAGE_PATH = Path(__file__).resolve().parents[2] / "config" / "triage.json"


@dataclass
class Triage:
    primary: str | None = None
    co_occurring: list[str] = field(default_factory=list)
    check_also: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    questions: list[str] = field(default_factory=list)
    referrals: list[str] = field(default_factory=list)
    red_flags: list[dict] = field(default_factory=list)
    boundary: bool = False   # body image concern outside scope (from pair.py)
    message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class Triager:
    def __init__(self, symptom_map: dict, config: dict | None = None, primary_min: int = 2, both_min: int = 2):
        self.cfg = config or json.loads(TRIAGE_PATH.read_text())
        self.labels = {c: v["label"] for c, v in symptom_map["conditions"].items()}
        self.specific = {c: {s["id"] for s in symptom_map["symptoms"] if s["conditions"] == [c]} for c in self.labels}
        self.any_symptom = {c: {s["id"] for s in symptom_map["symptoms"] if c in s["conditions"]} for c in self.labels}
        self.cues = {c: re.compile(rf"\b(?:{p})\b", re.I) for c, p in self.cfg["cues"].items()}
        self.flags = [(f["id"], re.compile(f["pattern"], re.I), f["message"]) for f in self.cfg["red_flags"]]
        self.primary_min, self.both_min = primary_min, both_min
        self.override_margin = 2  # evidence lead another condition needs to replace the scorer's top

    @staticmethod
    def _hits(rx: re.Pattern, text: str) -> list[str]:
        out = []
        for m in rx.finditer(text):
            before = " ".join(re.split(r"[.;!?]", text[:m.start()])[-1].split()[-8:])
            if not NEG.search(before):
                out.append(m.group(0).lower())
        return out

    def run(self, text: str, kept: set[str], scores: dict[str, float], pair: dict | None = None,
            top: str | None = None) -> Triage:
        t = Triage()
        ev = {}
        for c in self.labels:
            syms = sorted(kept & self.specific[c])
            cues = self._hits(self.cues[c], text) if c in self.cues else []
            # symptoms carry the weight; context cues add at most one point
            ev[c] = {"symptoms": syms, "cues": cues, "score": len(syms) + (1 if cues else 0)}
        if pair:  # eating disorder vs OCD: use the function-based resolver's evidence
            for c in ("ocd", "eating_disorder"):
                if c in pair.get("evidence", {}):
                    ev[c]["score"] = pair["evidence"][c]["score"]
                    ev[c]["cues"] = pair["evidence"][c]["cues"]
                    ev[c]["symptoms"] = pair["evidence"][c]["symptoms"]
        t.evidence = ev
        ranked = sorted(self.labels, key=lambda c: (-ev[c]["score"], -scores.get(c, 0.0)))
        best = ranked[0]
        pair_lead = pair.get("primary") if pair else None
        if pair_lead and ev[pair_lead]["score"] < self.primary_min:
            pair_lead = None  # one weak mention is a check_also, not a primary
        # the resolver only compares ED with OCD: let it pick the primary only when one of the two leads
        pair_in_lead = best in ("ocd", "eating_disorder") or top == "ocd"
        if pair and top in (None, "ocd") and pair_in_lead and (pair_lead or pair.get("boundary")):
            # ED is not a core condition, so the scorer's top can never be ED: let the
            # function-based resolver decide between them
            t.boundary = bool(pair.get("boundary"))
            t.primary = pair_lead or (None if t.boundary else top)
        elif top and ev[best]["score"] < ev[top]["score"] + self.override_margin:
            t.primary = top  # the weighted score's top stands unless clearly outweighed
        elif ev[best]["score"] >= self.primary_min and ev[best]["symptoms"]:
            t.primary = best
        for c in ranked:
            if c == t.primary or ev[c]["score"] == 0:
                continue
            if ev[c]["score"] >= self.both_min:
                t.co_occurring.append(c)
            elif ev[c]["symptoms"] or kept & self.any_symptom[c]:
                t.check_also.append(c)  # a cue alone (e.g. the word "weight") is not enough to ask
        if t.primary is None and t.co_occurring:  # nothing reached primary_min: cannot happen, kept for safety
            t.primary = t.co_occurring.pop(0)
        return self.finish(t, text, pair)

    def finish(self, t: Triage, text: str, pair: dict | None = None) -> Triage:
        """Questions, referrals, red flags and message for whatever primary / co_occurring / check_also
        t holds (also used after an LLM step sets them, see llm_triage.py)."""
        t.questions, t.referrals, t.red_flags = [], [], []
        surfaced = ([t.primary] if t.primary else []) + t.co_occurring + t.check_also
        seq = self.cfg["sequence_questions"]
        for i, a in enumerate(surfaced):
            for b in surfaced[i + 1:]:
                q = seq.get("|".join(sorted((a, b))))
                if q and q not in t.questions:
                    t.questions.append(q)
        t.referrals = [self.cfg["referral"][c] for c in surfaced if c in self.cfg["referral"]]
        if len(([t.primary] if t.primary else []) + t.co_occurring) >= 2:
            t.referrals.append(self.cfg["multi_referral"])
        for fid, rx, msg in self.flags:
            hits = self._hits(rx, text)
            if hits:
                t.red_flags.append({"id": fid, "found": hits[:3], "message": msg})
        t.message = pair.get("message", "") if (t.boundary and pair) else ""
        if t.primary:
            parts = [f"Most evidence points to {self.labels[t.primary]}"]
            if t.co_occurring:
                parts.append("with clear features of " + " and ".join(self.labels[c] for c in t.co_occurring))
            if t.check_also:
                parts.append("also check " + ", ".join(self.labels[c] for c in t.check_also))
            t.message = ("; ".join(parts) + ". This is not a diagnosis. " + t.message).strip()
        elif t.check_also:
            t.message = "Not enough to name a primary condition. Ask about: " + ", ".join(self.labels[c] for c in t.check_also) + "."
        return t
