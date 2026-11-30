"""Is an extracted symptom phrase a denial?

The phrase extractor copies case text closely, so it returns denials too: "does not drink or
use drugs", "has no unwanted images or urges", "no shakes or sweats". Embedding matching
ignores the "not" and counts them as the symptom. Many real symptoms are worded with a
negation, though ("no energy", "could not stay seated", "no longer enjoys choir", "has not
slept for two nights"), so a plain "contains not" rule would drop them.

A phrase is a denial when:
- it uses a denial verb ("denies", "denied", "negative for", "free of"), or
- "no" / "not" / "never" / "does not" ... governs a behaviour or problem, not a lost function.
  Lost functions (energy, interest, pleasure, sleep, appetite, focus, sitting still, stopping,
  controlling, enjoying, feeling, remembering, leaving the house, driving ...) stay symptoms, or
- it ends by attributing the behaviour elsewhere ("..., not weight", "not because of shape").
Inability ("can't", "cannot", "could not", "unable to") and "no longer" are never denials.
"""
from __future__ import annotations

import re

# "no X" / "not X-ing" where the missing thing is the symptom
_FUNCTION = (
    r"energy|interest\w*|pleasure|joy|enjoy\w*|fun|motivation|drive|appetite|hunger|hope|future|value|worth|"
    r"relief|rest|sleep\w*|slept|asleep|concentrat\w*|focus\w*|attention|memory|remember\w*|recall\w*|"
    r"sit\w*|seated|stay\w*|stop\w*|control\w*|relax\w*|finish\w*|complet\w*|feel\w*|felt|care|caring|cope|coping|"
    r"lift\w*|return\w*|get(?:ting)? (?:up|out)|leav\w*|left the house|go(?:ing)? out|went out|driv\w*|drove|"
    r"eat\w*|ate|work\w*|wash(?:ed)? (?:for|in)|shower\w*|laugh\w*|smil\w*|speak\w*|talk\w*|friends?|"
    r"wait\w*|organi[sz]\w*|follow(?:ing)? through|keep(?:ing)? up|trust\w*|close|connect\w*|"
    r"own|real|like (?:her|him|them|me|us)\b|like (?:her|him|them|my)sel\w*|know\w*|knew|like (?:her|his|their|my) own|worth anything|good enough|their fault|"
    r"in that precise order|aligned|balanced|arranged|symmetric\w*|even|neat|right|just right|orderly|lined up|"
    r"mandatory|optional|ease|go away|without"
)
_DENY_VERB = re.compile(r"\b(?:denie[sd]|deny(?:ing)?|negative for|rules? out|ruled out|absence of)\b"
                        r"|(?:^|\b(?:is|are|was|were|been|remains?|stays?)\s+)free (?:of|from)\b", re.I)
_NEG = re.compile(r"\b(?:no|not|never|none|nor|^without|doesn'?t|don'?t|didn'?t|isn'?t|wasn'?t|hasn'?t|haven'?t|hadn'?t)\b", re.I)
_NEVER_DENIAL = re.compile(
    r"\b(?:can'?t|cannot|could ?n'?t|could not|unable|no longer|not able|won'?t stop|nothing (?:helps|feels|seems)|despite)\b"
    # conditional or feared content: "upset if steps are not followed", "sweats when not using",
    # "needs to feel certain that something bad will not happen"
    r"|\b(?:if|when|whenever|unless|until)\b[^,]*\b(?:not|no|never)\b"
    r"|\b(?:fear\w*|afraid|scared|worr\w*|certain|sure|ensure|doubt\w*)\b[^,]*\b(?:not|no|never)\b", re.I)
_ATTRIBUTION = re.compile(r"(?:,|\bbut)\s*not\b[^,]*$|\bnot (?:because|due|linked|related|about|driven by|from|for)\b", re.I)
_FUNCTION_AFTER = re.compile(rf"^\W*(?:(?:any|a|an|the|much|enough|real|more|very|his|her|their|my|been|being|had|have|"
                             rf"able to|to|feel(?:ing)?|get(?:ting)?|really|as|in|at all)\s+)*(?:{_FUNCTION})\b", re.I)


def denied(phrase: str) -> bool:
    p = phrase or ""
    if _DENY_VERB.search(p):
        return True
    if _ATTRIBUTION.search(p):
        return True
    if _NEVER_DENIAL.search(p):
        return False
    m = _NEG.search(p)
    if not m:
        return False
    # skip auxiliaries after the negation: "does not vomit", "has no shakes", "did not drink"
    rest = p[m.end():]
    if m.group(0).lower() in ("no", "none", "without"):
        return not _FUNCTION_AFTER.search(rest)
    rest = re.sub(r"^\s*(?:do|does|did|have|has|had|be|been|is|are|was|were|use|uses|used|really|ever|once|always)\b", "", rest, flags=re.I)
    return not _FUNCTION_AFTER.search(rest)
