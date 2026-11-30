"""Deterministic checks a citation must pass besides embedding similarity.

Embeddings are blind to small edits that flip meaning: a changed number or a dropped "not"
moves the vector very little (63-72% of changed numbers passed the fine-tuned gate on the
weak-point test set). These rules compare a claim with the source sentence it is checked
against (the best match in the cited passage) and return the reasons it does not hold:

- number: every number in the claim must appear in the cited passage ("2 h" vs "4 h",
  "95% CI" vs "48% CI"). Number words up to twenty and "half" are read as digits.
- negation: the claim and the source sentence must agree on negation ("was associated" vs
  "was not associated"). Counted per sentence, after removing negations that do not flip the
  finding ("not only", "no longer", "regardless").
- direction: a claim that says up where the source only says down (or the reverse) on the
  same axis: quantity (increased / reduced), valence (improved / worsened), correlation
  (positively / negatively), extremes (highest / lowest).

Each rule only fires on a clear mismatch, so a faithful paraphrase passes. These checks never
mark a claim as supported; they can only flag one that the model or the gate accepted.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_NUM = re.compile(r"(?<![\w.])[-−]?(?:\d+(?:[.,]\d+)*|\.\d+)")
_WORD_NUM = re.compile(r"\b(" + "|".join(_WORDS) + r")\b", re.I)


def _norm_num(s: str) -> str:
    s = s.replace("−", "-").lstrip("-").replace(",", "")
    if s.startswith("."):
        s = "0" + s
    if "." in s:
        s = s.rstrip("0").rstrip(".") or "0"
    return s


def numbers(text: str) -> set[str]:
    out = {_norm_num(n) for n in _NUM.findall(text or "")}
    out |= {_WORDS[w.lower()] for w in _WORD_NUM.findall(text or "")}
    return {n for n in out if n}


_NEG = re.compile(
    r"\b(?:not|no|never|neither|nor|none|without|cannot|absent|absence|lack(?:ed|s|ing)?|fail(?:ed|s)? to|"
    r"\w+n't|non-?significant(?:ly)?|insignificant(?:ly)?|unclear)\b", re.I)
# negation words that do not flip a finding
_NEG_PSEUDO = re.compile(r"\b(?:not only|not just|no matter|not necessarily|regardless|no more than|no less than|"
                         r"not more than|not less than|no fewer than)\b", re.I)

_AXES = {
    "quantity": (
        r"increas\w*|higher|greater|more|rise|rises|rising|rose|risen|elevat\w*|rais\w*|upregulat\w*|up-regulat\w*|"
        r"enhanc\w*|augment\w*|boost\w*|larger|gain\w*|amplif\w*|accelerat\w*",
        r"decreas\w*|reduc\w*|lower\w*|less|fewer|declin\w*|drop\w*|fell|fall\w*|downregulat\w*|down-regulat\w*|"
        r"diminish\w*|attenuat\w*|smaller|loss|lost|suppress\w*|weaken\w*|slow\w*|shrink\w*|shrank|"
        r"inhibit\w*|blunt\w*"),
    "valence": (r"improv\w*|better|benefi\w*|protect\w*|ameliorat\w*|allevia\w*",
                r"worse\w*|worsen\w*|deteriorat\w*|harm\w*|exacerbat\w*|aggravat\w*|impair\w*"),
    "correlation": (r"positive(?:ly)?", r"negative(?:ly)?|inverse(?:ly)?"),
    "extreme": (r"highest|greatest|most|largest|maximum|max", r"lowest|least|smallest|minimum|min"),
}
_AXES_RX = {k: (re.compile(rf"\b(?:{u})\b", re.I), re.compile(rf"\b(?:{d})\b", re.I)) for k, (u, d) in _AXES.items()}


def negations(text: str) -> int:
    return len(_NEG.findall(_NEG_PSEUDO.sub(" ", text or "")))


def directions(text: str) -> dict[str, tuple[int, int]]:
    """Per axis: (count of up words, count of down words)."""
    t = _NEG_PSEUDO.sub(" ", text or "")
    out = {}
    for axis, (up, down) in _AXES_RX.items():
        u, d = len(up.findall(t)), len(down.findall(t))
        if u or d:
            out[axis] = (u, d)
    return out


@dataclass
class RuleCheck:
    ok: bool = True
    reasons: list[str] = field(default_factory=list)
    new_numbers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def check(claim: str, sentence: str, passage: str | None = None, rules: tuple[str, ...] = ("number", "negation", "direction"),
          similarity: float | None = None, min_similarity: float | None = None) -> RuleCheck:
    """Compare a claim with its best-matching source sentence (and the whole cited passage for numbers).

    The negation and direction rules assume the claim restates that sentence. When the claim
    sums up several sentences, its best match is a poor one and comparing word by word with it
    is wrong, so pass the match's similarity and the gate threshold: below it only the number
    rule runs (the embedding gate, or the model, judges the rest).
    """
    r = RuleCheck()
    if similarity is not None and min_similarity is not None and similarity < min_similarity:
        rules = tuple(x for x in rules if x == "number")
    if "number" in rules:
        new = sorted(numbers(claim) - numbers(passage if passage is not None else sentence))
        if new:
            r.new_numbers = new
            r.reasons.append(f"number not in the source: {', '.join(new)}")
    if "negation" in rules:
        nc, ns = negations(claim), negations(sentence)
        if nc != ns:
            r.reasons.append(f"negation differs: {nc} not / no in the claim, {ns} in the source")
    if "direction" in rules:
        dc, ds = directions(claim), directions(sentence)
        for axis, (cu, cd) in dc.items():
            su, sd = ds.get(axis, (0, 0))
            # a word flipped: one side gained what the other lost ("reduced" -> "increased", also in mixed sentences)
            if (cu > su and cd < sd) or (cd > sd and cu < su) or (cu and not su and sd and not cd) or (cd and not sd and su and not cu):
                r.reasons.append(f"direction differs ({axis}): claim up {cu} / down {cd}, source up {su} / down {sd}")
    r.ok = not r.reasons
    return r


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "") if len(s.strip()) > 20]
