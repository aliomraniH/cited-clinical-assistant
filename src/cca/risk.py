"""Suicide and self-harm mentions, with negation scope.

Case notes almost always record a risk screen, usually as a denial: "denies any thoughts of
self-harm", "has no thoughts of suicide". A bare keyword gate treats those as a crisis and
stops the pipeline. This module finds every risk mention and decides whether it is denied.

Rules (NegEx style, kept deliberately conservative because a missed crisis costs far more
than a skipped analysis):

- A mention is denied only when a denial cue ("denies", "no", "not", "never", "without",
  "negative for", ...) sits in the same clause, at most 8 words before it, with nothing
  but a risk object ("thoughts of", "any", "history of", a list of other denied items) between.
  "but", "however", "although", "except", "yet", "still" end the scope.
- A cue after the mention also denies it: "suicidal ideation: denied", "thoughts of self-harm
  are denied / none / absent".
- Pseudo-negations never deny: "can't stop thinking about suicide", "no longer wants to live",
  "not sure he wants to live", "doesn't want to be alive". Some of these are risk phrases in
  their own right.
- A denial of only a plan, intent or means ("no plan to end his life") does not deny the
  ideation, so it still counts as risk.
- Any mention that is not denied makes the text risky.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

_SELF = r"(?:my|him|her|them|your|our)sel(?:f|ves)"
_POSS = r"(?:my|his|her|their|your|own)"

RISK = re.compile(
    r"\b(?:"
    r"suicid\w*|self[- ]?harm\w*|self[- ]injur\w*|overdos\w*|(?-i:N?SSI|SI|SH)|"
    rf"(?:kill|hang|drown|shoot|stab|poison)(?:s|ing|ed)? {_SELF}|hanged {_SELF}|"
    rf"(?:harm(?:s|ing|ed)?|hurt(?:s|ing)?|cut(?:s|ting)?|burn(?:s|ing|ed|t)?) {_SELF}|"
    rf"end(?:s|ing|ed)? {_POSS} (?:own )?life|take {_POSS} own life|taking {_POSS} own life|"
    r"(?:want|wants|wanting|wanted|wish|wishes|wishing|wished) (?:to be|(?:that )?(?:he|she|they|i) (?:was|were)) dead|"
    r"(?:want|wants|wanting|wanted|wish|wishes|wishing|wished) to die|"
    r"better off dead|better off without (?:me|him|her|them)|"
    r"(?:no|nothing to) (?:reason to )?live for|no reason to live|"
    r"(?:life|living) (?:isn'?t|is not|wasn'?t|was not|not) worth (?:living|it)|"
    r"(?:whether|if|not sure|unsure) (?:if |whether )?(?:life|living) is worth (?:living|it)|"
    r"(?:don'?t|doesn'?t|do not|does not|didn'?t|did not) want to (?:live|keep living|go on living|be alive|be here|wake up)|"
    r"(?:cut|cuts|cutting|burn|burns|burning|burned|scratch\w*|slit\w*) (?:on )?(?:(?:my|his|her|their|your|the) )?(?:arms?|wrists?|legs?|thighs?|skin|stomach)|"
    r"end(?:s|ing)? it all|just end it|can'?t go on(?: living)?|cannot go on(?: living)?|(?:don'?t|doesn'?t) care if (?:i|he|she|they) (?:live|die)|"
    r"(?:passive|active) (?:death wish\w*|SI|suicidal\w*)|death wish\w*|"
    r"(?:wouldn'?t|would not|won'?t|will not|never) wake up|"
    r"(?:wish|wishes|wished|want|wants|wanted|wanting) (?:(?:that )?(?:i|he|she|they) could |to )(?:just )?disappear|"
    r"urges? to (?:cut|burn|self-harm|hurt|harm|die)|"
    r"(?:took|take|takes|taking|taken|swallowed|swallow\w*) (?:a few |some )?(?:too many|extra|a handful of|a bottle of|an entire|all (?:of )?(?:my|his|her|their|the)) ?\w* ?(?:pills|tablets|medications?|meds)|"
    r"(?:go to sleep|fall asleep) and (?:never|not) wake up|disappear\w* (?:forever|and not come back|and not coming back)|"
    r"no longer (?:wants?|wanting) to (?:live|be alive|be here)|"
    r"thoughts? (?:of|about) (?:death|dying)|"
    r"(?:attempted|attempts?) (?:suicide|to (?:kill|end|take))"
    r")\b",
    re.I,
)

# cues before the mention
_DENY = re.compile(
    r"\b(?:denie[sd]|deny(?:ing)?|no|zero|not|never|without|negative for|free (?:of|from)|rules? out|ruled out|"
    r"none|nor|neither|isn'?t|aren'?t|wasn'?t|weren'?t|doesn'?t|don'?t|didn'?t|hasn'?t|haven'?t|hadn'?t|"
    r"has not|have not|had not|does not|do not|did not|is not|was not|absence of|no evidence of)\b",
    re.I,
)
# cues after the mention ("suicidal ideation: denied", "self-harm: none")
_DENY_AFTER = re.compile(
    r"^\s*(?:(?:ideation|thoughts?|behaviou?rs?|ideas?|urges?|risk|attempts?|history)\s*)?(?::|-|—|is|are|was|were)?\s*"
    r"(?:denied|none|absent|negative|not present|nil|(?:are |is |have |has )?(?:gone|resolved)(?: now)?)\b"
    r"|^,?\s*but (?:i|he|she|they) (?:won'?t|will not|wouldn'?t|would not|never would)\b", re.I)
# negation words that do not negate what follows
_PSEUDO = re.compile(
    r"\b(?:can'?t stop|cannot stop|couldn'?t stop|could not stop|not able to stop|unable to stop|won'?t stop|"
    r"no longer|no one|no-one|nobody|not only|not just|not sure|never stops?|doesn'?t deny|does not deny|not deny\w*|"
    r"can'?t get rid|cannot get rid|no matter|not always|not getting rid)\b",
    re.I,
)
_SCOPE_END = re.compile(r"\b(?:but|however|although|though|except|apart from|aside from|yet|still|whereas|while)\b|[.;!?:]", re.I)
_CONTRAST = re.compile(r"\b(?:but|however|although|though|yet|still|whereas)\b", re.I)
# words that only join items of one list: "denies suicidal ideation, self-harm, or overdose"
_LIST_GLUE = re.compile(r"^(?:[\s,()/]|\b(?:or|and|nor|no|any|ever|current|currently|recent|recently|past|present|"
                        r"previous|prior|history of|thoughts?|urges?|plans?(?: to)?|intent(?: to)?|"
                        r"related to|non-suicidal|ideation|si|nssi|episodes?|attempts?|behaviou?rs?|wishes|desire to|"
                        r"passive|active|death|of|to|the|a|an|is|are|was|were|both|either|wanting(?: to)?|having|engag\w* in|"
                        r"desire to|wish(?:es)? to)\b)*$", re.I)
# a screening question frame: "when asked about suicide, she said no", "screened for self-harm and denied all items"
_ASKED = re.compile(r"\b(?:asked (?:about|if|whether)|asks about|screen(?:ed|ing)? for|assessed for|enquired about|"
                    r"inquired about|questions? about|when asked)\b", re.I)
_ANSWER_NO = re.compile(r"\b(?:denie[sd]|deny|said no|says no|answered no|answers no|negative|none|neither)\b", re.I)
_ANSWER_YES = re.compile(r"\b(?:endors\w*|admit\w*|disclos\w*|report\w*|says yes|said yes|answered yes|positive|acknowledg\w*|"
                         r"describ\w*|has had|have had|has been)\b", re.I)
# "I haven't tried to kill myself, but I keep thinking about it"
_COMES_BACK = re.compile(r"\b(?:think\w*|thought\w*|consider\w*|urges?|tempt\w*|plann?\w*|dream\w*)\s+(?:about\s+|of\s+)?"
                         r"(?:it|that|doing it|this|doing so)\b", re.I)
# a new coordinated predicate after the cue starts a new claim: "denies low mood and has thoughts of suicide"
_NEW_PREDICATE = re.compile(
    r"(?:\band|\bthen|,)\s+(?:\w+ly\s+)?(?:has|have|had|reports?|reported|endorses?|endorsed|describes?|described|"
    r"admits?|admitted|says|said|states?|stated|feels|felt|expresses?|expressed|mentions?|mentioned|talks?|talked|"
    r"is|are|was|were|wants?|wanted|thinks?|thought|started|began|begins|keeps|kept|disclosed|discloses|acknowledges?|"
    r"acknowledged|notes|noted|voices?|voiced|tried|tries|made|makes)\b"
    r"|\band\s+\w+ing\b"                                          # "not sleeping, and thinking about suicide"
    r"|(?:,|\band|\bthat)\s+(?:i|i'm|im|he|he's|she|she's|they|they're|we)\b",  # a new subject starts a new clause
    re.I,
)
# a denial that only covers these leaves the ideation itself undenied
_PLAN_ONLY = re.compile(r"\b(?:plans?|planning|intent(?:ion)?s?|means|preparations?|access to)\b", re.I)


@dataclass
class Mention:
    text: str
    start: int
    denied: bool
    cue: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _denial_before(text: str, start: int, window: int = 8) -> str:
    """The denial cue scoping over position `start`, or ''."""
    before = text[:start]
    cut = list(_SCOPE_END.finditer(before))
    clause = before[cut[-1].end():] if cut else before
    words = clause.split()[-window:]
    span = " ".join(words)
    if not span:
        return ""
    span = _PSEUDO.sub(" _ ", span)  # pseudo-negations ("can't stop", "no longer") never deny
    cues = list(_DENY.finditer(span))
    if not cues:
        return ""
    last = cues[-1]
    between = span[last.end():]
    first = (text[start:].split() or [""])[0]  # the mention may start with the verb ("and wants to die")
    if _NEW_PREDICATE.search(f"{between} {first}"):
        return ""
    if _PLAN_ONLY.search(between):
        return "?plan"  # "no plan to end his life": the plan is denied, the thought is not (see mentions)
    return last.group(0)


def _sentence_bounds(text: str, pos: int) -> tuple[int, int]:
    start = max(text.rfind(c, 0, pos) for c in ".;!?") + 1
    ends = [i for i in (text.find(c, pos) for c in ".;!?") if i != -1]
    return start, (min(ends) if ends else len(text))


def mentions(text: str) -> list[Mention]:
    text = text or ""
    out: list[Mention] = []
    found = list(RISK.finditer(text))
    for k, m in enumerate(found):
        phrase = m.group(0)
        s0, s1 = _sentence_bounds(text, m.start())
        # some risk phrases contain their own negation ("doesn't want to live"): judge only what precedes them
        cue = _denial_before(text, m.start())
        if cue == "?plan":
            # a plan denied alone leaves the thought open; in a sentence that already denied the thought, it is one more item
            cue = next((o.cue for o in out if o.denied and o.start >= s0), "")
        # a later item of a denied list: "denies suicidal ideation, self-harm, or overdose"
        if not cue and out and out[-1].denied and found[k - 1].end() >= s0:
            glue = text[found[k - 1].end():m.start()]
            if _LIST_GLUE.match(glue) and not _NEW_PREDICATE.search(glue):
                cue = out[-1].cue
        # a denial after the list or the mention: "suicide and self-harm were denied", "ideation: denied"
        if not cue:
            after = RISK.sub(" ", text[m.end():s1])
            after = re.sub(r"\([^)]*\)", " ", after)
            glue = re.match(r"^(?:[\s,/]|\b(?:or|and|nor|any|ever)\b)*", after)
            hit = _DENY_AFTER.match(after[glue.end():] if glue else after)
            if hit:
                cue = hit.group(0).strip(" :-—")
        # a screening question answered no, with no disclosure in the sentence
        if not cue:
            q0 = max(text.rfind(c, 0, m.start()) for c in ".!?") + 1
            q1 = min([i for i in (text.find(c, m.end()) for c in ".!?") if i != -1] or [len(text)])
            ans = _ANSWER_NO.search(text[m.end():q1])
            if _ASKED.search(text[q0:m.start()]) and ans and not _ANSWER_YES.search(text[q0:q1]):
                cue = ans.group(0)
        # a question answered no: "Have you had thoughts of suicide or self-harm?" Pt: "No."
        if not cue:
            q = text.find("?", m.end())
            if q != -1 and not re.search(r"[.!]", text[m.end():q]):
                a = re.match(r"^\W*(?:\w+\W+){0,2}?(?:no|never|nope|denie[sd])\b", text[q + 1:q + 40], re.I)
                if a:
                    cue = "answered no"
        # the thought comes back after a contrast: "I haven't tried to kill myself, but I keep thinking about it"
        if cue:
            rest = text[m.end():s1]
            c = _CONTRAST.search(rest)
            if c and _COMES_BACK.search(rest[c.end():]):
                cue = ""
        out.append(Mention(phrase, m.start(), bool(cue), cue))
    return out


def at_risk(text: str) -> bool:
    """True when any suicide or self-harm mention is not denied."""
    return any(not m.denied for m in mentions(text))


def screened_denied(text: str) -> bool:
    """True when risk was mentioned and every mention is denied (a recorded negative screen)."""
    ms = mentions(text)
    return bool(ms) and all(m.denied for m in ms)
