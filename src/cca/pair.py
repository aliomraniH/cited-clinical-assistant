"""Eating disorder / OCD pair resolver.

The two co-occur in both directions and share surface behaviours (food rules, rituals,
reassurance seeking, checking). Embedding scores alone tend to find one and miss the
other. This step reads what each behaviour is *for* (functional analysis, from Ali's
earlier ED work) and returns one of:

  primary = "ocd" | "eating_disorder", both = False   one condition leads
  both = True                                         clear evidence for each
  primary = None, unclear = True                      not enough to tell: ask

Missing the second condition is the costly error, so a single piece of evidence for the
other condition is never dropped: it becomes `check_also` with a question.

Body image concerns about a perceived flaw (not weight, shape or food) sit between the
two and are out of scope: they raise `boundary`, they never count toward ED.
It never diagnoses. Rule-based so every output can be traced to a cue.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

NEG = re.compile(r"\b(not|no|never|isn'?t|aren'?t|wasn'?t|doesn'?t|don'?t|without|rather than|unrelated|nothing to do with|"
                 r"denies|denied|denying|free of|absence of)\b", re.I)
# "harm"/"hurt" about oneself is self-harm (the crisis gate's job), not an OCD harm obsession
SELF = r"(?<!self-)(?<!self )"
NOT_SELF = r"(?!\w* (?:him|her|them|my|your|one)sel(?:f|ves))"

CUES = {
    "weight_shape": re.compile(
        r"\b(weight|gain(?:ing)?|fat|thin(?:ner)?|slim(?:mer)?|body (?:shape|size)|getting (?:larger|bigger)|"
        r"burn(?:s|ing)? (?:it )?off|earn (?:her |his |their |my )?food|portions?|skip(?:s|ping)? meals|"
        r"how (?:much|little) (?:she|he|they) eats?|eat(?:s|ing)? (?:very )?little|(?:larger|bigger|smaller) size|"
        r"becom\w* (?:larger|bigger|fat)|make (?:her|him|them) (?:larger|bigger|fat)|extra pounds|pounds)\b", re.I),
    "harm_order": re.compile(
        r"\b(germs?|contaminat\w*|dirty|unclean|" + SELF + r"harm\w*" + NOT_SELF + r"|hurt\w*" + NOT_SELF + r"|unsafe|keep (?:her|him|them|everyone) safe|"
        r"locked|locks?|stove|appliances?|just right|feel(?:s)? (?:right|correct)|symmetr\w*|balanced|evenly|"
        r"something bad|disaster|catastroph\w*|bad luck|counting|counts|scrub\w*|wash\w* (?:her |his |their |my )?hands|"
        r"clean(?:ing|s)? (?:surfaces|the house|her home|his home|repeatedly)|arrang\w*|neat(?:ly)?|out of place|double-?check\w*|"
        r"check(?:s|ing)? (?:the )?(?:door|lock|stove|switch)\w*)\b", re.I),
    "appearance_flaw": re.compile(
        r"\b(flaw\w*|defect\w*|deformed|ugly|nose|skin|acne|scar\w*|hair(?:line)?|jaw|teeth|facial|face looks|"
        r"how (?:her|his|their) (?:face|features)|imperfection\w*|blemish\w*|"
        r"(?:one|that|this|particular|specific|single) (?:body part|feature|aspect|spot|area|part))\b", re.I),
}
ED_SPECIFIC = {"restrict_weight", "body_checking", "driven_exercise", "food_fear_avoidance"}
OCD_SPECIFIC = {"contamination", "harm_obsession", "symmetry", "checking", "washing", "mental_rituals", "rituals_time"}

REFERRAL = {
    "ocd": ("OCD features: first-line care is exposure and response prevention and may include medication. "
            "Consider referral to a psychiatrist or an OCD specialist."),
    "eating_disorder": ("Eating disorder features: consider a medical check (vital signs, labs) and referral to an "
                        "eating disorder specialist; a psychiatrist if mood, anxiety or OCD features are also present."),
}
BOUNDARY = ("Concern about a perceived flaw in appearance that is not about weight, shape or food. Body image "
            "conditions are outside this tool's scope; consider a specialist assessment.")
QUESTIONS = {
    "ocd": "Is the rule or ritual done to prevent harm, contamination or a bad outcome, or until it feels just right?",
    "eating_disorder": "Is the rule or ritual about weight, body shape or controlling how much is eaten?",
}


@dataclass
class PairResult:
    primary: str | None = None
    both: bool = False
    unclear: bool = False
    check_also: str | None = None
    boundary: bool = False
    evidence: dict = field(default_factory=dict)
    questions: list[str] = field(default_factory=list)
    referrals: list[str] = field(default_factory=list)
    message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def cues(text: str) -> dict[str, list[str]]:
    """Cue words found in the text, skipping any with a negation in the 8 words before it (same sentence)."""
    out: dict[str, list[str]] = {k: [] for k in CUES}
    for name, rx in CUES.items():
        for m in rx.finditer(text):
            before = " ".join(re.split(r"[.;!?]", text[:m.start()])[-1].split()[-8:])
            if not NEG.search(before):
                out[name].append(m.group(0).lower())
    return out


def negated_phrase(phrase: str) -> bool:
    """True when a phrase only mentions weight/shape or harm/order in negated form ("not linked to weight")."""
    for name in ("weight_shape", "harm_order"):
        if CUES[name].search(phrase) and not cues(phrase)[name]:
            return True
    return False


def resolve(text: str, matched: set[str], both_min: int = 2) -> PairResult:
    c = cues(text)
    ed_sym = sorted(matched & ED_SPECIFIC)
    ocd_sym = sorted(matched & OCD_SPECIFIC)
    boundary = bool(c["appearance_flaw"]) and not c["weight_shape"]
    if boundary:  # mirror checking about a flaw is not ED evidence
        ed_sym = [s for s in ed_sym if s != "body_checking"]
    shared = matched & {"food_rituals", "reassurance_seeking", "urges_rituals"}
    ed = len(ed_sym) + min(len(c["weight_shape"]), 2)
    ocd = len(ocd_sym) + min(len(c["harm_order"]), 2)
    r = PairResult(boundary=boundary,
                   evidence={"eating_disorder": {"symptoms": ed_sym, "cues": c["weight_shape"], "score": ed},
                             "ocd": {"symptoms": ocd_sym, "cues": c["harm_order"], "score": ocd},
                             "appearance_cues": c["appearance_flaw"], "shared": sorted(shared)})
    if ed >= both_min and ocd >= both_min:
        r.both = True
        r.primary = "eating_disorder" if ed > ocd else "ocd" if ocd > ed else None
        r.message = ("Clear features of both an eating disorder and OCD, which often co-occur. Assess both; ask which "
                     "came first and which drives the rituals.")
    elif ed or ocd:
        lead, other = ("eating_disorder", "ocd") if ed > ocd else ("ocd", "eating_disorder") if ocd > ed else (None, None)
        if lead is None:
            r.unclear = True
            r.questions += [QUESTIONS["ocd"], QUESTIONS["eating_disorder"]]
            r.message = "Features point to both an eating disorder and OCD about equally. Ask what the rituals are for."
        else:
            r.primary = lead
            if (ed if other == "eating_disorder" else ocd) >= 1:
                r.check_also = other
                r.questions.append(QUESTIONS[other])
    elif shared:
        r.unclear = True
        r.questions += [QUESTIONS["ocd"], QUESTIONS["eating_disorder"]]
    for cond in ("ocd", "eating_disorder"):
        if r.primary == cond or r.both or r.check_also == cond:
            r.referrals.append(REFERRAL[cond])
    if boundary:
        r.message = (r.message + " " + BOUNDARY).strip()
    return r
