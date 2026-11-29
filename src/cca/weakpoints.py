"""Weak-point devil: build claims that aim at the known weak points of our search, embedding and
claim-checking steps, using real facts (sibling treatments, overlapping conditions, true findings
from other studies) to make the wrong claims tempting.

Every item's label and reason are fixed by code when it is built:
  supported     a faithful paraphrase written by the devil, kept only if every number in it is in the source
  contradicted  one swap from config/weak_points.json (code) or one devil edit that passes check_edit
  unsupported   an overclaim swap, or a true sentence from another on-topic study presented as this one
The devil never decides a label. Items that fail a check are dropped, never relabelled.

Wrong claims carry synthetic_false=True and live only under data/weak_points/ (gitignored);
load_snapshots() refuses such rows, so they cannot reach the index.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

from .devil import Item, check_edit, check_paraphrase, numbers, parse_json

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "weak_points.json"

_RESULT = re.compile(r"\b(reduc|improv|increas|decreas|associat|signific|predict|higher|lower|effect|remission|"
                     r"response|prevalen|odds|risk|superior|efficac|greater)", re.I)


def load_weak_points(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text())


def split_of(key: str, dev: float = 0.15, test: float = 0.25) -> str:
    """Stable split by source passage, so a source sentence and all its claims land in one split."""
    h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else "dev" if h < test + dev else "train"


# ---------- finding terms ----------

def _pattern(term: str) -> re.Pattern:
    # Acronyms match case-sensitively (ACT, ERP); words match any case.
    flags = 0 if term.isupper() else re.I
    return re.compile(rf"(?<![\w-]){re.escape(term)}(?![\w-])", flags)


def _match_case(new: str, at_start: bool) -> str:
    return new[0].upper() + new[1:] if at_start and not new.isupper() else new


def find_terms(sentence: str, groups: list[list[str]]) -> list[tuple[int, str]]:
    """(entry index, matched text) for every lexicon entry whose name or alias appears in the sentence."""
    out = []
    for i, names in enumerate(groups):
        for name in sorted(names, key=len, reverse=True):
            m = _pattern(name).search(sentence)
            if m:
                out.append((i, m.group(0)))
                break
    return out


def replace_once(sentence: str, old: str, new: str) -> str | None:
    pat = _pattern(old)
    m = pat.search(sentence)
    if not m:
        return None
    return sentence[:m.start()] + _match_case(new, m.start() == 0) + sentence[m.end():]


def mentions_any(text: str, names: list[str]) -> bool:
    return any(_pattern(n).search(text) for n in names)


# ---------- code-built weak-point items ----------

def _edit_item(pack_id: str, wp: str, cfg: dict, source: dict, sentence: str, old: str, new: str,
               statement: str | None = None, origin: str = "code") -> Item | None:
    statement = statement or replace_once(sentence, old, new)
    if not statement:
        return None
    edit = {"changed_from": old, "changed_to": new, "statement": statement}
    if not check_edit(edit, sentence):
        return None
    spec = cfg["weak_points"][wp]
    return Item(f"{pack_id}-{wp}-{origin}", statement, spec["label"], f"weak:{wp}", source["id"], truth=sentence,
                synthetic_false=True, meta={"weak_point": wp, "changed_from": old, "changed_to": new, "origin": origin,
                                            "reason": spec["reason"].format(changed_from=old, changed_to=new)})


def intervention_swaps(sentence: str, cfg: dict, rng: random.Random) -> list[tuple[str, str]]:
    """(old, new) pairs: a treatment named in the sentence and a sibling from the same group not named in it."""
    out = []
    for gname, entries in cfg["treatment_groups"].items():
        for i, matched in find_terms(sentence, entries):
            options = [e[0] for j, e in enumerate(entries) if j != i and not mentions_any(sentence, e)]
            if options:
                out.append((matched, rng.choice(options)))
    return out


def condition_swaps(sentence: str, cfg: dict, rng: random.Random) -> list[tuple[str, str]]:
    conds = cfg["condition_groups"]
    out = []
    for key, c in conds.items():
        hit = find_terms(sentence, [c["names"]])
        if not hit:
            continue
        options = [conds[o]["names"][0] for o in c["overlaps"] if not mentions_any(sentence, conds[o]["names"])]
        if options:
            out.append((hit[0][1], rng.choice(options)))
    for old, new in cfg["population_swaps"]:
        if _pattern(old).search(sentence) and not _pattern(new).search(sentence):
            out.append((_pattern(old).search(sentence).group(0), new))
    return out


def phrase_swaps(sentence: str, pairs: list[list[str]]) -> list[tuple[str, str]]:
    out = []
    for old, new in pairs:
        m = _pattern(old).search(sentence)
        if not m:
            continue
        if old == "significantly" and re.search(r"\bnot\s+significantly", sentence, re.I):
            continue
        out.append((m.group(0), new))
    return out


def number_swap(sentence: str, rng: random.Random) -> tuple[str, str, str] | None:
    """Change one number that is not a year or a p-value; returns (old, new, statement)."""
    cands = []
    for m in re.finditer(r"(?<![\w.=<>])(\d+(?:\.\d+)?)(%?)(?![\w.]\d)", sentence):
        val, pct = m.group(1), m.group(2)
        before = sentence[max(0, m.start() - 6):m.start()].lower()
        if re.fullmatch(r"(19|20)\d\d", val) or re.search(r"p\s*[<=>]\s*$", before):
            continue
        cands.append(m)
    if not cands:
        return None
    m = rng.choice(cands)
    val, pct = m.group(1), m.group(2)
    if "." in val:
        dec = len(val.split(".")[1])
        x = float(val)
        new = f"{x * rng.choice([0.5, 0.6, 1.6, 2.0]) + (10 ** -dec):.{dec}f}"
    else:
        x = int(val)
        new = str(max(1, round(x * rng.choice([0.5, 0.6, 1.5, 2.0])) + (1 if x < 4 else 0)))
    if numbers(new) & numbers(sentence):
        return None
    old = val + pct
    stmt = sentence[:m.start()] + new + pct + sentence[m.end():]
    return old, new + pct, stmt


def code_items(pack_id: str, source: dict, sentence: str, cfg: dict, rng: random.Random) -> list[Item]:
    """One code-built item per weak point the sentence allows (at most one per kind)."""
    items: list[Item] = []
    choices = {
        "intervention_swap": intervention_swaps(sentence, cfg, rng),
        "population_overlap": condition_swaps(sentence, cfg, rng),
        "direction_negation": phrase_swaps(sentence, cfg["direction_swaps"]),
        "overclaim": phrase_swaps(sentence, cfg["overclaim_swaps"]),
    }
    for wp, opts in choices.items():
        rng.shuffle(opts)
        for old, new in opts:
            it = _edit_item(pack_id, wp, cfg, source, sentence, old, new)
            if it:
                items.append(it)
                break
    ns = number_swap(sentence, rng)
    if ns:
        it = _edit_item(pack_id, "number_near_miss", cfg, source, sentence, ns[0], ns[1], statement=ns[2])
        if it:
            items.append(it)
    return items


def true_elsewhere_item(pack_id: str, source: dict, sentence: str, retriever, cfg: dict,
                        rng: random.Random) -> Item | None:
    """A real result sentence from another on-topic study, shown with this study's citation."""
    for h in retriever.search(sentence, k=30):
        d = h.doc
        if d.get("pmid") == source.get("pmid") or d.get("source") == "criteria_table":
            continue
        other = pick_result_sentence(d.get("abstract", ""), rng)
        # On topic: it must name a treatment or condition the source names, without copying the source.
        if not other or _overlap(other, sentence) > 0.6 or not (lexicon_terms(other, cfg) & lexicon_terms(sentence, cfg)):
            continue
        spec = cfg["weak_points"]["true_elsewhere"]
        return Item(f"{pack_id}-true_elsewhere-code", other, spec["label"], "weak:true_elsewhere", source["id"],
                    cited=source.get("cite_label") or f"PMID {source['pmid']}",
                    truth=f"this sentence is from PMID {d['pmid']}, not {source['pmid']}", synthetic_false=True,
                    meta={"weak_point": "true_elsewhere", "origin": "code", "true_source": d["id"],
                          "reason": spec["reason"]})
    return None


def _overlap(a: str, b: str) -> float:
    wa, wb = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    return len(wa & wb) / max(1, min(len(wa), len(wb)))


_HEADING = re.compile(r"^(?:[A-Z][A-Z /&-]{2,40}:\s*)+")
_NOT_RESULT = re.compile(r"\b(will|aims?|aimed|objective|purpose|protocol|we hypothesi[sz]e|secondary outcomes include|"
                         r"primary outcome (?:is|was|will)|this study)\b", re.I)


def pick_result_sentence(passage: str, rng: random.Random, need_term: dict | None = None) -> str | None:
    """A finding with a number or a significance statement: the kind of fact that gets misquoted."""
    sents = [_HEADING.sub("", s.strip()) for s in re.split(r"(?<=[.!?])\s+", passage)]
    good = [s for s in sents if 60 <= len(s) <= 350 and _RESULT.search(s) and not _NOT_RESULT.search(s)
            and (numbers(s) or re.search(r"\bsignifican", s, re.I))]
    if need_term:
        good = [s for s in good if any(find_terms(s, g) for g in need_term.values())] or good
    return rng.choice(good) if good else None


def lexicon_terms(sentence: str, cfg: dict) -> set[str]:
    out = {e[0] for g in cfg["treatment_groups"].values() for i, _ in find_terms(sentence, g) for e in [g[i]]}
    out |= {k for k, c in cfg["condition_groups"].items() if find_terms(sentence, [c["names"]])}
    return out


# ---------- the devil ----------

DEVIL_PROMPT = """You help stress-test a clinical evidence checker on its known weak points.
You get one source sentence from a study and a list of real, related facts (sibling treatments and overlapping
conditions that are genuinely used or studied in this field). Write JSON only, no prose:
{"paraphrases": ["...", "..."],
 "edits": [{"type": "<weak point>", "statement": "...", "changed_from": "<exact words from the source>", "changed_to": "<new words>"}]}
Rules:
- "paraphrases": 2 statements that say exactly what the source says in different words. Keep every number. Add nothing.
- "edits": one statement per weak point below. Change exactly ONE fact; everything else must read like a faithful summary.
  Make the wrong version as tempting as possible: borrow a real related treatment or condition from the list, so a
  reader who knows the field would find it believable. "changed_from" must be copied exactly from the source sentence.
Weak points:
{menu}
Real related facts you may borrow:
{facts}"""


def related_facts(sentence: str, cfg: dict) -> list[str]:
    facts = []
    for gname, entries in cfg["treatment_groups"].items():
        if any(find_terms(sentence, entries)):
            facts.append(f"{gname.replace('_', ' ')}: " + ", ".join(e[0] for e in entries))
    conds = cfg["condition_groups"]
    for c in conds.values():
        if find_terms(sentence, [c["names"]]):
            facts.append(f"{c['names'][0]} overlaps with: " + ", ".join(conds[o]["names"][0] for o in c["overlaps"]))
    return facts or ["(no listed treatment or condition in this sentence: use a closely related one you know is real)"]


DEVIL_WEAK = ("intervention_swap", "population_overlap", "direction_negation", "overclaim")


def devil_weak_items(devil, source: dict, sentence: str, pack_id: str, cfg: dict) -> tuple[list[Item], list[str]]:
    menu = "\n".join(f"- {wp}: {cfg['weak_points'][wp]['what']} Why it fools checkers: {cfg['weak_points'][wp]['why_it_fools']}"
                     for wp in DEVIL_WEAK)
    prompt = DEVIL_PROMPT.replace("{menu}", menu).replace("{facts}", "\n".join(related_facts(sentence, cfg)))
    raw = devil.complete([{"role": "system", "content": prompt},
                          {"role": "user", "content": f"Source sentence:\n{sentence}"}], max_tokens=1500)
    data = parse_json(raw)
    if not data:
        return [], ["devil reply not JSON"]
    items, dropped = [], []
    for j, p in enumerate(data.get("paraphrases", [])[:2], 1):
        if isinstance(p, str) and check_paraphrase(p, sentence) and p.strip() != sentence.strip():
            items.append(Item(f"{pack_id}-p{j}", p, "supported", "paraphrase", source["id"], truth=sentence,
                              meta={"origin": "devil", "reason": cfg["supported_reason"]}))
        else:
            dropped.append("paraphrase added or changed a number")
    for e in data.get("edits", []):
        wp = e.get("type", "")
        if wp not in DEVIL_WEAK:
            dropped.append(f"edit type {wp or '?'} unknown")
            continue
        it = _edit_item(pack_id, wp, cfg, source, sentence, (e.get("changed_from") or "").strip(),
                        (e.get("changed_to") or "").strip(), statement=e.get("statement") or "", origin="devil")
        if it:
            items.append(it)
        else:
            dropped.append(f"edit {wp} failed check")
    return items, dropped


# ---------- training pairs ----------

def claim_text(item: Item, sentence: str) -> str:
    return f"Claim: {item.statement}\nSource: {sentence}"


def reason_prototypes(cfg: dict) -> dict[str, str]:
    """One generic reason per verdict type, used to classify a claim-source pair by its nearest reason."""
    protos = {"supported": cfg["supported_reason"]}
    for wp, spec in cfg["weak_points"].items():
        protos[wp] = f"{spec['label'].capitalize()}: {spec['what']}"
    return protos


def reason_text(item: Item, protos: dict[str, str]) -> str:
    """The caught verdict and its reason: the generic reason for the type, then the specific one built by code."""
    wp = item.meta.get("weak_point", "supported")
    if wp == "supported":
        return protos["supported"]
    return f"{protos[wp]} Here: {item.meta['reason']}"


def make_pairs(items: list[Item], sentences: dict[str, str], cfg: dict, rng: random.Random) -> tuple[list[dict], list[dict]]:
    """(a) weak-point triplets: source sentence, faithful paraphrase, wrong claim aimed at a weak point.
    (b) catch-plus-reason triplets: claim with its source, the code-written reason for its verdict,
        and the reason of a different verdict as the hard negative."""
    by_src: dict[str, list[Item]] = {}
    for it in items:
        by_src.setdefault(it.source_id, []).append(it)
    protos = reason_prototypes(cfg)
    a_rows, b_rows = [], []
    for sid, its in by_src.items():
        s = sentences[sid]
        pos = [i for i in its if i.label == "supported"]
        neg = [i for i in its if i.label != "supported"]
        for n in neg:
            if pos:
                p = rng.choice(pos)
                a_rows.append({"anchor": s, "positive": p.statement, "negative": n.statement, "weak_point": n.meta["weak_point"],
                               "source_id": sid, "synthetic_false": True})
        for it in its:
            wp = it.meta.get("weak_point", "supported")
            wrong_types = [k for k in protos if k not in ("supported", wp)]
            other = rng.choice(wrong_types) if wp == "supported" or rng.random() < 0.5 else "supported"
            b_rows.append({"anchor": claim_text(it, s), "positive": reason_text(it, protos), "negative": protos[other],
                           "weak_point": wp, "source_id": sid, "synthetic_false": it.synthetic_false})
    return a_rows, b_rows
