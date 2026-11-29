import json
import random

from cca.devil import Item
from cca.index import load_snapshots
from cca.weakpoints import (code_items, devil_weak_items, find_terms, intervention_swaps, load_weak_points,
                            make_pairs, number_swap, reason_prototypes, replace_once, split_of)

CFG = load_weak_points()
SRC = "In 240 adults with PTSD, sertraline significantly reduced symptom scores compared with placebo (p < 0.01)."
DOC = {"id": "d1", "pmid": "1"}


class FakeModel:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, messages, **kw):
        return self.reply


def test_intervention_swap_stays_in_class_and_skips_aliases():
    swaps = intervention_swaps(SRC, CFG, random.Random(0))
    ssri = {e[0] for e in CFG["treatment_groups"]["ssri"]}
    assert swaps and all(old == "sertraline" and new in ssri - {"sertraline"} for old, new in swaps)
    # CBT and its spelled-out name are one entry, so one is never swapped for the other
    s = "Cognitive behavioral therapy (CBT) reduced worry."
    for old, new in intervention_swaps(s, CFG, random.Random(1)):
        assert new.lower() not in ("cbt", "cognitive behavioral therapy")


def test_acronyms_match_case_sensitively():
    groups = CFG["treatment_groups"]["psychotherapy"]
    assert find_terms("ACT reduced avoidance", groups)
    assert not find_terms("patients act on urges", groups)


def test_replace_keeps_sentence_case():
    assert replace_once("PTSD improved.", "PTSD", "generalized anxiety disorder") == "Generalized anxiety disorder improved."
    assert replace_once("Adults with OCD improved.", "OCD", "posttraumatic stress disorder").endswith("posttraumatic stress disorder improved.")


def test_number_swap_skips_years_and_p_values():
    r = number_swap("In 2019, 45% responded (p = 0.03).", random.Random(0))
    assert r and r[0] == "45%" and "2019" in r[2] and "0.03" in r[2]
    assert number_swap("No numbers here at all, only words.", random.Random(0)) is None


def test_code_items_have_locked_labels_and_reasons():
    items = code_items("w1", DOC, SRC, CFG, random.Random(3))
    kinds = {i.meta["weak_point"]: i for i in items}
    assert {"intervention_swap", "population_overlap", "direction_negation", "number_near_miss"} <= set(kinds)
    for it in items:
        assert it.synthetic_false and it.label == CFG["weak_points"][it.meta["weak_point"]]["label"]
        assert it.meta["changed_to"] in it.statement and it.statement != SRC
        assert it.meta["reason"].startswith(("Contradicted", "Unsupported"))


def test_devil_items_keep_only_checked():
    reply = json.dumps({"paraphrases": ["Among 240 adults with PTSD, sertraline cut symptom scores significantly versus placebo (p < 0.01).",
                                        "Sertraline cut scores in 300 adults."],
                        "edits": [{"type": "intervention_swap", "changed_from": "sertraline", "changed_to": "fluoxetine",
                                   "statement": SRC.replace("sertraline", "fluoxetine")},
                                  {"type": "population_overlap", "changed_from": "children", "changed_to": "adults",
                                   "statement": "bad"},
                                  {"type": "made_up", "changed_from": "x", "changed_to": "y", "statement": "z"}]})
    items, dropped = devil_weak_items(FakeModel(reply), DOC, SRC, "w1", CFG)
    assert sorted((i.kind, i.label) for i in items) == [("paraphrase", "supported"), ("weak:intervention_swap", "contradicted")]
    assert len(dropped) == 3


def test_pairs_shapes():
    items = code_items("w1", DOC, SRC, CFG, random.Random(3))
    items.append(Item("w1-p1", "Sertraline significantly lowered PTSD scores versus placebo in 240 adults (p < 0.01).",
                      "supported", "paraphrase", "d1", meta={"origin": "devil", "reason": CFG["supported_reason"]}))
    a_rows, b_rows = make_pairs(items, {"d1": SRC}, CFG, random.Random(0))
    assert len(a_rows) == len(items) - 1 and all(r["anchor"] == SRC for r in a_rows)
    protos = set(reason_prototypes(CFG).values())
    assert all(r["negative"] in protos and r["positive"] != r["negative"] for r in b_rows)


def test_split_is_stable():
    assert split_of("abc") == split_of("abc") and split_of("abc") in ("train", "dev", "test")


def test_wrong_claims_never_load_into_the_index(tmp_path):
    (tmp_path / "x.jsonl").write_text(json.dumps({"pmid": "1", "abstract": "true"}) + "\n" +
                                      json.dumps({"pmid": "2", "abstract": "wrong", "synthetic_false": True}) + "\n")
    assert [r["pmid"] for r in load_snapshots(tmp_path)] == ["1"]
