import json

from cca.llm_triage import LLMTriage, merge, parse
from cca.overlap import MAP_PATH, llm_extract, parse_phrases
from cca.pair import cues
from cca.triage import Triager

MAP = json.loads(MAP_PATH.read_text())
IDS = list(MAP["conditions"])
T = Triager(MAP)


class FakeClient:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def complete(self, messages, max_tokens=700, reasoning_effort=None, temperature=0.0):
        self.calls.append(reasoning_effort)
        return self.replies.pop(0)


def test_parse_reply_keeps_known_ids_only():
    got = parse('```json\n{"primary": "ocd", "co_occurring": ["depression", "bipolar", "ocd"], "evidence": {}}\n```', set(IDS))
    assert got == {"primary": "ocd", "co_occurring": ["depression"], "evidence": {}}
    assert parse('{"primary": "schizophrenia"}', set(IDS)) is None
    assert parse("", set(IDS)) is None


def test_llm_triage_retries_and_turns_thinking_off():
    c = FakeClient(["", '{"primary": "gad", "co_occurring": []}'])
    assert LLMTriage(c, IDS)("text")["primary"] == "gad"
    assert c.calls == ["none", "none"]


def test_merge_takes_llm_lists_and_keeps_pipeline_findings_as_check_also():
    t = T.run("low mood and drinking every night", {"low_mood", "anhedonia", "craving", "more_than_intended"},
              {"depression": 0.6, "substance_use": 0.5}, top="depression")
    assert t.primary == "depression"
    t = merge(T, t, "low mood and drinking every night", {"primary": "substance_use", "co_occurring": ["adhd"]})
    assert t.primary == "substance_use" and t.co_occurring == ["adhd"]
    assert "depression" in t.check_also  # never dropped
    assert t.evidence["llm"]["agreed_with_pipeline"] is False
    assert any("Substance use features" in r for r in t.referrals)


def test_merge_backed_only_moves_unsupported_condition_to_check_also():
    t = T.run("worries about everything", {"worry_many", "worry_uncontrollable"}, {"gad": 0.7}, top="gad")
    t = merge(T, t, "worries about everything", {"primary": "gad", "co_occurring": ["adhd"]}, backed_only=True)
    assert t.co_occurring == [] and "adhd" in t.check_also


def test_merge_without_llm_reply_keeps_pipeline():
    t = T.run("worries about everything", {"worry_many", "worry_uncontrollable"}, {"gad": 0.7}, top="gad")
    assert merge(T, t, "worries about everything", None).primary == "gad"


def test_extractor_retries_empty_reply_and_reads_nested_list():
    c = FakeClient(["", '[["worries about money", "tight shoulders"]]'])
    assert llm_extract("He worries about money. Tight shoulders.", c) == ["worries about money", "tight shoulders"]
    assert c.calls == ["none", "none"]
    assert parse_phrases('[["a b", "c d"]]') == ["a b", "c d"]


def test_self_harm_denial_is_not_an_ocd_harm_cue():
    assert cues("He denies thoughts of harming himself.")["harm_order"] == []
    assert cues("No thoughts of self-harm. Tomasz denies hurting himself.")["harm_order"] == []
    assert cues("She is afraid of harming her baby.")["harm_order"] == ["harming"]
    t = T.run("denies any thoughts of harming herself", set(), {}, top=None)
    assert t.evidence["ocd"]["cues"] == []


def test_pair_resolver_cannot_pick_primary_when_another_condition_leads():
    # substance use leads on evidence; a weak OCD lead from the ED/OCD resolver must not become primary
    pair = {"primary": "ocd", "both": False, "boundary": False,
            "evidence": {"ocd": {"symptoms": ["harm_obsession"], "cues": ["locks"], "score": 2},
                         "eating_disorder": {"symptoms": [], "cues": [], "score": 0}}}
    t = T.run("drinks every night, failed to cut down, keeps drinking despite warnings",
              {"more_than_intended", "use_despite_harm", "craving"}, {"substance_use": 0.5}, pair=pair, top=None)
    assert t.primary == "substance_use"
