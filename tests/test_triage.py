import json

from cca.overlap import MAP_PATH
from cca.triage import Triager

T = Triager(json.loads(MAP_PATH.read_text()))


def test_primary_secondary_and_sequence_question():
    t = T.run("low mood and drinking every night since losing the job",
              {"low_mood", "anhedonia", "craving", "more_than_intended"}, {"depression": 0.6, "substance_use": 0.5}, top="depression")
    assert t.primary == "depression" and "substance_use" in t.co_occurring
    assert any("Which came first" in q for q in t.questions)
    assert any("psychiatric evaluation" in r for r in t.referrals)


def test_single_piece_of_evidence_is_check_also():
    t = T.run("worries about everything, tense, drinks wine to calm down", {"worry_many", "muscle_tension", "self_medicating"},
              {"gad": 0.7}, top="gad")
    assert t.primary == "gad" and "substance_use" in t.check_also and not t.co_occurring


def test_referral_for_every_condition():
    cfg = json.loads(open("config/triage.json").read())
    assert set(cfg["referral"]) == set(json.loads(MAP_PATH.read_text())["conditions"])


def test_red_flags():
    t = T.run("shaky in the morning until he drinks; hears voices telling him things", {"withdrawal"}, {}, top=None)
    assert {f["id"] for f in t.red_flags} == {"withdrawal", "psychosis"}


def test_negated_cue_ignored():
    t = T.run("no history of trauma; worries about everything", {"worry_many", "worry_uncontrollable"}, {"gad": 0.7}, top="gad")
    assert t.evidence["ptsd"]["cues"] == []
