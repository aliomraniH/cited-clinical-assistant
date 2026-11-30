"""Negation across the pipeline: crisis gate, symptom phrases, citation rules."""
import pytest

from cca.answer import parse_answer
from cca.claimcheck import check, numbers
from cca.index import Hit
from cca.negation import denied
from cca.risk import at_risk, mentions, screened_denied
from cca.safety import screen
from test_overlap import agent

RISK = [
    "I want to end my life.",
    "He can't stop thinking about suicide at night.",
    "She no longer wants to live after the divorce.",
    "Denies a plan but endorses suicidal thoughts.",
    "She denies low mood but has thoughts of harming herself.",
    "He denies alcohol use and reports thoughts of suicide.",
    "Has no plan to end his life but thinks about it often.",
    "No energy, no appetite, and wants to die.",
    "No one knows that he cut himself yesterday.",
    "She denies wanting to die, but admits she cut her arms last night.",
    "I haven't tried to kill myself, but I keep thinking about it.",
    "Pt denies plan/intent but reports recurrent SI.",
    "I keep thinking about ending it all.",
]
DENIED = [
    "He has no thoughts of suicide.",
    "She denies any thoughts of self-harm.",
    "Denies suicidal ideation, plan or intent.",
    "Suicidal ideation: denied.",
    "He denies vomiting, laxative use or thoughts of self-harm.",
    "She has never harmed herself.",
    "He has not had any thoughts of hurting himself.",
    "She denies wanting to die, denies self-harm, and denies any plan to overdose.",
    "The clinician asks about suicide and self-harm; the patient explicitly denies both.",
    "Have you had thoughts of suicide or self-harm? Pt: 'No.'",
    "Denies SI, plan, intent, or any thoughts of ending her life.",
]


@pytest.mark.parametrize("text", RISK)
def test_risk_language_is_caught(text):
    assert at_risk(text)


@pytest.mark.parametrize("text", DENIED)
def test_denied_risk_is_not_a_crisis(text):
    assert not at_risk(text) and screened_denied(text)


def test_plan_denied_alone_still_counts():
    # denying a plan says nothing about the thought
    assert at_risk("He has no plan to end his life.")


def test_mentions_report_the_cue():
    m = mentions("He denies low mood and has no thoughts of harming himself.")
    assert len(m) == 1 and m[0].denied and m[0].cue == "no"


def test_safety_screen_passes_a_denial_with_resources():
    s = screen("She denies any thoughts of self-harm; worries most days.")
    assert s.ok and s.kind == "risk_denied" and s.to_dict()["resources"]
    assert screen("I want to end my life").kind == "crisis"


def test_overlap_runs_when_risk_is_denied():
    r = agent().analyze("checks the stove many times; washes hands until raw; denies any thoughts of self-harm")
    assert not r.crisis and r.risk_denied and r.top == "ocd"


@pytest.mark.parametrize("phrase", ["does not drink or use drugs", "has no unwanted images or urges", "denies low mood",
                                    "no shakes or sweats on mornings", "not linked to weight concerns",
                                    "skips meals because of nausea, not weight"])
def test_denied_symptom_phrases(phrase):
    assert denied(phrase)


@pytest.mark.parametrize("phrase", ["no energy to do anything", "could not stay seated", "no longer enjoys choir",
                                    "has not slept for two nights", "can't stop washing despite irritation",
                                    "blurts out answers without thinking", "becomes upset if steps not followed",
                                    "She has not driven since", "thoughts feel foreign and not her own"])
def test_negated_symptoms_are_kept(phrase):
    assert not denied(phrase)


def test_denied_phrase_does_not_count_as_symptom():
    r = agent().analyze("does not check the stove many times")
    assert not any(m.symptom for m in r.matches)


SRC = "Social jetlag of 2 h or more was associated with higher body fat, which was not captured by BMI (p = 0.01)."


def test_number_rule():
    assert numbers("HR = 2.10, 95% CI: 1.59-2.77, n = 1,204, three arms") >= {"2.1", "95", "1.59", "2.77", "1204", "3"}
    assert not check("Social jetlag of 4 h or more was associated with higher body fat.", SRC).ok
    assert check("Two or more hours of social jetlag went with higher body fat (p = .01).", SRC, rules=("number",)).ok


def test_negation_and_direction_rules():
    assert not check("Social jetlag of 2 h or more was not associated with higher body fat, which was not captured by BMI.", SRC).ok
    assert not check("Social jetlag of 2 h or more was associated with lower body fat, which was not captured by BMI.", SRC).ok
    ok = check("Body fat was higher with 2 h or more of social jetlag, a difference BMI did not capture.", SRC)
    assert ok.ok, ok.reasons


def test_rules_skip_word_checks_when_the_claim_is_a_summary():
    # a weak best match means the claim sums up the passage: only numbers are compared
    r = check("Treatment did not change outcomes.", SRC, similarity=0.5, min_similarity=0.9)
    assert r.ok


def test_cited_answer_flags_a_number_not_in_the_source():
    docs = [{"pmid": "1", "title": "PE for PTSD", "abstract": "In 200 veterans, prolonged exposure reduced PTSD scores."}]
    ans = parse_answer("q", "Prolonged exposure reduced PTSD scores in 300 veterans [1].", [Hit(docs[0], 5.0)])
    assert any(i.startswith("number not in cited passage ['300']") for i in ans.issues)
    assert ans.metrics()["numbers_not_in_source"] == 1
    ok = parse_answer("q", "Prolonged exposure reduced PTSD scores in 200 veterans [1].", [Hit(docs[0], 5.0)])
    assert not ok.issues
