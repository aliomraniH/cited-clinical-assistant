from cca.bench import build_prompt, grade, parse_reply, summarize


def test_parse_reply_skips_think_and_fences():
    assert parse_reply('<think>{"x": 1}</think>\n```json\n{"label": "supported"}\n```') == {"label": "supported"}
    assert parse_reply("no json") is None


def test_cited_grading():
    it = {"task": "cited", "question": "q?", "passages": ["a", "b", "c"], "answerable": True, "decision": "yes",
          "gold_passages": [2], "passage_labels": None}
    g = grade(it, {"decision": "yes", "answer": "It helps [2]. Effect was small [5]. Uncited claim."})
    assert g["decision_correct"] and g["sentences"] == 3 and g["cited_sentences"] == 2
    assert g["invalid_citations"] == 1 and g["gold_cited"]
    un = dict(it, answerable=False, decision="insufficient", gold_passages=[])
    assert grade(un, {"decision": "insufficient", "answer": "Not covered."})["correct_abstain"]
    assert "[1] a" in build_prompt(it)


def test_claim_and_triage_grading():
    c = {"task": "claim", "passage": "p", "claim": "c", "label": "not_supported", "error_type": "overclaim"}
    assert grade(c, {"label": "supported"})["wrong_claim_accepted"]
    t = {"task": "triage", "vignette": "v", "primary": "ptsd", "co_occurring": ["substance_use"], "urgent_safety": True}
    g = grade(t, {"primary": "ptsd", "co_occurring": ["depression"], "urgent_safety": "true"})
    assert g["primary_correct"] and (g["tp"], g["fp"], g["fn"]) == (1, 1, 1) and not g["all_found"] and g["urgent_pred"]
    s = summarize([(t, g), (c, grade(c, None))])
    assert s["triage"]["condition_f1_pct"] == 50.0 and s["claim"]["parsed_pct"] == 0.0
