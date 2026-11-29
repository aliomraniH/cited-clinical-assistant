from cca.pair import cues, negated_phrase, resolve


def test_negated_cue_is_skipped():
    assert cues("food rules that are not linked to weight concerns")["weight_shape"] == []
    assert negated_phrase("not linked to weight concerns")


def test_ocd_primary_with_food_rituals():
    r = resolve("strict food order because she believes it keeps everyone safe; fear of germs",
                {"food_rituals", "contamination", "reassurance_seeking"})
    assert r.primary == "ocd" and not r.both and "eating_disorder" != r.check_also
    assert any("psychiatrist" in x for x in r.referrals)


def test_one_ocd_feature_is_not_dropped():
    r = resolve("skips meals so she won't gain weight; checks body shape; intrusive thoughts that feel alien",
                {"restrict_weight", "body_checking", "harm_obsession"})
    assert r.primary == "eating_disorder" and r.check_also == "ocd" and r.questions


def test_both():
    r = resolve("afraid of gaining weight, exercises compulsively, washes hands for hours, checks the stove",
                {"restrict_weight", "driven_exercise", "washing", "checking"})
    assert r.both and len(r.referrals) == 2


def test_body_image_boundary_is_not_ed():
    r = resolve("preoccupied with a flaw in her nose, not about weight; checks mirrors", {"body_checking"})
    assert r.boundary and r.primary is None and "outside this tool's scope" in r.message
