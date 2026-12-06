from medcache import DOMAIN_GROUPS, domain_prior


def test_group_scales():
    scales = {name: group["scale"] for name, group in DOMAIN_GROUPS.items()}
    assert scales == {"intervention": 0.70, "diagnostic_imaging": 0.85, "clinical_exam": 0.95,
                      "rehabilitation": 1.00, "animation_education": 1.25}


def test_matching():
    p = domain_prior("Laparoscopic dissection of the gallbladder with a surgical hook.")
    assert (p.domain, p.scale) == ("intervention", 0.70)
    assert set(p.keyword_hits) == {"laparoscopic", "dissection", "surgical"}
    assert domain_prior("A physical therapy session with crutches.").domain == "rehabilitation"
    assert domain_prior("An animated diagram of the heart for teaching.").domain == "animation_education"


def test_keywords_match_whole_tokens_only():
    assert domain_prior("A CT scan of the chest.").domain == "diagnostic_imaging"
    # "ct" inside "doctor" or "act" must not count as an imaging keyword.
    p = domain_prior("The doctor explains how the heart muscles act.")
    assert p.domain == "clinical_exam" and p.scores["diagnostic_imaging"] == 0


def test_ties_take_the_most_conservative_scale():
    p = domain_prior("surgery on an animation")  # one hit each: intervention 0.70 vs animation 1.25
    assert p.scores["intervention"] == p.scores["animation_education"] == 1
    assert p.domain == "intervention"


def test_no_match_is_neutral():
    for prompt in ("A city street at night.", "", None):
        p = domain_prior(prompt)
        assert (p.domain, p.scale, p.keyword_hits) == ("neutral", 1.0, ())
