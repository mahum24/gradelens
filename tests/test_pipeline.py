from gradelens import centring, identify, pipeline


def candidate(card_id="base1-15", name="Venusaur", number="15/102"):
    return identify.Candidate(card_id, name, number, 0.9, 0.9)


def flat_centring(agreed=True):
    return centring.Centring(50.0, 50.0, 50.0, 10, agreed, 0.9)


def test_a_label_carries_the_card_the_grade_and_the_centring():
    label = pipeline.compose_label(candidate(), "PSA", "10", flat_centring())
    assert "Venusaur" in label
    assert "BASE1 15/102" in label
    assert "PSA 10" in label
    assert "centring" in label


def test_centring_is_left_off_a_label_when_the_measurements_disagree():
    label = pipeline.compose_label(candidate(), "PSA", "10", flat_centring(agreed=False))
    assert "centring" not in label


def test_an_unidentified_card_still_gets_whatever_is_known():
    assert pipeline.compose_label(None, "CGC", "9.5", None) == "CGC 9.5"


def test_nothing_known_makes_no_label():
    assert pipeline.compose_label(None, None, None, None) == ""
