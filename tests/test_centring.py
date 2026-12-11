import numpy as np

from gradelens import centring


def card_with_borders(left, right, top, bottom, width=400, height=560):
    """A plain card: flat yellow border, busy artwork inside it."""
    card = np.full((height, width, 3), (40, 210, 240), np.uint8)   # BGR yellow
    inner = np.random.default_rng(0).integers(0, 255, (height - top - bottom, width - left - right, 3))
    card[top : height - bottom, left : width - right] = inner.astype(np.uint8)
    return card


def test_an_evenly_printed_card_measures_fifty_fifty():
    measured = centring.measure(card_with_borders(30, 30, 30, 30))
    assert abs(measured.horizontal - 50) < 3
    assert abs(measured.vertical - 50) < 3
    assert measured.max_grade == 10


def test_a_card_printed_off_to_one_side_is_caught():
    measured = centring.measure(card_with_borders(48, 16, 30, 30))
    assert measured.horizontal > 65
    assert measured.max_grade <= 8


def test_the_grade_cap_follows_the_worse_axis():
    assert centring.max_grade_for(52.0) == 10
    assert centring.max_grade_for(58.0) == 9
    assert centring.max_grade_for(64.0) == 8
    assert centring.max_grade_for(90.0) == 4


def test_a_yellow_card_on_yellow_artwork_is_still_measured():
    """The colour test is blind here; the detail test is not."""
    card = np.full((560, 400, 3), (40, 210, 240), np.uint8)
    noise = np.random.default_rng(1).integers(-25, 25, (500, 340, 3))
    card[30:530, 30:370] = np.clip(card[30:530, 30:370].astype(int) + noise, 0, 255).astype(np.uint8)
    measured = centring.measure(card)
    assert abs(measured.horizontal - 50) < 6


def test_the_description_reads_the_way_a_grader_writes_it():
    measured = centring.measure(card_with_borders(30, 30, 30, 30))
    assert "left-right" in measured.describe() and "top-bottom" in measured.describe()
