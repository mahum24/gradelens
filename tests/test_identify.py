from gradelens import identify


def candidate(card_id, name, number, score):
    return identify.Candidate(card_id, name, number, score, score)


def test_a_matching_name_lifts_a_candidate_past_a_better_looking_one():
    shortlist = [
        candidate("base4-15", "Venusaur", "15/130", 0.82),
        candidate("base1-15", "Venusaur", "15/102", 0.80),
    ]
    found = identify.rerank(shortlist, "Venusaur", "15/102")
    assert found.best.card_id == "base1-15"


def test_text_that_matches_nothing_leaves_the_order_alone():
    shortlist = [candidate("a-1", "Pikachu", "1/10", 0.9), candidate("b-2", "Raichu", "2/10", 0.7)]
    found = identify.rerank(shortlist, "Snorlax", "99/99")
    assert [c.card_id for c in found.candidates] == ["a-1", "b-2"]


def test_confidence_collapses_when_two_candidates_are_level():
    level = identify.rerank(
        [candidate("a-1", "A", "1/1", 0.80), candidate("b-1", "B", "2/2", 0.80)], "", ""
    )
    clear = identify.rerank(
        [candidate("a-1", "A", "1/1", 0.90), candidate("b-1", "B", "2/2", 0.60)], "", ""
    )
    assert level.confidence < 0.2 < clear.confidence


def test_an_empty_shortlist_is_no_identification():
    found = identify.rerank([], "Venusaur", "15/102")
    assert found.best is None and found.confidence == 0.0
