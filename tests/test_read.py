from gradelens import read


def test_hit_points_and_stage_are_stripped_from_a_card_name():
    assert read._clean_name("Venusaur 100 HP") == "Venusaur"
    assert read._clean_name("BASIC Pikachu") == "Pikachu"


def test_the_largest_grade_number_on_a_label_wins():
    items = [
        read.TextItem("GEM MT 10", 0.95, 100, 40, 38),
        read.TextItem("2023", 0.90, 300, 40, 12),
    ]
    grade, confidence = read._grade_from(items)
    assert grade == "10" and confidence == 0.95


def test_a_collector_number_is_not_mistaken_for_a_grade():
    items = [read.TextItem("15/102", 0.99, 100, 40, 30)]
    assert read._grade_from(items) == (None, 0.0)


def test_half_grades_survive():
    items = [read.TextItem("9.5", 0.9, 10, 10, 40)]
    assert read._grade_from(items)[0] == "9.5"


def test_the_card_type_printed_above_a_name_is_thrown_away():
    assert read._clean_name("STAGEI Sylveon") == "Sylveon"
    assert read._clean_name("BASIG Fan Rotom") == "Fan Rotom"
    assert read._clean_name("Pokemon Kangaskhan") == "Kangaskhan"


def test_hit_points_and_level_are_removed_wherever_they_sit():
    assert read._clean_name("Varoom 90 HP") == "Varoom"
    assert read._clean_name("Magneton LV 30") == "Magneton"


def test_words_the_reader_joined_are_split_again():
    assert read._clean_name("Puzzle ofTime") == "Puzzle of Time"
    assert read._clean_name("Rocket'sSneak Attack") == "Rocket's Sneak Attack"


def test_a_real_name_is_left_alone():
    assert read._clean_name("Charizard ex") == "Charizard ex"
    assert read._clean_name("Mega Lucario ex") == "Mega Lucario ex"
