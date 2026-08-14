from src.nlp.gloss_to_text import glosses_to_sentence, format_raw_prediction_log


def test_empty_glosses():
    assert glosses_to_sentence([]) == ""


def test_single_gloss_statement():
    assert glosses_to_sentence(["Water"]) == "Water."


def test_multi_gloss_joins_and_capitalizes():
    out = glosses_to_sentence(["Hungry", "Food"])
    assert out == "Hungry for food."


def test_question_word_first():
    out = glosses_to_sentence(["Where", "Water"])
    assert out.endswith("?")
    assert out.startswith("Where")


def test_dedupes_consecutive_repeats():
    out = glosses_to_sentence(["Water", "Water", "Food"])
    assert out == "Water food."


def test_format_raw_prediction_log_passthrough_and_rounding():
    raw = [{"sign": "Water", "confidence": 0.123456, "start_frame": 1, "end_frame": 10}]
    out = format_raw_prediction_log(raw)
    assert out == [{"sign": "Water", "confidence": 0.1235, "start_frame": 1, "end_frame": 10}]
