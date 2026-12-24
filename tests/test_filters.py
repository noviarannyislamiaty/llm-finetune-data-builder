from ftdata.filters import (apply_filters, check_boilerplate, check_language, check_length,
                            check_refusal, check_toxicity, english_score)


def ex(p, r):
    return {"prompt": p, "response": r}


GOOD = ex("My router keeps dropping the connection every hour.",
          "Please try these steps: 1) Restart the router. 2) Move it away from the microwave oven.")


def test_good_example_passes_all():
    kept, funnel, reasons = apply_filters([GOOD])
    assert kept == [GOOD] and reasons == {}
    assert [s for s, _ in funnel][0] == "segmented"


def test_length_short_prompt():
    assert check_length(ex("ok", GOOD["response"])) == "prompt_too_short"


def test_length_short_and_long_response():
    assert check_length(ex(GOOD["prompt"], "Sure.")) == "response_too_short"
    assert check_length(ex(GOOD["prompt"], "word " * 401)) == "response_too_long"


def test_language_detects_spanish_and_german():
    assert check_language(ex("Mi tableta no se conecta al wifi desde ayer, que puedo hacer?",
                             GOOD["response"])) == "not_english"
    assert check_language(ex(GOOD["prompt"], "Bitte verwenden Sie ein anderes Kabel und starten Sie neu.")) == "not_english"
    assert english_score(GOOD["response"]) > english_score("Por favor reinicie el router")


def test_toxicity():
    assert check_toxicity(ex("Shut up and just fix it, moron.", GOOD["response"])) == "toxic_language"
    assert check_toxicity(GOOD) is None


def test_toxicity_word_boundary():
    assert check_toxicity(ex("My charger is dumbbell shaped", GOOD["response"])) is None


def test_refusal_patterns():
    assert check_refusal(ex(GOOD["prompt"], "I'm sorry, but I can't help with that request.")) == "assistant_refusal"
    assert check_refusal(ex(GOOD["prompt"], "As an AI assistant I cannot access your device.")) == "assistant_refusal"
    assert check_refusal(GOOD) is None


def test_boilerplate_holding_message():
    assert check_boilerplate(ex(GOOD["prompt"], "Let me check that for you. One moment please.")) == "boilerplate_response"
    assert check_boilerplate(GOOD) is None


def test_funnel_is_non_increasing():
    rows = [GOOD, ex("ok", "Sure."), ex(GOOD["prompt"], "I'm sorry, but I can't help with that request.")]
    kept, funnel, reasons = apply_filters(rows)
    counts = [n for _, n in funnel]
    assert counts == sorted(counts, reverse=True)
    assert len(kept) == 1 and sum(reasons.values()) == 2
