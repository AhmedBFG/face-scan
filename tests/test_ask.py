"""Ask the report (src/ai/ask.py): answers come only from the report's numbers, a health question is never
answered, the language model is only ever a LOCAL one and its answer is checked like the interpretation.
A fake model is used: no test talks to Ollama or uses the GPU."""
import config
from src.ai import ask
from test_report import analysis

SESSION = {"preset": "poor scanner", "noise_mm": 0.6, "noise_kind": "smooth", "hole_radius_mm": 20.0,
           "bump_mm": 3.7, "dent_mm": -2.3}


def test_keyword_answers_come_from_the_report():
    a = analysis()
    where = ask.answer(a, "Where did it change most?")
    assert "2.9 mm, near the right cheek" in where["text"] and where["source"] == "the report's own sentences"
    assert "Volume above the noise floor: right cheek 0.84 ml out" in ask.answer(a, "How much volume?")["text"]
    assert "Largest" not in ask.answer(a, "How much volume?")["text"]          # the specific topic, not every change
    assert "noise floor: 0.6 mm" in ask.answer(a, "Is the change real?")["text"].lower()
    assert "No change above the noise floor in the chin." in ask.answer(a, "Did the chin change?")["text"]   # unchanged too
    assert "No change above" not in ask.answer(a, "Where did it change most?")["text"]  # only when the region is named
    assert not ask.refused("Is the noise floor normal for this scanner?") and ask.refused("Is this swelling normal?")
    other = ask.answer(a, "What colour is the sky?")
    assert other["text"] == ask.HELP and other["source"].startswith("fixed text")


def test_method_questions_and_region_questions_find_their_facts():
    a = analysis()
    assert "red means the surface moved outward" in ask.answer(a, "What do the colours on the map mean?")["text"]
    assert "lined up with the first" in ask.answer(a, "How does this work?")["text"]
    lines = ask.ask_facts(a)
    assert any(line.startswith("region right cheek: largest outward change") for line in lines)
    assert any(line.startswith("quality checks that passed:") for line in lines)
    chin = ask.relevant_lines("How big is the change at the chin?", lines)
    assert any(line.startswith("region chin:") for line in chin) and not any("region right cheek" in line for line in chin)


def test_a_wrong_answer_gets_one_more_try_and_a_second_wrong_one_falls_back():
    seen = []

    def gen(m, p):
        seen.append(p)
        return "It grew by 7.5 mm." if len(seen) == 1 else "The largest outward change is 2.9 mm near the right cheek."
    fixed = ask.answer(analysis(), "Where?", use_llm=True, generate=gen)
    assert "numbers checked" in fixed["source"] and "7.5" in fixed["note"] and "rejected because" in seen[1]
    twice = ask.answer(analysis(), "Where?", use_llm=True, generate=lambda m, p: "It grew by 7.5 mm.")
    assert twice["source"] == "the report's own sentences" and "second answer" in twice["note"]
    # what a real run let through: a region's peak (chin 0.2 mm, within the 0.6 mm floor) called above it ...
    wrong = "The chin moved outward by 0.2 mm, above the noise floor."
    assert "within it" in ask.answer(analysis(), "Chin?", use_llm=True, generate=lambda m, p: wrong)["note"]
    # ... and a numberless "the result is within the noise floor" when both largest changes are above it
    both = analysis()
    both["change"]["inward"] = {"mm": 1.1, "where": "near the chin", "above_floor": True}
    said = "The result is within the noise floor."
    assert "within the noise floor" in ask.answer(both, "Sure?", use_llm=True, generate=lambda m, p: said)["note"]
    real = "The result is above the noise floor, hence it is considered a real change."     # the 12-02 run's wording
    assert "called a change real" in ask.answer(both, "Sure?", use_llm=True, generate=lambda m, p: real)["note"]
    ok = "The nose change is within the noise floor."                    # a named region may be: not caught
    assert "numbers checked" in ask.answer(both, "Nose?", use_llm=True, generate=lambda m, p: ok)["source"]


def test_an_explicit_value_claim_is_judged_even_next_to_the_other_word():
    from src.ai.report import false_claim
    v = {1.7: "above", 0.4: "within"}
    assert "within the noise floor" in false_claim("The 1.7 mm value is within the noise floor, so it cannot be a "
                                                   "change above noise.", v)
    assert false_claim("1.7 mm is above the noise floor while 0.4 mm stays within the noise floor.", v) is None


def test_a_health_question_gets_the_fixed_reply_and_no_model_is_asked():
    calls = []
    for q in ("Should I see a doctor?", "Is this swelling dangerous?", "What caused it?", "Is that normal?"):
        r = ask.answer(analysis(), q, use_llm=True, generate=lambda m, p: calls.append(m) or "x")
        assert r["text"] == ask.REFUSAL
    assert calls == [] and not ask.refused("Where did it change most?")


def test_only_the_local_model_answers_and_its_numbers_are_checked():
    seen = []
    good = ask.answer(analysis(), "Where?", use_llm=True,
                      generate=lambda m, p: seen.append(m) or "The largest outward change is 2.9 mm near the right cheek.")
    assert good["text"].startswith("The largest outward") and "numbers checked" in good["source"]
    assert seen == [config.REPORT["llm_model"]] and config.REPORT["gemini_model"] not in seen   # never online
    made_up = ask.answer(analysis(), "Where did it change most?", use_llm=True,
                         generate=lambda m, p: "It grew by 7.5 mm.")
    assert "2.9 mm" in made_up["text"] and "7.5" in made_up["note"]                     # back to the report's sentences
    # the first real run's answer: every number right, but "real" is more than the report can say
    real = ask.answer(analysis(), "Is it real?", use_llm=True,
                      generate=lambda m, p: "The change on the cheek is real, as 2.9 mm is above the noise floor.")
    assert real["source"] == "the report's own sentences" and "called a change real" in real["note"]
    fine = ask.answer(analysis(), "Is it real?", use_llm=True,
                      generate=lambda m, p: "It is not a real change: the scan is simulated, 2.9 mm is above the noise floor.")
    assert "numbers checked" in fine["source"]
    margin = ask.answer(analysis(), "Where?", use_llm=True,
                        generate=lambda m, p: "It changed most near the right cheek, above the noise floor by 2.9 mm.")
    assert "never computes" in margin["note"]
    # third real run: only the floor's number, and a false "no change above it" (2.9 mm is above it)
    none_above = ask.answer(analysis(), "Is the floor normal?", use_llm=True,
                            generate=lambda m, p: "The noise floor is 0.6 mm, and no change is above this value.")
    assert "at least one is" in none_above["note"]
    quiet = analysis(floor=5.0)                                        # nothing above a 5 mm floor: then it is true
    assert "numbers checked" in ask.answer(quiet, "Anything above?", use_llm=True, generate=lambda m, p:
                                           "The noise floor is 5.0 mm, and no change is above it.")["source"]
    for wording in ("It is 2.9 mm above the floor.", "The change sits above the floor by 2.9 mm."):
        assert "never computes" in ask.answer(analysis(), "Where?", use_llm=True, generate=lambda m, p: wording)["note"]
    # a LIMIT from a check's reason is not a measurement: the review's case (alignment warn, model says 2.5 mm)
    warned = analysis()
    warned["quality"]["checks"].append({"scan": "both scans", "name": "alignment", "verdict": "warn", "value": 1.2,
                                        "unit": "mm", "reason": "residual 1.2 mm (warn above 1 mm, fail above 2.5 mm)"})
    limit = ask.answer(warned, "Where?", use_llm=True, generate=lambda m, p: "The largest change is 2.5 mm.")
    assert limit["source"] == "the report's own sentences" and "2.5" in limit["note"]
    # one sentence per problem: 4 sentences pass for a question (the interpretation keeps its 3), 6 do not
    four = "The scan quality is pass. One. Two. The largest outward change is 2.9 mm."
    assert "numbers checked" in ask.answer(analysis(), "What is wrong?", use_llm=True, generate=lambda m, p: four)["source"]
    # fourth real run: right numbers, but a warned check called "within the warn threshold"
    wrong = "The alignment residual is 1.2 mm, within the warn threshold."
    assert "within a quality limit" in ask.answer(warned, "What is wrong?", use_llm=True, generate=lambda m, p: wrong)["note"]
    assert "numbers checked" in ask.answer(analysis(), "Is it fine?", use_llm=True, generate=lambda m, p:
                                           "The scan quality is pass, within every limit.")["source"]   # true when all pass
    for said in ("The residual of 1.2 mm is within acceptable limits.",
                 "It is within the acceptable range for the warn threshold."):          # the real run's wording
        assert "within a quality limit" in ask.answer(warned, "Ok?", use_llm=True, generate=lambda m, p: said)["note"]
    # a sentence about a check that PASSED may say "within" even when another check warned
    assert "numbers checked" in ask.answer(warned, "Holes?", use_llm=True, generate=lambda m, p:
                                           "The holes check is within its limit.")["source"]
    assert ask.within_limit_problem("The alignment is fine. The holes are within the limit.", warned["quality"]["checks"]) is None
    # a reference value in a check's reason is not a measurement of this scan
    smooth = analysis()
    smooth["quality"]["checks"].append({"scan": "both scans", "name": "noise kind", "verdict": "warn", "value": 0.58,
                                        "unit": "", "reason": "looks SMOOTH (smoothness 0.58: about 0.3 for independent "
                                                              "noise, 0.7 for smooth)"})
    ref = ask.answer(smooth, "Smooth?", use_llm=True, generate=lambda m, p: "The smoothness is 0.7.")
    assert "0.7" in ref["note"]
    six = "A. B. C. D. E. F."
    assert "6 sentences" in ask.answer(analysis(), "What is wrong?", use_llm=True, generate=lambda m, p: six)["note"]
    offline = ask.answer(analysis(), "Where did it change most?", use_llm=True, generate=lambda m, p: 1 / 0)
    assert "not available" in offline["note"] and "2.9 mm" in offline["text"]


def test_a_limit_may_be_named_as_a_limit_but_not_used_as_a_measurement():
    failed = analysis()
    failed["quality"]["checks"].append({"scan": "both scans", "name": "alignment", "verdict": "fail", "value": 5.64,
                                        "unit": "mm", "reason": "alignment failed: residual 5.64 mm, fitness 0.81 "
                                                                "(limits 2.5 mm / 0.8)"})
    # the 12-04 run's answer to "why did it fail?", discarded twice for its "2.5" before NAMED_LIMIT
    said = ("It failed because the scans could not be lined up, with residual 5.64 mm, which is outside the limits of "
            "2.5 mm.")
    assert "numbers checked" in ask.answer(failed, "Why did it fail?", use_llm=True, generate=lambda m, p: said)["source"]
    for wrong in ("The largest change is 2.5 mm.", "The residual is 2.5 mm, above the limit."):
        r = ask.answer(failed, "Why?", use_llm=True, generate=lambda m, p: wrong)
        assert "numbers checked" not in r["source"] and "2.5" in r["note"]
    warned = analysis()
    warned["quality"]["checks"].append({"scan": "both scans", "name": "alignment", "verdict": "warn", "value": 1.2,
                                        "unit": "mm", "reason": "residual 1.2 mm (warn above 1 mm, fail above 2.5 mm)"})
    named = "The alignment residual of 1.2 mm warned; a fail threshold of 2.5 mm was not reached."
    assert "numbers checked" in ask.answer(warned, "Ok?", use_llm=True, generate=lambda m, p: named)["source"]
    # a typical value of the noise-kind check is not a limit, even when the model calls it one
    assert ask.without_named_limits("a threshold of 0.7", {2.5}) == "a threshold of 0.7"
    assert ask.without_named_limits("the 2.5 mm fail limit", {2.5}) == "the  mm fail limit"
    assert ask.without_named_limits("below the 0.68 warning threshold", {0.68}) == "below the  warning threshold"


def test_a_value_that_met_its_own_limit_is_not_put_past_a_limit():
    mixed = ("It failed because the scans could not be lined up due to alignment failure with residual 5.64 mm and "
             "fitness 0.81, which is outside the limits of 2.5 mm.")                  # the 12-04 run, word for word
    for reason in ("alignment failed: residual 5.64 mm, fitness 0.81 (limits 2.5 mm / 0.8)",      # summaries before
                   "alignment failed on the residual: residual 5.64 mm (fail above 2.5 mm), fitness 0.81 (fail below 0.8)"):
        failed = analysis()
        failed["quality"]["checks"].append({"scan": "both scans", "name": "alignment", "verdict": "fail", "value": None,
                                            "unit": "mm", "reason": reason})
        r = ask.answer(failed, "Why did it fail?", use_llm=True, generate=lambda m, p: mixed)
        assert "numbers checked" not in r["source"] and "0.81 met its own limit" in r["note"]
        for fine in ("The residual 5.64 mm is above the 2.5 mm limit, while fitness 0.81 was fine.",
                     "The fitness 0.81 is above its limit of 0.8.", "The residual 5.64 mm is outside the limits of 2.5 mm."):
            assert "numbers checked" in ask.answer(failed, "Why?", use_llm=True, generate=lambda m, p: fine)["source"]
    old = {"scan": "both scans", "name": "alignment", "verdict": "fail",
           "reason": "alignment failed: residual 5.64 mm, fitness 0.81 (limits 2.5 mm / 0.8); the scans are too different"}
    assert ask.check_lines({"quality": {"checks": [old]}}) == [   # an old summary is shown to the model in today's words
        "both scans alignment check: fail, alignment failed on the residual: residual 5.64 mm (fail above 2.5 mm), "
        "fitness 0.81 (fail below 0.8); the scans are too different"]
    # below a LOWER limit is the failure: true when said of the identity check (the 12-04 run), not of the alignment
    identity = {"scan": "both scans", "name": "identity", "verdict": "warn", "reason": "similarity 0.40, warn below 0.68"}
    said = "The identity check warns, with a similarity of 0.40, which is below the threshold of 0.68."
    assert ask.within_limit_problem(said, [identity, old]) is None
    assert ask.within_limit_problem("The alignment residual is below the threshold.", [identity, old]) is not None
    both = {"verdict": "fail", "reason": "residual 5.64 mm (fail above 2.5 mm), fitness 0.4 (fail below 0.8)"}
    assert ask.passed_values([both]) == {}                                          # both failed: nothing to protect
    assert ask.passed_values([{**both, "verdict": "pass"}]) == {}                  # a passed check is not judged


def test_the_hidden_truth_of_a_session_is_not_among_the_facts():
    lines = " ".join(ask.ask_facts({**analysis(), "session": SESSION}))
    assert "3.7" not in lines and "2.3" not in lines and "the second scan is simulated" in lines


def test_how_sure_and_same_person_have_their_own_facts_12_07():
    """12-07 run with the real 3B model: "How sure is the result?" on a report without the how-sure re-runs got "The
    result is within the how-sure range"; "Is it the same person?" got "The report does not say" (a passed identity
    check was only a name in a list); "The largest outward and inward changes are within the noise floor" passed."""
    a = analysis()
    a["change"]["confidence"] = None
    lines = ask.ask_facts(a)
    assert any(line.startswith("how sure: the report does not say") for line in lines)
    assert "how sure: the report does not say" in ask.answer(a, "How sure is the result?")["text"].lower()
    a["quality"]["checks"].append({"scan": "both scans", "name": "identity", "verdict": "pass", "reason":
                                   "the two faces look like the same person to the face recognition model (similarity "
                                   "0.94, warn below 0.68); weak evidence, not proof"})
    calls = []
    same = ask.answer(a, "Is it the same person?", use_llm=True, generate=lambda m, p: calls.append(m) or "Yes.")
    assert not calls and same["source"] == "the report's own sentences" and "weak evidence, not proof" in same["text"]
    both = analysis()
    both["change"]["inward"] = {"mm": 1.1, "where": "near the chin", "above_floor": True}
    said = "The scan quality is good, and the largest outward and inward changes are within the noise floor."
    assert "within the noise floor" in ask.answer(both, "Good?", use_llm=True, generate=lambda m, p: said)["note"]
    ok = "The nose change is within the noise floor."                    # a named region still may be
    assert "numbers checked" in ask.answer(both, "Nose?", use_llm=True, generate=lambda m, p: ok)["source"]
