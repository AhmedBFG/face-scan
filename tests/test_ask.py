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
    other = ask.answer(a, "What colour is the sky?")
    assert other["text"] == ask.HELP and other["source"].startswith("fixed text")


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
    offline = ask.answer(analysis(), "Where did it change most?", use_llm=True, generate=lambda m, p: 1 / 0)
    assert "not available" in offline["note"] and "2.9 mm" in offline["text"]


def test_the_hidden_truth_of_a_session_is_not_among_the_facts():
    lines = " ".join(ask.ask_facts({**analysis(), "session": SESSION}))
    assert "3.7" not in lines and "2.3" not in lines and "the second scan is simulated" in lines
