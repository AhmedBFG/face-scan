"""Ask the report: a question about one comparison, answered only from its computed numbers.

    face3d\\Scripts\\python.exe -m src.ai.ask results\\head_mm\\summary.json "Where did it change most?"
    face3d\\Scripts\\python.exe -m src.ai.ask results\\head_mm\\summary.json "Is the chin change real?" --llm

Three layers, like the report:
  0. A question about health, causes or what to do gets a fixed reply. It is never given to a model: this is a
     visualization prototype, not a medical device, and it cannot know why a surface moved.
  1. Without a model: the report's own fact sentences that match the question's words. Always works.
  2. With --llm: the LOCAL language model (Ollama) answers from the same facts. Never the Gemini API: a question
     is free text and may hold a name, and the project's rule is that only computed numbers may leave this
     computer. Its answer must pass the interpretation's checks (every number one of the facts, no diagnosis
     word, no wrong above/within-the-noise-floor claim); otherwise layer 1 answers and says why.
The hidden truth of a simulated scan session is NOT among the facts, so asking cannot give away what
"Reveal the hidden truth" is for.
"""

import argparse
import json
import re
from pathlib import Path

import config
from src.ai.numbers import change_decimals, confidence_line, volume_line
from src.ai.report import _ollama_generate, claim_problem, facts, validate_text, verdicts_of

REFUSAL = ("This prototype only describes how the surface changed in shape. It cannot say what caused a change, "
           "whether it matters for health, or what to do about it: ask a doctor about that.")
# The false claims "is real", "floor by N" and "no change above" are checked in report.claim_problem (shared with the
# PDF paragraph). Ask also sees the quality checks, which brought a fourth: "what is wrong with this scan?" (alignment
# 1.19 mm against a 1 mm warn limit, holes 0.51% against 0.2%) got "1.19 mm, within the warn threshold", every number
# right. A "within/below/under ... threshold/limit/range/level" sentence is discarded when it is about a check that
# warned or failed (within_limit_problem). A real answer said "within the acceptable range for the warn threshold":
# up to 3 words may stand between.
WITHIN_LIMIT = re.compile(r"\b(within|below|under|inside)\s+(\w+\s+){0,3}?(threshold|limit|range|level)", re.I)
# Reference numbers in check reasons that are not measurements of THIS scan: limits ("warn above 1 mm"), the
# noise-kind check's typical values ("0.3 for independent noise, 0.7 for smooth") and a failed alignment's limits
# ("limits 2.5 mm / 0.8"). Removed from the numbers the answer may use.
LIMIT_TEXT = re.compile(r"\b(warn|fail)\w*\s+(above|below)\s+\d+(\.\d+)?"
                        r"|\d+(\.\d+)?\s+for\s+(independent|smooth)"
                        r"|\blimits\s+\d+(\.\d+)?\s*mm\s*/\s*\d+(\.\d+)?", re.I)
# "normal" is refused only when the question is not about the measurement itself ("Is the noise floor normal?")
MEASUREMENT_WORDS = ("noise", "floor", "volume", "quality", "align", "residual", "scanner")
HELP = ("I can answer from this report about where and how much the surface changed, the noise floor, the volume "
        "per region and the scan quality.")

# question words (matched as word beginnings: "swell" matches "swelling") -> the start of the fact lines that answer
TOPICS = (
    (("where", "most", "large", "big", "outward", "inward", "swell", "dent", "grew", "moved", "cheek",
      "chin", "nose"), ("largest",)),
    (("noise", "floor", "real", "reliab", "trust", "sure", "signific", "above", "within", "certain", "range",
      "repeat"), ("largest", "noise floor", "how sure")),
    (("volume", "ml", "much", "region", "area"), ("volume", "no region")),
    (("quality", "scan", "good", "bad", "warn", "fail", "pass", "smooth", "hole"), ("scan quality", "both scans",
                                                                                     "first scan", "second scan")),
    (("align", "line", "lined", "residual", "pose"), ("alignment", "the two scans could not")),
    (("simulat", "fake", "real person"), ("the second scan is simulated",)),
)


def ask_facts(section):
    """The lines a question is answered from: the interpretation's facts plus the region volumes, every quality
    check that did not pass, the alignment residual and whether the scan is simulated. `section` is the "report"
    part of summary.json (or the analysis dict of report.compare_scans)."""
    lines = facts(section)
    ch = section["change"]
    if ch and volume_line(ch.get("regions")):
        lines.append(volume_line(ch.get("regions")))
        # without this line "Did the nose change?" got "The report does not say" from the real model
        # one line per region: in a single list the 3B model still missed the nose
        lines += [f"no change above the noise floor in the {r['region']}" for r in ch["regions"]
                  if r["outward_ml"] == 0 and r["inward_ml"] == 0]
    if confidence_line(ch):                      # only for a comparison run with --confidence
        lines.append(confidence_line(ch))
    lines += check_lines(section)
    if section.get("alignment"):
        lines.append(f"alignment residual on the stable regions: {section['alignment']['rmse_mm']:.2f} mm")
    if section.get("simulated"):
        lines.append("the second scan is simulated: it shows the method, not a real change")
    return lines


def check_lines(section):
    """The quality checks that did not pass, with their reasons. Their reasons also hold LIMIT values ("warn above
    1 mm, fail above 2.5 mm"): the model reads them, but its answer may only use the measured values (answer())."""
    return [f"{c['scan']} {c['name']} check: {c['verdict']}, {c['reason']}" for c in section["quality"]["checks"]
            if c["verdict"] != "pass"]


def within_limit_problem(text, checks):
    """The reason to discard `text`, or None: a sentence calls something within a limit (WITHIN_LIMIT) and is about
    a quality check that did not pass. A sentence is about the checks it names ("alignment", "hole" for "holes",
    "point density"); one that names none ("1.19 mm is within acceptable limits") counts as being about all of them,
    so it is discarded if any check did not pass. `checks` is section["quality"]["checks"]."""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if not WITHIN_LIMIT.search(sentence):
            continue
        named = [c for c in checks if re.search(r"\b" + re.escape(c["name"].rstrip("s")), sentence, re.I)]
        if any(c["verdict"] != "pass" for c in (named or checks)):
            return "it called a value within a quality limit, but that quality check warned or failed"
    return None


def _any_above(section):
    ch = section["change"]
    return bool(ch) and any(ch[k]["above_floor"] for k in ("outward", "inward"))


def _verdicts(section):
    ch = section["change"]
    if not ch or ch["noise_floor_mm"] is None:
        return {}
    return verdicts_of(((ch[k]["mm"], ch[k]["above_floor"]) for k in ("outward", "inward")), change_decimals(ch))


def _has(text, words):
    return any(re.search(r"\b" + re.escape(w), text) for w in words)


def refused(question):
    """True for a question about health, causes or advice (config.REPORT ask_refuse_words, as word beginnings).
    "normal" alone is ambiguous: refused, unless the question is about the measurement (MEASUREMENT_WORDS)."""
    q = question.lower()
    words = [w for w in config.REPORT["ask_refuse_words"] if w != "normal"]
    return _has(q, words) or (_has(q, ("normal",)) and not _has(q, MEASUREMENT_WORDS))


def keyword_answer(question, lines):
    """Layer 1: the fact lines that answer the question's topics, as sentences; None if none match."""
    q = question.lower()
    starts = [s for words, ss in TOPICS if _has(q, words) for s in ss]
    if not starts and _has(q, ("chang",)):           # "change" alone, nothing more specific: the largest changes
        starts = ["largest"]
    picked = [line for line in lines if line.lower().startswith(tuple(starts))] if starts else []
    # an unchanged region only when the question names it ("Did the nose change?"), not in every answer
    picked += [line for line in lines if line.startswith("no change above") and line.rsplit("the ", 1)[-1] in q]
    if not picked:
        return None
    return " ".join(line[0].upper() + line[1:] + ("" if line.endswith(".") else ".") for line in picked)


def answer(section, question, use_llm=False, generate=None):
    """{text, source, note} for one question about one comparison. `generate(model, prompt)` can be replaced in
    tests; by default it is the local Ollama server."""
    question = question.strip()
    if not question:
        return {"text": HELP, "source": "fixed text", "note": None}
    if refused(question):
        return {"text": REFUSAL, "source": "fixed text (questions about health or causes are not answered)", "note": None}
    lines = ask_facts(section)
    found = keyword_answer(question, lines)
    fallback = ({"text": found, "source": "the report's own sentences", "note": None} if found else
                {"text": HELP, "source": "fixed text (no part of the report matched the question)", "note": None})
    if not use_llm:
        return fallback
    prompt = ("Answer one question about a comparison of two 3D face scans, using only these facts.\nFacts:\n"
              + "\n".join(f"- {line}" for line in lines)
              + f"\nQuestion: {question}\nRules: at most {config.REPORT['ask_max_sentences']} sentences. Use only "
                "the numbers in the facts, exactly as written. If the facts do not answer the question, say that the "
                "report does not say. Never say that a change is real or true: say only whether it is above or within "
                "the noise floor. Describe only: never give a diagnosis, a cause or advice. Plain text.")
    generate = generate or _ollama_generate
    notes = []
    for model in (config.REPORT["llm_model"], config.REPORT["llm_fallback_model"]):     # local models only
        try:
            text = generate(model, prompt)
        except Exception as e:      # no server, no model, timeout: the next model, then layer 1
            notes.append(f"The local language model ({model}) was not available ({type(e).__name__}).")
            continue
        # a check's measured value (1.19 mm, 0.51%) may be used, its limits ("warn above 1 mm") may not
        checks = check_lines(section)
        measured = [line for line in lines if line not in checks] + [LIMIT_TEXT.sub("", line) for line in checks]
        ok, why = validate_text(text, measured, _verdicts(section), config.REPORT["ask_max_sentences"])
        if ok and claim_problem(text, _any_above(section)):
            ok, why = False, claim_problem(text, _any_above(section))
        elif ok and within_limit_problem(text, section["quality"]["checks"]):
            ok, why = False, within_limit_problem(text, section["quality"]["checks"])
        if ok:
            return {"text": text.strip(), "source": f"local LLM ({model}), numbers checked", "note": None}
        notes.append(f"The local language model's answer was discarded because {why}.")
        break
    return {**fallback, "note": " ".join(notes)}


def main():
    ap = argparse.ArgumentParser(description="Answer a question about one comparison from its computed numbers.")
    ap.add_argument("summary", help="results/<first scan>/summary.json of the comparison")
    ap.add_argument("question")
    ap.add_argument("--llm", action="store_true", help="let the LOCAL language model answer (never an online one)")
    args = ap.parse_args()
    path = Path(args.summary)
    section = json.loads(path.read_text()).get("report") if path.exists() else None
    if not section:
        raise SystemExit(f"no comparison in {path}: run one first")
    print("ANSWER " + json.dumps(answer(section, args.question, args.llm)))


if __name__ == "__main__":
    main()
