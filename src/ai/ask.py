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
from src.ai.report import _ollama_generate, claim_problem, facts, numbers_in, validate_text, verdicts_of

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
# ... but "why did it fail?" is answered by naming the limit: "residual 5.64 mm, outside the limits of 2.5 mm" was
# discarded twice (12-04 run). A limit may be used when it stands right next to the word limit/threshold ("the limits
# of 2.5 mm", "the 2.5 mm fail limit"); "The largest change is 2.5 mm" still is not.
NAMED_LIMIT = re.compile(r"\b(?:limits?|thresholds?)\s+(?:of\s+|at\s+)?(\d+(?:\.\d+)?)"
                         r"|(\d+(?:\.\d+)?)\s*(?:mm|%)?\s+(?:(?:warn|fail)\w*\s+)?(?:limits?|thresholds?)\b", re.I)
# "normal" is refused only when the question is not about the measurement itself ("Is the noise floor normal?")
MEASUREMENT_WORDS = ("noise", "floor", "volume", "quality", "align", "residual", "scanner")
HELP = ("I can answer from this report about where and how much the surface changed, the noise floor, the volume "
        "per region and the scan quality.")

IDENTITY_WORDS = ("same person", "same face", "identity")
# question words (matched as word beginnings: "swell" matches "swelling") -> the start of the fact lines that answer
TOPICS = (
    (("where", "most", "large", "big", "outward", "inward", "swell", "dent", "grew", "moved", "cheek",
      "chin", "nose"), ("largest",)),
    (("noise", "floor", "real", "reliab", "trust", "sure", "signific", "above", "within", "certain", "range",
      "repeat"), ("largest", "noise floor", "how sure")),
    (("volume", "ml", "much", "region", "area"), ("volume", "no region")),
    # "quality checks" (the passed ones): without it "Is the scan quality good?" saw no check at all (12-07 run)
    (("quality", "scan", "good", "bad", "warn", "fail", "pass", "smooth", "hole"),
     ("scan quality", "quality checks", "both scans", "first scan", "second scan")),
    # its own topic: among every quality line "Is it the same person?" got "The report does not say" (12-04, 12-07 runs)
    (IDENTITY_WORDS, ("both scans identity",)),
    (("align", "line", "lined", "residual", "pose", "fitness"), ("alignment", "the two scans could not", "both scans")),
    (("simulat", "fake", "real person"), ("the second scan is simulated",)),
    # questions about the method itself: answered from METHOD below
    # "colours"/"colour map", not "colour": "What colour is the sky?" must still get the help text
    (("work", "method", "colours", "colors", "colour map", "color map", "red", "blue", "mean", "noise floor", "line up",
      "lined up", "average"),
     ("how the comparison", "the colour map", "the size of a change", "the noise floor is", "the how-sure range")),
)
# What the program does, in plain words: a question like "What do the colours mean?" or "How does this work?" had no
# fact to answer from, so the model said "The report does not say" (first real run). True for every comparison; the
# only number (the averaging patch) comes from config, so the number check accepts it.
METHOD = (
    "how the comparison works: the second scan is lined up with the first on parts that rarely change (the forehead and "
    "the ears), then for every point the distance to the first scan's surface is measured, outward or inward",
    "the colour map: red means the surface moved outward, blue means it moved inward, pale means no change",
    f"the size of a change is the average over the {config.SYNTHETIC['smoothing_neighbours']} nearest points, so a small "
    "sharp change reads a little lower than it is",
    "the noise floor is the largest change the method reported when nothing had changed, measured on simulated copies "
    "of the first scan; a change smaller than the noise floor cannot be told apart from noise",
    "the how-sure range is where a repeat scan would likely read, found by running the comparison again with fresh "
    "simulated noise and a slightly different line-up",
    "this program is a student visualization prototype, not a medical device: it describes how a surface changed in "
    "shape and cannot say why it changed",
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
    if ch:
        # every region's own peaks: "How big is it at the chin?" had only the head's largest changes to go by
        d = change_decimals(ch)
        lines += [f"region {r['region']}: largest outward change {r['peak_outward_mm']:.{d}f} mm, largest inward change "
                  f"{r['peak_inward_mm']:.{d}f} mm" for r in ch.get("regions") or []]
    if confidence_line(ch):                      # only for a comparison run with --confidence
        lines.append(confidence_line(ch))
    elif ch:
        # without it "How sure is the result?" got "The result is within the how-sure range" from the METHOD line alone
        # (12-07 run): nothing said the range was never measured
        lines.append("how sure: the report does not say, because this comparison was run without the how-sure "
                     "re-runs (tick How sure and run it again to get a range)")
    lines += check_lines(section)
    passed = [f"{c['name']} ({c['scan']})" for c in section["quality"]["checks"] if c["verdict"] == "pass"]
    if passed:                                   # without numbers: their limits are not measurements of this scan
        lines.append("quality checks that passed: " + ", ".join(passed))
    if section.get("alignment"):
        lines.append(f"alignment residual on the stable regions: {section['alignment']['rmse_mm']:.2f} mm")
    if section.get("simulated"):
        lines.append("the second scan is simulated: it shows the method, not a real change")
    return lines + list(METHOD)


def check_lines(section):
    """The quality checks that did not pass, with their reasons, and the identity check always: as a bare
    "identity (both scans)" among the passed checks, "Is it the same person?" got "The report does not say" (12-07
    run). Their reasons also hold LIMIT values ("warn above 1 mm, fail above 2.5 mm"): the model reads them, but its
    answer may only use the measured values (answer())."""
    return [f"{c['scan']} {c['name']} check: {c['verdict']}, {OLD_ALIGNMENT.sub(_new_alignment, c['reason'])}"
            for c in section["quality"]["checks"] if c["verdict"] != "pass" or c["name"] == "identity"]


def _new_alignment(m):
    """An alignment reason written before 12-04 in today's words (src/core/alignment.py), each value next to its own
    limit: from "fitness 0.81 (limits 2.5 mm / 0.8)" the model said the fitness was past the 2.5 mm limit."""
    rmse, fit, max_rmse, min_fit = m.groups()
    bad = " and ".join(n for n, b in (("residual", float(rmse) > float(max_rmse)),
                                      ("fitness", float(fit) < float(min_fit))) if b)
    return (f"alignment failed on the {bad}: residual {rmse} mm (fail above {max_rmse} mm), fitness {fit} (fail below "
            f"{min_fit})")


def without_named_limits(text, limits):
    """`text` with each number in `limits` removed where it is named as a limit (NAMED_LIMIT), for the number check
    only: anywhere else a limit value still counts as not computed."""
    def drop(m):
        n = m[1] or m[2]
        return m[0].replace(n, "", 1) if float(n) in limits else m[0]
    return NAMED_LIMIT.sub(drop, text)


# A value with its own limit in a check's reason: "1.2 mm (warn above 1 mm", "0.81 (fail below 0.8" ...
OWN_LIMIT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:mm|%)?\s*\((?:warn|fail)\s+(above|below)\s+(\d+(?:\.\d+)?)", re.I)
# ... and the alignment reason before 12-04: "residual 5.64 mm, fitness 0.81 (limits 2.5 mm / 0.8)"
OLD_ALIGNMENT = re.compile(r"(?:alignment failed: )?residual (\d+(?:\.\d+)?) mm, fitness (\d+(?:\.\d+)?) \(limits (\d+(?:\.\d+)?) mm / "
                           r"(\d+(?:\.\d+)?)\)")
# words that put a value past a limit; "above"/"over" only for an upper limit, "below"/"under" only for a lower one
PAST_ANY = ("outside", "exceed", "beyond", "past", "broke", "breaks", "violat")
PAST_SIDE = {"above": ("above", "over"), "below": ("below", "under")}
# a sentence that contrasts ("residual 5.64 mm is too large, while fitness 0.81 was fine") is not judged
CONTRAST = re.compile(r"\b(while|but|whereas|although|though|fine|passed|met|within|only)\b", re.I)


def passed_values(checks):
    """{value: side of its limit that fails ("above"/"below")} for the values in the reasons of checks that did not
    pass that are themselves on the good side of their limit: the fitness 0.81 against its 0.8 when only the residual
    failed."""
    out = {}
    for c in checks:
        if c["verdict"] == "pass":
            continue
        pairs = [(float(v), side.lower(), float(lim)) for v, side, lim in OWN_LIMIT.findall(c["reason"])]
        m = OLD_ALIGNMENT.search(c["reason"])
        if m:
            pairs += [(float(m[1]), "above", float(m[3])), (float(m[2]), "below", float(m[4]))]
        out.update({v: side for v, side, lim in pairs if (v <= lim if side == "above" else v >= lim)})
    return out


def past_limit_problem(text, checks):
    """The reason to discard `text`, or None: a sentence puts a value past a limit ("residual 5.64 mm and fitness
    0.81, which is outside the limits of 2.5 mm", 12-04 run) while that value met its own limit."""
    good = passed_values(checks)
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        low = sentence.lower()
        if not good or CONTRAST.search(sentence) or not re.search(r"\b(limit|threshold)", low):
            continue
        for v in set(numbers_in(sentence)) & set(good):
            if any(re.search(r"\b" + w, low) for w in PAST_ANY + PAST_SIDE[good[v]]):     # not "overall", "understand"
                return f"it put {v:g} past a limit, but {v:g} met its own limit"
    return None


def within_limit_problem(text, checks):
    """The reason to discard `text`, or None: a sentence calls something within a limit (WITHIN_LIMIT) and is about
    a quality check that did not pass. A sentence is about the checks it names ("alignment", "hole" for "holes",
    "point density"); one that names none ("1.19 mm is within acceptable limits") counts as being about all of them,
    so it is discarded if any check did not pass. `checks` is section["quality"]["checks"]."""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        m = WITHIN_LIMIT.search(sentence)
        if not m:
            continue
        named = [c for c in checks if re.search(r"\b" + re.escape(c["name"].rstrip("s")), sentence, re.I)]
        bad = [c for c in (named or checks) if c["verdict"] != "pass"]
        if m[1].lower() in ("below", "under"):
            # below a LOWER limit is the failure, said truly: "similarity 0.40, below the threshold of 0.68" (12-04)
            bad = [c for c in bad if not (re.search(r"(warn|fail)\w*\s+below", c["reason"], re.I)
                                          and not re.search(r"(warn|fail)\w*\s+above", c["reason"], re.I))]
        if bad:
            return "it called a value within a quality limit, but that quality check warned or failed"
    return None


# "How sure is the result?" got "The result is within the noise floor" (12-02 run), with no number for the number
# check to judge, while both largest changes were above it. Only "the result/change(s)/swelling/dent" right after
# "the": "The nose change is within the noise floor" names a region and may be true.
# "The largest outward and inward changes are within the noise floor" passed (12-07 run): plain size/direction words
# may stand between, a region name may not.
RESULT_WITHIN = re.compile(r"\bthe\s+((largest|biggest|main|overall|measured|outward|inward|and|both)\s+){0,5}"
                           r"(result|results|change|changes|swelling|dent)\s+(is|are|was|were)\s+(still\s+)?"
                           r"(within|below|inside|under)\s+the\s+noise\s+floor", re.I)


def _all_above(section):
    ch = section["change"]
    return bool(ch) and all(ch[k]["above_floor"] for k in ("outward", "inward"))


def _any_above(section):
    ch = section["change"]
    return bool(ch) and any(ch[k]["above_floor"] for k in ("outward", "inward"))


def _verdicts(section):
    """Above or within the floor for every change size among the facts: the two largest changes, each region's peaks
    and the how-sure ranges. A real run said "the left cheek moved outward by 0.3 mm ... above the noise floor" (a
    region peak, within it) and "2.3-2.5 mm ... within the noise floor" (a range, above it); with only the two
    largest changes judged, both passed."""
    ch = section["change"]
    if not ch or ch["noise_floor_mm"] is None:
        return {}
    floor = ch["noise_floor_mm"]
    pairs = [(ch[k]["mm"], ch[k]["above_floor"]) for k in ("outward", "inward")]
    pairs += [(r[k], r[k] > floor) for r in ch.get("regions") or [] for k in ("peak_outward_mm", "peak_inward_mm")]
    c = ch.get("confidence") or {}
    pairs += [(x, x > floor) for k in ("outward_range_mm", "inward_range_mm") for x in c.get(k) or []]
    return verdicts_of(pairs, change_decimals(ch))


def _has(text, words):
    return any(re.search(r"\b" + re.escape(w), text) for w in words)


def refused(question):
    """True for a question about health, causes or advice (config.REPORT ask_refuse_words, as word beginnings).
    "normal" alone is ambiguous: refused, unless the question is about the measurement (MEASUREMENT_WORDS)."""
    q = question.lower()
    words = [w for w in config.REPORT["ask_refuse_words"] if w != "normal"]
    return _has(q, words) or (_has(q, ("normal",)) and not _has(q, MEASUREMENT_WORDS))


def relevant_lines(question, lines):
    """The fact lines about the question's topics (TOPICS), plus a region's own lines when the question names it;
    [] if nothing matches."""
    q = question.lower()
    starts = [s for words, ss in TOPICS if _has(q, words) for s in ss]
    if not starts and _has(q, ("chang",)):           # "change" alone, nothing more specific: the largest changes
        starts = ["largest"]
    picked = [line for line in lines if line.lower().startswith(tuple(starts))] if starts else []
    # a region only when the question names it ("Did the nose change?"), not in every answer
    named = [r for r in {line.rsplit("the ", 1)[-1] for line in lines if line.startswith("no change above")}
             | {line[len("region "):].split(":")[0] for line in lines if line.startswith("region ")} if r in q]
    picked += [line for line in lines if line not in picked and any(
        line.startswith((f"no change above the noise floor in the {r}", f"region {r}:")) for r in named)]
    return picked


def keyword_answer(question, lines):
    """Layer 1: the fact lines that answer the question's topics, as sentences; None if none match."""
    picked = relevant_lines(question, lines)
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
    # "Is it the same person?": the 3B model answered from the "simulated" line and ignored the identity check, and with
    # the identity line first it said "The scans are of the same person" for weak evidence (12-07 runs; first-first also
    # made "Did the nose change?" take the cheek's 2.4 mm). The check's own sentence says it right.
    if not use_llm or (found and _has(question.lower(), IDENTITY_WORDS)):
        return fallback
    # The 3B model gets lost in a long list: with every fact line (method, regions, checks) it said "The report does not
    # say" to 9 of 15 everyday questions (12-02 run). So it sees the core facts plus the lines about the question's
    # topics, and every line only when no topic matched. The number check still accepts every computed number.
    core = facts(section) + [line for line in lines if line.startswith("the second scan is simulated")]
    topical = [line for line in relevant_lines(question, lines) if line not in core]
    shown = core + topical if topical else lines
    prompt = ("You answer one question from a non-expert about a comparison of two 3D face scans, using only these "
              "facts.\nFacts:\n" + "\n".join(f"- {line}" for line in shown)
              + f"\nQuestion: {question}\nRules: start with the direct answer, in 1 to 3 full sentences of plain "
                "English in your own words; do not copy the fact lines. Use only the numbers in the facts, exactly as "
                "written, with their units. If the facts do not answer the question, say that the report does not "
                "say. Never say that a change is real or true: say whether it is above or within the noise floor. "
                "Describe only: never give a diagnosis, a cause or advice.")
    generate = generate or _ollama_generate
    # a check's measured value (1.19 mm, 0.51%) may be used, its limits ("warn above 1 mm") may not
    checks = check_lines(section)
    measured = [line for line in lines if line not in checks] + [LIMIT_TEXT.sub("", line) for line in checks]
    limits = {float(n) for line in checks for m in LIMIT_TEXT.finditer(line) if " for " not in m[0]
              for n in re.findall(r"\d+(?:\.\d+)?", m[0])}

    def problem(text):
        ok, why = validate_text(without_named_limits(text, limits), measured, _verdicts(section),
                                config.REPORT["ask_max_sentences"])
        if not ok:
            return why
        if _all_above(section) and RESULT_WITHIN.search(text):
            return "it called the result within the noise floor, but both largest changes are above it"
        checks_all = section["quality"]["checks"]
        return (claim_problem(text, _any_above(section)) or within_limit_problem(text, checks_all)
                or past_limit_problem(text, checks_all))

    notes = []
    for model in (config.REPORT["llm_model"], config.REPORT["llm_fallback_model"]):     # local models only
        try:
            text = generate(model, prompt)
            why = problem(text)
            if why:
                # one second try with the reason: a real run lost "2.4 mm above the noise floor" (read as a margin)
                # and "within the range 1.5-1.8 mm" (read as within the floor) to checks a rewording passes
                notes.append(f"The local language model's first answer was discarded because {why}.")
                text = generate(model, prompt + f"\nYour first answer was: {text.strip()}\nIt was rejected because "
                                f"{why}. Write a new answer that follows the rules.")
                why = problem(text)
        except Exception as e:      # no server, no model, timeout: the next model, then layer 1
            notes.append(f"The local language model ({model}) was not available ({type(e).__name__}).")
            continue
        if not why:
            return {"text": text.strip(), "source": f"local LLM ({model}), numbers checked",
                    "note": " ".join(notes) or None}
        notes.append(f"Its second answer was discarded too, because {why}.")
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
