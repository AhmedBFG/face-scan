"""Compare two scans and write the PDF report (milestone 5). Run from the repo root:

    face3d\\Scripts\\python.exe -m src.ai.report --no-llm                       # demo on head_mm.ply
    face3d\\Scripts\\python.exe -m src.ai.report data\\female_head_mm.ply --no-llm
    face3d\\Scripts\\python.exe -m src.ai.report data\\scan1_mm.ply data\\scan2_mm.ply

Add --subject NAME (and --date YYYY-MM-DD) to also store the comparison in that person's history
(src/ai/history.py). With ONE mesh the second scan is simulated (the same mesh with a known swelling and dent, noise and
motion), because real repeat scans do not exist yet; the report says so. With TWO meshes the second
is compared against the first. Output: reports/<first>_vs_<second>.pdf (git-ignored: it shows a face),
results/<first>/m5_heatmap.png and the "report" section of results/<first>/summary.json.

The report has two layers:
  Layer 1  everything is computed numbers put into fixed sentences (jinja2) and a PDF (reportlab).
           It needs nothing else and always works.
  Layer 2  a small LOCAL language model (Ollama, config.REPORT) may rewrite the one interpretation
           paragraph. Its text is used only if every number in it is one of the computed numbers, it
           contains no diagnosis word, and it does not call a change within the noise floor "above" it
           (or the reverse); otherwise the Layer 1 sentence stays. Nothing leaves this
           computer, and no mesh or image is ever given to the model: it sees a few lines of numbers.

Limits (also printed in every report): not a medical device; the noise floor comes from simulated
noise; distances to the nearest point under-state sideways movement; the program cannot tell a real
change from a different expression, hair or pose.
"""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import jinja2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import config
from src.ai import confidence, history, identity, noise_kind
from src.ai.numbers import change_decimals, confidence_line
from src.ai.quality import check_alignment, check_identity, check_noise_kind, check_scan, overall_verdict
from src.core.alignment import icp_align
from src.core.distance import distance_colors, signed_distance
from src.core.mesh_io import mesh_stats
from src.metrics.landmarks import LandmarkDetector, LandmarkError, landmark_metrics
from src.metrics.surface_stats import distance_stats, region_change, region_labels, vertex_areas
from src.synthetic.bumps import apply_changes
from src.synthetic.harness import Harness, random_motion
from src.synthetic.sites import cheek_points, face_regions
from src.viewer import plotting as P
from src.viewer.runs import load_target, out_dir_for, scale_of, update_summary

DEMO_BUMP_MM, DEMO_DENT_MM = +3.0, -2.0          # the simulated change of the demo (as in heatmap_figure)
CHANGE_THRESHOLD_MM = 1.0                        # "share of the surface that moved more than this"
VERDICT_COLOR = {"pass": "#1b9e77", "warn": "#e8710a", "fail": "#c0392b"}


# ----------------------------------------------------------------------------
# Comparing two scans
# ----------------------------------------------------------------------------
def demo_later_scan(ref, bump_mm=DEMO_BUMP_MM, dent_mm=DEMO_DENT_MM, seed=None):
    """A simulated second scan of `ref`: +3 mm swelling on the subject's right cheek, -2 mm dent on the
    left cheek, then the sensor noise and a random head motion of config.SYNTHETIC (fixed seed).
    Other sizes and seeds give the different 'visits' of the history demo."""
    v = np.asarray(ref.vertices)
    right, left, _ = cheek_points(v, config.UP_AXIS)
    radius = config.SYNTHETIC["bump_radius_mm"]
    later = apply_changes(ref, [(right, radius, bump_mm), (left, radius, dent_mm)])
    rng = np.random.default_rng(config.SYNTHETIC["random_seed"] if seed is None else seed)
    later.vertices = o3d.utility.Vector3dVector(
        np.asarray(later.vertices) + rng.normal(0.0, config.SYNTHETIC["sensor_noise_mm"], v.shape))
    later.transform(random_motion(rng, config.SYNTHETIC))
    later.compute_vertex_normals()
    return later


def _scan_facts(mesh, file, scale):
    st = mesh_stats(mesh)
    return {"file": file, "n_triangles": st["n_triangles"],
            "vertex_spacing_mm": round(st["approx_vertex_spacing_mm"], 2), "scale_applied": scale}


def _strongest(smoothed, sign, vertices, sites, floor):
    """The strongest outward (sign +1) or inward (-1) change of a smoothed field, with a place name."""
    i = int(np.argmax(sign * smoothed))
    size = float(max(sign * smoothed[i], 0.0))
    point = vertices[i]
    name, dist = min(((n, float(np.linalg.norm(point - p))) for n, p in sites.items()), key=lambda x: x[1])
    name = name.split(" (")[0].replace("top of head", "top of the head")
    if dist <= config.REPORT["site_reach_mm"]:
        where = f"near the {name}"
    else:
        where = f"on the head, {dist:.0f} mm from the nearest named site (the {name})"
    return {"mm": round(size, 2), "where": where, "point": [round(float(x), 1) for x in point],
            "above_floor": bool(floor is not None and size > floor)}


def measure_change(ref, aligned, floor, heatmap_png):
    """Signed distance of the aligned second scan to the first, and its strongest changes.

    The strongest change is read from the field AVERAGED over each vertex's nearest neighbours and only
    on the head, exactly as the validation harness measures it (Harness.smooth / .head): the noise floor
    was measured that way, so only numbers measured the same way may be compared with it."""
    res = signed_distance(aligned, ref)
    h = Harness(aligned)
    smoothed = np.where(h.head, h.smooth(res.signed_mm), 0.0)
    sites, site_notes = face_regions(np.asarray(ref.vertices), config.UP_AXIS)
    v = np.asarray(aligned.vertices)
    # regions: the head split around the named sites (within the same reach that "near the ..." uses),
    # with area, peaks and volume of the change; measured on the same smoothed field as the noise floor
    labels = region_labels(v, sites, config.REPORT["site_reach_mm"])
    areas = vertex_areas(v, np.asarray(aligned.triangles))
    change = {
        "outward": _strongest(smoothed, +1.0, v, sites, floor),
        "inward": _strongest(smoothed, -1.0, v, sites, floor),
        "noise_floor_mm": floor,
        "stats": {k: round(x, 4) for k, x in distance_stats(res.signed_mm, CHANGE_THRESHOLD_MM).items()},
        "regions": region_change(smoothed[h.head], areas[h.head], labels[h.head], floor),
        "noise": noise_kind.detect(h, res.signed_mm),          # smooth or independent (quality check "noise kind")
        "heatmap_png": None,
    }
    if heatmap_png is not None:
        save_heatmap(aligned, res.signed_mm, change, heatmap_png)
        change["heatmap_png"] = str(heatmap_png)
    # off the head the field is not measured (0 above only so it is never the strongest): NaN for the time-lapse
    return change, site_notes, field_on_first(ref, aligned, np.where(h.head, smoothed, np.nan))


def field_on_first(ref, aligned, smoothed):
    """The smoothed change field moved onto the FIRST scan's points: each takes the value of the nearest point
    of the aligned second scan (NaN beyond config.HISTORY field_max_gap_mm: nothing there to compare). Each
    second scan has its own points, but every visit of a person has the same first scan, so on its points the
    visits can be shown one after another on one surface (the time-lapse). Returns {points, values}; NaN where
    `smoothed` is NaN (off the head) or nothing is near."""
    p = np.asarray(ref.vertices, dtype=np.float32)
    gap, nearest = cKDTree(np.asarray(aligned.vertices)).query(p)
    values = np.where(gap <= config.HISTORY["field_max_gap_mm"], smoothed[nearest], np.nan)
    return {"points": p, "values": values.astype(np.float32)}


def _landmark_table(ref, aligned, jitter, usable):
    """Landmark distances of both scans side by side, and the identity check that uses the same two
    front renders: ({rows, note}, face). `face` is {"similarity": x}, {"note": why it was not run} or
    None when no face was found. Any problem (no model file, no face found) becomes a note instead of
    an error: the report must still be written."""
    try:
        detector = LandmarkDetector()
    except LandmarkError as e:
        return {"rows": [], "note": f"Landmark distances were not measured: {e}"}, None
    try:
        first, second = detector.detect(ref), detector.detect(aligned)
    except LandmarkError as e:
        return {"rows": [], "note": f"Landmark distances were not measured: {e}"}, None
    finally:
        detector.close()
    a, b = landmark_metrics(first.points), landmark_metrics(second.points)
    try:
        face = {"similarity": identity.similarity(first, second)}
    except identity.IdentityError as e:
        face = {"note": f"The identity check was not run: {e}"}
    rows = []
    for name in a:
        # the measured jitter is how far ONE scan strays from the true value; a difference between two
        # scans can be off by both strays at once, so it is judged against twice the jitter
        diff, j = b[name] - a[name], (jitter or {}).get(name)
        j = None if j is None else 2.0 * j
        if j is None:
            note = "jitter not measured"
        elif not (usable or {}).get(name, True):
            note = "not usable on this mesh (jitter too large)"
        else:
            note = "above jitter" if abs(diff) > j else "within jitter"
        rows.append({"name": name.replace("_", " "), "reference_mm": round(a[name], 1), "later_mm": round(b[name], 1),
                     "difference_mm": round(diff, 1), "jitter_mm": j, "note": note})
    return {"rows": rows, "note": None if jitter else "Run src.viewer.landmark_figure on the first scan to "
                                                      "measure how much each distance jitters."}, face


def compare_scans(ref, later, ref_file="first scan", later_file="second scan", scale=1.0, simulated=False,
                  heatmap_png=None, noise_floor_mm=None, landmark_jitter=None, landmark_usable=None, session=None,
                  floor_noise=None, with_confidence=False):
    """Quality-check both scans, align the second onto the first and measure the change.

    Returns the `analysis` dict everything else in this module works from:
      reference / later   {file, n_triangles, vertex_spacing_mm, scale_applied}
      quality             {verdict, checks}            (src/ai/quality.py)
      alignment           {rmse_mm, fitness} or None when the alignment failed
      change              {outward, inward, noise_floor_mm, stats, heatmap_png} or None
      landmarks           {rows, note} or None
      simulated, notes
      session             the hidden truth of a simulated scan session (src/synthetic/scan_session.py) or None
      floor_noise         {mm, kind} of the noise the noise floor was MEASURED with (the validation's settings)
    with_confidence: also re-run the comparison (src/ai/confidence.py, a few seconds more) and put the ranges and the
    how-sure map in change["confidence"] (the map next to the heatmap, m5_confidence.png).
    noise_floor_mm / landmark_jitter / landmark_usable come from the validation runs of the FIRST scan
    (results/<mesh>/summary.json); without them the report says that a change cannot be judged.
    A failed alignment is not an error here: it gives a "fail" verdict and a report without a heatmap."""
    checks = check_scan(ref, "first scan") + check_scan(later, "second scan")
    analysis = {"reference": _scan_facts(ref, ref_file, scale), "later": _scan_facts(later, later_file, scale),
                "simulated": simulated, "session": session, "floor_noise": floor_noise, "alignment": None,
                "change": None, "landmarks": None, "notes": [], "field": None}
    try:
        align = icp_align(later, ref)
    except ValueError as e:                      # icp_align's alarm: the scans do not line up
        checks.append(check_alignment(error=e))
        # two different people are the likeliest reason (the UI test of two HUTUBS heads: residual 4.9 mm).
        # The identity model looks at each scan alone, so it can still say so without an alignment.
        _, face = _landmark_table(ref, later, None, None)
        if face and "similarity" in face:
            checks.append(check_identity(face["similarity"]))
    else:
        checks.append(check_alignment(rmse_mm=align.rmse_mm))
        aligned = o3d.geometry.TriangleMesh(later)
        aligned.transform(align.transform)
        aligned.compute_vertex_normals()
        analysis["alignment"] = {"rmse_mm": round(align.rmse_mm, 3), "fitness": round(align.fitness, 3)}
        analysis["change"], analysis["notes"], analysis["field"] = measure_change(ref, aligned, noise_floor_mm,
                                                                                  heatmap_png)
        # the kind of noise the floor was simulated with (as limits() reads it); None: there is no floor
        floor_kind = None if noise_floor_mm is None else (floor_noise or {}).get(
            "kind", config.SYNTHETIC.get("noise_kind", "independent"))
        checks.append(check_noise_kind(analysis["change"]["noise"], floor_kind))
        if with_confidence:
            png = None if heatmap_png is None else Path(heatmap_png).with_name("m5_confidence.png")
            analysis["change"]["confidence"] = confidence.confidence(ref, aligned, noise_floor_mm, floor_noise, png)
        analysis["landmarks"], face = _landmark_table(ref, aligned, landmark_jitter, landmark_usable)
        if face and "similarity" in face:
            checks.append(check_identity(face["similarity"]))
        elif face:
            analysis["notes"] = [*analysis["notes"], face["note"]]
    analysis["quality"] = {"verdict": overall_verdict(checks), "checks": checks}
    return analysis


def save_heatmap(aligned, signed_mm, change, png):
    """Three views of the second scan coloured by how far each point moved; the two strongest changes
    are pointed out in the front view."""
    p = np.asarray(aligned.vertices)
    sat = config.HEATMAP["saturation_mm"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.8))
    fig.subplots_adjust(left=0.01, right=0.9, top=0.9, bottom=0.03, wspace=0.03)
    titles = ("Seen from the subject's right side", "Seen from the front", "Seen from the subject's left side")
    for ax, view, title in zip(axes, ("right", "front", "left"), titles):
        P.draw_points(ax, p, view, colors=distance_colors(signed_mm), s=1.6)
        P.frame_view(ax, p, view, headroom=0.3)
        P.panel_title(ax, "", title)
    marks = [(change["outward"], "+", "#b2182b", "outward"), (change["inward"], "-", "#2166ac", "inward")]
    marks.sort(key=lambda m: m[0]["point"][0])                 # the one further left in the picture first
    for (c, sign, col, word), (x, ha) in zip(marks, ((0.01, "left"), (0.99, "right"))):
        P.callout(axes[1], f"largest {word}:\n{sign}{c['mm']:.1f} mm", c["point"][:2], (x, 0.99), color=col, ha=ha)
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(-sat, sat), cmap=config.HEATMAP["colormap"])
    cb = fig.colorbar(sm, cax=fig.add_axes([0.92, 0.15, 0.015, 0.65]))
    cb.set_label("how far the surface moved (mm): red = outward, blue = inward", fontsize=9)
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# The interpretation paragraph: template (layer 1) or validated local LLM (layer 2)
# ----------------------------------------------------------------------------
TEMPLATE = jinja2.Template("""
{% if change %}
  {% for label, c in [("outward", change.outward), ("inward", change.inward)] %}
    The largest {{ label }} change is {{ fmt|format(c.mm) }} mm {{ c.where }}
    {%- if change.noise_floor_mm is none -%}
      ; no noise floor was measured for this mesh, so it cannot be said whether this is a real change.
    {%- elif c.above_floor -%}
      , above the noise floor of {{ fmt|format(change.noise_floor_mm) }} mm.
    {%- else -%}
      , within the noise floor of {{ fmt|format(change.noise_floor_mm) }} mm, so it cannot be told from measurement noise.
    {%- endif %}
  {% endfor %}
{% else %}
  The two scans could not be compared because they could not be lined up.
{% endif %}
The scan quality check gave: {{ quality.verdict }}.
""")


def facts(analysis):
    """The few lines of numbers the language model is given, and the only numbers its text may contain."""
    lines = [f"scan quality verdict: {analysis['quality']['verdict']}"]
    change = analysis["change"]
    if change is None:
        return lines + ["the two scans could not be lined up, so no change was measured"]
    floor, d = change["noise_floor_mm"], change_decimals(change)
    for label in ("outward", "inward"):
        c = change[label]
        judged = "noise floor unknown" if floor is None else ("above" if c["above_floor"] else "within") + " the noise floor"
        lines.append(f"largest {label} change: {c['mm']:.{d}f} mm, {c['where']} ({judged})")
    lines.append("noise floor: not measured" if floor is None else f"noise floor: {floor:.{d}f} mm")
    return lines


def numbers_in(text):
    """Every number written in `text`, as floats, in order. The 3 in "3D" (or 2D) is a word, not a
    measurement; without this exception a model that writes "3D scans" is rejected for an invented number."""
    return [float(n) for n in re.findall(r"\d+(?:\.\d+)?(?!\d|[dD]\b)", text)]


ABOVE_WORDS, WITHIN_WORDS = ("above", "exceed"), ("within", "below", "inside", "under")
VALUE_CLAIM = re.compile(r"(\d+(?:\.\d+)?)\s*mm\b(?:\s+[\w-]+){0,3}?\s+(?:is|are|was|were|lies|stays|remains)\s+"
                         r"(?:still\s+|clearly\s+|well\s+)?(within|below|inside|under|above|over)\s+(?:the\s+)?noise\s+floor",
                         re.I)


def verdicts_of(pairs, decimals=1):
    """{value in mm: "above" | "within"} from (mm, above_floor) pairs, for false_claim; values are keyed as
    printed (`decimals`). above_floor None (no noise floor) is skipped, and so is a value that occurs with
    both verdicts: in a text it could not be told which one is meant."""
    out, clash = {}, set()
    for mm, above in pairs:
        if above is None:
            continue
        key, verdict = float(f"{mm:.{decimals}f}"), "above" if above else "within"
        if out.setdefault(key, verdict) != verdict:
            clash.add(key)
    return {k: v for k, v in out.items() if k not in clash}


def false_claim(text, verdicts):
    """The first wrong noise-floor claim in `text` as a reason, or None.

    The number check alone let this through in a real run: "0.4 mm ... all above the noise floor of
    0.6 mm", with 0.4 within the floor. So: a sentence that uses only "above" words must not contain a
    value that is within the floor, and the reverse. Deliberately blunt. It errs towards discarding
    ("not above" is read as "above"), which only costs a fall-back to the fixed sentence. It CANNOT
    judge a sentence that uses both kinds of word, or a wrong place, order or anything else."""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        # an explicit "<value> mm ... is within/above the noise floor", even in a sentence that uses both kinds of
        # word: "The 1.7 mm value is within the noise floor, so it cannot be trusted as a change above noise" passed
        # the rule below in a real Ask run (1.7 mm was above the floor)
        for m in VALUE_CLAIM.finditer(sentence):
            n, said = float(m[1]), "above" if m[2].lower() in ABOVE_WORDS + ("over",) else "within"
            if verdicts.get(n, said) != said:
                return f"it described the {n:g} mm change as {said} the noise floor, but it is {verdicts[n]} it"
        low = sentence.lower()
        said = {name for name, words in (("above", ABOVE_WORDS), ("within", WITHIN_WORDS))
                if any(w in low for w in words)}
        if len(said) != 1:
            continue
        for n in numbers_in(sentence):
            if verdicts.get(n, *said) not in said:
                return f"it described the {n:g} mm change as {said.pop()} the noise floor, but it is {verdicts[n]} it"
    return None


# False claims with correct numbers, each found in a real run of "ask the report" (src/ai/ask.py, README):
# "the change on the cheek is real", "above the noise floor by 2.5 mm" (2.5 mm was the change itself), and "no change
# is above this value" when one was. Above the floor is not "real": an expression or pose looks the same. Only the
# affirmative "is real" is caught, so "not a real change" stays allowed.
# "considered": "it is considered a real change" passed an Ask run on 12-02
REAL_CLAIM = re.compile(r"\b(is|are|was|were|looks|seems)\s+(considered\s+)?(really\s+|truly\s+|a\s+)?(real|true|genuine)\b",
                        re.I)
FLOOR_MARGIN = re.compile(r"floor by\s+\d|\d+(\.\d+)?\s*mm\s+(above|over|below|under)\s+the\s+(noise\s+)?floor", re.I)
NO_CHANGE_ABOVE = re.compile(r"\b(no|none of the)\s+(\w+\s+)?changes?\b[^.]*\b(above|exceed)", re.I)


def claim_problem(text, any_above):
    """Why `text` makes one of the false claims above, or None. `any_above`: at least one change is above the noise
    floor (then "no change ... above" is false)."""
    if REAL_CLAIM.search(text):
        return "it called a change real, and the report can only say whether it is above the noise floor"
    if FLOOR_MARGIN.search(text):
        return "it gave a distance above the noise floor, which the report never computes"
    if any_above and NO_CHANGE_ABOVE.search(text):
        return "it said no change is above the noise floor, but at least one is"
    return None


def validate_text(text, fact_lines, verdicts=None, max_sentences=None):
    """(ok, reason). Text from the language model is acceptable only if it is not empty, has at most
    `max_sentences` (default config max_paragraph_sentences) sentences, contains no diagnosis word, and every
    number in it is one of the numbers in the facts. An invented or mis-copied number is the one mistake a report
    must never make, so a single unknown number discards the whole text. With `verdicts` (verdicts_of) a wrong
    above/within-the-noise-floor claim discards it too (false_claim)."""
    limit = config.REPORT["max_paragraph_sentences"] if max_sentences is None else max_sentences
    text = text.strip()
    if not text:
        return False, "it was empty"
    n = len(re.findall(r"[.!?](?:\s|$)", text))
    if n > limit:
        return False, f"it had {n} sentences, more than the {limit} allowed"
    for word in config.REPORT["banned_words"]:
        if word in text.lower():
            return False, f"it used the word '{word}', and the report must not diagnose or explain causes"
    if config.REPORT["require_numbers_match"]:
        allowed = numbers_in(" ".join(fact_lines))
        unknown = [n for n in numbers_in(text) if not any(abs(n - a) < 1e-9 for a in allowed)]
        if unknown:
            return False, f"it contained numbers that were not computed: {', '.join(f'{n:g}' for n in unknown)}"
    wrong = false_claim(text, verdicts or {})
    if wrong:
        return False, wrong
    return True, ""


def _ollama_generate(model, prompt):
    """One answer from the local Ollama server. keep_alive=0 unloads the model right after, so the 4 GB
    of video memory are free again for the viewer."""
    import ollama                                   # only needed for layer 2
    client = ollama.Client(host=config.REPORT["ollama_host"], timeout=config.REPORT["llm_timeout_s"])
    return client.generate(model=model, prompt=prompt, options={"temperature": 0}, keep_alive=0)["response"]


def _gemini_generate(model, prompt):
    """One answer from the Gemini API (free tier). Plain urllib so no new package is needed. The key
    comes from an environment variable; a missing key raises, which makes the caller fall back."""
    import json, os, urllib.request
    key = os.environ.get(config.REPORT["gemini_key_env"])
    if not key:
        raise RuntimeError(f"{config.REPORT['gemini_key_env']} is not set")
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps({"contents": [{"parts": [{"text": prompt}]}],
                         "generationConfig": {"temperature": 0}}).encode(),
        headers={"x-goog-api-key": key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=config.REPORT["llm_timeout_s"]) as r:
        return json.load(r)["candidates"][0]["content"]["parts"][0]["text"]


def _generate(model, prompt):
    """Route a model name to its provider: the configured Gemini model goes to the API, the rest to Ollama."""
    if model == config.REPORT["gemini_model"]:
        return _gemini_generate(model, prompt)
    return _ollama_generate(model, prompt)


def interpretation(analysis, use_llm=None, generate=None):
    """{text, source, note}: the interpretation paragraph, where it came from, and (if the language
    model was not used) why. `generate(model, prompt) -> text` can be replaced in tests."""
    template = " ".join(TEMPLATE.render(**analysis, fmt=f"%.{change_decimals(analysis['change'])}f").split())
    change = analysis["change"]
    known = change is not None and change["noise_floor_mm"] is not None
    verdicts = (verdicts_of(((change[k]["mm"], change[k]["above_floor"]) for k in ("outward", "inward")),
                            change_decimals(change)) if known else {})
    return llm_paragraph(template, facts(analysis), "compares two 3D face scans", use_llm, generate, verdicts)


def llm_paragraph(template, fact_lines, about, use_llm=None, generate=None, verdicts=None):
    """{text, source, note}: the local language model's paragraph about `fact_lines` if it passes
    validate_text, else the fixed sentence `template` and why. `about` finishes the sentence "a report
    that ...". Shared by the interpretation above and the trend paragraph of src/ai/history.py, so
    both go through the same number check."""
    use_llm = config.REPORT["use_local_llm"] if use_llm is None else use_llm
    if not use_llm:
        return {"text": template, "source": "template", "note": "The local language model was switched off."}
    prompt = (f"You write one short paragraph for a report that {about}.\nFacts:\n"
              + "\n".join(f"- {line}" for line in fact_lines)
              + f"\nRules: at most {config.REPORT['max_paragraph_sentences']} sentences. Use only the numbers in the "
                "facts, exactly as written. Describe only: never give a diagnosis, a cause or advice. Plain text.")
    generate = generate or _generate
    notes = []                      # one line per model that failed, so no provider's failure is hidden
    models = (config.REPORT["llm_model"], config.REPORT["llm_fallback_model"])
    if config.REPORT["llm_provider"] == "gemini":
        models = (config.REPORT["gemini_model"],) + models
    for model in models:
        remote = model == config.REPORT["gemini_model"]
        label = "Gemini API" if remote else "local language model"
        try:
            text = generate(model, prompt)
        except Exception as e:      # layer 1 must always work: no key, no server, no model, timeout -> next/template
            notes.append(f"The {label} ({model}) was not available ({type(e).__name__}: {e}).")
            continue
        ok, why = validate_text(text, fact_lines, verdicts)
        if ok:                      # the claim checks found in Ask's real runs guard the PDF paragraph too
            wrong = claim_problem(text, "above" in (verdicts or {}).values())
            ok, why = wrong is None, wrong
        if ok:
            return {"text": text.strip(), "source": f"{'Gemini API' if remote else 'local LLM'} ({model}), numbers checked",
                    "note": None}
        notes.append(f"The {label}'s text was discarded because {why}.")
        break
    return {"text": template, "source": "template", "note": " ".join(notes) + " The template sentence was used."}


# ----------------------------------------------------------------------------
# The PDF
# ----------------------------------------------------------------------------
def limits(analysis):
    """The limits section: what this report can not tell you."""
    out = []
    session = analysis.get("session")
    if session:
        hole = (f", and a round hole of {session['hole_radius_mm']:g} mm radius at the chin" if session["hole_radius_mm"] else "")
        out.append(f"BOTH scans are SIMULATED (a scan session of a '{session['preset']}' made from one head): each has its "
                   f"own random points, {session['noise_mm']:g} mm of {session['noise_kind']} noise and a random head pose{hole}. "
                   f"The second scan carries a hidden change of {session['bump_mm']:+g} mm on the subject's right cheek "
                   f"and {session['dent_mm']:+g} mm on the left cheek, so the measured values above can be checked against "
                   "it. This report demonstrates the method; it shows no real person and no real scanner.")
    elif analysis.get("foreign_session"):
        f = analysis["foreign_session"]
        out.append(f"The second scan is SIMULATED (a '{f['preset']}' scan with {f['noise_mm']:g} mm of {f['noise_kind']} "
                   "noise), but it was not made in the same session as the first scan. The change hidden in its own "
                   "session is not a change against THIS first scan, so no known truth can be given here. This report "
                   "demonstrates the method; it shows no real person and no real scanner.")
    elif analysis["simulated"]:
        out.append(f"The second scan is SIMULATED: it is the first scan with a {DEMO_BUMP_MM:+g} mm swelling on the "
                   f"subject's right cheek and a {DEMO_DENT_MM:+g} mm dent on the left cheek added on purpose, plus "
                   "simulated noise and head motion. This report demonstrates the method; it shows no real change.")
    scale = analysis["reference"]["scale_applied"]
    if scale != 1.0:
        out.append(f"All millimetre values rely on an estimated size of this model (scale x{scale:g}), not on a "
                   "measured one.")
    # the noise the floor was really measured with (the validation's own settings), not the session's or the default
    measured = analysis.get("floor_noise") or {}
    noise_mm = measured.get("mm", config.SYNTHETIC["sensor_noise_mm"])
    smooth = measured.get("kind", config.SYNTHETIC.get("noise_kind", "independent")) == "smooth"
    out += [
        f"The noise floor was measured with simulated {'smooth' if smooth else 'independent'} noise ({noise_mm:g} "
        "mm per point) on copies of the same model, with the first scan treated as clean. Two real scans differ more "
        "than that, so a real change should be clearly above it. "
        + ("The quality check does not notice smooth noise (neighbouring points move together; noise sweep in "
           "docs/DETAILS.md)."
           if smooth else
           "If a real scanner's noise is smooth (neighbouring points move together) the floor is two to three times "
           "higher than this, and the quality check does not notice that kind of noise (noise sweep in docs/DETAILS.md)."),
        "Each point is compared with the NEAREST point of the first scan. Movement along the surface (sideways) is "
        "under-stated; only movement in or out is measured well.",
        f"The size of a change is an average over the {config.SYNTHETIC['smoothing_neighbours']} nearest points (a "
        "patch about 15 mm across), so that it can be compared with the noise floor. That reads small, sharp "
        "changes too low: a 3 mm swelling 40 mm wide reads about 2.5 mm.",
        "Volumes count only the part of a change above the noise floor, so that noise adds no volume (none was "
        "found with no change). They read low: on two test heads 70-100% of a 3-5 mm swelling's volume, and only a "
        "quarter to two thirds of a 1 mm one (src.viewer.volume_figure). Regions are cut by straight-line distance, not by "
        "anatomy.",
        "The program cannot tell why a surface moved: a different expression, hair, weight, head pose or a scanning "
        "error all look like change.",
        "Landmark distances are a model's guess of where eyes, nose and mouth are. In tests they followed only about "
        "a fifth of a real change, so they describe shape; the heatmap is the tool for change.",
        "The quality thresholds are starting values tuned on two computer models, not on real scans.",
    ]
    return out


# What the report says about the data it is made from (face measurements are biometric data).
PRIVACY = (
    "This report, the numbers behind it and any history are kept only on this computer (reports/, results/ and "
    "data/history/: the history database and the change maps of the time-lapse). Nothing is uploaded.",
    "If a language model wrote the interpretation, only the short list of computed numbers was sent to it, never a "
    "scan, a picture or a name.",
    "A person is only added to a history once their consent is recorded. Their history can be exported as a CSV "
    "file or deleted completely (History tab, or src.ai.history NAME --export FILE / --delete).",
    "Face measurements are biometric data: share this report only with the person it is about.",
)


# The look of the presentation and the app (navy, violet, lavender), kept light enough to print: the page is white,
# only the header band is dark.
NAVY, VIOLET, LAVENDER, STRIPE, GREY = "#0c1f66", "#7c5cfa", "#c4b5fd", "#f4f2ff", "#6b7280"


def _table(rows, widths, header=True):
    style = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d6d3f0")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("FONTSIZE", (0, 0), (-1, -1), 8.5),
             ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, colors.HexColor(STRIPE)])]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t = Table(rows, colWidths=[w * mm for w in widths], repeatRows=1 if header else 0)
    t.setStyle(TableStyle(style))
    return t


def _decorate(canvas, doc, stamp, first):
    """Header and footer drawn on every page: a navy band with the title on the first page, a thin violet line on
    the others, and on all pages the not-a-medical-device notice and the page number."""
    w, h = A4
    canvas.saveState()
    if first:
        canvas.setFillColor(colors.HexColor(NAVY))
        canvas.rect(0, h - 30 * mm, w, 30 * mm, stroke=0, fill=1)
        canvas.setFillColor(colors.HexColor(VIOLET))
        canvas.rect(0, h - 31.2 * mm, w, 1.2 * mm, stroke=0, fill=1)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 20)
        canvas.drawString(20 * mm, h - 16 * mm, "Face scan comparison report")
        canvas.setFillColor(colors.HexColor(LAVENDER))
        canvas.setFont("Helvetica", 9)
        canvas.drawString(20 * mm, h - 23 * mm, f"Student visualization prototype  |  not a medical device  |  generated {stamp}")
    else:
        canvas.setStrokeColor(colors.HexColor(VIOLET))
        canvas.setLineWidth(1.2)
        canvas.line(20 * mm, h - 11 * mm, w - 20 * mm, h - 11 * mm)
        canvas.setFillColor(colors.HexColor(GREY))
        canvas.setFont("Helvetica", 8)
        canvas.drawString(20 * mm, h - 9.5 * mm, "Face scan comparison report")
    canvas.setFillColor(colors.HexColor(GREY))
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(20 * mm, 9 * mm, "Face change prototype: a visualization, not a medical device and not a diagnosis.")
    canvas.drawRightString(w - 20 * mm, 9 * mm, f"page {doc.page}")
    canvas.restoreState()


def _glance(analysis, style):
    """One row of four cells at the top: scan quality, noise floor, largest outward and inward change. The rest of
    the report explains these four numbers."""
    small = ParagraphStyle("glance_small", parent=style, fontSize=7.5, leading=9.5, textColor=colors.HexColor(GREY))
    big = ParagraphStyle("glance_big", parent=style, fontSize=15, leading=19, fontName="Helvetica-Bold")

    def cell(label, value, note, color=NAVY):          # three paragraphs, each with its own line height
        return [Paragraph(label.upper(), small), Paragraph(f'<font color="{color}">{escape(value)}</font>', big),
                Paragraph(escape(note), small)]

    q, ch = analysis["quality"], analysis["change"]
    cells = [cell("Scan quality", q["verdict"].upper(), "worst of the checks below", VERDICT_COLOR[q["verdict"]])]
    if ch is None:
        cells += [cell("Change", "not measured", "the scans could not be lined up"), "", ""]
    else:
        floor, d = ch["noise_floor_mm"], change_decimals(ch)
        cells.append(cell("Noise floor", "not measured" if floor is None else f"{floor:.{d}f} mm",
                          "largest false change when nothing changed (simulated)"))
        for label in ("outward", "inward"):
            c = ch[label]
            judged = ("no noise floor to judge it" if floor is None else
                      "ABOVE the noise floor" if c["above_floor"] else "within the noise floor")
            cells.append(cell(f"Largest {label}", f"{c['mm']:.{d}f} mm", f"{c['where']}; {judged}"))
    t = Table([cells], colWidths=[42.5 * mm] * 4)
    t.setStyle(TableStyle(([("SPAN", (1, 0), (3, 0))] if ch is None else []) +   # no change: one wide cell, no empty boxes
                          [("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(LAVENDER)),
                           ("LINEBEFORE", (1, 0), (-1, -1), 0.4, colors.HexColor(LAVENDER)),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(STRIPE)),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    return t


def write_pdf(analysis, interp, path):
    """Write the report for `analysis` (compare_scans) and `interp` (interpretation) to `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.5, leading=13)
    cell = ParagraphStyle("cell", parent=body, fontSize=8.5, leading=10.5)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10, textColor=colors.HexColor("#555555"))
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], spaceBefore=12, spaceAfter=5, textColor=colors.HexColor(NAVY),
                        keepWithNext=1)                # a heading never ends a page alone
    glance = ParagraphStyle("glance", parent=body, leading=13)

    def p(text, style=body):
        return Paragraph(escape(str(text)), style)

    def verdict(v):
        return Paragraph(f'<font color="{VERDICT_COLOR[v]}"><b>{v.upper()}</b></font>', cell)

    stamp = f"{datetime.now():%Y-%m-%d %H:%M}"
    story = [Spacer(1, 20 * mm)]                       # room for the header band, drawn on the first page only
    box = Table([[p(config.REPORT["disclaimer"])]], colWidths=[170 * mm])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff4d6")),
                             ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#e0b040"))]))
    story += [box, Paragraph("At a glance", h2), _glance(analysis, glance)]

    story.append(Paragraph("Scans compared", h2))
    rows = [["", "File", "Triangles", "Point spacing"]]
    for label, s in (("First scan", analysis["reference"]), ("Second scan", analysis["later"])):
        rows.append([label, p(s["file"], cell), f"{s['n_triangles']:,}", f"{s['vertex_spacing_mm']:.2f} mm"])
    story.append(_table(rows, (28, 82, 30, 30)))
    if analysis["simulated"]:
        story.append(Paragraph("<b>The second scan is simulated</b> (see Limits).", body))

    q = analysis["quality"]
    story.append(Paragraph(f'Scan quality: <font color="{VERDICT_COLOR[q["verdict"]]}">{q["verdict"].upper()}</font>', h2))
    story.append(p("Rule-based checks. The overall verdict is the worst single one. The identity line, when "
                   "present, comes from a face recognition model and can only warn.", small))
    rows = [["Scan", "Check", "Verdict", "Why"]]
    rows += [[c["scan"], c["name"], verdict(c["verdict"]), p(c["reason"], cell)] for c in q["checks"]]
    story.append(_table(rows, (24, 26, 16, 104)))

    story.append(Paragraph("Where the surface changed", h2))
    change = analysis["change"]
    if change is None:
        story.append(p("The scans could not be lined up, so no change was measured (see the alignment check above)."))
    else:
        if change["heatmap_png"]:
            w, h = ImageReader(change["heatmap_png"]).getSize()
            story.append(Image(change["heatmap_png"], width=170 * mm, height=170 * mm * h / w))
        floor, st, d = change["noise_floor_mm"], change["stats"], change_decimals(change)
        rows = [["Measurement", "Value", "Meaning"]]
        for label in ("outward", "inward"):
            c = change[label]
            judged = ("no noise floor on file" if floor is None else
                      "above the noise floor" if c["above_floor"] else "within the noise floor: not a reliable change")
            rows.append([f"Largest {label} change", f"{c['mm']:.{d}f} mm", p(f"{c['where']}; {judged}", cell)])
        rows += [
            ["Noise floor", "not measured" if floor is None else f"{floor:.{d}f} mm",
             p("the largest false change the method showed when nothing had changed (simulated)"
               + ("; run src.viewer.validation_figure on the first scan to measure it" if floor is None else ""), cell)],
            ["Typical difference", f"{st['mean_abs_mm']:.2f} mm", p("average distance between the two surfaces", cell)],
            [f"Moved out more than {CHANGE_THRESHOLD_MM:g} mm", f"{st['frac_outward'] * 100:.1f}%", p("share of the points", cell)],
            [f"Moved in more than {CHANGE_THRESHOLD_MM:g} mm", f"{st['frac_inward'] * 100:.1f}%", p("share of the points", cell)],
            ["Compared", f"{st['valid_fraction'] * 100:.1f}%",
             p("share of the second scan that has a counterpart on the first", cell)],
        ]
        story += [Spacer(1, 4), _table(rows, (48, 26, 96))]
        if change.get("regions"):                      # reports saved before the regions existed have none
            story.append(Paragraph("Change per region", h2))
            story.append(p("The head split around the named places (each point belongs to the nearest one within "
                           f"{config.REPORT['site_reach_mm']:g} mm). Volume counts only the change above the noise floor.",
                           small))
            rows = [["Region", "Area", "Peak out", "Peak in", "Above floor", "Volume out", "Volume in"]]
            for r in change["regions"]:
                ml = "-" if r["outward_ml"] is None else None           # no floor: no volume (see region_change)
                rows.append([r["region"], f"{r['area_cm2']:.0f} cm²", f"{r['peak_outward_mm']:.{d}f} mm",
                             f"{r['peak_inward_mm']:.{d}f} mm",
                             ml or f"{r['changed_area_cm2']:.1f} cm²", ml or f"{r['outward_ml']:.2f} ml",
                             ml or f"{r['inward_ml']:.2f} ml"])
            story.append(_table(rows, (36, 20, 21, 21, 24, 24, 24)))
        if change.get("confidence"):                   # only when asked for (--confidence)
            c = change["confidence"]
            part = [Paragraph("How sure", h2), p(confidence_line(change))]
            if c.get("png"):
                w, h = ImageReader(c["png"]).getSize()
                part.append(Image(c["png"], width=170 * mm, height=170 * mm * h / w))
            story.append(KeepTogether(part))           # the heading and its sentence go with the map, not apart
            if "outward_range_mm" in c:                # too few re-runs aligned: no ranges to explain
                story.append(p(f"The comparison was done {c['runs']} more times, each with a fresh draw of simulated scanner "
                           "noise (the kind and size the noise floor was measured with) and a slightly different start "
                           "for the alignment. Their spread shows how much one reading wobbles; a repeat scan differs by "
                           f"two such wobbles, and the ranges hold {c.get('likely', 0.9):.0%} of them. Clearly changed: "
                           "even the low end of the range is beyond the noise floor; within the noise: the whole range "
                           "is inside it. In a check with simulated scans 96 of 100 outward and 92 of 100 inward repeat "
                           "readings fell inside their ranges (src.ai.confidence). It knows only the simulated noise, "
                           "not a real scanner's, and nothing about expression or pose."
                           + (f" {c['failed_runs']} re-run(s) could not be aligned and were left out."
                              if c.get("failed_runs") else ""), small))

    lm = analysis["landmarks"]
    if lm is not None:
        story.append(Paragraph("Landmark distances", h2))
        if lm["rows"]:
            rows = [["Distance", "First", "Second", "Difference", "Jitter", "Reading"]]
            for r in lm["rows"]:
                rows.append([r["name"], f"{r['reference_mm']:.1f} mm", f"{r['later_mm']:.1f} mm",
                             f"{r['difference_mm']:+.1f} mm",
                             "-" if r["jitter_mm"] is None else f"±{r['jitter_mm']:.1f} mm", p(r["note"], cell)])
            story.append(_table(rows, (42, 22, 22, 24, 22, 38)))
            story.append(p("Jitter here = twice the measured jitter of one scan (both scans can be off at once). "
                           "A difference within it is not a change.", small))
        if lm["note"]:
            story.append(p(lm["note"], small))

    story.append(Paragraph("Interpretation", h2))
    story.append(p(interp["text"]))
    story.append(p(f"Source of this paragraph: {interp['source']}." + (f" {interp['note']}" if interp["note"] else ""), small))

    story.append(Paragraph("Limits", h2))
    for text in limits(analysis) + list(analysis["notes"]):
        story.append(Paragraph("&bull; " + escape(text), body))

    story.append(Paragraph("Privacy", h2))
    for text in PRIVACY:
        story.append(Paragraph("&bull; " + escape(text), body))

    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=16 * mm,
                      bottomMargin=16 * mm, title="Face scan comparison report").build(
        story, onFirstPage=lambda c, d: _decorate(c, d, stamp, True), onLaterPages=lambda c, d: _decorate(c, d, stamp, False))
    return path


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
def _floor_noise(saved):
    """{mm, kind} of the noise the saved noise floor was measured with, or None if no floor is on file."""
    s = saved.get("validation", {}).get("settings")
    return None if not s else {"mm": s["sensor_noise_mm"], "kind": s.get("noise_kind", "independent")}


def run(ref_arg=None, later_arg=None, use_llm=None, out_pdf=None, subject=None, when=None, consent_date=None,
        with_confidence=False):
    """Compare (or simulate) and write heatmap, PDF and summary. Returns (analysis, pdf path).
    with_confidence: add the how-sure ranges and map (src/ai/confidence.py, a few seconds more).
    With `subject` the comparison is also added to that person's history (src/ai/history.py), dated
    `when` (YYYY-MM-DD, the day of the second scan; default today). A new person needs `consent_date`."""
    ref, ref_path = load_target(ref_arg)
    if subject:
        history.open_history(subject, ref_path.name, when, consent_date)   # a refused entry stops here, before the work
    session = foreign = None
    if later_arg:
        later, later_path = load_target(later_arg)
        later_file, later_stem = later_path.name, later_path.stem
        sidecar = later_path.with_suffix(".sim.json")          # a scan from src/synthetic/scan_session.py says so
        if sidecar.exists():
            s = json.loads(sidecar.read_text())
            # Its hidden change is only true against the first scan of the SAME session (both files carry the same
            # description, renamed copies too). Against any other first scan it is still simulated, but has no truth.
            # shortcut: the description cannot tell A from B, so a session's B used as the first scan and its A as the
            # later one would read the truth reversed; scan_session always makes A the first scan.
            ref_side = ref_path.with_suffix(".sim.json")
            if ref_side.exists() and json.loads(ref_side.read_text()) == s:
                session = s
            else:
                foreign = s
    else:
        later, later_file, later_stem = demo_later_scan(ref), f"{ref_path.name} with a simulated change", "demo"
    out = out_dir_for(ref_path)
    summary = out / "summary.json"
    saved = json.loads(summary.read_text()) if summary.exists() else {}
    lm = saved.get("landmarks", {})
    analysis = compare_scans(
        ref, later, ref_file=ref_path.name, later_file=later_file, scale=scale_of(ref_path),
        simulated=not later_arg or session is not None or foreign is not None, heatmap_png=out / "m5_heatmap.png",
        noise_floor_mm=saved.get("validation", {}).get("noise_floor_mm"),
        landmark_jitter=lm.get("noise_floor_mm"), landmark_usable=lm.get("usable"), session=session,
        floor_noise=_floor_noise(saved), with_confidence=with_confidence)
    analysis["foreign_session"] = foreign
    interp = interpretation(analysis, use_llm)
    pdf = write_pdf(analysis, interp, out_pdf or config.REPORTS_DIR / f"{ref_path.stem}_vs_{later_stem}.pdf")
    update_summary(out, ref_path, ref, "report", {
        "second_scan": later_file, "simulated": analysis["simulated"], "session": session,
        "quality": analysis["quality"],
        "alignment": analysis["alignment"], "change": analysis["change"],
        "interpretation_source": interp["source"], "interpretation": interp["text"],
        "interpretation_note": interp["note"], "pdf": str(pdf)})
    if subject:
        history.add_entry(subject, analysis, when, consent_date)
    return analysis, pdf


def main():
    ap = argparse.ArgumentParser(description="Compare two scans and write the PDF report.")
    ap.add_argument("first", nargs="?", help="first (reference) scan, prepared mesh (default: config.DEFAULT_MESH)")
    ap.add_argument("second", nargs="?", help="second scan; left out = a simulated change of the first scan")
    ap.add_argument("--no-llm", action="store_true", help="template text only, do not contact Ollama")
    ap.add_argument("--out", help="PDF path (default: reports/<first>_vs_<second>.pdf)")
    ap.add_argument("--subject", help="also add this comparison to the history of this person (src.ai.history)")
    ap.add_argument("--date", help="day of the second scan for the history, YYYY-MM-DD (default: today)")
    ap.add_argument("--consent", action="store_true", help="the person agreed to be stored (needed the first time "
                                                           "a person is added; recorded with today's date)")
    ap.add_argument("--confidence", action="store_true", help="also measure how sure the change map is: re-run the "
                                                              "comparison (src.ai.confidence, a few seconds more)")
    args = ap.parse_args()
    try:
        analysis, pdf = run(args.first, args.second, use_llm=False if args.no_llm else None, out_pdf=args.out,
                            subject=args.subject, when=args.date,
                            consent_date=f"{datetime.now():%Y-%m-%d}" if args.consent else None,
                            with_confidence=args.confidence)
    except history.HistoryError as e:            # bad subject name / date, or a different first scan
        raise SystemExit(f"nothing was done, the history refused the entry: {e}")
    print(f"quality: {analysis['quality']['verdict'].upper()}")
    for c in analysis["quality"]["checks"]:
        print(f"  {c['verdict']:5s} {c['scan']:12s} {c['name']:14s} {c['reason']}")
    if analysis["change"]:
        for label in ("outward", "inward"):
            c = analysis["change"][label]
            print(f"largest {label} change: {c['mm']:.1f} mm {c['where']}")
        if confidence_line(analysis["change"]):
            print(confidence_line(analysis["change"]))
    print("saved", pdf)


if __name__ == "__main__":
    main()
