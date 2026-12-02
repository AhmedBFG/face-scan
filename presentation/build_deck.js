// Builds presentation/face_scan.pptx (17 slides, about 12 minutes, non-expert audience, dark navy/violet/pink look).
//   1. PYTHONPATH=. face3d\Scripts\python.exe presentation\make_assets.py     (backgrounds, icons, head pictures)
//   2. cd presentation && node build_deck.js
// Every number in a chart comes from the result files in ../results, so the deck follows the project;
// the few numbers typed here (alignment error) say where they come from. Edit the text below, rebuild.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL_DIR + "/scripts/apply_theme.js");
const { addMotion } = require("./motion");

const ROOT = path.join(__dirname, "..");
const ASSETS = path.join(__dirname, "assets");
const OUT = path.join(__dirname, process.env.DECK_OUT || "face_scan.pptx");           // DECK_OUT: write elsewhere while the old file is open in PowerPoint
const R = (f) => JSON.parse(fs.readFileSync(path.join(ROOT, f), "utf8"));
const A = (f) => path.join(ASSETS, f);

// ---- theme: one place for colours and fonts -------------------------------------------------------------
// Dark deck: "background" = deep navy, "text" = white. Heading font Bahnschrift SemiBold ships with Windows 10/11;
// on a machine without it PowerPoint substitutes another font (text may wrap differently).
const THEME = {
  name: "Face change dark",
  headFontFace: "Bahnschrift SemiBold", bodyFontFace: "Segoe UI",
  colors: { dk1: "FFFFFF", lt1: "050E33", dk2: "C4B5FD", lt2: "0C1F66",
            accent1: "7C5CFA", accent2: "D946EF", accent3: "F472B6", accent4: "38BDF8", accent5: "C4B5FD", accent6: "2F4BD6",
            hlink: "38BDF8", folHlink: "C4B5FD" },
};
const HEX = { sky: "38BDF8", pink: "F472B6", violet: "7C5CFA", fuchsia: "D946EF", lav: "C4B5FD", white: "FFFFFF",
              edge: "2F4BD6", grid: "26358F", card: "0C1F66", navy: "050E33" };

// ---- data from the result files -------------------------------------------------------------------------
const SWEEP = R("results/noise_sweep/summary.json");                              // src.viewer.noise_sweep, every head
const sweep = SWEEP.pooled, sweepHeads = SWEEP.heads.length;                         // 12 bumps per height and head
// the noise floor with smooth noise as a multiple of the floor with independent noise of the same size, over the three sizes
// both kinds were swept at (0.3, 0.6, 1 mm): slide 9's big number. 58 heads: 2.1, 2.7 and 2.9, so "2-3x" (5 heads read 3x)
const ratios = ["0.3", "0.6", "1"].map((l) => sweep[`smooth:${l}`].noise_floor_mean_mm / sweep[`independent:${l}`].noise_floor_mean_mm);
const [ratioLo, ratioHi] = [Math.round(Math.min(...ratios)), Math.round(Math.max(...ratios))];
const floorRatio = ratioLo === ratioHi ? `${ratioLo}×` : `${ratioLo}–${ratioHi}×`;
const found = (key, h) => (100 * sweep[key].found[h]) / sweep[key].n[h];
const anomaly = Object.values(R("results/anomaly_hutubs/summary.json").panels).map((p) => p.per_height["1"]);
const sum = (rows, f) => rows.reduce((a, r) => a + f(r), 0);
const anomalyShare = (f) => (100 * sum(anomaly, f)) / sum(anomaly, (r) => r.n);
const ct = Object.values(R("results/change_type_hutubs/summary.json").results);
const ctShare = (k) => (100 * sum(ct, (r) => r[k])) / sum(ct, (r) => r.n);
const ql = Object.values(R("results/quality_learned_hutubs/summary.json").panels);
const qlShare = (k) => (100 * sum(ql, (r) => r[k].correct)) / sum(ql, (r) => r.n);
const ALIGN = { rotation_deg: "0.06", point_mm: "0.09" };                          // results/hutubs_pp10_mm/m1_alignment.png

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";                                                       // 13.33 x 7.5 in
pres.title = "Spotting tiny changes in a 3D face scan";
pres.author = "Ahmed Belgacem";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---- layouts (backgrounds are pictures made by make_assets.py: pptxgenjs has no gradient fills) -------------
pres.defineSlideMaster({
  title: "TITLE_DARK", background: { path: A("bg_title.png") },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.35, w: 5.9, h: 2.6, margin: 0, fontSize: 40, color: C.text1, align: "left", valign: "top" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.6, w: 5.7, h: 1.2, margin: 0, fontSize: 20, color: C.accent5, align: "left", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CLOSE_DARK", background: { path: A("bg_close.png") },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.8, w: 11.7, h: 1.3, margin: 0, fontSize: 40, color: C.text1, align: "left", valign: "middle" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { path: A("bg_content.png") },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 0.62, w: 11.9, h: 0.95, margin: 0, fontSize: 32, color: C.text1, align: "left", valign: "middle" }, text: "" } },
    { text: { text: "Face change detection  |  student prototype  |  not a medical device",
              options: { x: 0.7, y: 7.02, w: 9, h: 0.3, fontSize: 11, color: C.accent5, margin: 0, align: "left" } } },
  ],
  slideNumber: { x: 12.1, y: 7.02, w: 0.5, h: 0.3, fontSize: 11, color: C.accent5, align: "right" },
});

// ---- small helpers ----------------------------------------------------------------------------------------
// Motion: shapes made inside move(...) are remembered by name and animated by motion.js after the build.
// Every shape of one move() appears together; the moves of a slide play one after another, on their own.
const MOTION = {};                                                                  // slide number -> { groups: [{ names, effect, dur }] }
let GROUP = null, TXT = 0;
const reg = (name) => { if (GROUP) GROUP.push(name); return name; };
const move = (effect, build, o = {}) => {
  GROUP = [];
  build();
  (MOTION[pres.slides.length] ??= { groups: [] }).groups.push({ names: GROUP, effect, ...o });
  GROUP = null;
};
const card = (s, name, x, y, w, h, fill = C.background2, line = HEX.edge) =>
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: line, width: 0.75 }, objectName: reg(name) });
const badge = (s, name, n, x, y, d = 0.62, fill = C.accent1) => {
  s.addShape(pres.ShapeType.ellipse, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0.5 }, objectName: reg(name + " circle") });
  s.addText(String(n), { x, y, w: d, h: d, fontSize: 22, bold: true, color: C.text1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: reg(name + " number") });
};
const text = (s, str, o) => s.addText(str, { isTextBox: true, margin: 0, valign: "top", color: C.text1, fontSize: 18, ...o, objectName: reg(o.objectName || `Text ${++TXT}`) });
const pic = (s, file, o) => s.addImage({ path: A(file), ...o, objectName: reg(o.objectName) });

// Moving background: the layout holds only the gradient; the dot field and the rings are pictures at the very back of every
// slide (added first), and motion.js lets the rings breathe and the dots drift until the slide ends. In a still export they
// sit exactly where the old one-piece background had them. Made by make_assets.py; backdrop.json says where the rings are.
const BACKDROP = JSON.parse(fs.readFileSync(A("backdrop.json"), "utf8"));
const SLIDE_W = 13.333, SLIDE_H = 7.5;
const KIND_OF = { TITLE_DARK: "title", CLOSE_DARK: "close", CONTENT: "content" };
const addSlideWithBackdrop = pres.addSlide.bind(pres);
// Three depths, back to front, each with its own slow rhythm (an out-and-back loop of 16 to 34 s, eased at both ends, so
// nothing ever starts, stops or repeats in step):
//   glows  big soft colour discs (no edge) that float along curved paths; fainter on content slides so text stays easy to read
//   dots   the dot field, drawn 60 px beyond every edge, drifts about 1 % of the slide
//   rings  stay in place and fade to half strength and back
// A path is in shares of the slide size; "C" makes a smooth curve. Positions are the centre of each glow as shares of the slide.
const GLOWS = {
  title:   [{ img: "orb_violet", cx: 0.18, cy: 0.30, d: 8.5, fade: 50, dur: 26000, path: "M 0 0 C 0.03 -0.07 0.09 -0.08 0.12 -0.02 C 0.15 0.04 0.08 0.09 0 0.05 E" },
            { img: "orb_pink",   cx: 0.78, cy: 0.85, d: 7.0, fade: 55, dur: 31000, path: "M 0 0 C -0.04 -0.06 -0.10 -0.05 -0.12 0.00 C -0.14 0.05 -0.06 0.07 0 0.03 E" },
            { img: "orb_blue",   cx: 0.50, cy: 0.05, d: 7.5, fade: 55, dur: 34000, path: "M 0 0 C -0.05 0.04 -0.09 0.10 -0.04 0.14 C 0.02 0.18 0.06 0.08 0 0 E" }],
  content: [{ img: "orb_violet", cx: 0.10, cy: 0.95, d: 7.5, fade: 74, dur: 26000, path: "M 0 0 C 0.03 -0.07 0.09 -0.08 0.12 -0.02 C 0.15 0.04 0.08 0.08 0 0.05 E" },
            { img: "orb_blue",   cx: 0.62, cy: 0.02, d: 8.0, fade: 78, dur: 34000, path: "M 0 0 C -0.05 0.04 -0.09 0.10 -0.04 0.14 C 0.02 0.18 0.06 0.08 0 0 E" },
            { img: "orb_pink",   cx: 0.97, cy: 0.88, d: 5.5, fade: 80, dur: 29000, path: "M 0 0 C -0.04 -0.06 -0.10 -0.05 -0.12 0.00 C -0.14 0.05 -0.06 0.07 0 0.03 E" }],
  close:   [{ img: "orb_violet", cx: 0.85, cy: 0.15, d: 8.5, fade: 50, dur: 28000, path: "M 0 0 C -0.03 0.06 -0.08 0.08 -0.11 0.03 C -0.14 -0.02 -0.07 -0.07 0 -0.04 E" },
            { img: "orb_pink",   cx: 0.25, cy: 0.85, d: 7.0, fade: 55, dur: 32000, path: "M 0 0 C 0.04 -0.05 0.09 -0.04 0.11 0.01 C 0.13 0.06 0.05 0.08 0 0.03 E" },
            { img: "orb_blue",   cx: 0.55, cy: 0.50, d: 6.5, fade: 70, dur: 36000, path: "M 0 0 C 0.05 0.03 0.07 0.09 0.02 0.11 C -0.04 0.13 -0.06 0.05 0 0 E" }],
};
// How lively the glows are: SPEED divides every glow's loop time (the times above are the calm version), GLOW_REACH
// stretches every path. Turn both down for a calmer deck, up for a livelier one.
const SPEED = 2.6, GLOW_REACH = 1.5;
const reach = (path, k) => path.replace(/-?\d*\.?\d+/g, (n) => String(+(parseFloat(n) * k).toFixed(4)));
pres.addSlide = (o) => {
  const s = addSlideWithBackdrop(o);
  const kind = KIND_OF[o.masterName], b = BACKDROP[kind], r = b.ring_r * SLIDE_W, m = b.dots_margin * SLIDE_W;
  const ambient = [];
  GLOWS[kind].forEach((g, i) => {                                                    // names are numbered: a slide may hold several glows
    s.addImage({ path: A(`${g.img}.png`), x: g.cx * SLIDE_W - g.d / 2, y: g.cy * SLIDE_H - g.d / 2, w: g.d, h: g.d, transparency: g.fade, objectName: `Backdrop glow ${i + 1}` });
    ambient.push({ name: `Backdrop glow ${i + 1}`, kind: "path", dur: Math.round(g.dur / SPEED), path: reach(g.path, GLOW_REACH) });
  });
  s.addImage({ path: A(`dots_${kind}.png`), x: -m, y: -m, w: SLIDE_W + 2 * m, h: SLIDE_H + 2 * m, objectName: "Backdrop dots" });
  s.addImage({ path: A(`rings_${kind}.png`), x: b.ring_cx * SLIDE_W - r, y: b.ring_cy * SLIDE_H - r, w: 2 * r, h: 2 * r, objectName: "Backdrop rings" });
  ambient.push({ name: "Backdrop dots", kind: "path", dur: 7000, path: reach("M 0 0 C 0.004 -0.006 0.010 -0.006 0.012 -0.002 E", 1.6) },   // 0.019 of the slide at most: inside the 60 px margin
               { name: "Backdrop rings", kind: "pulse", dur: 4500, to: 40 });
  (MOTION[pres.slides.length] ??= { groups: [] }).ambient = ambient;
  return s;
};
const label = (s, str) => text(s, str.toUpperCase(), { x: 0.7, y: 0.38, w: 8, h: 0.3, fontSize: 13, bold: true, color: C.accent5, charSpacing: 4 });
const credit = (s, str, w = 11.9) => text(s, str, { x: 0.7, y: 6.68, w, h: 0.3, fontSize: 11, color: C.accent5 });
const arrow = (s, name, x, y) => s.addShape(pres.ShapeType.rightArrow, { x, y, w: 0.26, h: 0.36, fill: { color: C.accent4 }, line: { color: C.accent4, width: 0.5 }, objectName: reg(name) });
const chartBase = {
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelFontSize: 14, valAxisLabelFontSize: 12, legendFontSize: 14, dataLabelFontSize: 14, titleFontSize: 16, titleColor: HEX.white,
  catAxisLabelColor: HEX.white, valAxisLabelColor: HEX.lav, legendColor: HEX.white, dataLabelColor: HEX.white,
  valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" },
  showTitle: false, valAxisMinVal: 0, valAxisMaxVal: 112, valAxisMajorUnit: 25, valAxisLabelFormatCode: '0"%"',   // headroom for the labels
};
// chart titles are separate text boxes: a title inside the chart collided with the data labels at 100%
const chartTitle = (s, str, x, w) => text(s, str, { x, y: 1.85, w, h: 0.4, fontSize: 17, bold: true, color: C.accent5 });
// a row of three equal pictures with a caption under each (slides 2 and 5)
const trio = (s, items) => items.forEach(([file, head, desc, alt], i) => move("fade", () => {
  const x = 0.7 + i * 4.1, d = 3.75;
  pic(s, file, { x, y: 1.8, w: d, h: d, objectName: alt });                       // a .gif here plays by itself in slide-show mode
  text(s, head, { x, y: 5.65, w: d, h: 0.4, fontSize: 21, bold: true, fontFace: "+mj-lt" });
  text(s, desc, { x, y: 6.07, w: d, h: 0.6, fontSize: 14, color: C.accent5 });
}, { dur: 600 }));

// =============================================================================================================
// 1  Title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
s.addText("Spotting tiny changes in a 3D face scan", { placeholder: "title" });
s.addText("A student prototype that shows where a face surface moved, and how sure it is", { placeholder: "body" });
move("fade", () => {
  card(s, "Head picture card", 7.0, 0.75, 5.8, 5.8, C.background2, HEX.violet);
  pic(s, "spin_points.gif", { x: 7.1, y: 0.85, w: 5.6, h: 5.6, objectName: "Head as a cloud of points, swaying" });
}, { dur: 900 });
move("fade", () => {
  s.addShape(pres.ShapeType.roundRect, { x: 0.8, y: 5.5, w: 2.9, h: 0.46, rectRadius: 0.23, fill: { color: C.background1 }, line: { color: C.accent3, width: 1.5 }, objectName: reg("Not a medical device pill") });
  s.addText("Not a medical device", { x: 0.8, y: 5.5, w: 2.9, h: 0.46, fontSize: 15, bold: true, color: C.accent3, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: reg("Not a medical device text") });
});
move("fade", () => text(s, "Ahmed Belgacem  |  Applied IT  |  2026", { x: 0.8, y: 6.25, w: 6, h: 0.35, fontSize: 16, color: C.accent5 }));
text(s, "Head scan: HUTUBS database (TU Berlin, CC BY 4.0). Every scan in this talk is simulated from it.", { x: 0.8, y: 6.95, w: 8, h: 0.3, fontSize: 11, color: C.accent5 });
s.addNotes("About 30 seconds. Say: This project looks at two 3D scans of the same face, taken at different times, and shows where the surface moved. The picture on the right is what a 3D scan really is: thousands of measured points on the skin. Say clearly that this is a student prototype, never a medical device, and that every scan I show is simulated from a public head database.");

// 2  What is a 3D scan
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
label(s, "Introduction");
s.addText("What is a 3D scan?", { placeholder: "title" });
trio(s, [["spin_points.gif", "1  Points", "A scanner measures many thousands of points on the skin.", "Head as points"],
         ["spin_wire.gif", "2  Mesh", "Neighbouring points are joined into tiny triangles.", "Head as a wire mesh"],
         ["spin_shaded.gif", "3  Surface", "Together the triangles form a smooth 3D surface we can measure.", "Head as a shaded surface"]]);
credit(s, "Head: HUTUBS database (TU Berlin), CC BY 4.0, doi 10.14279/depositonce-8487.");
s.addNotes("About 30 seconds. For anyone who has never seen one: a 3D scanner measures a cloud of points on the skin, like the left picture. Joining neighbouring points gives a mesh of small triangles, in the middle. Shaded, it looks like a head again. Everything in this project works on that surface. All lengths are in millimetres.");

// 3  The problem
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
label(s, "The problem");
s.addText("Two scans of one face never match exactly", { placeholder: "title" });
const reasons = [["The head is in a slightly different position", "Even a small turn or shift moves every point."],
                 ["The scanner adds measurement noise", "Every point is a little off, by an unknown amount."],
                 ["The change we look for is tiny", "A few millimetres: about the thickness of a coin."]];
move("fade", () => {
  pic(s, "align_before.png", { x: 7.9, y: 1.75, w: 4.7, h: 4.7, objectName: "Two scans of one head, not lined up" });
  text(s, "The same head scanned twice (blue and pink): the points do not sit on each other.", { x: 7.9, y: 6.5, w: 4.7, h: 0.5, fontSize: 12, color: C.accent5 });
}, { dur: 700 });
reasons.forEach(([h, d], i) => move("wipeLeft", () => {
  const y = 1.8 + i * 1.22;
  card(s, `Reason ${i + 1} card`, 0.7, y, 6.7, 1.08);
  badge(s, `Reason ${i + 1}`, i + 1, 0.95, y + 0.23, 0.62);
  text(s, h, { x: 1.85, y: y + 0.14, w: 5.4, h: 0.4, fontSize: 18, bold: true });
  text(s, d, { x: 1.85, y: y + 0.58, w: 5.4, h: 0.4, fontSize: 14, color: C.accent5 });
}, { gap: 350 }));
move("fade", () => {
  s.addShape(pres.ShapeType.roundRect, { x: 0.7, y: 5.55, w: 6.7, h: 1.05, rectRadius: 0.12, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0.5 }, objectName: reg("Question card") });
  text(s, "Is a 2 mm difference a real change, or only noise?", { x: 1.0, y: 5.55, w: 6.1, h: 1.05, fontSize: 22, bold: true, valign: "middle", fontFace: "+mj-lt" });
}, { dur: 600 });
s.addNotes("About 50 seconds. Explain in plain words: if you scan a person twice, the two scans differ for boring reasons. The head is not in exactly the same position, you can see the blue and the pink scan are shifted against each other. And the scanner is never perfectly accurate. The change we want to find may be only a few millimetres. So the real question is not 'is there a difference', there always is, but 'is it bigger than the noise'. That one question drives the whole project.");

// 4  How it works
pres.addSection({ title: "Method" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
label(s, "Method");
s.addText("Four steps from two scans to an answer", { placeholder: "title" });
const steps = [["icon_align.png", "Line up", "Match the two scans on parts that rarely change: the forehead and the ears."],
               ["icon_measure.png", "Measure", "For every point, how far did the surface move, outward or inward?"],
               ["icon_judge.png", "Judge", "Compare with the noise floor: the biggest change we see when nothing changed."],
               ["icon_report.png", "Report", "A colour map, a PDF, and a plain-English summary."]];
steps.forEach(([icon, h, d], i) => move("wipeLeft", () => {
  const x = 0.7 + i * 3.05;
  card(s, `Step ${i + 1} card`, x, 1.85, 2.75, 4.15);
  pic(s, icon, { x: x + 0.25, y: 2.05, w: 1.0, h: 1.0, objectName: `Step ${i + 1} icon` });
  text(s, `STEP ${i + 1}`, { x: x + 0.25, y: 3.25, w: 2.3, h: 0.3, fontSize: 12, bold: true, color: C.accent3, charSpacing: 3 });
  text(s, h, { x: x + 0.25, y: 3.55, w: 2.3, h: 0.5, fontSize: 26, bold: true, fontFace: "+mj-lt" });
  text(s, d, { x: x + 0.25, y: 4.2, w: 2.3, h: 1.7, fontSize: 16, color: C.accent5 });
  if (i < 3) arrow(s, `Arrow ${i + 1}`, x + 2.77, 3.75);
}, { gap: 300 }));
move("fade", () => text(s, "Step 3 is the one that makes the difference: it stops us from calling noise a change.", { x: 0.7, y: 6.3, w: 11.9, h: 0.5, fontSize: 20, bold: true, color: C.accent3 }));
s.addNotes("About 40 seconds. Walk through the four cards. One: line up the two scans, using the forehead and ears because they hardly change. Two: for every point on the surface, measure how far it moved, outward or inward. Three, the important one: compare each result with the noise floor. Four: produce the colour map, a PDF report and a short summary in plain English. The next three slides show steps one to three.");

// 5  Step 1: line up
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
label(s, "Step 1");
s.addText("Line up the two scans", { placeholder: "title" });
trio(s, [["stable_regions.png", "Use what stays put", "Pink: forehead and ears. They hardly change, so we match on them.", "Stable regions of the head"],
         ["align_move.gif", "Lining up", "Blue and pink are the same head: the pink scan slides and turns onto the blue one.", "Pink scan sliding onto the blue scan"],
         ["align_after.png", "After", `Lined up. Test with a known movement: off by only ${ALIGN.rotation_deg}° and ${ALIGN.point_mm} mm.`, "After alignment"]]);
move("fade", () => arrow(s, "Before to after arrow", 8.55, 3.5));
credit(s, "Head: HUTUBS database (TU Berlin), CC BY 4.0. The movement in the test is simulated.");
s.addNotes("About 50 seconds. Step one is lining up. We do not line up on the whole face, because the thing we look for could be on the face and would get hidden. We use the forehead and ears, shown in pink, which hardly change. Middle picture: two scans of one head, shifted against each other. Right: after lining up they sit on each other. How good is it? We move a scan by a known amount, ask the tool to undo it, and check: it is off by about a twentieth of a degree and a tenth of a millimetre.");

// 6  Step 2: the heatmap
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
label(s, "Step 2");
s.addText("A colour map of where the surface moved", { placeholder: "title" });
const hmW = 7.9, hmH = (hmW * 690) / 1612;
move("wipeLeft", () => {                                                           // reveals right side, front, left side in turn
  card(s, "Heatmap card", 0.7, 1.8, hmW + 0.3, hmH + 0.3, HEX.white, HEX.violet);
  pic(s, "heatmap_full.png", { x: 0.85, y: 1.95, w: hmW, h: hmH, objectName: "Heatmap, three views" });
}, { dur: 1100 });
[["Red", "moved outward", "E5484D"], ["Blue", "moved inward", "3B82F6"], ["Pale", "no change", "D8DCE8"]].forEach(([n, d, col], i) => move("fade", () => {
  const x = 0.7 + i * 2.75;
  card(s, `Legend ${i + 1} card`, x, 5.5, 2.6, 0.9);
  s.addShape(pres.ShapeType.ellipse, { x: x + 0.2, y: 5.8, w: 0.3, h: 0.3, fill: { color: col }, line: { color: col, width: 0.5 }, objectName: reg(`Legend ${i + 1} dot`) });
  text(s, n, { x: x + 0.7, y: 5.62, w: 1.8, h: 0.35, fontSize: 18, bold: true });
  text(s, d, { x: x + 0.7, y: 5.98, w: 1.8, h: 0.35, fontSize: 14, color: C.accent5 });
}, { dur: 400, gap: 100 }));
move("fade", () => {
  card(s, "Viewer card", 9.1, 1.8, 3.5, 4.6, HEX.white, HEX.violet);
  const vH = 4.3, vW = (vH * 610) / 796;
  pic(s, "viewer_hutubs.png", { x: 9.1 + (3.5 - vW) / 2, y: 1.95, w: vW, h: vH, objectName: "3D viewer window" });
  text(s, "The 3D viewer: turn the head and switch views.", { x: 9.1, y: 6.45, w: 3.5, h: 0.5, fontSize: 12, color: C.accent5, align: "center" });
}, { dur: 700 });
credit(s, "Head scan: HUTUBS (TU Berlin), CC BY 4.0. The change is simulated.", 8.2);
s.addNotes("About 50 seconds. This is what the tool produces. Three views of the same head: the right side, the front and the left side. Red means the surface moved outward, blue inward, pale means no change. Almost the whole head is pale. The red spot is a swelling we added on one cheek, the blue spot a dent on the other. On the right is the 3D viewer I built with Open3D: you can turn the head around and switch between views. The two small balls mark where the tool says the changes are.");

// 7  Step 3: noise floor
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
label(s, "Step 3");
s.addText("Is it a real change, or only noise?", { placeholder: "title" });
const npW = 11.9, npH = (npW * 740) / 2680;
move("wipeLeft", () => pic(s, "noise_profile.png", { x: 0.7, y: 1.75, w: npW, h: npH * 0.8, sizing: { type: "crop", x: 0, y: 0, w: npW, h: npH * 0.8 }, objectName: "A 2 mm bump with no noise and two kinds of noise" }), { dur: 1600, gap: 300 });
move("fade", () => {
  card(s, "Noise floor card", 0.7, 4.85, 5.85, 1.75);
  text(s, "The noise floor", { x: 0.95, y: 5.02, w: 5.4, h: 0.4, fontSize: 19, bold: true, color: C.accent3 });
  text(s, "Compare a scan with a copy where nothing changed. The biggest “change” it shows is the floor.", { x: 0.95, y: 5.5, w: 5.4, h: 1.0, fontSize: 17 });
});
move("fade", () => {
  card(s, "Rule card", 6.75, 4.85, 5.85, 1.75);
  text(s, "The rule", { x: 7.0, y: 5.02, w: 5.4, h: 0.4, fontSize: 19, bold: true, color: C.accent4 });
  text(s, "A change smaller than the noise floor is not reported as real.", { x: 7.0, y: 5.5, w: 5.4, h: 1.0, fontSize: 17 });
});
s.addNotes("About 1 minute. Imagine a line across the cheek. On the left, a perfect scan: the 2 millimetre bump is easy to see. Real scanners add noise. In the middle, noise where every point is wrong on its own: if you average over a patch, the errors cancel and the bump is still visible. On the right, noise where neighbouring points are wrong together, like a slow wave: averaging cannot remove it, and the bump is hidden or a false bump appears. That is why the tool measures a noise floor: compare a scan with a copy where nothing changed, and the biggest change it finds is the floor. Smaller than that is not reported as real. The curves here are drawn for explanation, not measured data.");

// 8  Known bumps
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
label(s, "Testing");
s.addText("How we test it: bumps of a known size", { placeholder: "title" });
move("fade", () => {
  card(s, "Chart card", 0.7, 1.8, 6.9, 4.75);
  chartTitle(s, "Share of bumps found, by bump height", 0.95, 6.4);
}, { dur: 500, gap: 0 });
move("wipeBottom", () => {                                                          // the bars grow up from the axis, one height at a time
  s.addChart(pres.charts.BAR, [{ name: "Bumps found", labels: ["1 mm", "2 mm", "3 mm", "5 mm"], values: ["1", "2", "3", "5"].map((h) => found("independent:0.3", h)) }],
    { ...chartBase, x: 0.85, y: 2.3, w: 6.6, h: 4.15, barDir: "col", chartColors: [HEX.sky], barGapWidthPct: 60,
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0"%"', showLegend: false, objectName: reg("Bumps found chart") });
}, { chart: { by: "category", count: 4, dur: 800, gap: 350 } });
const bullets = [["Press", "a smooth bump of 1, 2, 3 or 5 mm into a head, at four places"], ["Disturb", "add scanner noise and a random head movement"], ["Check", "does the tool find it, in the right place, in the right direction?"]];
bullets.forEach(([h, d], i) => move("wipeLeft", () => {
  const y = 1.95 + i * 1.5;
  badge(s, `Test ${i + 1}`, i + 1, 8.0, y + 0.05, 0.55);
  text(s, h, { x: 8.75, y, w: 3.85, h: 0.4, fontSize: 20, bold: true });
  text(s, d, { x: 8.75, y: y + 0.42, w: 3.85, h: 0.9, fontSize: 15, color: C.accent5 });
}, { gap: 300 }));
credit(s, `${sweepHeads} heads, ${sweep["independent:0.3"].n["1"]} bumps per height, simulated noise of 0.3 mm per point. 1 mm bumps: ${sweep["independent:0.3"].found["1"]} of ${sweep["independent:0.3"].n["1"]} found.`);
s.addNotes("About 50 seconds. How do we know the tool works? We cannot ask a person to grow a bump, so we make one on the computer. We press a smooth bump of known size, 1 to 5 millimetres, into a head, add scanner noise and a random head movement, and see whether the tool finds it where it should be. On all 58 heads it found every 3 and 5 millimetre bump, 99 percent of the 2 millimetre bumps and 95 percent of the 1 millimetre bumps. But careful: this assumes the gentle kind of noise from the last slide, on every point separately. The next slide shows what happens with the other kind.");

// 9  The honest slide
pres.addSection({ title: "Honesty and AI" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Honesty and AI" });
label(s, "Honesty");
s.addText("The honest part: it depends on the kind of noise", { placeholder: "title" });
const levels = ["0.3", "0.6", "1"];
move("fade", () => {
  card(s, "Chart card", 0.7, 1.8, 7.5, 4.75);
  chartTitle(s, "Share of 1 mm bumps found, as scanner noise grows", 0.95, 7.0);
}, { dur: 500, gap: 0 });
move("wipeLeft", () => {                                                            // each line is drawn from left to right, the gentle noise first
  s.addChart(pres.charts.LINE, [
    { name: "Every point has its own noise", labels: levels.map((l) => Number(l).toFixed(1)), values: levels.map((l) => found("independent:" + l, "1")) },
    { name: "Neighbouring points move together", labels: levels.map((l) => Number(l).toFixed(1)), values: levels.map((l) => found("smooth:" + l, "1")) }],
    { ...chartBase, x: 0.85, y: 2.3, w: 7.2, h: 4.15, chartColors: [HEX.sky, HEX.pink], lineSize: 3, lineDataSymbolSize: 10,
      showValue: true, dataLabelPosition: "t", dataLabelFormatCode: '0"%"', showLegend: true, legendPos: "b",
      showCatAxisTitle: true, catAxisTitle: "Noise of the scanner (mm of error per point)", catAxisTitleFontFace: "+mn-lt", catAxisTitleFontSize: 13, catAxisTitleColor: HEX.lav,
      objectName: reg("Noise chart") });
}, { chart: { by: "series", count: 2, dur: 1500, gap: 700 } });
move("fade", () => {
  card(s, "Message card", 8.5, 1.8, 4.1, 4.75);
  text(s, floorRatio, { x: 8.8, y: 1.95, w: 3.5, h: 1.0, fontSize: 60, bold: true, color: C.accent3, fontFace: "+mj-lt" });
  text(s, "higher noise floor when the noise is smooth: neighbouring points move together.", { x: 8.8, y: 3.05, w: 3.5, h: 1.4, fontSize: 18 });
  text(s, "We do not know which kind a real scanner has. A small network now spots the smooth kind and warns.", { x: 8.8, y: 4.6, w: 3.5, h: 1.8, fontSize: 18, bold: true, color: C.accent4 });
}, { dur: 700 });
credit(s, `Simulated noise on ${sweepHeads} heads. The noise floor is the biggest false change seen when nothing changed.`);
s.addNotes("About 1 minute, and the most important slide for honesty. The blue line is the gentle kind of noise from the last slide: with more noise the tool finds fewer 1 millimetre bumps. The pink line is the harder kind, where neighbouring points are wrong together, like a slow wave. It is much worse: even weak noise of that kind hides most 1 millimetre changes, and the noise floor is two to three times higher. Real scanners are probably somewhere between. We have no real scans, so we cannot say where. What the tool can do: a small neural network looks at the change map of every comparison and says whether its noise looks smooth. If it does, and the noise floor was measured with the gentle kind, the report warns that the floor is too low. On 26 simulated sessions it was right every time.");

// 10  How sure: a range for every answer
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Honesty and AI" });
label(s, "Honesty");
s.addText("How sure is each answer?", { placeholder: "title" });
const SURE = { out: "B2182B", in: "2166AC", possible: "F4A261", within: "D9D9D9" };   // the map's own colours (config.CONFIDENCE)
const sureW = 2.25, sureH = sureW * 535 / 389;                                      // front view of the how-sure map
[["good", "Good scanner", C.accent4, "2.5 mm: a repeat scan would read 2.4 to 2.6 mm", "Clearly changed: both cheeks"],
 ["poor", "Poor scanner", C.accent3, "2.4 mm: a repeat scan would read 1.8 to 3.1 mm", "Clearly changed: nothing"]].forEach(([k, h, col, range, verdict], i) => move("fade", () => {
  const x = 0.7 + i * 3.85;
  text(s, h, { x, y: 1.65, w: 3.55, h: 0.45, fontSize: 22, bold: true, color: col, fontFace: "+mj-lt" });
  card(s, `${h} map card`, x, 2.15, 3.55, sureH + 0.2, HEX.white, HEX.violet);
  pic(s, `sure_${k}.png`, { x: x + (3.55 - sureW) / 2, y: 2.25, w: sureW, h: sureH, objectName: `${h} how-sure map` });
  text(s, range, { x, y: 5.5, w: 3.55, h: 0.55, fontSize: 15 });
  text(s, verdict, { x, y: 6.05, w: 3.55, h: 0.35, fontSize: 16, bold: true, color: col });
}, { dur: 700, gap: 500 }));
move("fade", () => {
  card(s, "How card", 8.45, 1.65, 4.15, 4.8);
  text(s, "30", { x: 8.75, y: 1.8, w: 3.6, h: 0.9, fontSize: 54, bold: true, color: C.accent3, fontFace: "+mj-lt" });
  text(s, "more runs of the comparison, each with fresh noise and a nudged line-up. Their spread gives the range.", { x: 8.75, y: 2.75, w: 3.6, h: 1.2, fontSize: 15 });
  [["out", "Clearly changed"], ["possible", "Possibly changed"], ["within", "Within the noise"]].forEach(([c, t], j) => {
    const y = 4.05 + j * 0.38;
    s.addShape(pres.ShapeType.ellipse, { x: 8.78, y: y + 0.06, w: 0.22, h: 0.22, fill: { color: SURE[c] }, line: { color: SURE[c], width: 0.5 }, objectName: reg(`Sure legend ${j + 1} dot`) });
    if (c === "out") s.addShape(pres.ShapeType.ellipse, { x: 9.04, y: y + 0.06, w: 0.22, h: 0.22, fill: { color: SURE.in }, line: { color: SURE.in, width: 0.5 }, objectName: reg("Sure legend inward dot") });
    text(s, t, { x: 9.4, y, w: 3.0, h: 0.35, fontSize: 14, color: C.accent5 });
  });
  text(s, "Checked: 96 of 100 repeat scans fell inside their range. My first version managed only 5 of 10.", { x: 8.75, y: 5.25, w: 3.6, h: 1.1, fontSize: 15, bold: true, color: C.accent4 });
}, { dur: 700 });
credit(s, "The two simulated scan sessions of the demo (HUTUBS head, CC BY 4.0), front view. Optional: a box in the app.");
s.addNotes("About 1 minute. The noise floor is one number for the whole head. This slide adds a range to every answer. The tool runs the same comparison 30 more times, each time with fresh simulated scanner noise and with the line-up started from a slightly different position. How much the answer wobbles gives a range: where a repeat scan would likely read. Left, the good scanner: the swelling reads 2.5 millimetres, and a repeat scan would read between 2.4 and 2.6. Both cheeks are marked clearly changed. Right, the poor scanner from the demo: 2.4 millimetres, but a repeat scan could read anything from 1.8 to 3.1, and nothing on the head is clearly changed. With this poor scanner the tool reported a change above its noise floor 170 millimetres away from the real dent, and in nine such test sessions half of the changes reported above the floor were in the wrong place. The range warns about exactly that. I checked the ranges against new simulated scans of one head with the gentle kind of noise: 96 of 100 fell inside. My first version was too confident, only 5 of 10, because it forgot that this scan is itself just one random draw. Finding that mistake by testing is the point.");

// 11  Where AI is used, and what keeps each part honest
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Honesty and AI" });
label(s, "AI in this project");
s.addText("Where AI is used, and how it is kept honest", { placeholder: "title" });
const aiParts = [["Language model", "Writes the summary", "Gemini (free) or local qwen2.5 3B", "Every number and claim is checked"],
                 ["Language model", "Answers questions", "qwen2.5 3B, only on this laptop", "Health questions get a fixed reply"],
                 ["Pretrained", "Finds eyes, nose, mouth", "MediaPipe Face Landmarker", "Its jitter is measured: 1 to 3 mm"],
                 ["Pretrained", "Same person?", "ArcFace face recognition", "It can only warn, never decide"],
                 ["Trained by me", "Spots smooth noise", "A small neural network", "Right on 26 of 26 test sessions"],
                 ["Trained by me", "Tried and dropped", "Three more networks", "A simple rule won: next slide"]];
const TAG = { "Language model": C.accent4, Pretrained: C.accent5, "Trained by me": C.accent3 };
aiParts.forEach(([tag, h, model, guard], i) => move("fade", () => {
  const x = 0.7 + (i % 3) * 4.1, y = 1.75 + Math.floor(i / 3) * 2.3;
  card(s, `AI part ${i + 1} card`, x, y, 3.8, 2.1);
  text(s, tag.toUpperCase(), { x: x + 0.25, y: y + 0.18, w: 3.3, h: 0.3, fontSize: 11, bold: true, color: TAG[tag], charSpacing: 3 });
  text(s, h, { x: x + 0.25, y: y + 0.5, w: 3.3, h: 0.45, fontSize: 20, bold: true, fontFace: "+mj-lt" });
  text(s, model, { x: x + 0.25, y: y + 1.0, w: 3.3, h: 0.4, fontSize: 14, color: C.accent5 });
  text(s, guard, { x: x + 0.25, y: y + 1.45, w: 3.3, h: 0.45, fontSize: 14, bold: true, color: C.accent4 });
}, { dur: 450, gap: 150 }));
move("fade", () => text(s, "No AI decides alone: each answer is checked, has a fallback, or can only warn.", { x: 0.7, y: 6.4, w: 11.9, h: 0.5, fontSize: 18, bold: true, color: C.accent3 }));
s.addNotes("About 1 minute. AI is used in five places, and each one has something that keeps it honest. Two language models: one writes the short summary in the report, the other answers questions typed into the app. The summary can use a free online model, Gemini, but only numbers are sent; questions only ever go to a small model running on this laptop, qwen2.5 with 3 billion parameters, because a question could contain a name. Every number and every claim in their text is checked against the measurements, and a question about health or causes gets a fixed reply. Two pretrained models: MediaPipe finds the eyes, nose and mouth on a picture of the scan, and we measured how much its answers jitter, 1 to 3 millimetres. ArcFace, a face recognition model, checks that both scans look like the same person, but it can only warn, never stop a comparison. And one small network I trained myself on simulated scans: it recognises the smooth kind of noise from the honesty slide, and was right on 26 of 26 test sessions. I also trained three more networks, and a simple rule beat them. That is the next slide.");

// 12  Learned methods vs simple
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Honesty and AI" });
label(s, "Honesty");
s.addText("Smarter methods? On 58 heads the simple one won", { placeholder: "title" });
const tasks = ["Finding 1 mm bumps", "Naming the type of change", "Judging scan quality"];
move("fade", () => {
  card(s, "Chart card", 0.7, 1.8, 8.3, 4.75);
  chartTitle(s, "Correct answers, same simulated scans, same questions", 0.95, 7.8);
}, { dur: 500, gap: 0 });
move("wipeBottom", () => {                                                          // one task at a time: the simple bar and the learned bar together
  s.addChart(pres.charts.BAR, [
    { name: "Simple method (a rule we wrote)", labels: tasks, values: [anomalyShare((r) => r.baseline), ctShare("rule"), qlShare("rules")] },
    { name: "Learned neural network", labels: tasks, values: [anomalyShare((r) => r.autoencoder), ctShare("learned"), qlShare("learned")] }],
    { ...chartBase, x: 0.85, y: 2.3, w: 8.0, h: 4.15, barDir: "col", chartColors: [HEX.sky, HEX.pink], barGapWidthPct: 45,
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0"%"', showLegend: true, legendPos: "b", objectName: reg("Simple vs learned chart") });
}, { chart: { by: "category", count: 3, dur: 800, gap: 700 } });
move("fade", () => {
  card(s, "Lesson card", 9.3, 1.8, 3.3, 4.75);
  text(s, "The lesson", { x: 9.55, y: 2.0, w: 2.9, h: 0.4, fontSize: 16, bold: true, color: C.accent5 });
  text(s, "A clear rule beat the learned model, or tied it. We kept the rule.", { x: 9.55, y: 2.5, w: 2.8, h: 2.2, fontSize: 21, bold: true, color: C.accent3, fontFace: "+mj-lt" });
  text(s, "Each head was tested by a network that never saw it.", { x: 9.55, y: 4.85, w: 2.8, h: 1.5, fontSize: 14, color: C.accent5 });
}, { dur: 700 });
credit(s, "Simulated scans: 3 own heads and 55 HUTUBS heads. A tuned network might do better; ours was not tuned.");
s.addNotes("About 50 seconds. We also tried learning-based methods, small neural networks, for three jobs: finding very small bumps, naming the type of change, and judging scan quality. We compared each with a simple rule we wrote ourselves, on the same simulated scans, using 58 different heads, and testing every head with a network that had never seen it. The simple rule won or tied every time. For very small bumps the network was far worse. We did not tune the networks, so I do not claim networks are bad in general; only that here, the clear rule is the better choice, and it can be explained.");

// 13  AI writes, checked
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Honesty and AI" });
label(s, "AI in the report");
s.addText("An AI writes the summary, and its words are checked", { placeholder: "title" });
const flow = [["Numbers", "the measured results"], ["AI writes", "one short paragraph"], ["Checks", "every number and every claim must match"], ["Final text", "the AI's text if it passes, otherwise a fixed sentence"]];
flow.forEach(([h, d], i) => move("wipeLeft", () => {
  const x = 0.7 + i * 3.05;
  card(s, `Flow ${i + 1} card`, x, 1.85, 2.75, 2.1, i === 2 ? C.accent1 : C.background2, i === 2 ? HEX.violet : HEX.edge);
  text(s, h, { x: x + 0.2, y: 2.05, w: 2.35, h: 0.5, fontSize: 22, bold: true, fontFace: "+mj-lt" });
  text(s, d, { x: x + 0.2, y: 2.7, w: 2.35, h: 1.15, fontSize: 16, color: i === 2 ? C.text1 : C.accent5 });
  if (i < 3) arrow(s, `Flow arrow ${i + 1}`, x + 2.77, 2.75);
}, { gap: 350 }));
move("fade", () => {
  card(s, "Example card", 0.7, 4.3, 7.5, 2.3);
  text(s, "A real example", { x: 1.0, y: 4.5, w: 6.9, h: 0.4, fontSize: 16, bold: true, color: C.accent3 });
  text(s, "The AI called a 2.5 mm change “within the noise”. It was above the noise floor. The check caught it and the fixed sentence was used instead.", { x: 1.0, y: 4.95, w: 6.9, h: 1.5, fontSize: 19 });
}, { dur: 700 });
move("fade", () => {
  card(s, "Privacy card", 8.55, 4.3, 4.05, 2.3);
  text(s, "Privacy", { x: 8.85, y: 4.5, w: 3.5, h: 0.4, fontSize: 16, bold: true, color: C.accent4 });
  text(s, "Only numbers are sent, never a scan or an image. Questions typed into the app stay on this computer.", { x: 8.85, y: 4.95, w: 3.5, h: 1.5, fontSize: 16 });
}, { dur: 700 });
s.addNotes("About 1 minute. The report contains one short paragraph in plain English, and an AI language model can write it from the measured numbers. But AI can be wrong, so we do not trust it. Every number in its text must match a measured number, and every claim of the type 'above the noise' or 'within the noise' must match the measurement. It must also not use words like diagnosis. If anything fails, the report uses a fixed sentence instead and says why. The example is real: the AI called a 2.5 millimetre change 'within the noise' when it was above it, and the check threw the text out. Only numbers ever leave the computer, never scans or images. In the app you can also type a question about a result, like 'where did it change most?'. That is answered only by a model on this laptop, with the same checks, and a question about health or causes gets a fixed reply.");

// 14  The app
pres.addSection({ title: "Demo and close" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Demo and close" });
label(s, "The app");
s.addText("How the app works", { placeholder: "title" });
const appW = 8.3, appH = (appW * 892) / 1652, k = appW / 1652;                       // screenshot is 1652 x 892 px
move("fade", () => pic(s, "app_window.png", { x: 0.7, y: 1.8, w: appW, h: appH, objectName: "Screenshot of the app window" }), { dur: 700 });
// marker positions are pixels of the screenshot (presentation/make_screens.py, window 1652 x 972, cropped to 892 high)
const appSteps = [["Pick two scans", "Or press Simulated demo.", 1380, 112],
                  ["Press a button", "Run comparison, or a whole simulated scan session.", 1000, 292],
                  ["Read the verdict", "Green pass, orange warn, red fail, with the reason.", 770, 360],
                  ["Check the numbers", "Noise floor and the largest changes, each above or within it.", 770, 470],
                  ["See the colour map", "Red moved outward, blue moved inward.", 1595, 410],
                  ["Read it, or ask", "A short summary, and a box to ask a question about it.", 1600, 517]];
appSteps.forEach(([h, d, px, py], i) => move("fade", () => {
  const y = 1.8 + i * 0.77;
  badge(s, `App marker ${i + 1}`, i + 1, 0.7 + px * k - 0.2, 1.8 + py * k - 0.2, 0.4, C.accent2);
  badge(s, `App item ${i + 1}`, i + 1, 9.25, y + 0.03, 0.4, C.accent2);
  text(s, h, { x: 9.8, y, w: 2.8, h: 0.3, fontSize: 15, bold: true });
  text(s, d, { x: 9.8, y: y + 0.3, w: 2.8, h: 0.45, fontSize: 11, color: C.accent5 });
}, { dur: 400, gap: 250 }));
text(s, "Simulated scans of a HUTUBS head (TU Berlin, CC BY 4.0). Every button runs a command-line tool.", { x: 0.7, y: 6.4, w: 8.3, h: 0.5, fontSize: 12, color: C.accent5 });
s.addNotes("About 45 seconds. This is the app a user sees. It is a normal desktop window, no typing of commands. One: pick the first and the second scan, or press Simulated demo if you have no second scan. Two: press a button. Run comparison compares the two files; Simulated scan session makes two scan files first. Three: the coloured banner is the quality verdict: green pass, orange warn, red fail, always with the reason. Four: the number cards show the noise floor and the largest outward and inward change, each marked above or within the noise floor. Five: the colour map. Six: a short summary in words, with a box underneath to ask a question about this result; buttons open the PDF report and the 3D viewer. For a simulated session, the purple button reveals the change that was hidden in the second scan. The window itself measures nothing: every button runs the same command-line tool, so the window and the command line cannot disagree. If time allows, switch to the live window and press Simulated scan session with the good scanner.");

// 15  Examples of results: the report and the history
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Demo and close" });
label(s, "Results");
s.addText("What you get: a report and a history", { placeholder: "title" });
move("fade", () => {
  card(s, "Report card", 0.7, 1.8, 5.4, 4.4, C.background2, HEX.violet);
  const rH = 3.9, rW = (rH * 1881) / 1429;                                         // report_top.png is 1881 x 1429 px
  pic(s, "report_top.png", { x: 0.7 + (5.4 - rW) / 2, y: 2.05, w: rW, h: rH, objectName: "Top of the PDF report" });
  text(s, "The PDF report: quality checks, heatmap, numbers and a plain-English summary. It always says it is not a medical device.", { x: 0.7, y: 6.3, w: 5.4, h: 0.65, fontSize: 12, color: C.accent5 });
}, { dur: 700, gap: 400 });
move("fade", () => {
  card(s, "History card", 6.4, 1.8, 6.2, 4.4, HEX.white, HEX.violet);
  const hH = 4.1, hW = (hH * 783) / 588;                                          // history_left.png is 783 x 588 px
  pic(s, "history_left.png", { x: 6.4 + (6.2 - hW) / 2, y: 1.95, w: hW, h: hH, objectName: "History chart" });
  text(s, "A history, simulated scans: a swelling grows 1 mm per visit and rises out of the grey noise floor.", { x: 6.4, y: 6.3, w: 6.2, h: 0.65, fontSize: 12, color: C.accent5 });
}, { dur: 700 });
s.addNotes("About 45 seconds. Two more results the app produces. On the left, the first page of the PDF report: a warning that it is a student prototype and not a medical device, the two scans, the quality checks with the reason for each, and further down the colour map and the numbers. On the right, the history of one person over several visits. Here it is simulated: we added a swelling that grows by one millimetre each visit. The grey band is the noise floor. The red line rises out of it, so we can say the change is real, while the blue line stays inside it. Both are simulated scans of the public head.");

// 16  Where it could be used
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Demo and close" });
label(s, "Possible uses");
s.addText("Where this technology could be used", { placeholder: "title" });
const fields = [["icon_medical.png", "Medicine", "Showing where swelling went down after an operation or an injury."],
                ["icon_dental.png", "Dentistry", "Following how a jaw or a cheek changes shape during a treatment."],
                ["icon_cosmetic.png", "Cosmetic surgery", "Comparing before and after in millimetres, with a noise floor."],
                ["icon_sport.png", "Sport and rehabilitation", "Later, other body parts: how an arm or a leg changes over weeks."],
                ["icon_fit.png", "Masks and helmets", "Seeing where a mask, helmet or glasses press on the skin."],
                ["icon_industry.png", "Industry", "The same method compares a part with its design and finds dents or wear."]];
fields.forEach(([icon, h, d], i) => move("fade", () => {
  const x = 0.7 + (i % 3) * 4.1, y = 1.8 + Math.floor(i / 3) * 2.3;
  card(s, `Field ${i + 1} card`, x, y, 3.8, 2.1);
  pic(s, icon, { x: x + 0.25, y: y + 0.25, w: 0.8, h: 0.8, objectName: `Field ${i + 1} icon` });
  text(s, h, { x: x + 1.2, y: y + 0.25, w: 2.45, h: 0.8, fontSize: 19, bold: true, valign: "middle", fontFace: "+mj-lt" });
  text(s, d, { x: x + 0.25, y: y + 1.2, w: 3.35, h: 0.85, fontSize: 14, color: C.accent5 });
}, { dur: 450, gap: 100 }));
move("fade", () => text(s, "Ideas only: none of this has been tested here, and this prototype is not a medical device.", { x: 0.7, y: 6.4, w: 11.9, h: 0.5, fontSize: 16, bold: true, color: C.accent3 }));
s.addNotes("About 50 seconds. Where could this go? Wherever someone wants to see in millimetres how a surface has changed between two visits. In medicine, for example, to show where swelling went down after an operation. In dentistry, to follow how a jaw or cheek changes during a treatment. In cosmetic surgery, to compare before and after. The core of the program is not specific to faces, so later it could handle arms and legs for sport and rehabilitation, and it could show where a mask or helmet presses on the skin. Outside the body, the same comparison finds dents or wear on a part compared with its design. Be clear: these are ideas, not results. I have tested none of them, and this prototype is not a medical device.");

// 17  Limits
s = pres.addSlide({ masterName: "CLOSE_DARK", sectionTitle: "Demo and close" });
s.addText("What this is", { placeholder: "title" });
[["What it is", "A visualization prototype for tracking change on a surface.", C.accent1, HEX.violet],
 ["What it uses", "Simulated scans only, made from a public head database.", C.accent6, HEX.edge],
 ["What it does not do", "It does not diagnose, and the AI never claims a diagnosis.", C.accent2, HEX.fuchsia]].forEach(([h, d, fill, line], i) => move("wipeLeft", () => {
  const x = 0.8 + i * 3.95;
  card(s, `Closing card ${i + 1}`, x, 2.5, 3.7, 2.8, fill, line);
  text(s, h, { x: x + 0.3, y: 2.8, w: 3.1, h: 0.4, fontSize: 17, bold: true, color: C.text1 });
  text(s, d, { x: x + 0.3, y: 3.4, w: 3.1, h: 2.3, fontSize: 22 });
}, { dur: 700, gap: 300 }));
text(s, "Head data: HUTUBS database, Brinkmann et al. (2019), CC BY 4.0, doi 10.14279/depositonce-8487.", { x: 0.8, y: 6.5, w: 11.7, h: 0.3, fontSize: 13, color: C.accent5 });
s.addNotes("About 30 seconds. Close honestly. This is a visualization and tracking prototype. Every scan in it is simulated, because no real repeat scans were available. It does not diagnose anything, and the AI part never claims to. Credit the head data: HUTUBS, TU Berlin, CC BY 4.0. Then take questions.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  for (let n = 1; n <= pres.slides.length; n++) {                                   // transitions: a push where a new part starts, a slow fade at the end
    const m = (MOTION[n] ??= { groups: [] });
    m.transition = [4, 9, 14].includes(n) ? "push" : n === pres.slides.length ? "fadeSlow" : "fade";   // first slide of each section
  }
  await addMotion(OUT, MOTION);
  console.log("written", OUT);
})();
