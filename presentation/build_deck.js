// Builds presentation/face_scan.pptx (10 slides, about 10 minutes, non-expert audience).
//   cd presentation && node build_deck.js
// Every number in a chart comes from the result files in ../results, so the deck follows the project;
// the few numbers typed here (alignment error) say where they come from. Edit the text below, rebuild.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL_DIR + "/scripts/apply_theme.js");

const ROOT = path.join(__dirname, "..");
const ASSETS = path.join(__dirname, "assets");
const OUT = path.join(__dirname, "face_scan.pptx");
const R = (f) => JSON.parse(fs.readFileSync(path.join(ROOT, f), "utf8"));

// ---- theme: one place for colours and fonts -------------------------------------------------------------
const THEME = {
  name: "Face change",
  headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "16232B", lt1: "FFFFFF", dk2: "0F5A58", lt2: "EEF4F3",
            accent1: "0F766E", accent2: "E8710A", accent3: "2166AC", accent4: "B2182B", accent5: "5B6770", accent6: "8FB8B4",
            hlink: "0F766E", folHlink: "5B6770" },
};
const HEX = { teal: "0F766E", orange: "E8710A", grid: "D5E0DE", muted: "5B6770", ink: "16232B", tint: "EEF4F3" };

// ---- data from the result files -------------------------------------------------------------------------
const sweep = R("results/noise_sweep/summary.json").pooled;                     // 5 heads, 60 bumps per height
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

// ---- layouts ----------------------------------------------------------------------------------------------
pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.6, w: 7.4, h: 1.9, fontSize: 46, bold: true, color: C.background1, align: "left", valign: "top" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.75, w: 7.2, h: 1.1, fontSize: 22, color: C.background2, align: "left", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CLOSE_DARK", background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.8, w: 11.7, h: 1.3, fontSize: 40, bold: true, color: C.background1, align: "left", valign: "middle" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 0.4, w: 11.9, h: 1.1, fontSize: 34, bold: true, color: C.text1, align: "left", valign: "middle" }, text: "" } },
    { text: { text: "Face change detection  |  student prototype  |  not a medical device",
              options: { x: 0.7, y: 7.02, w: 9, h: 0.3, fontSize: 11, color: C.accent5, margin: 0, align: "left" } } },
  ],
  slideNumber: { x: 12.1, y: 7.02, w: 0.5, h: 0.3, fontSize: 11, color: C.accent5, align: "right" },
});

// ---- small helpers ----------------------------------------------------------------------------------------
const card = (s, name, x, y, w, h, fill = C.background2) =>
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: HEX.grid, width: 0.75 }, objectName: name });
const badge = (s, name, n, x, y, d = 0.62, fill = C.accent1) => {
  s.addShape(pres.ShapeType.ellipse, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0.5 }, objectName: name + " circle" });
  s.addText(String(n), { x, y, w: d, h: d, fontSize: 22, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: name + " number" });
};
const text = (s, str, o) => s.addText(str, { isTextBox: true, margin: 0, valign: "top", color: C.text1, fontSize: 18, ...o });
const credit = (s, str) => text(s, str, { x: 0.7, y: 6.68, w: 11.9, h: 0.3, fontSize: 11, color: C.accent5 });
const chartBase = {
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelFontSize: 14, valAxisLabelFontSize: 12, legendFontSize: 14, dataLabelFontSize: 14, titleFontSize: 16, titleColor: HEX.ink,
  catAxisLabelColor: HEX.ink, valAxisLabelColor: HEX.muted, valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" },
  showTitle: false, valAxisMinVal: 0, valAxisMaxVal: 112, valAxisMajorUnit: 25, valAxisLabelFormatCode: '0"%"',   // headroom for the labels
};
// chart titles are separate text boxes: a title inside the chart collided with the data labels at 100%
const chartTitle = (s, str, x, w) => text(s, str, { x, y: 1.75, w, h: 0.4, fontSize: 17, bold: true, color: C.accent5 });

// =============================================================================================================
// 1  Title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
s.addText("Spotting tiny changes in a 3D face scan", { placeholder: "title" });
s.addText("A student prototype that shows where a face surface moved, and how sure it is", { placeholder: "body" });
s.addShape(pres.ShapeType.roundRect, { x: 0.8, y: 5.1, w: 2.9, h: 0.46, rectRadius: 0.23, fill: { color: C.text1 }, line: { color: C.accent2, width: 1.5 }, objectName: "Not a medical device pill" });
s.addText("Not a medical device", { x: 0.8, y: 5.1, w: 2.9, h: 0.46, fontSize: 15, bold: true, color: C.accent2, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "Not a medical device text" });
text(s, "Ahmed Belgacem  |  Applied IT  |  2026", { x: 0.8, y: 6.1, w: 6, h: 0.35, fontSize: 16, color: C.accent6 });
card(s, "Heatmap card", 8.75, 0.7, 3.95, 6.1, C.background1);
const frontH = 5.5, frontW = (frontH * 360) / 672;                                  // the picture keeps its own proportions
s.addImage({ path: path.join(ASSETS, "heatmap_front.png"), x: 8.75 + (3.95 - frontW) / 2, y: 0.7 + (6.1 - frontH) / 2, w: frontW, h: frontH, objectName: "Heatmap, front view" });
text(s, "Head scan: HUTUBS database (TU Berlin, CC BY 4.0). The change shown is simulated.", { x: 0.8, y: 6.95, w: 7.6, h: 0.3, fontSize: 11, color: C.accent6 });
s.addNotes("About 30 seconds. Say: This project looks at two 3D scans of the same face, taken at different times, and shows where the surface moved. The red and blue spots on the right are the answer the tool gives: red means the surface moved outward, blue means inward. Say clearly that this is a student prototype, never a medical device, and that the change in this picture is simulated.");

// 2  The problem
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("Two scans of one face never match exactly", { placeholder: "title" });
const reasons = [["The head is in a slightly different position", "Even a small turn or shift moves every point of the surface."],
                 ["The scanner adds measurement noise", "Every point is a little off, and nobody knows by how much for a given scanner."],
                 ["The change we look for is tiny", "A few millimetres: about the thickness of a coin."]];
reasons.forEach(([h, d], i) => {
  const y = 1.85 + i * 1.55;
  card(s, `Reason ${i + 1} card`, 0.7, y, 6.7, 1.35);
  badge(s, `Reason ${i + 1}`, i + 1, 0.95, y + 0.37);
  text(s, h, { x: 1.9, y: y + 0.2, w: 5.3, h: 0.45, fontSize: 20, bold: true });
  text(s, d, { x: 1.9, y: y + 0.68, w: 5.3, h: 0.6, fontSize: 16, color: C.accent5 });
});
s.addShape(pres.ShapeType.roundRect, { x: 7.9, y: 1.85, w: 4.7, h: 4.45, rectRadius: 0.12, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0.5 }, objectName: "Question card" });
text(s, "The question", { x: 8.3, y: 2.2, w: 3.9, h: 0.4, fontSize: 16, bold: true, color: C.background2 });
text(s, "Is a 2 mm difference a real change, or only noise?", { x: 8.3, y: 2.75, w: 3.9, h: 2.4, fontSize: 30, bold: true, color: C.background1, fontFace: "+mj-lt" });
text(s, "This tool tries to answer, and to say how sure it is.", { x: 8.3, y: 5.2, w: 3.9, h: 0.8, fontSize: 16, color: C.background2 });
s.addNotes("About 1 minute. Explain in plain words: if you scan a person twice, the two scans differ for boring reasons: the head is not in exactly the same position, and the scanner is never perfectly accurate. The change we want to find may be only a few millimetres. So the real question is not 'is there a difference', there always is, but 'is it bigger than the noise'. That one question drives the whole project.");

// 3  How it works
pres.addSection({ title: "Method" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("Four steps from two scans to an answer", { placeholder: "title" });
const steps = [["Line up", "Match the two scans on parts that rarely change: the forehead and the ears."],
               ["Measure", "For every point, how far did the surface move, outward or inward?"],
               ["Judge", "Compare with the noise floor: the biggest change we see when nothing changed."],
               ["Report", "A colour map, a PDF, and a plain-English summary."]];
steps.forEach(([h, d], i) => {
  const x = 0.7 + i * 3.05;
  card(s, `Step ${i + 1} card`, x, 1.95, 2.75, 3.75);
  badge(s, `Step ${i + 1}`, i + 1, x + 0.25, 2.2, 0.7, i === 2 ? C.accent2 : C.accent1);
  text(s, h, { x: x + 0.25, y: 3.15, w: 2.3, h: 0.5, fontSize: 26, bold: true, fontFace: "+mj-lt" });
  text(s, d, { x: x + 0.25, y: 3.8, w: 2.3, h: 1.8, fontSize: 18, color: C.accent5 });
  if (i < 3) s.addShape(pres.ShapeType.rightArrow, { x: x + 2.78, y: 3.65, w: 0.24, h: 0.34, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0.5 }, objectName: `Arrow ${i + 1}` });
});
text(s, "Step 3 is the one that makes the difference: it stops us from calling noise a change.", { x: 0.7, y: 6.0, w: 11.9, h: 0.5, fontSize: 20, bold: true, color: C.accent2 });
s.addNotes("About 1 minute. Walk through the four cards. One: line up the two scans, using the forehead and ears because they hardly change. Two: for every point on the surface, measure how far it moved, outward or inward. Three, the important one: compare each result with the noise floor. The noise floor is the biggest 'change' the tool finds when we deliberately compare a scan with a copy of itself where nothing changed. Anything smaller than that cannot be trusted. Four: produce the colour map, a PDF report and a short summary in plain English.");

// 4  The heatmap
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("The result: a colour map of where the surface moved", { placeholder: "title" });
const hmW = 8.9, hmH = (hmW * 690) / 1612;
s.addImage({ path: path.join(ASSETS, "heatmap_full.png"), x: 0.7, y: 1.9, w: hmW, h: hmH, objectName: "Heatmap, three views" });
text(s, "A real head scan with a simulated change: red = moved outward, blue = moved inward.", { x: 0.7, y: 1.9 + hmH + 0.15, w: hmW, h: 0.6, fontSize: 15, color: C.accent5 });
[[ALIGN.rotation_deg + "°", "alignment error when we undo a known head movement"], [ALIGN.point_mm + " mm", "average point error after lining up"]].forEach(([n, d], i) => {
  const y = 1.9 + i * 2.15;
  card(s, `Stat ${i + 1} card`, 9.95, y, 2.65, 1.95);
  text(s, n, { x: 10.15, y: y + 0.2, w: 2.3, h: 0.8, fontSize: 40, bold: true, color: C.accent1, fontFace: "+mj-lt" });
  text(s, d, { x: 10.15, y: y + 1.0, w: 2.3, h: 0.85, fontSize: 14, color: C.accent5 });
});
credit(s, "Head scan: HUTUBS database (TU Berlin), CC BY 4.0, doi 10.14279/depositonce-8487. The change is simulated.");
s.addNotes("About 1 minute. This is what the tool produces. Three views of the same head: the right side, the front and the left side. Almost the whole surface is pale, which means no change. The red spot is a swelling we added on one cheek, the blue spot a dent on the other. The two numbers on the right show how well step one works: we move a scan by a known amount, ask the tool to undo it, and check how close it gets. It is off by less than a tenth of a degree and a tenth of a millimetre.");

// 5  Known bumps
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("How we test it: bumps of a known size", { placeholder: "title" });
chartTitle(s, "Share of bumps found, by bump height", 0.7, 6.6);
s.addChart(pres.charts.BAR, [{ name: "Bumps found", labels: ["1 mm", "2 mm", "3 mm", "5 mm"], values: ["1", "2", "3", "5"].map((h) => found("independent:0.3", h)) }],
  { ...chartBase, x: 0.7, y: 2.2, w: 6.6, h: 4.3, barDir: "col", chartColors: [HEX.teal], barGapWidthPct: 60,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0"%"', showLegend: false, objectName: "Bumps found chart" });
const bullets = [["Press", "a smooth bump of 1, 2, 3 or 5 mm into a head, at four places"], ["Disturb", "add scanner noise and a random head movement"], ["Check", "does the tool find it, in the right place, in the right direction?"]];
bullets.forEach(([h, d], i) => {
  const y = 1.95 + i * 1.5;
  badge(s, `Test ${i + 1}`, i + 1, 7.8, y + 0.05, 0.55);
  text(s, h, { x: 8.55, y, w: 4.0, h: 0.4, fontSize: 20, bold: true });
  text(s, d, { x: 8.55, y: y + 0.42, w: 4.0, h: 0.9, fontSize: 16, color: C.accent5 });
});
credit(s, `Five heads, ${sweep["independent:0.3"].n["1"]} bumps per height, simulated noise of 0.3 mm per point. 1 mm bumps: ${sweep["independent:0.3"].found["1"]} of ${sweep["independent:0.3"].n["1"]} found.`);
s.addNotes("About 1 minute. How do we know the tool works? We cannot ask a patient to grow a bump, so we make one on the computer. We press a smooth bump of known size, 1 to 5 millimetres, into a head, add scanner noise and a random head movement, and see whether the tool finds it where it should be. From 2 millimetres up it found every bump; for 1 millimetre it found nearly all. But careful: this assumes a particular, fairly gentle kind of noise. The next slide shows what happens when the noise is different.");

// 6  The honest slide
pres.addSection({ title: "Honesty and AI" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Honesty and AI" });
s.addText("The honest part: it depends on the kind of noise", { placeholder: "title" });
const levels = ["0.3", "0.6", "1"];
chartTitle(s, "Share of 1 mm bumps found, as scanner noise grows", 0.7, 7.2);
s.addChart(pres.charts.LINE, [
  { name: "Every point has its own noise", labels: levels.map((l) => Number(l).toFixed(1)), values: levels.map((l) => found("independent:" + l, "1")) },
  { name: "Neighbouring points move together", labels: levels.map((l) => Number(l).toFixed(1)), values: levels.map((l) => found("smooth:" + l, "1")) }],
  { ...chartBase, x: 0.7, y: 2.2, w: 7.2, h: 4.3, chartColors: [HEX.teal, HEX.orange], lineSize: 3, lineDataSymbolSize: 10,
    showValue: true, dataLabelPosition: "t", dataLabelFormatCode: '0"%"', showLegend: true, legendPos: "b",
    showCatAxisTitle: true, catAxisTitle: "Noise of the scanner (mm of error per point)", catAxisTitleFontFace: "+mn-lt", catAxisTitleFontSize: 13, catAxisTitleColor: HEX.muted,
    objectName: "Noise chart" });
card(s, "Message card", 8.3, 1.85, 4.3, 4.65);
text(s, "3×", { x: 8.6, y: 2.05, w: 3.7, h: 1.0, fontSize: 60, bold: true, color: C.accent2, fontFace: "+mj-lt" });
text(s, "higher noise floor when the noise is smooth: neighbouring points move together.", { x: 8.6, y: 3.1, w: 3.7, h: 1.4, fontSize: 19 });
text(s, "We do not know which kind a real scanner has. So we show both, and say so.", { x: 8.6, y: 4.65, w: 3.7, h: 1.6, fontSize: 19, bold: true, color: C.accent1 });
credit(s, "Simulated noise on five heads. The noise floor is the biggest false change seen when nothing changed.");
s.addNotes("About 1 minute, and the most important slide for honesty. The teal line is the gentle kind of noise from the last slide: with more noise the tool finds fewer 1 millimetre bumps. The orange line is a harder kind, where neighbouring points are wrong together, like a slow wave. It is about three times worse: even weak noise of that kind hides most 1 millimetre changes. Real scanners are probably somewhere between. We have no real scans, so we cannot say where. What we can say is: this is the range, and a change smaller than the noise floor should not be reported as real.");

// 7  Learned methods vs simple
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Honesty and AI" });
s.addText("Smarter methods? On 58 heads the simple one won", { placeholder: "title" });
const tasks = ["Finding 1 mm bumps", "Naming the type of change", "Judging scan quality"];
chartTitle(s, "Correct answers, same simulated scans, same questions", 0.7, 8.0);
s.addChart(pres.charts.BAR, [
  { name: "Simple method (a rule we wrote)", labels: tasks, values: [anomalyShare((r) => r.baseline), ctShare("rule"), qlShare("rules")] },
  { name: "Learned neural network", labels: tasks, values: [anomalyShare((r) => r.autoencoder), ctShare("learned"), qlShare("learned")] }],
  { ...chartBase, x: 0.7, y: 2.2, w: 8.0, h: 4.3, barDir: "col", chartColors: [HEX.teal, HEX.orange], barGapWidthPct: 45,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0"%"', showLegend: true, legendPos: "b", objectName: "Simple vs learned chart" });
card(s, "Lesson card", 9.1, 1.85, 3.5, 4.6);
text(s, "The lesson", { x: 9.4, y: 2.1, w: 3.0, h: 0.4, fontSize: 16, bold: true, color: C.accent5 });
text(s, "A clear rule beat the learned model, or tied it. We kept the rule.", { x: 9.4, y: 2.6, w: 3.0, h: 2.0, fontSize: 22, bold: true, color: C.accent1, fontFace: "+mj-lt" });
text(s, "Each head was tested by a network that never saw it.", { x: 9.4, y: 4.75, w: 3.0, h: 1.4, fontSize: 15, color: C.accent5 });
credit(s, "Simulated scans: 3 own heads and 55 HUTUBS heads. A tuned network might do better; ours was not tuned.");
s.addNotes("About 1 minute. We also tried learning-based methods, small neural networks, for three jobs: finding very small bumps, naming the type of change, and judging scan quality. We compared each with a simple rule we wrote ourselves, on the same simulated scans, using 58 different heads, and testing every head with a network that had never seen it. The simple rule won or tied every time. For very small bumps the network was far worse. We did not tune the networks, so I do not claim networks are bad in general; only that here, the clear rule is the better choice, and it can be explained.");

// 8  AI writes, checked
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Honesty and AI" });
s.addText("An AI writes the summary, and its words are checked", { placeholder: "title" });
const flow = [["Numbers", "the measured results"], ["AI writes", "one short paragraph"], ["Checks", "every number and every claim must match"], ["Final text", "the AI's text if it passes, otherwise a fixed sentence"]];
flow.forEach(([h, d], i) => {
  const x = 0.7 + i * 3.05;
  card(s, `Flow ${i + 1} card`, x, 1.9, 2.75, 2.1, i === 2 ? C.accent1 : C.background2);
  text(s, h, { x: x + 0.2, y: 2.1, w: 2.35, h: 0.5, fontSize: 22, bold: true, color: i === 2 ? C.background1 : C.text1, fontFace: "+mj-lt" });
  text(s, d, { x: x + 0.2, y: 2.75, w: 2.35, h: 1.15, fontSize: 17, color: i === 2 ? C.background2 : C.accent5 });
  if (i < 3) s.addShape(pres.ShapeType.rightArrow, { x: x + 2.78, y: 2.8, w: 0.24, h: 0.34, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0.5 }, objectName: `Flow arrow ${i + 1}` });
});
card(s, "Example card", 0.7, 4.4, 7.5, 2.1);
text(s, "A real example", { x: 1.0, y: 4.6, w: 6.9, h: 0.4, fontSize: 16, bold: true, color: C.accent2 });
text(s, "The AI called a 2.5 mm change “within the noise”. It was above the noise floor. The check caught it and the fixed sentence was used instead.", { x: 1.0, y: 5.05, w: 6.9, h: 1.3, fontSize: 20 });
card(s, "Privacy card", 8.55, 4.4, 4.05, 2.1);
text(s, "Privacy", { x: 8.85, y: 4.6, w: 3.5, h: 0.4, fontSize: 16, bold: true, color: C.accent1 });
text(s, "Only numbers are sent, never a scan or an image. A model on this computer is the backup.", { x: 8.85, y: 5.05, w: 3.5, h: 1.3, fontSize: 17 });
s.addNotes("About 1 minute. The report contains one short paragraph in plain English, and an AI language model can write it from the measured numbers. But AI can be wrong, so we do not trust it. Every number in its text must match a measured number, and every claim of the type 'above the noise' or 'within the noise' must match the measurement. It must also not use words like diagnosis. If anything fails, the report uses a fixed sentence instead and says why. The example is real: the AI called a 2.5 millimetre change 'within the noise' when it was above it, and the check threw the text out. Only numbers ever leave the computer, never scans or images, and a model on this laptop is the backup.");

// 9  Demo
pres.addSection({ title: "Demo and close" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Demo and close" });
s.addText("Demo: a simulated scan session", { placeholder: "title" });
const imgW = 5.95;                                                                  // the two crops have different heights
[["good", "Good scanner", "Both changes found at the right cheeks: 2.5 and 1.6 mm (hidden truth: 3 and 2 mm).", C.accent1, 342],
 ["poor", "Poor scanner", "One change is reported far from where it really is. Only the revealed truth shows it.", C.accent2, 386]].forEach(([k, h, d, col, px], i) => {
  const x = 0.7 + i * 6.2;
  text(s, h, { x, y: 1.65, w: imgW, h: 0.45, fontSize: 22, bold: true, color: col, fontFace: "+mj-lt" });
  s.addImage({ path: path.join(ASSETS, `${k}_crop.png`), x, y: 2.2, w: imgW, h: (imgW * px) / 778, objectName: `${h} result` });
  text(s, d, { x, y: 5.3, w: imgW, h: 0.7, fontSize: 16 });
});
card(s, "Batch card", 0.7, 6.1, 11.9, 0.7, C.accent1);
text(s, "Poor scanner, 9 test sessions: 5 of 10 changes reported above the noise floor were in the wrong place.", { x: 1.0, y: 6.1, w: 11.3, h: 0.7, fontSize: 18, bold: true, color: C.background1, valign: "middle" });
s.addNotes("About 1.5 minutes. Switch to the live window if time allows. The button 'Simulated scan session' makes two separate scan files from a head, the way a scanner would, with a hidden change in the second. Press it with 'good scanner' first: the tool finds both changes near the right cheeks and shows the hidden truth next to its answer. Then 'poor scanner': the tool reports a change above its own noise floor, but far from where the real dent is. This is the point of the demo: a noisy scanner can fool the method, and only because this is a simulation can we see it. In a test of 27 sessions, 9 of them with the poor scanner, 5 of the 10 changes reported above the noise floor were in the wrong place. If the live demo fails, these two pictures are the backup.");

// 10 Limits and next
s = pres.addSlide({ masterName: "CLOSE_DARK", sectionTitle: "Demo and close" });
s.addText("What this is, and what comes next", { placeholder: "title" });
card(s, "Is card", 0.8, 2.5, 5.7, 3.4, C.accent1);
text(s, "What it is", { x: 1.15, y: 2.8, w: 5.0, h: 0.4, fontSize: 17, bold: true, color: C.background2 });
text(s, "A visualisation prototype. All scans are simulated. It does not diagnose, and the AI never claims a diagnosis.", { x: 1.15, y: 3.4, w: 5.0, h: 2.3, fontSize: 24, color: C.background1 });
card(s, "Next card", 6.85, 2.5, 5.7, 3.4, C.accent2);
text(s, "Next step", { x: 7.2, y: 2.8, w: 5.0, h: 0.4, fontSize: 17, bold: true, color: C.background1 });
text(s, "Scan one real person twice and measure the real noise floor. Then we know which row of the noise chart applies.", { x: 7.2, y: 3.4, w: 5.0, h: 2.3, fontSize: 24, color: C.background1 });
text(s, "Head data: HUTUBS database, Brinkmann et al. (2019), CC BY 4.0, doi 10.14279/depositonce-8487.", { x: 0.8, y: 6.5, w: 11.7, h: 0.3, fontSize: 13, color: C.accent6 });
s.addNotes("About 1 minute. Close honestly. This is a visualisation and tracking prototype. Every scan in it is simulated, because no real repeat scans were available. It does not diagnose anything, and the AI part never claims to. The most useful next step is simple: scan one real person twice, minutes apart, and measure the real noise floor. That tells us which line of the noise chart is the real one. Credit the head data: HUTUBS, TU Berlin, CC BY 4.0. Then take questions.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written", OUT);
})();
