// Adds slide transitions and entrance animations to a finished .pptx. pptxgenjs cannot write either, so this edits
// the slide XML directly (a .pptx is a zip of XML files). Used by build_deck.js after the deck is written.
//
//   await addMotion(file, { 4: { transition: "push", groups: [
//     { names: ["Chart card"], effect: "fade", dur: 500 },                                       // shapes appear together
//     { names: ["Bumps chart"], effect: "wipeBottom", chart: { by: "category", count: 4 } },     // a chart, one category at a time
//   ] } })
//
// groups play one after the other, on their own right after the slide appears (no clicks needed while talking).
// A shape is found by the objectName it was given in build_deck.js.
// A chart group first shows the axes and legend, then one step per category (bars grow) or per series (a line is
// drawn), the same as "Effect Options > By Category / By Series" in PowerPoint.
const JSZip = require("jszip");
const fs = require("fs");

// effect -> [PowerPoint preset id, preset subtype, animEffect filter]
const FX = { fade: [10, 0, "fade"], wipeLeft: [22, 8, "wipe(left)"], wipeBottom: [22, 4, "wipe(down)"] };
// transitions use only the original (PowerPoint 2007) elements, so every version of PowerPoint reads them
const TRANSITIONS = { fade: '<p:transition spd="med"><p:fade/></p:transition>', fadeSlow: '<p:transition spd="slow"><p:fade/></p:transition>',
                      push: '<p:transition spd="med"><p:push dir="l"/></p:transition>' };
// chart build steps: -3 = axes, grid and legend, -4 = "all", 0.. = one category or series
const CHART_EL = (si, ci, step) => `<a:chart seriesIdx="${si}" categoryIdx="${ci}" bldStep="${step}"/>`;

// One unit = shapes (or chart parts) that start together: { targets: [{ spid, el }], effect, dur, gap, grp }
function unitsOf(g, ids) {
  const spid = (name) => {
    if (ids[name] === undefined) throw new Error(`motion: no shape named "${name}" on this slide`);
    return ids[name];
  };
  const dur = g.dur || 500, gap = g.gap ?? 150;
  if (!g.chart) return [{ targets: g.names.map((n) => ({ spid: spid(n) })), effect: g.effect, dur, gap }];
  const id = spid(g.names[0]), by = g.chart.by;
  const units = [{ targets: [{ spid: id, el: CHART_EL(-3, -3, "gridLegend") }], effect: "fade", dur: 400, gap: 100, grp: true }];
  for (let i = 0; i < g.chart.count; i++) {
    units.push({ targets: [{ spid: id, el: by === "category" ? CHART_EL(-4, i, "category") : CHART_EL(i, -4, "series") }],
                 effect: g.effect, dur: g.chart.dur || 700, gap: g.chart.gap ?? 250, grp: true });
  }
  units[units.length - 1].gap = gap;                       // the group's own gap after its last step
  units.chartBuild = { spid: id, by };
  return units;
}

// Looping background motion ("repeat until end of slide", out and back with easing at both ends, so it never jerks):
//   path:  the shape follows a motion path given in shares of the slide size, e.g. "M 0 0 C 0.04 -0.05 0.1 -0.04 0.12 0.02 E"
//          (curves make it float instead of sliding in a line)
//   pulse: the shape's opacity goes from 100 % down to `to` per cent and back
// Adding ptsTypes or rCtr to a path made PowerPoint call the file corrupt: leave them out.
function motion(a, b, loop, tgt) {
  const names = `<p:attrNameLst><p:attrName>ppt_x</p:attrName><p:attrName>ppt_y</p:attrName></p:attrNameLst>`;
  return `<p:animMotion origin="layout" path="${a.path}" pathEditMode="relative"><p:cBhvr><p:cTn id="${b}" ${loop}/>${tgt}${names}</p:cBhvr></p:animMotion>`;
}
function pulse(a, b, loop, tgt) {
  return `<p:anim calcmode="lin" valueType="num"><p:cBhvr><p:cTn id="${b}" ${loop}/>${tgt}<p:attrNameLst><p:attrName>style.opacity</p:attrName></p:attrNameLst></p:cBhvr>` +
    `<p:tavLst><p:tav tm="0"><p:val><p:fltVal val="1"/></p:val></p:tav><p:tav tm="100000"><p:val><p:fltVal val="${a.to / 100}"/></p:val></p:tav></p:tavLst></p:anim>`;
}

function ambientXml(list, ids, nextId) {
  return list.map((a) => {
    const spid = ids[a.name];
    if (spid === undefined) throw new Error(`motion: no shape named "${a.name}" on this slide`);
    const [e, b, mid] = [nextId(), nextId(), nextId()];
    const loop = `dur="${a.dur}" autoRev="1" repeatCount="indefinite" accel="50000" decel="50000" fill="hold"`;
    const tgt = `<p:tgtEl><p:spTgt spid="${spid}"/></p:tgtEl>`;
    const body = a.kind === "pulse" ? pulse(a, b, loop, tgt) : motion(a, b, loop, tgt);
    const [preset, cls] = a.kind === "pulse" ? [9, "emph"] : [0, "path"];
    return `<p:par><p:cTn id="${mid}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>` +
      `<p:par><p:cTn id="${e}" presetID="${preset}" presetClass="${cls}" presetSubtype="0" fill="hold" nodeType="withEffect"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>${body}</p:childTnLst></p:cTn></p:par>` +
      `</p:childTnLst></p:cTn></p:par>`;
  }).join("");
}

function timing(groups, ids, ambient = []) {
  let n = 3;                                              // 1 = root, 2 = main sequence, 3 = the auto-start group
  let start = 300;                                        // ms after the slide appears
  const builds = [];
  const loops = ambientXml(ambient, ids, () => ++n);
  const middle = groups.flatMap((g) => {
    const units = unitsOf(g, ids);
    if (units.chartBuild) builds.push(units.chartBuild);
    return units;
  }).map((u) => {
    const [preset, sub, filter] = FX[u.effect];
    const midId = ++n;
    const effects = u.targets.map((t, k) => {
      const [e, set, anim] = [++n, ++n, ++n];
      const tgt = t.el ? `<p:spTgt spid="${t.spid}"><p:graphicEl>${t.el}</p:graphicEl></p:spTgt>` : `<p:spTgt spid="${t.spid}"/>`;
      return `<p:par><p:cTn id="${e}" presetID="${preset}" presetClass="entr" presetSubtype="${sub}" fill="hold"${u.grp ? ' grpId="0"' : ""} nodeType="${k === 0 ? "afterEffect" : "withEffect"}">` +
        `<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>` +
        `<p:set><p:cBhvr><p:cTn id="${set}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn><p:tgtEl>${tgt}</p:tgtEl>` +
        `<p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr><p:to><p:strVal val="visible"/></p:to></p:set>` +
        `<p:animEffect transition="in" filter="${filter}"><p:cBhvr><p:cTn id="${anim}" dur="${u.dur}"/><p:tgtEl>${tgt}</p:tgtEl></p:cBhvr></p:animEffect>` +
        `</p:childTnLst></p:cTn></p:par>`;
    }).join("");
    const xml = `<p:par><p:cTn id="${midId}" fill="hold"><p:stCondLst><p:cond delay="${start}"/></p:stCondLst><p:childTnLst>${effects}</p:childTnLst></p:cTn></p:par>`;
    start += u.dur + u.gap;
    return xml;
  }).join("");
  const bld = builds.length ? `<p:bldLst>${builds.map((b) => `<p:bldGraphic spid="${b.spid}" grpId="0"><p:bldSub><a:bldChart bld="${b.by}"/></p:bldSub></p:bldGraphic>`).join("")}</p:bldLst>` : "";
  return `<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>` +
    `<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>` +
    `<p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>${loops}${middle}</p:childTnLst></p:cTn></p:par>` +
    `</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>` +
    `<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq></p:childTnLst></p:cTn></p:par></p:tnLst>${bld}</p:timing>`;
}

async function addMotion(file, slides) {
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  for (const [num, m] of Object.entries(slides)) {
    const part = `ppt/slides/slide${num}.xml`;
    let xml = await zip.file(part).async("string");
    const ids = {};
    for (const mt of xml.matchAll(/<p:cNvPr id="(\d+)" name="([^"]*)"/g)) ids[mt[2]] = mt[1];
    const animated = (m.groups && m.groups.length) || (m.ambient && m.ambient.length);
    const add = (m.transition ? TRANSITIONS[m.transition] : "") + (animated ? timing(m.groups || [], ids, m.ambient || []) : "");
    if (xml.includes("<p:transition") || xml.includes("<p:timing")) throw new Error(`${part} already has motion`);
    xml = xml.replace("</p:sld>", add + "</p:sld>");                 // schema order: cSld, clrMapOvr, transition, timing
    zip.file(part, xml);
  }
  await dedupeMedia(zip);
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

// pptxgenjs stores a picture again for every slide that uses it (the moving background alone is 2 pictures x 16 slides).
// Identical files are merged: every relationship that pointed at a copy points at the first one, and the copies are dropped.
async function dedupeMedia(zip) {
  const crypto = require("crypto");
  const first = {}, rename = {};
  for (const name of Object.keys(zip.files).filter((n) => n.startsWith("ppt/media/"))) {
    const hash = crypto.createHash("sha1").update(await zip.file(name).async("nodebuffer")).digest("hex") + name.slice(name.lastIndexOf("."));
    if (first[hash]) rename[name.split("/").pop()] = first[hash].split("/").pop();
    else first[hash] = name;
  }
  for (const rels of Object.keys(zip.files).filter((n) => n.endsWith(".rels"))) {
    let xml = await zip.file(rels).async("string");
    const fixed = xml.replace(/Target="([^"]*\/media\/)([^"]+)"/g, (m, dir, f) => (rename[f] ? `Target="${dir}${rename[f]}"` : m));
    if (fixed !== xml) zip.file(rels, fixed);
  }
  for (const dup of Object.keys(rename)) zip.remove("ppt/media/" + dup);
}

module.exports = { addMotion };
