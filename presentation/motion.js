// Adds slide transitions and entrance animations to a finished .pptx. pptxgenjs cannot write either, so this edits
// the slide XML directly (a .pptx is a zip of XML files). Used by build_deck.js after the deck is written.
//
//   await addMotion(file, { 4: { transition: "push", groups: [{ names: ["Chart card"], effect: "fade", dur: 500 }] } })
//
// groups play one after the other, on their own right after the slide appears (no clicks needed while talking);
// every shape of a group appears together. A shape is found by the objectName it was given in build_deck.js.
const JSZip = require("jszip");
const fs = require("fs");

// effect -> [PowerPoint preset id, preset subtype, animEffect filter]
const FX = { fade: [10, 0, "fade"], wipeLeft: [22, 8, "wipe(left)"], wipeBottom: [22, 4, "wipe(down)"] };
// transitions use only the original (PowerPoint 2007) elements, so every version of PowerPoint reads them
const TRANSITIONS = { fade: '<p:transition spd="med"><p:fade/></p:transition>', fadeSlow: '<p:transition spd="slow"><p:fade/></p:transition>',
                      push: '<p:transition spd="med"><p:push dir="l"/></p:transition>' };

function timing(groups, ids) {
  let n = 3;                                              // 1 = root, 2 = main sequence, 3 = the auto-start group
  let start = 300;                                        // ms after the slide appears
  const middle = groups.map((g) => {
    const [preset, sub, filter] = FX[g.effect];
    const dur = g.dur || 500;
    const midId = ++n;
    const effects = g.names.map((name, k) => {
      const spid = ids[name];
      if (spid === undefined) throw new Error(`motion: no shape named "${name}" on this slide`);
      const [e, set, anim] = [++n, ++n, ++n];
      return `<p:par><p:cTn id="${e}" presetID="${preset}" presetClass="entr" presetSubtype="${sub}" fill="hold" nodeType="${k === 0 ? "afterEffect" : "withEffect"}">` +
        `<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>` +
        `<p:set><p:cBhvr><p:cTn id="${set}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn><p:tgtEl><p:spTgt spid="${spid}"/></p:tgtEl>` +
        `<p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr><p:to><p:strVal val="visible"/></p:to></p:set>` +
        `<p:animEffect transition="in" filter="${filter}"><p:cBhvr><p:cTn id="${anim}" dur="${dur}"/><p:tgtEl><p:spTgt spid="${spid}"/></p:tgtEl></p:cBhvr></p:animEffect>` +
        `</p:childTnLst></p:cTn></p:par>`;
    }).join("");
    const xml = `<p:par><p:cTn id="${midId}" fill="hold"><p:stCondLst><p:cond delay="${start}"/></p:stCondLst><p:childTnLst>${effects}</p:childTnLst></p:cTn></p:par>`;
    start += dur + (g.gap ?? 150);
    return xml;
  }).join("");
  return `<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>` +
    `<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>` +
    `<p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>${middle}</p:childTnLst></p:cTn></p:par>` +
    `</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>` +
    `<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq></p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>`;
}

async function addMotion(file, slides) {
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  for (const [num, m] of Object.entries(slides)) {
    const part = `ppt/slides/slide${num}.xml`;
    let xml = await zip.file(part).async("string");
    const ids = {};
    for (const mt of xml.matchAll(/<p:cNvPr id="(\d+)" name="([^"]*)"/g)) ids[mt[2]] = mt[1];
    const add = (m.transition ? TRANSITIONS[m.transition] : "") + (m.groups && m.groups.length ? timing(m.groups, ids) : "");
    if (xml.includes("<p:transition") || xml.includes("<p:timing")) throw new Error(`${part} already has motion`);
    xml = xml.replace("</p:sld>", add + "</p:sld>");                 // schema order: cSld, clrMapOvr, transition, timing
    zip.file(part, xml);
  }
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

module.exports = { addMotion };
