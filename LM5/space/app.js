import { Generator, V, buildRequest, decodeSong } from "./lm5.js";
import { RemiDecoder, toMidiBytes } from "./remi.js";

const $ = (id) => document.getElementById(id);
const status = (t) => ($("status").textContent = t);
const progress = (f) => ($("prog").style.width = `${Math.round(f * 100)}%`);
const tick = () => new Promise((r) => setTimeout(r, 0));

// ---- controls ----
const KEYS = V.KEYS.filter((k) => k !== "none"), TSIGS = V.TIMESIGS.filter((t) => t !== "other");
$("key").innerHTML = KEYS.map((k) => `<option>${k}</option>`).join("");
$("ts").innerHTML = TSIGS.map((k) => `<option>${k}</option>`).join("");
const DEFAULT_INST = ["DRUMS", "Bass", "Guitar", "Piano"];
$("inst").innerHTML = V.FAMILIES.map((f) => `<label><input type="checkbox" value="${f}" ${DEFAULT_INST.includes(f) ? "checked" : ""}>${f === "DRUMS" ? "Drums" : f}</label>`).join("");
for (const [id, out] of [["bpm", "bpmOut"], ["den", "denOut"], ["blk", "blkOut"], ["tmp", "tmpOut"]]) $(id).oninput = () => ($(out).textContent = $(id).value);
const picked = () => [...document.querySelectorAll("#inst input:checked")].map((i) => i.value);
function refreshLead() {
  const cur = $("lead").value, c = picked().filter((f) => f !== "Bass" && f !== "DRUMS");
  $("lead").innerHTML = `<option value="">Automatic</option>` + c.map((f) => `<option>${f}</option>`).join("");
  if (c.includes(cur)) $("lead").value = cur;
}
$("inst").onchange = refreshLead; refreshLead();

// ---- models + tokenizer (lazy, one session per variant) ----
let decoder = null;
function loadScript(src) { return new Promise((res, rej) => { const s = document.createElement("script"); s.src = src; s.onload = res; s.onerror = rej; document.head.append(s); }); }
async function fetchBytes(url, label, quiet) {
  const r = await fetch(url);
  const total = +r.headers.get("content-length") || 0, reader = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; if (total && !quiet) { progress(got / total); status(`${label} ${(got / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB`); } }
  const out = new Uint8Array(got); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
let ortP = null;
const ensureOrt = () => (ortP ||= (async () => {
  await loadScript("ort.wasm.min.js");
  ort.env.wasm.wasmPaths = "./";
  ort.env.wasm.numThreads = 1; // single thread: works without cross-origin isolation
  decoder = new RemiDecoder(await (await fetch("tokenizer.json")).json());
})().catch((e) => { ortP = null; throw e; }));
const gens = {}, genP = {};
const ensureModel = (v) => (genP[v] ||= (async () => {
  await ensureOrt();
  const bytes = await fetchBytes(`lm5_${v}_step_fp16.onnx`, `Downloading LM 5 ${v}`);
  status(`Starting LM 5 ${v}...`);
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  gens[v] = new Generator(ort, session);
})().catch((e) => { genP[v] = null; throw e; }));

// ---- piano roll ----
const PALETTE = ["#5b5bd6", "#e5484d", "#30a46c", "#f5a524", "#0ea5e9", "#d6409f", "#8e4ec6", "#12a594", "#ab6400", "#6e56cf"];
const colorOf = (tr) => (tr.isDrum ? "#8b8d98" : PALETTE[(tr.program >> 3) % PALETTE.length]);
const famName = (tr) => (tr.isDrum ? "Drums" : V.FAMILIES[tr.program >> 3]);
let score = null, rollImg = null, endTick = 1;
function drawRoll() {
  const c = $("roll"), g = c.getContext("2d"), W = c.width, Hh = c.height;
  const css = getComputedStyle(document.body);
  g.fillStyle = css.getPropertyValue("--bg"); g.fillRect(0, 0, W, Hh);
  if (!score) return;
  const pitched = score.tracks.filter((t) => !t.isDrum), drums = score.tracks.filter((t) => t.isDrum);
  endTick = 1; let lo = 127, hi = 0;
  for (const t of score.tracks) for (const n of t.notes) { endTick = Math.max(endTick, n.t + n.d); if (!t.isDrum) { lo = Math.min(lo, n.p); hi = Math.max(hi, n.p); } }
  if (hi < lo) { lo = 40; hi = 80; }
  lo -= 2; hi += 2;
  const hasDrumNotes = drums.some((t) => t.notes.length);
  const drumH = hasDrumNotes ? 70 : 0, top = 8, bot = Hh - drumH - (drumH ? 6 : 0);
  const x = (t) => (t / endTick) * (W - 4) + 2, y = (p) => top + (1 - (p - lo) / (hi - lo + 1)) * (bot - top);
  // bar lines every 4 bars (block borders)
  const blockTicks = V.BLOCK_BARS * score.tpq * 4 * score.timesigs[0].num / score.timesigs[0].den;
  g.strokeStyle = css.getPropertyValue("--line"); g.lineWidth = 1;
  for (let t = blockTicks; t < endTick; t += blockTicks) { g.beginPath(); g.moveTo(x(t), 0); g.lineTo(x(t), Hh); g.stroke(); }
  g.globalAlpha = 0.85;
  for (const t of pitched) { g.fillStyle = colorOf(t); const h = Math.max(2, (bot - top) / (hi - lo + 1) - 0.5); for (const n of t.notes) g.fillRect(x(n.t), y(n.p), Math.max(1.5, x(n.t + n.d) - x(n.t)), h); }
  if (hasDrumNotes) {
    const dn = drums.flatMap((t) => t.notes.map((n) => n.p)), dl = Math.min(...dn), dh = Math.max(...dn);
    g.fillStyle = colorOf(drums[0]);
    for (const t of drums) for (const n of t.notes) g.fillRect(x(n.t), Hh - drumH + (1 - (n.p - dl) / (dh - dl + 1)) * (drumH - 4), 2, 4);
  }
  g.globalAlpha = 1;
  rollImg = g.getImageData(0, 0, W, Hh);
  const seen = new Map(); for (const t of score.tracks) if (t.notes.length) seen.set(`${t.role === "LEAD" ? "Lead: " : ""}${famName(t)}`, colorOf(t));
  $("legend").innerHTML = [...seen].map(([n, col]) => `<span><i style="background:${col}"></i>${n}</span>`).join("");
}
function drawCursor(frac) {
  if (!rollImg) return;
  const c = $("roll"), g = c.getContext("2d");
  g.putImageData(rollImg, 0, 0);
  g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--fg") || "#000";
  g.fillRect(2 + frac * (c.width - 4), 0, 2, c.height);
}

// ---- generate ----
const results = {}; // variant -> {score, midi, info}
let shown = null, midiUrl = null, busy = false;
function show(v) {
  stopPlayback();
  shown = v; const r = results[v];
  score = r.score; midiBytes = r.midi; drawRoll();
  if (midiUrl) URL.revokeObjectURL(midiUrl);
  midiUrl = URL.createObjectURL(new Blob([r.midi], { type: "audio/midi" }));
  $("dl").href = midiUrl; $("dl").download = `lm5_${v}_seed${r.seed}.mid`; $("dl").classList.remove("disabled");
  $("play").disabled = false;
  $("viewA").classList.toggle("on", v === "A"); $("viewB").classList.toggle("on", v === "B");
  status(r.info);
}
$("viewA").onclick = () => results.A && show("A");
$("viewB").onclick = () => results.B && show("B");
let midiBytes = null;
$("go").onclick = async () => {
  if (busy) return;
  const fams = picked();
  if (!fams.length) { status("Pick at least one instrument."); return; }
  if (fams.length > V.N_PARTS) { status(`Pick at most ${V.N_PARTS} instruments.`); return; }
  busy = true; $("go").disabled = true; $("play").disabled = true; stopPlayback();
  try {
    const which = $("var").value === "AB" ? ["A", "B"] : [$("var").value];
    const seed = $("seed").value === "" ? Math.floor(Math.random() * 1e6) : +$("seed").value;
    const base = { tempo: +$("bpm").value, timeSig: $("ts").value, key: $("key").value, density: +$("den").value, families: fams, leadFamily: $("lead").value || null };
    for (const v of which) {
      await ensureModel(v);
      const { meta, prefix } = buildRequest({ ...base, variant: v });
      const t0 = performance.now();
      let r;
      for (let attempt = 0; attempt < 3; attempt++) { // a few seeds end instantly; retry quietly
        r = await gens[v].generate({ prefix, nBlocks: +$("blk").value, temp: +$("tmp").value, seed: seed + attempt,
          onProgress: async (i, n, ends) => { progress(i / n); status(`LM 5 ${v}: writing... ${i} tokens, ${ends} / ${$("blk").value} blocks`); await tick(); } });
        if (r.ids.length - prefix.length >= 150) break;
      }
      const sc = decodeSong(r.ids, v, decoder, meta.parts);
      const notes = sc.tracks.reduce((s, t) => s + t.notes.length, 0);
      if (!notes) { status(`LM 5 ${v}: that seed did not produce usable music. Try another seed.`); continue; }
      const qpm = sc.tempos[0].qpm, secs = (Math.max(...sc.tracks.flatMap((t) => t.notes.map((n) => n.t + n.d))) / sc.tpq) * (60 / qpm);
      const got = sc.tracks.filter((t) => t.notes.length).map((t) => `${t.role === "LEAD" ? "lead " : ""}${t.isDrum ? "Drums" : t.family}`).join(", ");
      const missing = sc.tracks.filter((t) => !t.notes.length).length;
      results[v] = { score: sc, midi: toMidiBytes(sc), seed,
        info: `LM 5 ${v} · ${((performance.now() - t0) / 1000).toFixed(1)} s · seed ${seed} · ${r.ids.length - prefix.length} tokens, ${r.blocks} blocks${r.windowFull ? " (window full)" : ""} · ${notes} notes · about ${secs.toFixed(0)} s at ${qpm.toFixed(0)} BPM\nAsked: ${meta.tempo} BPM (grid), ${meta.timeSig}, ${meta.key}, ${fams.map((f) => (f === "DRUMS" ? "Drums" : f)).join(" + ")}\nParts with notes: ${got}${missing ? ` (${missing} requested part${missing > 1 ? "s" : ""} stayed silent)` : ""}` };
      show(v);
    }
    $("viewrow").hidden = !(results.A && results.B && which.length === 2);
    progress(1);
  } catch (e) { console.error(e); status("Something went wrong: " + e.message); }
  finally { busy = false; $("go").disabled = false; }
};

// ---- playback (SpessaSynth + GeneralUser GS, loaded on first Play) ----
let ctx = null, synth = null, seq = null, raf = 0, loadedBytes = null;
function stopPlayback() { if (seq) seq.pause(); cancelAnimationFrame(raf); $("play").textContent = "Play"; }
let sfP = null, synthP = null;
const sfBytes = (quiet) => (sfP ||= fetchBytes("GeneralUser-GS.sf2", "Downloading the instrument sounds", quiet).catch((e) => { sfP = null; throw e; }));
const ensureSynth = () => (synthP ||= loadSynth().catch((e) => { synthP = null; synth = null; throw e; }));
async function loadSynth() {
  const { WorkletSynthesizer, Sequencer } = await import("./spessasynth_lib.js");
  ctx = new AudioContext();
  await ctx.audioWorklet.addModule("spessasynth_processor.min.js");
  const sf = await sfBytes(false);
  synth = new WorkletSynthesizer(ctx);
  await synth.soundBankManager.addSoundBank(sf.buffer, "main");
  await synth.isReady;
  synth.connect(ctx.destination);
  seq = new Sequencer(synth);
  seq.loopCount = 0;
}
function loop() {
  const d = seq.duration || 1;
  drawCursor(Math.min(1, seq.currentTime / d));
  if (seq.paused || seq.currentTime >= d - 0.05) { if (!seq.paused) seq.pause(); $("play").textContent = "Play"; return; }
  raf = requestAnimationFrame(loop);
}
$("play").onclick = async () => {
  try {
    if (seq && !seq.paused && loadedBytes === midiBytes) { stopPlayback(); return; }
    $("play").disabled = true;
    if (!seq) { $("play").textContent = "Loading sounds..."; status("Loading the instrument sounds (32 MB). Playback starts as soon as they're ready."); }
    await ensureSynth(); await ctx.resume();
    if (loadedBytes !== midiBytes) { seq.loadNewSongList([{ binary: midiBytes.slice().buffer }]); loadedBytes = midiBytes; await tick(); }
    else if (seq.currentTime >= (seq.duration || 1) - 0.1) seq.currentTime = 0;
    seq.play(); $("play").textContent = "Pause"; progress(0); status("Playing.");
    raf = requestAnimationFrame(loop);
  } catch (e) { console.error(e); status("Playback failed: " + e.message); }
  finally { $("play").disabled = false; if (!seq || seq.paused) $("play").textContent = "Play"; }
};
drawRoll();
// quiet preload of the default model (B) and the sounds so the first Generate is quick
ensureModel("B").then(() => { status("LM 5 B is ready. Pick your instruments and press Generate (A downloads on first use)."); sfBytes(true).catch(() => {}); }).catch((e) => status("Model failed to load: " + e.message + ". Press Generate to retry."));
