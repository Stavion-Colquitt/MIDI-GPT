// LM 5 in the browser: request -> control prefix, ONNX KV-cache sampling, block/part decoding, instrument assignment.
// Port of lm5_vocab.py / lm5_generate.py / lm5_tok.decode_song (checked note-by-note against the Python code, see test5.mjs).
export const V = {
  BASE: 8192, VOCAB: 8302, EOT: 2, BLOCK: 2048, BLOCK_BARS: 4,
  TIMESIGS: ["4/4", "3/4", "6/8", "2/4", "12/8", "other"],
  NAMES: ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"],
  FAMILIES: ["Piano", "ChromPerc", "Organ", "Guitar", "Bass", "Strings", "Ensemble", "Brass", "Reed", "Pipe",
    "SynthLead", "SynthPad", "SynthFX", "Ethnic", "Percussive", "SFX", "DRUMS"],
  ROLES: ["DRUMS", "BASS", "CHORD", "LEAD", "OTHER"],
  ROLE_ORDER: ["LEAD", "BASS", "CHORD", "DRUMS", "OTHER"],
  N_PARTS: 8, N_TEMPO: 32, TEMPO_MIN: 40, TEMPO_MAX: 250,
};
V.KEYS = [...V.NAMES.map((n) => `${n} major`), ...V.NAMES.map((n) => `${n} minor`), "none"];
V.TEMPO_VALUES = Array.from({ length: V.N_TEMPO }, (_, i) => Math.round((V.TEMPO_MIN + i * (V.TEMPO_MAX - V.TEMPO_MIN) / (V.N_TEMPO - 1)) * 1000) / 1000);
V.T0 = V.BASE; V.S0 = V.T0 + V.N_TEMPO; V.K0 = V.S0 + V.TIMESIGS.length; V.D0 = V.K0 + V.KEYS.length;
V.C0 = V.D0 + 6; V.R0 = V.C0 + V.N_PARTS; V.F0 = V.R0 + V.ROLES.length; V.P0 = V.F0 + V.FAMILIES.length;
V.BLOCK_START = V.P0 + V.N_PARTS; V.BLOCK_END = V.BLOCK_START + 1; V.CTRL_END = V.BLOCK_END + 1;
if (V.CTRL_END + 1 !== V.VOCAB) throw new Error("vocab layout mismatch");

export const FAMILY_PROGRAM = { Piano: 0, ChromPerc: 8, Organ: 16, Guitar: 24, Bass: 32, Strings: 40, Ensemble: 48, Brass: 56, Reed: 64,
  Pipe: 72, SynthLead: 80, SynthPad: 88, SynthFX: 96, Ethnic: 104, Percussive: 112, SFX: 120, DRUMS: 0 };
const DEFAULT_PROGRAM = { DRUMS: 0, BASS: 32, CHORD: 0, LEAD: 80, OTHER: 0 };
const GM_RANGES = { Piano: [21, 108], ChromPerc: [48, 84], Organ: [36, 96], Guitar: [40, 88], Bass: [28, 67], Strings: [36, 103],
  Ensemble: [36, 96], Brass: [34, 82], Reed: [36, 96], Pipe: [48, 96], SynthLead: [24, 108], SynthPad: [24, 108], SynthFX: [24, 108],
  Ethnic: [36, 96], Percussive: [24, 108], SFX: [24, 108] };
const ROLE_FAMILIES = {
  LEAD: ["SynthLead", "Reed", "Pipe", "Piano", "Guitar", "Brass", "Strings", "Organ"], BASS: ["Bass"],
  CHORD: ["Guitar", "Piano", "Organ", "Strings", "Ensemble", "SynthPad"], DRUMS: ["DRUMS"], OTHER: null };
const FAMILY_PRIOR = { SynthLead: 1.0, Reed: 0.6, Pipe: 0.6, Piano: 0.3, Guitar: 0.2, Ensemble: 0.2, Brass: 0.1 };

// ---- request -> parts ----
export const snapTempo = (bpm) => V.TEMPO_VALUES.reduce((b, v) => (Math.abs(v - bpm) < Math.abs(b - bpm) ? v : b), V.TEMPO_VALUES[0]);
const tempoBin = (bpm) => Math.max(0, Math.min(V.N_TEMPO - 1, Math.round((bpm - V.TEMPO_MIN) / ((V.TEMPO_MAX - V.TEMPO_MIN) / (V.N_TEMPO - 1)))));

// Families picked in the UI -> role-tagged parts. leadFamily: a family from the list, or null for automatic.
export function uiParts(fams, leadFamily) {
  const cand = fams.filter((f) => f !== "Bass" && f !== "DRUMS");
  const prior = (f) => FAMILY_PRIOR[f] ?? 0;
  let lead = leadFamily && fams.includes(leadFamily) ? leadFamily : null;
  if (!lead && cand.length) lead = cand.reduce((b, f) => (prior(f) > prior(b) || (prior(f) === prior(b) && f > b) ? f : b));
  const chordOk = new Set(ROLE_FAMILIES.CHORD);
  return fams.map((f) => ({ family: f, role: f === lead ? "LEAD" : f === "DRUMS" ? "DRUMS" : f === "Bass" ? "BASS" : chordOk.has(f) ? "CHORD" : "OTHER" }));
}
function orderParts(parts) {
  const rank = Object.fromEntries(V.ROLE_ORDER.map((r, i) => [r, i]));
  return parts.map((p) => ({ ...p })).sort((a, b) => (rank[a.role] ?? 99) - (rank[b.role] ?? 99)).slice(0, V.N_PARTS); // stable sort
}
function assignInstruments(parts, requested) {
  const taken = new Set();
  for (const p of parts) {
    let allowed = ROLE_FAMILIES[p.role];
    if (allowed === null || allowed === undefined) {
      allowed = requested.filter((f) => !taken.has(f));
      if (!allowed.length) allowed = ["Piano", "Guitar", "Strings", "Ensemble", "Organ", "SynthPad"].filter((f) => !taken.has(f));
    }
    const want = allowed.filter((f) => requested.includes(f) && !taken.has(f));
    const free = allowed.filter((f) => !taken.has(f));
    p.family = (want.length ? want : free.length ? free : allowed)[0];
    taken.add(p.family);
  }
  return parts;
}
// -> { meta, prefix }. variant "A": roles only in the prefix, instruments are assigned here for the octave shift / playback.
export function buildRequest({ variant, tempo, timeSig, key, density, families, leadFamily }) {
  let parts = orderParts(uiParts(families, leadFamily));
  if (variant === "A") parts = assignInstruments(parts, families.slice());
  const meta = { tempo: snapTempo(tempo), timeSig, key, density, parts: parts.map((p) => ({ role: p.role, family: p.family })) };
  const prefix = [V.T0 + tempoBin(meta.tempo), V.S0 + V.TIMESIGS.indexOf(timeSig), V.K0 + V.KEYS.indexOf(key), V.D0 + density, V.C0 + parts.length - 1];
  for (const p of parts) { prefix.push(V.R0 + V.ROLES.indexOf(p.role)); if (variant === "B") prefix.push(V.F0 + V.FAMILIES.indexOf(p.family)); }
  prefix.push(V.CTRL_END);
  return { meta, prefix };
}

// ---- sampling ----
function mulberry32(a) {
  return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
export class Generator {
  constructor(ort, session) { this.ort = ort; this.s = session; this.L = 12; this.row = 8 * 64; }
  async step(ids, pos, cache, P) {
    const { ort } = this;
    const feed = { ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]), pos0: new ort.Tensor("int64", BigInt64Array.of(BigInt(pos)), [1]) };
    for (let l = 0; l < this.L; l++) {
      feed[`k${l}`] = new ort.Tensor("float32", cache.k[l].subarray(0, P * this.row), [P, 8, 64]);
      feed[`v${l}`] = new ort.Tensor("float32", cache.v[l].subarray(0, P * this.row), [P, 8, 64]);
    }
    const out = await this.s.run(feed);
    for (let l = 0; l < this.L; l++) { cache.k[l].set(out[`nk${l}`].data, P * this.row); cache.v[l].set(out[`nv${l}`].data, P * this.row); }
    return out.logits.data;
  }
  // Samples the whole vocabulary (like lm5_generate.sample_song) until nBlocks BLOCK_ENDs, EOT, or the 2048-token window is full.
  async generate({ prefix, nBlocks = 4, temp = 0.9, topK = 50, seed = 1, noEot = true, noEmpty = true, onProgress }) {
    const rnd = mulberry32(seed >>> 0);
    const cache = { k: [], v: [] };
    for (let l = 0; l < this.L; l++) { cache.k.push(new Float32Array(V.BLOCK * this.row)); cache.v.push(new Float32Array(V.BLOCK * this.row)); }
    let logits = await this.step(prefix, 0, cache, 0);
    let P = prefix.length;
    const ids = prefix.slice(), N = V.VOCAB;
    const buf = new Float32Array(N), sorted = new Float32Array(N), probs = new Float32Array(N);
    let ends = 0, full = false;
    const maxNew = V.BLOCK - prefix.length;
    for (let i = 0; i < maxNew; i++) {
      for (let j = 0; j < N; j++) buf[j] = logits[j] / temp;
      if (noEot) buf[V.EOT] = -Infinity; // the page asks for N blocks: do not let the model end the song early
      if (noEmpty && ids[ids.length - 1] === V.BLOCK_START) buf[V.BLOCK_END] = -Infinity; // a block must hold at least one part
      sorted.set(buf); sorted.sort();
      const thr = sorted[N - Math.min(topK, N)];
      let mx = -Infinity;
      for (let j = 0; j < N; j++) if (buf[j] >= thr && buf[j] > mx) mx = buf[j];
      let sum = 0;
      for (let j = 0; j < N; j++) { const p = buf[j] >= thr ? Math.exp(buf[j] - mx) : 0; probs[j] = p; sum += p; }
      let r = rnd() * sum, nxt = N - 1;
      for (let j = 0; j < N; j++) { r -= probs[j]; if (r <= 0 && probs[j] > 0) { nxt = j; break; } }
      ids.push(nxt);
      if (nxt === V.EOT) break;
      if (nxt === V.BLOCK_END && ++ends >= nBlocks) break;
      if (i === maxNew - 1) { full = true; break; }
      if (onProgress && i % 16 === 0) await onProgress(i, maxNew, ends);
      logits = await this.step([nxt], P, cache, P);
      P += 1;
    }
    return { ids, blocks: ends, windowFull: full };
  }
}

// ---- decoding (port of lm5_tok.parse_header / decode_song) ----
const ticksPerBar = (tpq, ts) => { const [n, d] = ts === "other" ? [4, 4] : ts.split("/").map(Number); return Math.round((tpq * 4 * n) / d); };
export function parseSong(ids, variant) {
  let i = 0;
  const hdr = { tempoId: ids[0], tsId: ids[1], keyId: ids[2], densId: ids[3], count: ids[4] - V.C0 + 1, parts: [] };
  i = 5;
  for (let k = 0; k < hdr.count; k++) {
    const role = V.ROLES[ids[i++] - V.R0];
    const fam = variant === "B" ? V.FAMILIES[ids[i++] - V.F0] : null;
    hdr.parts.push({ role, family: fam });
  }
  if (ids[i] !== V.CTRL_END) throw new Error("bad prefix");
  i++;
  const blocks = []; let cur = null;
  for (; i < ids.length; i++) {
    const t = ids[i];
    if (t === V.EOT) break;
    if (t === V.BLOCK_START) { cur = []; blocks.push(cur); continue; }
    if (t === V.BLOCK_END) { cur = null; continue; }
    if (t >= V.P0 && t < V.P0 + V.N_PARTS) { if (!cur) { cur = []; blocks.push(cur); } cur.push({ part: t - V.P0, ids: [] }); continue; }
    if (cur && cur.length) cur[cur.length - 1].ids.push(t);
  }
  return { hdr, blocks };
}
// assigned: families from buildRequest (variant A: shifted into range and used for the General MIDI program).
export function decodeSong(ids, variant, decoder, assigned) {
  const { hdr, blocks } = parseSong(ids, variant);
  const bpm = V.TEMPO_VALUES[Math.max(0, Math.min(V.N_TEMPO - 1, hdr.tempoId - V.T0))];
  const ts = V.TIMESIGS[Math.max(0, Math.min(V.TIMESIGS.length - 1, hdr.tsId - V.S0))];
  const [num, den] = ts === "other" ? [4, 4] : ts.split("/").map(Number);
  const per = hdr.parts.map(() => []);
  const tpq = decoder.td;
  blocks.forEach((blk, b) => {
    for (const seg of blk) {
      if (!seg.ids.length || seg.part >= per.length) continue;
      let s;
      try { s = decoder.decodeToks(["TimeSig_" + (ts === "other" ? "4/4" : ts), ...decoder.idsToTokens(seg.ids)]); } catch (e) { continue; }
      if (!s.tracks.length) continue;
      const off = b * V.BLOCK_BARS * ticksPerBar(tpq, ts);
      for (const n of s.tracks[0].notes) per[seg.part].push([n.t + off, n.d, n.p, n.v]);
    }
  });
  const tracks = hdr.parts.map((info, k) => {
    const fam = info.family ?? assigned?.[k]?.family ?? null;
    const notes = per[k].sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2] || a[3] - b[3]).map(([t, d, p, v]) => ({ t, d: Math.max(1, d), p, v }));
    if (variant === "A" && fam && GM_RANGES[fam] && notes.length && info.role !== "DRUMS") shiftIntoRange(notes, fam);
    const program = fam ? FAMILY_PROGRAM[fam] ?? DEFAULT_PROGRAM[info.role] : DEFAULT_PROGRAM[info.role] ?? 0;
    return { program, isDrum: info.role === "DRUMS", role: info.role, family: info.role === "DRUMS" ? "DRUMS" : fam, notes };
  });
  return { tracks, tempos: [{ t: 0, qpm: bpm }], timesigs: [{ t: 0, num, den }], tpq };
}
function shiftIntoRange(notes, fam) {
  const [lo, hi] = GM_RANGES[fam];
  let mn = 127, mx = 0;
  for (const n of notes) { if (n.p < mn) mn = n.p; if (n.p > mx) mx = n.p; }
  let shift = 0;
  while (mx + shift > hi && shift > -48) shift -= 12;
  while (mn + shift < lo && shift < 48) shift += 12;
  if (shift) for (const n of notes) n.p += shift;
}
