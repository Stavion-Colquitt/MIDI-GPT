// Browser/Node port of miditok 3.1.0 REMI+BPE decoding for the MIDI-GPT tokenizer (time_division 16, programs, one token stream).
export class RemiDecoder {
  constructor(tok) {
    const m = JSON.parse(tok._model).model;
    this.idToStr = [];
    for (const [s, id] of Object.entries(m.vocab)) this.idToStr[id] = s;
    this.charToTok = tok._vocab_base_byte_to_token;
    this.td = 16; // ticks per quarter in the decoded score
  }
  idsToTokens(ids) {
    const out = [];
    for (const id of ids) {
      const s = this.idToStr[id];
      if (s === undefined) continue;
      for (const ch of s) {
        if (ch === "▁") continue; // Metaspace marker (bar start)
        const t = this.charToTok[ch];
        if (t !== undefined) out.push(t);
      }
    }
    return out;
  }
  // tokens -> {tracks:[{program,isDrum,notes:[{t,d,p,v}]}], tempos:[{t,qpm}], timesigs:[{t,num,den}]}
  decode(ids) { return this.decodeToks(this.idsToTokens(ids)); }
  decodeToks(toks) {
    const tpbOf = (den) => (this.td * 4) / den;
    const tpos = (tpb) => (tpb === 16 ? 2 : 1);
    const tracks = new Map();
    const tempos = [];
    let ts = { t: 0, num: 4, den: 4 };
    const timesigs = [];
    for (const k of toks) {
      if (k.startsWith("TimeSig_")) { const [n, d] = k.slice(8).split("/").map(Number); timesigs.push({ t: 0, num: n, den: d }); ts = timesigs[0]; break; }
      if (/^(Pitch|PitchDrum|Velocity|Duration)_/.test(k)) break;
    }
    if (!timesigs.length) timesigs.push({ t: 0, num: 4, den: 4 });
    let cur = timesigs[timesigs.length - 1];
    let tpb = tpbOf(cur.den), tpp = tpos(tpb), tpbar = tpb * cur.num;
    let tick = 0, tickBar = 0, bar = -1, prog = 0, prevEnd = 0;
    const durTicks = (s, tpb_) => { const [a, b, c] = s.split(".").map(Number); return Math.trunc((a + b / c) * tpb_ + 1e-9); };
    for (let i = 0; i < toks.length; i++) {
      const k = toks[i];
      const us = k.indexOf("_");
      const type = k.slice(0, us), val = k.slice(us + 1);
      if (k === "Bar_None") {
        bar++;
        if (bar > 0) tick = tickBar + tpbar;
        tickBar = tick;
      } else if (type === "Position") {
        if (bar === -1) bar = 0;
        tick = tickBar + parseInt(val) * tpp;
      } else if (type === "Pitch" || type === "PitchDrum") {
        const pitch = parseInt(val);
        if (pitch < 21 || pitch > 109) continue;
        const vt = toks[i + 1], dt = toks[i + 2];
        if (vt === undefined || dt === undefined) continue;
        if (vt.startsWith("Velocity_") && dt.startsWith("Duration_")) {
          const d = durTicks(dt.slice(9), tpb);
          if (!tracks.has(prog)) tracks.set(prog, { program: prog === -1 ? 0 : prog, isDrum: prog === -1, notes: [] });
          tracks.get(prog).notes.push({ t: tick, d, p: pitch, v: parseInt(vt.slice(9)) });
          prevEnd = Math.max(prevEnd, tick + d);
        }
      } else if (type === "Program") {
        prog = parseInt(val);
      } else if (type === "Tempo") {
        tempos.push({ t: tick, qpm: parseFloat(val) });
        prevEnd = Math.max(prevEnd, tick);
      } else if (type === "TimeSig") {
        const [n, d] = val.split("/").map(Number);
        if (n !== cur.num || d !== cur.den) {
          cur = { t: tick, num: n, den: d };
          timesigs.push(cur);
          tpb = tpbOf(d); tpp = tpos(tpb); tpbar = tpb * n;
        }
      }
    }
    return { tracks: [...tracks.values()], tempos, timesigs, tpq: this.td };
  }
}

// Standard MIDI File (format 1) bytes from a decoded score.
export function toMidiBytes(score) {
  const tpq = score.tpq;
  const u32 = (n) => [(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255];
  const u16 = (n) => [(n >>> 8) & 255, n & 255];
  const vlq = (n) => { const b = [n & 127]; n >>>= 7; while (n) { b.unshift((n & 127) | 128); n >>>= 7; } return b; };
  const chunk = (id, data) => [...[...id].map((c) => c.charCodeAt(0)), ...u32(data.length), ...data];
  const trk = (events) => {
    events.sort((a, b) => a.t - b.t || a.o - b.o);
    const data = []; let last = 0;
    for (const e of events) { data.push(...vlq(e.t - last), ...e.b); last = e.t; }
    data.push(0, 0xff, 0x2f, 0);
    return chunk("MTrk", data);
  };
  const meta = [];
  const tempos = score.tempos.length ? score.tempos : [{ t: 0, qpm: 120 }];
  for (const x of tempos) { const us = Math.round(60e6 / x.qpm); meta.push({ t: x.t, o: 0, b: [0xff, 0x51, 3, (us >> 16) & 255, (us >> 8) & 255, us & 255] }); }
  for (const s of score.timesigs) meta.push({ t: s.t, o: 0, b: [0xff, 0x58, 4, s.num, Math.log2(s.den) | 0, 24, 8] });
  const out = [chunk("MThd", [...u16(1), ...u16(1 + score.tracks.length), ...u16(tpq)]), trk(meta)];
  let ch = 0;
  for (const tr of score.tracks) {
    const c = tr.isDrum ? 9 : (ch === 9 ? ++ch : ch++) % 16;
    const ev = [{ t: 0, o: 0, b: [0xc0 | c, tr.program] }];
    for (const n of tr.notes) {
      ev.push({ t: n.t, o: 2, b: [0x90 | c, n.p, Math.max(1, Math.min(127, n.v))] });
      ev.push({ t: n.t + Math.max(1, n.d), o: 1, b: [0x80 | c, n.p, 0] });
    }
    out.push(trk(ev));
  }
  return new Uint8Array(out.flat());
}
