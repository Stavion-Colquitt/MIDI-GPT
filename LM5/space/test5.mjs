// Checks the JS port against the Python reference (ref5.json from make_ref5.py): decoded notes, request prefixes, instrument assignment.
import fs from "node:fs";
import { RemiDecoder, toMidiBytes } from "./remi.js";
import { decodeSong, buildRequest, parseSong } from "./lm5.js";
const tok = JSON.parse(fs.readFileSync("tokenizer.json", "utf8"));
const ref = JSON.parse(fs.readFileSync(process.argv[2] || "ref5.json", "utf8"));
const dec = new RemiDecoder(tok);
let bad = 0;
ref.songs.forEach((s, si) => {
  const sc = decodeSong(s.ids, s.variant, dec, s.shift_fams ? s.shift_fams.map((f) => ({ family: f })) : null);
  let diffs = 0, total = 0;
  const wantTracks = s.variant === "A" ? s.shifted : s.tracks.map((t) => t.notes);
  sc.tracks.forEach((tr, k) => {
    const got = tr.notes.map((n) => [n.t, n.d, n.p, n.v]);
    const want = wantTracks[k] || [];
    total += want.length;
    for (let i = 0; i < Math.max(got.length, want.length); i++) if (JSON.stringify(got[i]) !== JSON.stringify(want[i])) { if (diffs++ < 3) console.log(`song ${si} track ${k} diff @${i}`, got[i], want[i]); }
  });
  // variant A: Python shifted with a made-up family list, so the JS call has to use the same list
  const tsOk = sc.timesigs[0].num === s.ts[0] && sc.timesigs[0].den === s.ts[1] && Math.abs(sc.tempos[0].qpm - s.qpm) < 1e-3;
  console.log(`song ${si} ${s.variant}: tracks ${sc.tracks.length}/${s.tracks.length} notes ${total} diffs ${diffs} tempo/ts ${tsOk}`);
  bad += diffs + (tsOk ? 0 : 1) + (sc.tracks.length === s.tracks.length ? 0 : 1);
});
ref.requests.forEach((r, ri) => {
  const fams = r.fams;
  const lead = null;
  const { meta, prefix } = buildRequest({ variant: r.variant, tempo: r.bpm, timeSig: r.ts, key: r.key, density: r.dens, families: fams, leadFamily: lead });
  const ok = JSON.stringify(prefix) === JSON.stringify(r.prefix) && meta.tempo === r.tempo_snapped &&
    JSON.stringify(meta.parts) === JSON.stringify(r.meta_parts.map((p) => ({ role: p.role, family: p.family })));
  if (!ok) { console.log("request mismatch", ri, r.variant, fams, "\n js", JSON.stringify(prefix), JSON.stringify(meta.parts), "\n py", JSON.stringify(r.prefix), JSON.stringify(r.meta_parts)); bad++; }
});
console.log(`requests checked: ${ref.requests.length}`);
console.log(bad === 0 ? "ALL MATCH" : "MISMATCH " + bad);
