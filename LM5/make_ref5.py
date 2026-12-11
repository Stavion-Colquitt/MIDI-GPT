"""Reference data for the JS port of LM 5 decoding / request building (CPU only, read-only on data).

For each variant: the first few validation songs' token ids (cut at 1,700 tokens), decoded by lm5_tok.decode_song
(notes per part), plus decoded-and-range-shifted notes for variant A. Also request -> (meta, prefix) cases from
lm5_generate.build_prefix. Output: web5\\ref5.json (test data, NOT uploaded to the Space).
"""
import os, sys, json, copy
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
H0 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H0)
import lm5_vocab as V
import lm5_tok as T
import lm5_generate as G
import lm5_eval_gen as EV
from lm3_vocab import FAMILIES

out = {"songs": [], "requests": []}
for var in ("A", "B"):
    d = os.path.join(H0, "lm5_data", "full", var)
    vb = np.fromfile(os.path.join(d, "val.bin"), dtype=np.uint16).astype(np.int64)
    idx = np.load(os.path.join(d, "val_idx.npy"))
    taken = 0
    for row in idx:
        start, ln = int(row[0]), int(row[1])
        if ln < 1500 or int(row[2]) < 3:
            continue
        ids = [int(x) for x in vb[start:start + min(ln, 1700)]]
        sc = T.decode_song(ids, var, block_bars=4)
        hdr, _ = T.parse_header(ids, var)
        tracks = []
        for tr in sc.tracks:
            tracks.append({"name": tr.name, "program": int(tr.program), "is_drum": bool(tr.is_drum),
                           "notes": sorted([[int(n.time), int(n.duration), int(n.pitch), int(n.velocity)] for n in tr.notes])})
        entry = {"variant": var, "ids": ids, "tpq": int(sc.ticks_per_quarter),
                 "ts": [int(sc.time_signatures[0].numerator), int(sc.time_signatures[0].denominator)],
                 "qpm": float(sc.tempos[0].qpm), "tracks": tracks, "parts": hdr["parts"]}
        if var == "A":   # range-shifted copy using a made-up family list of the right length
            fams = (["Guitar", "Bass", "Piano", "Strings", "Brass", "Reed", "Pipe", "Organ"])[:len(sc.tracks)]
            sc2 = T.decode_song(ids, var, block_bars=4)
            sc2 = G.shift_into_range(sc2, fams)
            entry["shift_fams"] = fams
            entry["shifted"] = [sorted([[int(n.time), int(n.duration), int(n.pitch), int(n.velocity)] for n in tr.notes]) for tr in sc2.tracks]
        out["songs"].append(entry)
        taken += 1
        if taken >= 3:
            break
    print(var, "songs", taken)

# request cases (UI-style: instrument list -> roles via a port of assign_roles + DRUMS role), both variants
cases = [
    (["DRUMS", "Bass", "Guitar", "Piano"], 120, "4/4", "C major", 3),
    (["Bass", "Guitar", "Strings", "Reed", "Organ"], 87.4, "3/4", "A minor", 2),
    (["Piano", "Strings", "SynthPad"], 150, "6/8", "F# minor", 5),
    (["DRUMS", "Bass", "SynthLead", "Brass", "Ensemble"], 168.7, "other", "none", 4),
    (["Guitar", "Brass"], 73.8, "2/4", "Eb major", 0),
]
POOL_NOT_LEAD = ("Bass", "DRUMS")
CHORD_OK = set(G.ROLE_FAMILIES["CHORD"])
def ui_roles(fams):
    import lm5_roles as R
    def prior(f):
        return -99.0 if f in R.LEAD_EXCLUDE_FAMILIES else R.FAMILY_PRIOR.get(f, 0.0)
    cand = [f for f in fams if f not in POOL_NOT_LEAD]
    lead = max(cand, key=lambda f: (prior(f), f)) if cand else None
    parts = []
    for f in fams:
        role = "LEAD" if f == lead else "DRUMS" if f == "DRUMS" else "BASS" if f == "Bass" else "CHORD" if f in CHORD_OK else "OTHER"
        parts.append({"role": role, "family": f, "name": f})
    return parts

for fams, bpm, ts, key, dens in cases:
    for var in ("A", "B"):
        req = {"variant": var, "tempo_bpm": bpm, "time_sig": ts, "key": key, "density_bin": dens,
               "parts": ui_roles(fams), "requested_families": [f for f in fams], "block_bars": 4}
        meta, prefix = G.build_prefix(copy.deepcopy(req))
        out["requests"].append({"variant": var, "fams": fams, "bpm": bpm, "ts": ts, "key": key, "dens": dens,
                                "parts_in": req["parts"], "meta_parts": meta["parts"], "tempo_snapped": meta["tempo_bpm"],
                                "prefix": prefix})
json.dump(out, open(os.path.join(H0, "web5", "ref5.json"), "w"), separators=(",", ":"))
print("wrote ref5.json", round(os.path.getsize(os.path.join(H0, "web5", "ref5.json")) / 1e3), "KB;",
      len(out["songs"]), "songs,", len(out["requests"]), "requests")
