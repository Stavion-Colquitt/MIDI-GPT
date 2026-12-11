"""LM 5 evaluation metrics for generated multi-track MIDI.

CLI
  py -3.12 lm5_metrics.py DIR_OR_GLOB --out name        -> name.json + name.md for one set
  py -3.12 lm5_metrics.py --baselines --out lm5_metrics_baselines
                                                        -> real / LM 4 / LM 4B / shuffled side by side

score_file(path) -> dict of per-file metrics (score_score(Score) does the same for a parsed score).

Metrics per file, then mean / p10 / p50 / p90 per set:
1) RANGE   share of notes outside the playable range of the track's GM family, and the share of
           non-drum tracks with more than 10% of their notes out of range. Drum tracks (is_drum)
           are skipped: their pitch numbers are kit slots, not pitches.
2) ROLES   drums = is_drum; bass = polyphony <= 1.5 and mean pitch < 48; chord = polyphony >= 2.5;
           melody = polyphony < 1.5 and mean pitch at or above the file median (all notes); else
           other. Polyphony is the time-weighted mean number of simultaneously sounding notes.
           Reports the share of tracks per role, has_bass / has_chord / has_melody, spread_3parts.
3) COHERENCE
   (a) dissonance: at every beat onset, all simultaneous note pairs from different non-drum tracks
       (max 8 notes per track per beat); share whose interval is a minor 2nd (1), major 2nd (2) or
       tritone (6) against the rest ("consonant"; unison counts as consonant).
   (b) key fit: per non-drum track, share of notes whose pitch class is in the key's scale. Key =
       lm3_vocab.controls_from_score(s)["key"]; if that is "none" (confidence < 0.6) the file's key
       metrics are None and key == "none" is counted separately.
   (c) bass-on-chord: bass onsets where >= 3 pitch classes sound among the chord tracks; share whose
       bass pitch class is one of them.
   (d) onset alignment: for each pair of non-drum tracks, the share of the sparser track's onsets
       that coincide within 1/16 beat with an onset of the other; mean over pairs.
4) PARTS   number of non-empty tracks, notes per beat.

GM PLAYABLE RANGES. family = program // 8, family names as in lm3_vocab.FAMILIES; MIDI note numbers:
  Piano (0-7) 21-108, ChromPerc (8-15) 48-84, Organ (16-23) 36-96, Guitar (24-31) 40-88,
  Bass (32-39) 28-67, Strings (40-47) 36-103, Ensemble (48-55) 36-96, Brass (56-63) 34-82,
  Reed (64-71) 36-96, Pipe (72-79) 48-96, SynthLead/SynthPad/SynthFX (80-95) 24-108,
  Ethnic (104-111) 36-96, Percussive (112-119) 24-108, SFX (120-127) 24-108.

Sources and assumptions for that table:
  - family -> program-group mapping is General MIDI (program // 8).
  - Piano 21-108 = A0 to C8 (88 keys). Bass 28-67 = E1 to G4 (double bass / bass guitar E1, high G
    on the neck). Guitar 40-88 = E2 to E6. Strings 36-103 = union of the four orchestral string
    ranges (cello low C2 36 ... violin high A7 103). Brass 34-82 = horn low 34 ... trumpet high 82.
  - Per-instrument MIDI extremes behind those unions:
    https://soundprogramming.net/file-formats/midi-note-ranges-of-orchestral-instruments/
    (violin 55-103, viola 48-91, cello 36-76, double bass 28-67, acoustic guitar 40-88,
    trumpet 55-82, trombone 40-72, french horn 34-77, tuba 28-58, flute 60-96, piccolo 74-102,
    oboe 58-91, english horn 52-81).
  - Organ 36-96, Ensemble 36-96, Reed 36-96, Pipe 48-96 and Synth 24-108 are the bounds given for
    this metric (conventions, not specs). ChromPerc 48-84 (tuned percussion span), Ethnic 36-96,
    Percussive 24-108 and SFX 24-108 are deliberately wide assumptions: those groups have no
    standard playable range, so they should rarely trip the metric.
  - A real arrangement may legitimately write outside these bounds (a string patch covering synth
    parts, a piano patch used for a bass line). The metric measures unusual register use,
    not correctness.
"""
import argparse, copy, glob, json, os, random, sys, time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from symusic import Score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lm3_vocab as V

GM_RANGES = {
    "Piano": (21, 108), "ChromPerc": (48, 84), "Organ": (36, 96), "Guitar": (40, 88),
    "Bass": (28, 67), "Strings": (36, 103), "Ensemble": (36, 96), "Brass": (34, 82),
    "Reed": (36, 96), "Pipe": (48, 96), "SynthLead": (24, 108), "SynthPad": (24, 108),
    "SynthFX": (24, 108), "Ethnic": (36, 96), "Percussive": (24, 108), "SFX": (24, 108),
}
SCALES = {"major": np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1]),
          "minor": np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0])}
DISSONANT = np.array([1, 2, 6])
ALIGN_TOL_BEATS = 1.0 / 16.0
MAX_NOTES_PER_TRACK_PER_BEAT = 8
MAX_BASS_ONSETS = 400
RNG_SEED = 20261209


# ---------------------------------------------------------------- helpers
def _arrays(tr):
    d = tr.notes.numpy()
    return (np.asarray(d["pitch"], dtype=np.int64), np.asarray(d["time"], dtype=np.int64),
            np.asarray(d["duration"], dtype=np.int64))


def _polyphony(st, du):
    """Time-weighted mean number of simultaneously sounding notes."""
    if st.size == 0:
        return 0.0
    t = np.concatenate([st, st + du]).astype(np.float64)
    d = np.concatenate([np.ones(st.size), -np.ones(st.size)])
    order = np.lexsort((d, t))              # at equal time: note-offs (-1) before note-ons (+1)
    t, d = t[order], d[order]
    lvl = np.cumsum(d)
    span = t[-1] - t[0]
    if span <= 0:
        return float(st.size)
    return float((lvl[:-1] * np.diff(t)).sum() / span)


def _sounding(track, tick):
    m = (track["st"] <= tick) & (track["st"] + track["du"] > tick)
    return track["p"][m]


def _key_mask(key):
    """'A minor' -> boolean 12-vector of scale pitch classes, or None for 'none'."""
    if not key or key == "none" or " " not in key:
        return None
    name, mode = key.rsplit(" ", 1)
    if name not in V.NAMES or mode not in SCALES:
        return None
    return np.roll(SCALES[mode], V.NAMES.index(name))


def score_score(s, label=None):
    """Metrics of one parsed symusic Score. Metrics that do not apply are None."""
    tpq = int(s.ticks_per_quarter) or 480
    end = float(max(s.end(), 0))
    beats = max(end / tpq, 1e-9)
    out = {"label": label, "n_tracks": 0, "n_drum_tracks": 0, "n_notes": 0,
           "beats": round(beats, 2), "notes_per_beat": None, "key": "none", "empty": True}
    tracks = []
    for tr in s.tracks:
        p, st, du = _arrays(tr)
        if p.size == 0:
            continue
        tracks.append({"drum": bool(tr.is_drum), "program": int(tr.program), "p": p, "st": st, "du": du,
                       "poly": _polyphony(st, du), "mean_pitch": float(p.mean())})
    if not tracks:
        return out
    out["empty"] = False
    out["n_tracks"] = len(tracks)
    out["n_drum_tracks"] = int(sum(1 for t in tracks if t["drum"]))
    out["n_notes"] = int(sum(t["p"].size for t in tracks))
    out["notes_per_beat"] = round(out["n_notes"] / beats, 3)
    nd = [t for t in tracks if not t["drum"]]

    # ---- 1 range violations
    o_notes = t_notes = bad_tracks = 0
    for t in nd:
        lo, hi = GM_RANGES.get(V.FAMILIES[t["program"] // 8], (24, 108))
        o = int(((t["p"] < lo) | (t["p"] > hi)).sum())
        t["out_share"] = o / float(t["p"].size)
        o_notes += o
        t_notes += int(t["p"].size)
        bad_tracks += int(t["out_share"] > 0.10)
    out["share_notes_out_of_range"] = round(o_notes / t_notes, 4) if t_notes else None
    out["share_tracks_out_of_range_gt10"] = round(bad_tracks / len(nd), 4) if nd else None

    # ---- 2 role fit
    med = float(np.median(np.concatenate([t["p"] for t in tracks])))
    counts = defaultdict(int)
    for t in tracks:
        if t["drum"]:
            role = "drums"
        elif t["poly"] <= 1.5 and t["mean_pitch"] < 48:
            role = "bass"
        elif t["poly"] >= 2.5:
            role = "chord"
        elif t["poly"] < 1.5 and t["mean_pitch"] >= med:
            role = "melody"
        else:
            role = "other"
        t["role"] = role
        counts[role] += 1
    for r in ("drums", "bass", "chord", "melody", "other"):
        out["role_share_" + r] = round(counts[r] / float(len(tracks)), 3)
    out["has_drums"] = int(counts["drums"] > 0)
    out["has_bass"] = int(counts["bass"] > 0)
    out["has_chord"] = int(counts["chord"] > 0)
    out["has_melody"] = int(counts["melody"] > 0)
    out["spread_3parts"] = int(counts["bass"] > 0 and counts["chord"] > 0 and counts["melody"] > 0)

    # ---- 3a consonance at every beat onset
    rng = np.random.default_rng(RNG_SEED)
    n_dis = n_con = 0
    for b in range(int(beats) + 1):
        tick = int(round(b * tpq))
        tid, pcs = [], []
        for i, t in enumerate(nd):
            sel = _sounding(t, tick)
            if sel.size == 0:
                continue
            if sel.size > MAX_NOTES_PER_TRACK_PER_BEAT:
                sel = rng.choice(sel, MAX_NOTES_PER_TRACK_PER_BEAT, replace=False)
            tid.extend([i] * int(sel.size))
            pcs.extend(int(x) for x in sel)
        if len(pcs) < 2:
            continue
        tid = np.asarray(tid, dtype=np.int64)
        pcs = np.asarray(pcs, dtype=np.int64)
        iu = np.triu_indices(pcs.size, 1)
        keep = tid[iu[0]] != tid[iu[1]]
        if not keep.any():
            continue
        iv = np.abs(pcs[iu[0]][keep] - pcs[iu[1]][keep]) % 12
        hit = np.isin(iv, DISSONANT)
        n_dis += int(hit.sum())
        n_con += int(iv.size - hit.sum())
    tot = n_dis + n_con
    out["n_pairs_sampled"] = tot
    out["dissonant_pair_share"] = round(n_dis / tot, 4) if tot else None
    out["consonant_pair_share"] = round(n_con / tot, 4) if tot else None

    # ---- 3b key fit
    try:
        c = V.controls_from_score(s) or {}
    except Exception:
        c = {}
    out["key"] = c.get("key", "none")
    km = _key_mask(out["key"])
    if km is not None and nd:
        fits = [float(km[t["p"] % 12].mean()) for t in nd]
        allpc = np.concatenate([t["p"] for t in nd]) % 12
        out["key_fit_mean"] = round(float(np.mean(fits)), 4)
        out["key_fit_min"] = round(float(np.min(fits)), 4)
        out["key_fit_pooled"] = round(float(km[allpc].mean()), 4)
    else:
        out["key_fit_mean"] = out["key_fit_min"] = out["key_fit_pooled"] = None

    # ---- 3c bass on chord
    bt = [t for t in nd if t["role"] == "bass"]
    ct = [t for t in nd if t["role"] == "chord"]
    ok = tot_bc = 0
    if bt and ct:
        for t in bt:
            on = np.unique(t["st"])
            if on.size > MAX_BASS_ONSETS:
                on = on[np.linspace(0, on.size - 1, MAX_BASS_ONSETS).astype(int)]
            for t0 in on:
                pcs = set()
                for ch in ct:
                    pcs.update(int(x) for x in (_sounding(ch, int(t0)) % 12))
                if len(pcs) < 3:
                    continue
                tot_bc += 1
                pc = int(t["p"][t["st"] == t0][0]) % 12
                ok += int(pc in pcs)
    out["bass_on_chord_n"] = tot_bc
    out["bass_on_chord_share"] = round(ok / tot_bc, 4) if tot_bc else None

    # ---- 3d onset alignment between parts
    tol = max(2.0, tpq * ALIGN_TOL_BEATS)
    onsets = [np.unique(t["st"]) for t in nd]
    shares = []
    for i in range(len(nd)):
        for j in range(i + 1, len(nd)):
            a, b = onsets[i], onsets[j]
            if a.size < 3 or b.size < 3:
                continue
            sp, ot = (a, b) if a.size <= b.size else (b, a)
            idx = np.searchsorted(ot, sp)
            d1 = np.abs(sp - ot[np.clip(idx, 0, ot.size - 1)])
            d2 = np.abs(sp - ot[np.clip(idx - 1, 0, ot.size - 1)])
            shares.append(float((np.minimum(d1, d2) <= tol).mean()))
    out["onset_align_n_pairs"] = len(shares)
    out["onset_align_mean"] = round(float(np.mean(shares)), 4) if shares else None
    return out


def score_file(path):
    """Per-file metric dict for one MIDI path; parse failures come back with 'error' set."""
    try:
        s = Score(path)
    except Exception as e:
        return {"label": os.path.basename(path), "path": path, "empty": True, "error": repr(e)[:200]}
    d = score_score(s, os.path.basename(path))
    d["path"] = path
    return d


# ---------------------------------------------------------------- aggregation
NUM_KEYS = ["n_tracks", "n_drum_tracks", "n_notes", "notes_per_beat", "beats",
            "share_notes_out_of_range", "share_tracks_out_of_range_gt10",
            "role_share_drums", "role_share_bass", "role_share_chord", "role_share_melody",
            "role_share_other", "has_drums", "has_bass", "has_chord", "has_melody", "spread_3parts",
            "dissonant_pair_share", "consonant_pair_share", "key_fit_mean", "key_fit_min",
            "key_fit_pooled", "bass_on_chord_share", "onset_align_mean",
            "n_pairs_sampled", "bass_on_chord_n", "onset_align_n_pairs"]
SHORT = {"share_notes_out_of_range": "1 range: notes out of range",
         "share_tracks_out_of_range_gt10": "1 range: tracks >10% out of range",
         "role_share_drums": "2 role: drums", "role_share_bass": "2 role: bass",
         "role_share_chord": "2 role: chord", "role_share_melody": "2 role: melody",
         "role_share_other": "2 role: other",
         "has_drums": "2 has drums", "has_bass": "2 has bass", "has_chord": "2 has chord",
         "has_melody": "2 has melody", "spread_3parts": "2 bass+chord+melody present",
         "dissonant_pair_share": "3a dissonant pair share",
         "consonant_pair_share": "3a consonant pair share",
         "key_fit_mean": "3b key fit (mean track)", "key_fit_min": "3b key fit (worst track)",
         "key_fit_pooled": "3b key fit (pooled)",
         "bass_on_chord_share": "3c bass on chord", "onset_align_mean": "3d onset alignment",
         "n_tracks": "4 tracks", "n_drum_tracks": "4 drum tracks", "n_notes": "4 notes",
         "notes_per_beat": "4 notes per beat", "beats": "beats",
         "n_pairs_sampled": "aux pairs sampled", "bass_on_chord_n": "aux bass-chord onsets",
         "onset_align_n_pairs": "aux track pairs"}


def _vals(dicts, k):
    return [d[k] for d in dicts if isinstance(d.get(k), (int, float)) and not isinstance(d.get(k), bool)]


def aggregate(dicts):
    agg = {"n_files": len(dicts), "n_errors": sum(1 for d in dicts if d.get("error")),
           "n_empty": sum(1 for d in dicts if d.get("empty") and not d.get("error")),
           "share_key_none": round(sum(1 for d in dicts if d.get("key") == "none") / float(max(len(dicts), 1)), 4)}
    for k in NUM_KEYS:
        v = _vals(dicts, k)
        if not v:
            continue
        a = np.asarray(v, dtype=float)
        agg[k] = {"n": len(v), "mean": round(float(a.mean()), 4),
                  "p10": round(float(np.percentile(a, 10)), 4),
                  "p50": round(float(np.percentile(a, 50)), 4),
                  "p90": round(float(np.percentile(a, 90)), 4)}
    return agg


def auc(pos, neg):
    """Mann-Whitney AUC: probability that a random pos beats a random neg value (ties 0.5)."""
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    if pos.size == 0 or neg.size == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    sv = allv[order]
    ranks = np.empty(allv.size, dtype=float)
    i = 0
    while i < sv.size:
        j = i
        while j + 1 < sv.size and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def verdict(sep):
    if sep is None:
        return "no data"
    if sep >= 0.75:
        return "strong"
    if sep >= 0.60:
        return "useful"
    if sep >= 0.55:
        return "weak"
    return "does NOT separate (drop)"


# ---------------------------------------------------------------- set runner + single-set output
def score_many(paths, workers=2):
    if workers > 1 and len(paths) > 8:
        with Pool(workers) as p:
            return list(p.imap(score_file, paths, chunksize=4))
    return [score_file(p) for p in paths]


def run_set(name, paths, source, workers=2):
    t = time.time()
    dicts = score_many(paths, workers)
    return {"set": name, "source": source, "n_files": len(paths),
            "elapsed_s": round(time.time() - t, 1),
            "summary": aggregate(dicts),
            "files": [{k: v for k, v in d.items() if k != "path"} for d in dicts]}


def write_set_md(res, path):
    L = [f"# LM 5 metrics: {res['set']}", "",
         f"{res['n_files']} files from `{res['source']}`, {res['elapsed_s']}s CPU.", "",
         f"Parse errors {res['summary']['n_errors']}, empty scores {res['summary']['n_empty']}, "
         f"share of files with key 'none' {res['summary']['share_key_none']}.", "",
         "| metric | n | mean | p10 | p50 | p90 |", "|---|---|---|---|---|---|"]
    for k in NUM_KEYS:
        a = res["summary"].get(k)
        if a:
            L.append(f"| {SHORT.get(k, k)} | {a['n']} | {a['mean']} | {a['p10']} | {a['p50']} | {a['p90']} |")
    L += ["", "Ranges and definitions: docstring of `lm5_metrics.py`."]
    open(path, "w", encoding="utf-8").write("\n".join(L))
    return path


# ---------------------------------------------------------------- baselines
HERE = os.path.dirname(os.path.abspath(__file__))
KEEP = os.path.join(HERE, "dedupe_lm4", "keep.txt")
LAKH = r"D:\Datasets\lakh\lmd_full"
GIGA = r"D:\Datasets\gigamidi_mid"
LM4_LOCK = os.path.join(HERE, "lm4_eval_post", "lock")
LM4_FALLBACK = os.path.join(HERE, "lm4_eval")
LM4B_LOCK = os.path.join(HERE, "lm4_tempo_eval_latest_post", "lock")
SHUF_DIR = os.path.join(HERE, "lm5_shuffled")


def val_pool():
    """LM 4 validation split (tokens_lm4/meta.json: 'first hex byte of filename < 4'), applied to the
    dedupe_lm4 keep list. Returns {'lakh': [...], 'giga': [...]} full paths."""
    pool = {"lakh": [], "giga": []}
    with open(KEEP, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            tag, rel = line.split(":", 1)
            if tag not in pool:
                continue
            base = os.path.basename(rel)
            if base and base[0] in "0123":
                pool[tag].append(os.path.join(LAKH if tag == "lakh" else GIGA, rel))
    return pool


def _swap_tracks(a, b):
    """Song A's drums + first half of A's non-drum tracks, then song B's non-drum tracks."""
    ad = [t for t in a.tracks if not t.is_drum and len(t.notes) > 0]
    bd = [t for t in b.tracks if not t.is_drum and len(t.notes) > 0]
    if len(ad) < 2 or not bd:
        return None
    sc = Score()
    sc.ticks_per_quarter = int(a.ticks_per_quarter)
    for tm in a.tempos[:1]:
        sc.tempos.append(copy.deepcopy(tm))
    for ts in a.time_signatures[:1]:
        sc.time_signatures.append(copy.deepcopy(ts))
    for tr in a.tracks:
        if tr.is_drum and len(tr.notes) > 0:
            sc.tracks.append(copy.deepcopy(tr))
    half = max(1, len(ad) // 2)
    for tr in ad[:half]:
        sc.tracks.append(copy.deepcopy(tr))
    for tr in bd[: max(1, min(len(bd), len(ad) - half))]:
        sc.tracks.append(copy.deepcopy(tr))
    return sc


def build_shuffled(real_dicts, out_dir, seed=99):
    """150 files made of tracks from two different real songs, one from each half."""
    rng = random.Random(seed)
    items = [d for d in real_dicts if not d.get("error") and d.get("path")]
    rng.shuffle(items)
    os.makedirs(out_dir, exist_ok=True)
    out = []
    for i in range(0, len(items) - 1, 2):
        pa, pb = items[i]["path"], items[i + 1]["path"]
        try:
            a, b = Score(pa), Score(pb)
        except Exception:
            continue
        sc = _swap_tracks(a, b)
        if sc is None:
            continue
        k = len(out)
        path = os.path.join(out_dir, f"shuf_{k:03d}.mid")
        try:
            sc.dump_midi(path)
        except Exception:
            path = None
        d = score_score(sc, f"shuf_{k:03d}")
        d["path"] = path or "in-memory"
        d["pair"] = [os.path.basename(pa), os.path.basename(pb)]
        out.append(d)
    return out


def baselines(out_name, workers=2):
    t0 = time.time()
    vpool = val_pool()
    rng = random.Random(1234)
    real, src_n = [], {}
    for tag in ("lakh", "giga"):
        cand = sorted(vpool[tag])
        rng.shuffle(cand)
        cand = cand[:300]
        chosen = 0
        with Pool(workers) as p:
            for d in p.imap(score_file, cand, chunksize=8):
                if chosen >= 150:
                    break
                if d.get("error") or d.get("n_tracks", 0) < 3:
                    continue
                d["src"] = tag
                real.append(d)
                chosen += 1
        src_n[tag] = chosen
        print(f"[real] {tag}: {chosen} songs kept of {len(cand)} candidates", flush=True)

    lm4dir = LM4_LOCK if glob.glob(os.path.join(LM4_LOCK, "*.mid")) else LM4_FALLBACK
    lm4 = score_many(sorted(glob.glob(os.path.join(lm4dir, "*.mid"))), workers)
    lm4b = score_many(sorted(glob.glob(os.path.join(LM4B_LOCK, "*.mid"))), workers)
    print(f"[lm4] {len(lm4)} files from {lm4dir}; [lm4b] {len(lm4b)} files", flush=True)
    shuf = build_shuffled(real, SHUF_DIR)
    print(f"[shuffled] {len(shuf)} files written to {SHUF_DIR}", flush=True)

    sets = [("real", real), ("lm4", lm4), ("lm4b", lm4b), ("shuffled", shuf)]
    summaries = {n: aggregate(d) for n, d in sets}

    table, separation = [], []
    for k in NUM_KEYS:
        row = {"metric": k, "label": SHORT.get(k, k)}
        for n, d in sets:
            v = _vals(d, k)
            row[n] = round(float(np.mean(v)), 4) if v else None
        for q in ("p10", "p50", "p90"):
            row["real_" + q] = summaries["real"].get(k, {}).get(q)
        a = auc(_vals(real, k), _vals(shuf, k))
        sep = None if a is None else max(a, 1.0 - a)
        row["auc_real_vs_shuffled"] = None if a is None else round(a, 4)
        row["separation"] = None if sep is None else round(sep, 4)
        row["direction"] = None if a is None else ("real higher" if a > 0.5 else "shuffled higher")
        row["verdict"] = verdict(sep)
        table.append(row)
        separation.append({kk: row[kk] for kk in ("metric", "label", "auc_real_vs_shuffled",
                                                  "separation", "direction", "verdict")})

    def f(x, nd=3):
        if x is None:
            return "-"
        return f"{x:.{nd}f}" if isinstance(x, float) else str(x)

    L = []
    A = L.append
    A("# LM 5 metrics: real vs LM 4 vs LM 4B vs shuffled")
    A("")
    A(f"`lm5_metrics.py --baselines`, {round(time.time() - t0, 1)}s CPU, {workers} worker processes, "
      f"seeds 1234 (real) / 99 (shuffle). Written {time.strftime('%Y-%m-%d %H:%M')}.")
    A("")
    A("## Sets")
    A("")
    A(f"- **real**: {len(real)} songs ({src_n.get('lakh', 0)} Lakh, {src_n.get('giga', 0)} GigaMIDI), seeded sample "
      "of the LM 4 **validation** split (rule from `tokens_lm4/meta.json`: first hex byte of the file name < 4, "
      "so these files are not in training), drawn from `dedupe_lm4/keep.txt`, each with >= 3 non-empty tracks.")
    A(f"- **lm4**: {len(lm4)} files from `{os.path.relpath(lm4dir, HERE)}`.")
    A(f"- **lm4b**: {len(lm4b)} files from `{os.path.relpath(LM4B_LOCK, HERE)}`.")
    A(f"- **shuffled**: {len(shuf)} files in `lm5_shuffled/`, each built from a random pair of real songs: all of "
      "A's drum tracks, the first half of A's non-drum tracks, then B's non-drum tracks (no transposition). "
      "That is the incoherence control.")
    A("")
    A("Drum tracks are skipped by the range metric (their pitch numbers are kit slots); they still count in the "
      "role and part metrics.")
    A("")
    A("## Metric table (mean over files; p10/p50/p90 are the real set)")
    A("")
    A("| metric | real | real p10 | real p50 | real p90 | LM 4 | LM 4B | shuffled |")
    A("|---|---|---|---|---|---|---|---|")
    for r in table:
        A(f"| {r['label']} | {f(r['real'])} | {f(r['real_p10'])} | {f(r['real_p50'])} | {f(r['real_p90'])} | "
          f"{f(r['lm4'])} | {f(r['lm4b'])} | {f(r['shuffled'])} |")
    A("")
    A("## Separation: real vs shuffled")
    A("")
    A("AUC is Mann-Whitney on per-file values; separation = max(AUC, 1 - AUC) so the direction does not matter. "
      ">= 0.75 strong, 0.60-0.75 useful, 0.55-0.60 weak, < 0.55 counted as not separating.")
    A("")
    A("| metric | AUC | separation | direction | verdict |")
    A("|---|---|---|---|---|")
    for r in separation:
        A(f"| {r['label']} | {f(r['auc_real_vs_shuffled'])} | {f(r['separation'])} | "
          f"{r['direction'] or '-'} | {r['verdict']} |")
    dropped = [r["label"] for r in separation if r["verdict"].startswith("does NOT") or r["verdict"] == "no data"]
    A("")
    A("**Not separating (drop or fix):** " + (", ".join(dropped) if dropped else "none") + ".")
    A("")
    A("## Range table used (MIDI note numbers, GM family = program // 8)")
    A("")
    A("| GM family | programs | low | high |")
    A("|---|---|---|---|")
    for i, fam in enumerate(V.FAMILIES[:16]):
        lo, hi = GM_RANGES.get(fam, ("-", "-"))
        A(f"| {fam} | {8 * i}-{8 * i + 7} | {lo} | {hi} |")
    A("")
    A("Sources and assumptions (same text as the `lm5_metrics.py` docstring): piano A0-C8 = 21-108; bass E1-G4 = "
      "28-67; guitar E2-E6 = 40-88; strings = union of cello low C2 (36) to violin high A7 (103); brass = horn low "
      "(34) to trumpet high (82). Per-instrument MIDI extremes from "
      "https://soundprogramming.net/file-formats/midi-note-ranges-of-orchestral-instruments/ . Organ / ensemble / "
      "reed 36-96, pipe 48-96 and synth 24-108 are the conventional bounds given for this metric; ChromPerc 48-84, "
      "ethnic 36-96, percussive 24-108 and SFX 24-108 are deliberately wide assumptions because those groups have "
      "no standard playable range.")
    A("")
    A("## Per-set notes")
    A("")
    A(f"- files with key 'none' (key confidence < 0.6, so 3b skipped): real {summaries['real']['share_key_none']}, "
      f"LM 4 {summaries['lm4']['share_key_none']}, LM 4B {summaries['lm4b']['share_key_none']}, "
      f"shuffled {summaries['shuffled']['share_key_none']}.")
    A(f"- parse errors: real {summaries['real']['n_errors']}, LM 4 {summaries['lm4']['n_errors']}, "
      f"LM 4B {summaries['lm4b']['n_errors']}, shuffled {summaries['shuffled']['n_errors']}.")
    A("")
    A("## Caveats")
    A("")
    A("- LM 4 / LM 4B files are short 8-bar, 4-part requests (tpq 16), so absolute note counts and notes per beat are "
      "not comparable with full real songs; shares and per-note metrics are.")
    A("- 3c bass-on-chord only fires when the classifier finds both a bass and a chord track, which is rarer in "
      "generated files: check the sample counts before trusting it.")
    A("- The shuffled control keeps song A's tempo and time signature and adds B's parts untransposed, so the key and "
      "register clashes are there by construction; that is intended, but any purely rhythmic metric will not see it.")
    A("- The real set is drawn from the LM 4 validation split by the filename rule, so it is disjoint from training "
      "files; it is not restricted to the file types the model was conditioned on.")

    out = {"meta": {"script": "lm5_metrics.py", "mode": "baselines", "workers": workers,
                    "seed_real": 1234, "seed_shuffle": 99,
                    "real_source": "LM 4 val split (first hex byte of file name < 4) from dedupe_lm4/keep.txt",
                    "real_counts": src_n, "lm4_dir": lm4dir, "lm4b_dir": LM4B_LOCK,
                    "shuffled_dir": SHUF_DIR, "elapsed_s": round(time.time() - t0, 1)},
           "gm_ranges": {k: list(v) for k, v in GM_RANGES.items()},
           "table": table, "separation": separation, "sets": summaries}
    json.dump(out, open(out_name + ".json", "w", encoding="utf-8"), indent=1)
    open(out_name + ".md", "w", encoding="utf-8").write("\n".join(L))
    print("wrote", out_name + ".json", out_name + ".md", flush=True)
    for r in table:
        print(f"{r['label'][:32]:32s} real {f(r['real'])}  lm4 {f(r['lm4'])}  lm4b {f(r['lm4b'])}  "
              f"shuf {f(r['shuffled'])}  sep {f(r['separation'], 2)}  {r['verdict']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="LM 5 evaluation metrics for multi-track MIDI")
    ap.add_argument("target", nargs="?", help="directory or glob of .mid/.midi files")
    ap.add_argument("--out", required=True, help="output base name: writes name.json + name.md")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--baselines", action="store_true",
                    help="build the real / LM 4 / LM 4B / shuffled comparison")
    a = ap.parse_args()
    if a.baselines:
        baselines(a.out, a.workers)
        return
    if not a.target:
        ap.error("give a directory or glob, or --baselines")
    if any(ch in a.target for ch in "*?["):
        paths = sorted(glob.glob(a.target))
    else:
        paths = sorted(glob.glob(os.path.join(a.target, "*.mid")) + glob.glob(os.path.join(a.target, "*.midi")))
    if not paths:
        sys.exit(f"no .mid files found at {a.target}")
    res = run_set(os.path.basename(os.path.normpath(a.target)), paths, a.target, a.workers)
    json.dump(res, open(a.out + ".json", "w", encoding="utf-8"), indent=1)
    write_set_md(res, a.out + ".md")
    print(f"wrote {a.out}.json {a.out}.md ({len(paths)} files, {res['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
