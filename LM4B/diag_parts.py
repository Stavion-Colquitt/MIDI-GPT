"""Can instruments be assigned AFTER generation?

Needs the model to emit at least as many distinct musical parts as requested
instruments. CPU only, read-only on every input.

Reads:  lm4_eval/, lm4_tempo_eval_latest/, lm4_tempo_eval/
        each: results.json (rec["asked"]["instruments"], rec["id"]) + req_NN.mid
Writes: diag_parts.json  (only)

    py -3.12 diag_parts.py
"""
import json, os, sys, traceback
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
RUNS = ["lm4_eval", "lm4_tempo_eval_latest", "lm4_tempo_eval"]
MIN_NOTES = 8

FAMILIES = ["Piano", "ChromPerc", "Organ", "Guitar", "Bass", "Strings", "Ensemble", "Brass", "Reed", "Pipe",
            "SynthLead", "SynthPad", "SynthFX", "Ethnic", "Percussive", "SFX", "DRUMS"]

# role split thresholds (documented in the report)
CHORD_POLY = 2.5
BASS_MAX_PITCH = 48.0     # below C3
MEL_POLY_MAX = 1.5


def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def med(v):
    return float(np.median(v)) if len(v) else None


def family_of(program, is_drum):
    if is_drum or program is None or program < 0 or program >= 128:
        return "DRUMS"
    return FAMILIES[min(program // 8, len(FAMILIES) - 1)]


def notes_np(track):
    """(start_ticks, dur_ticks, pitch) numpy arrays for a symusic track."""
    try:
        arr = track.notes.numpy()
        return (np.asarray(arr["time"], dtype=np.float64),
                np.asarray(arr["duration"], dtype=np.float64),
                np.asarray(arr["pitch"], dtype=np.float64))
    except Exception:
        st, du, pi = [], [], []
        for n in track.notes:
            st.append(float(n.time)); du.append(float(n.duration)); pi.append(float(n.pitch))
        return np.array(st), np.array(du), np.array(pi)


def track_stats(track, tpq):
    st, du, pi = notes_np(track)
    n = int(len(st))
    d = {"n_notes": n}
    if n == 0:
        d.update(mean_pitch=None, polyphony=None, notes_per_beat=None)
        return d
    en = st + np.maximum(du, 1.0)
    onsets = np.unique(st)
    if len(onsets) <= 4000:
        poly = np.array([int(np.sum((st <= t) & (en > t))) for t in onsets], dtype=np.float64)
        mp = float(poly.mean())
    else:  # cheap fallback: mean of concurrent notes over a sample of onsets
        sel = onsets[:: max(1, len(onsets) // 4000)]
        poly = np.array([int(np.sum((st <= t) & (en > t))) for t in sel], dtype=np.float64)
        mp = float(poly.mean())
    beats = float(en.max()) / float(tpq) if tpq else None
    d["mean_pitch"] = round(float(pi.mean()), 2)
    d["polyphony"] = round(mp, 2)
    d["notes_per_beat"] = round(n / beats, 2) if beats and beats > 0 else None
    d["beats"] = round(beats, 2) if beats else None
    d["pitch_range"] = [int(pi.min()), int(pi.max())]
    return d


def load_run(run):
    p = os.path.join(H, run, "results.json")
    recs = json.load(open(p, encoding="utf-8"))["results"]
    return recs


def analyse_file(path, asked):
    from symusic import Score
    sc = Score(path)
    tpq = int(getattr(sc, "ticks_per_quarter", 0) or 0)
    tracks = []
    for ti, t in enumerate(sc.tracks):
        st = track_stats(t, tpq if tpq else 480)
        fam = family_of(int(getattr(t, "program", 0)), bool(getattr(t, "is_drum", False)))
        st.update(track_index=ti, program=int(getattr(t, "program", 0)),
                  is_drum=bool(getattr(t, "is_drum", False)), family=fam,
                  nonempty=bool(st["n_notes"] >= MIN_NOTES))
        tracks.append(st)
    nonempty = [t for t in tracks if t["nonempty"]]
    fams = sorted({t["family"] for t in nonempty})
    # role split over non-empty, non-drum tracks (median pitch per file)
    nd = [t for t in nonempty if not t["is_drum"] and t["family"] != "DRUMS"]
    pitches = [t["mean_pitch"] for t in nd if t["mean_pitch"] is not None]
    med_pitch = med(pitches)
    for t in nd:
        if t["polyphony"] >= CHORD_POLY:
            t["role"] = "chord"
        elif (t["mean_pitch"] is not None and med_pitch is not None and t["mean_pitch"] < BASS_MAX_PITCH
              and t["polyphony"] <= MEL_POLY_MAX):
            t["role"] = "bass"
        elif (t["mean_pitch"] is not None and med_pitch is not None and t["polyphony"] < MEL_POLY_MAX
              and t["mean_pitch"] >= med_pitch):
            t["role"] = "melody"
        else:
            t["role"] = "other"
    for t in nonempty:
        if "role" not in t:
            t["role"] = "drums"
    return {
        "ticks_per_quarter": tpq,
        "n_tracks_total": len(tracks),
        "n_nonempty": len(nonempty),
        "families_present": fams,
        "has_drums": any(t["role"] == "drums" for t in nonempty),
        "tracks": tracks,
        "file_median_pitch": med_pitch,
    }


def analyse_run(run):
    recs = load_run(run)
    out = {"run": run, "n_records": len(recs), "files": []}
    errs = []
    for rec in recs:
        rid = rec.get("id") or ""
        asked = [f for f in (rec.get("asked") or {}).get("instruments", []) if f]
        asked_set = sorted(set(asked))
        ev_got = sorted({f for f in ((rec.get("got") or {}).get("instruments") or []) if f})
        p = os.path.join(H, run, f"{rid}.mid")
        entry = {"file": f"{run}/{rid}.mid", "id": rid, "asked": asked_set,
                 "asked_n": len(asked_set), "got_eval": ev_got}
        if not os.path.exists(p):
            entry["error"] = "mid missing"
            out["files"].append(entry)
            continue
        try:
            a = analyse_file(p, asked_set)
        except Exception:
            entry["error"] = traceback.format_exc(limit=2)[-400:]
            errs.append(rid)
            out["files"].append(entry)
            continue
        entry.update(a)
        entry["missing_from_midi"] = sorted(set(asked_set) - set(a["families_present"]))
        entry["extra_in_midi"] = sorted(set(a["families_present"]) - set(asked_set))
        # same-family duplicate tracks among non-empty
        dup = {}
        for t in a["tracks"]:
            if t["nonempty"]:
                dup.setdefault(t["family"], 0)
                dup[t["family"]] += 1
        entry["dup_families"] = {k: v for k, v in dup.items() if v >= 2}
        out["files"].append(entry)
    out["n_errors"] = len(errs)
    return out


def summarise(r):
    files = [f for f in r["files"] if "error" not in f and "n_nonempty" in f]
    n = len(files)
    q1 = {}
    dist_tracks, dist_asked, dist_delta = {}, {}, {}
    ge = lost = 0
    for f in files:
        dist_tracks[f["n_nonempty"]] = dist_tracks.get(f["n_nonempty"], 0) + 1
        dist_asked[f["asked_n"]] = dist_asked.get(f["asked_n"], 0) + 1
        d = f["n_nonempty"] - f["asked_n"]
        dist_delta[d] = dist_delta.get(d, 0) + 1
        if f["n_nonempty"] >= f["asked_n"]:
            ge += 1
        else:
            lost += 1
    q1 = {
        "n_files": n,
        "dist_nonempty_tracks": {str(k): dist_tracks[k] for k in sorted(dist_tracks)},
        "dist_asked_families": {str(k): dist_asked[k] for k in sorted(dist_asked)},
        "dist_delta_tracks_minus_asked": {str(k): dist_delta[k] for k in sorted(dist_delta)},
        "n_tracks_ge_asked": ge, "pct_tracks_ge_asked": pct(ge, n),
        "n_tracks_lt_asked": lost, "pct_tracks_lt_asked": pct(lost, n),
        "mean_nonempty_tracks": round(sum(f["n_nonempty"] for f in files) / n, 2) if n else None,
        "mean_asked": round(sum(f["asked_n"] for f in files) / n, 2) if n else None,
    }

    missed = [f for f in files if f["missing_from_midi"]]
    m = len(missed)
    ge_m = [f for f in missed if f["n_nonempty"] >= f["asked_n"]]
    lt_m = [f for f in missed if f["n_nonempty"] < f["asked_n"]]
    q2 = {
        "n_missed_requests": m, "pct_of_files": pct(m, n),
        "n_missed_but_tracks_ge_asked": len(ge_m),
        "pct_missed_tracks_ge_asked": pct(len(ge_m), m),
        "n_missed_and_tracks_lt_asked": len(lt_m),
        "pct_missed_tracks_lt_asked": pct(len(lt_m), m),
        "examples_tracks_ge_asked": [{"file": f["file"], "asked": f["asked"], "got": f["families_present"],
                                      "missing": f["missing_from_midi"], "n_nonempty": f["n_nonempty"]}
                                     for f in ge_m[:12]],
        "examples_tracks_lt_asked": [{"file": f["file"], "asked": f["asked"], "got": f["families_present"],
                                      "missing": f["missing_from_midi"], "n_nonempty": f["n_nonempty"]}
                                     for f in lt_m[:12]],
    }

    dup_reqs = [f for f in missed if f["dup_families"]]
    spare = [f for f in dup_reqs if any(k not in f["asked"] for k in f["dup_families"])]
    dup_counts = {}
    for f in dup_reqs:
        for k, v in f["dup_families"].items():
            dup_counts[k] = dup_counts.get(k, 0) + 1
    # how many dup tracks are needed: at least one spare track beyond one per asked family
    q3 = {
        "n_missed_with_same_family_dup": len(dup_reqs),
        "pct_of_missed": pct(len(dup_reqs), m),
        "n_missed_with_dup_of_unasked_family": len(spare),
        "dup_family_counts": dict(sorted(dup_counts.items(), key=lambda kv: -kv[1])),
        "examples": [{"file": f["file"], "asked": f["asked"], "missing": f["missing_from_midi"],
                      "dup_families": f["dup_families"], "n_nonempty": f["n_nonempty"]}
                     for f in dup_reqs[:12]],
    }

    roles = {}
    quartet = 0
    quartet_miss = 0
    for f in files:
        rs = [t.get("role") for t in f["tracks"] if t.get("nonempty")]
        for x in rs:
            roles[x] = roles.get(x, 0) + 1
        have = set(rs)
        ok = {"drums", "bass", "chord", "melody"} <= have
        if ok:
            quartet += 1
            if f["missing_from_midi"]:
                quartet_miss += 1
    q4 = {
        "role_counts": {k: roles.get(k, 0) for k in ("drums", "bass", "chord", "melody", "other")},
        "n_files_with_drums_bass_chord_melody": quartet,
        "pct_files_with_quartet": pct(quartet, n),
        "n_quartet_but_missed_instrument": quartet_miss,
        "n_files_with_drums": sum(1 for f in files if f["has_drums"]),
        "pct_files_with_drums": pct(sum(1 for f in files if f["has_drums"]), n),
    }

    mism = [f for f in files if sorted(f["families_present"]) != sorted(f["got_eval"])]
    qx = {"n_family_set_mismatch_vs_eval": len(mism),
          "examples": [{"file": f["file"], "midi": f["families_present"], "eval": f["got_eval"]}
                       for f in mism[:8]]}
    return {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "sanity": qx, "n_errors": r["n_errors"]}


def main():
    out = {"meta": {"script": "diag_parts.py", "min_notes_nonempty": MIN_NOTES,
                    "chord_poly": CHORD_POLY, "bass_max_mean_pitch": BASS_MAX_PITCH,
                    "melody_poly_max": MEL_POLY_MAX,
                    "note": "non-empty = >=8 notes; families = GM group of 8, DRUMS if is_drum or program<0",
                    "numpy": np.__version__}, "runs": {}}
    try:
        import symusic
        out["meta"]["symusic"] = symusic.__version__
    except Exception:
        out["meta"]["symusic"] = None
    for run in RUNS:
        r = analyse_run(run)
        s = summarise(r)
        r["summary"] = s
        out["runs"][run] = r
        print(f"== {run}: files={s['q1']['n_files']} "
              f"ge_asked={s['q1']['n_tracks_ge_asked']} ({s['q1']['pct_tracks_ge_asked']}%) "
              f"missed={s['q2']['n_missed_requests']} "
              f"missed_ge={s['q2']['n_missed_but_tracks_ge_asked']} "
              f"dup={s['q3']['n_missed_with_same_family_dup']} "
              f"quartet={s['q4']['n_files_with_drums_bass_chord_melody']} "
              f"err={s['n_errors']}")
    p = os.path.join(H, "diag_parts.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()
