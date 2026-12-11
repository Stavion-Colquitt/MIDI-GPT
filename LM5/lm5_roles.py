"""LM 5 role and lead labelling for whole songs (one label per part).

Rules (from the LM 5 brief):
    drums = is_drum
    bass  = polyphony <= 1.5 and mean pitch < 48 (non-drum)
    chord = polyphony >= 2.5
    LEAD  = name rule first (track name case-insensitively matches lead|melody|vocal|solo|voice, highest note
            count wins), else heuristic: z(mean pitch) + 0.5*z(notes) among candidates with polyphony < 1.5 and
            >= 50 notes, plus a family prior (SynthLead +1.0, Reed +0.6, Pipe +0.6, Piano +0.3, Guitar +0.2,
            Ensemble +0.2, Brass +0.1; Bass and DRUMS are excluded)
    other = everything else
At most one LEAD per song. Confidence: 1.0 for the name rule, else the margin between the top two scores.
"""
import numpy as np

LEAD_WORDS = ("lead", "melody", "vocal", "solo", "voice")
FAMILY_PRIOR = {"SynthLead": 1.0, "Reed": 0.6, "Pipe": 0.6, "Piano": 0.3, "Guitar": 0.2,
                "Ensemble": 0.2, "Brass": 0.1}
LEAD_EXCLUDE_FAMILIES = ("Bass", "DRUMS")
MAX_POLY_LEAD = 1.5
MIN_NOTES_LEAD = 50
BASS_MAX_POLY = 1.5
BASS_MAX_PITCH = 48.0
CHORD_MIN_POLY = 2.5


def track_feats(notes, tpq, n_bars=None):
    """n, mean pitch, polyphony (mean simultaneously sounding notes), notes/bar, range."""
    if not len(notes):
        return None
    t = np.array([n.time for n in notes], dtype=np.int64)
    d = np.array([n.duration for n in notes], dtype=np.int64)
    p = np.array([n.pitch for n in notes], dtype=np.int64)
    order = np.argsort(t, kind="stable")
    ss = t[order]
    es = np.sort(t + d)
    active = np.searchsorted(ss, ss, side="right") - np.searchsorted(es, ss, side="right")
    end_tick = int((t + d).max())
    beats = max(end_tick / float(tpq or 480), 1e-6)
    n = int(len(p))
    npb = n / max((n_bars or 0), 1) if n_bars else n / (beats / 4.0)
    return {"n": n, "meanpitch": float(p.mean()), "poly": float(active.mean()), "npb": float(npb),
            "lo": int(p.min()), "hi": int(p.max()), "beats": float(beats)}


def _z(xs):
    a = np.asarray(xs, dtype=float)
    if a.size == 0:
        return a
    sd = a.std()
    return (a - a.mean()) / sd if sd > 1e-9 else np.zeros_like(a)


LEAD_MODEL_PATH = None          # set below; classifier trained by lm5_leadclf.py (names never used as features)
LEAD_MODEL_CUTOFF = 0.15        # picks with p below this get no LEAD (about 4% of held-out songs)
USE_LEAD_MODEL = True
_CLF = {}


def _lead_model():
    if "m" not in _CLF:
        try:
            import os, joblib
            path = LEAD_MODEL_PATH or os.path.join(os.path.dirname(os.path.abspath(__file__)), "lm5_leadclf.joblib")
            _CLF["m"] = joblib.load(path)["clf"]
        except Exception:
            _CLF["m"] = None
    return _CLF["m"]


def _model_pick(parts, tpq):
    """Index of the classifier's lead among non-drum parts, with its probability; None if unavailable."""
    m = _lead_model()
    if m is None or not tpq:
        return None
    try:
        import numpy as _np
        import lm5_leadclf as LC
        idxs, rows, _meta = LC.song_feats({"tpq": tpq, "parts": parts})
        pr = m.predict_proba(_np.array(rows, dtype=float))[:, 1]
        j = int(_np.argmax(pr))
        return idxs[j], float(pr[j]), {idxs[k]: round(float(pr[k]), 3) for k in range(len(idxs))}
    except Exception:
        return None


def pick_lead(parts, tpq=None):
    """Returns (index or None, rule, confidence, scores dict)."""
    cands = [i for i, p in enumerate(parts) if not p["is_drum"]]
    named = [i for i in cands if any(w in (p_name(parts[i]).lower()) for w in LEAD_WORDS)]
    if named:
        best = max(named, key=lambda i: parts[i]["feats"]["n"])
        return best, "name", 1.0, {i: None for i in named}
    if USE_LEAD_MODEL and tpq:
        mp = _model_pick(parts, tpq)
        if mp is not None:
            bi, bp, sc = mp
            if bp < LEAD_MODEL_CUTOFF:
                return None, "model", round(bp, 3), sc
            return bi, "model", round(bp, 3), sc
    pool = [i for i in cands if parts[i]["family"] not in LEAD_EXCLUDE_FAMILIES
            and parts[i]["feats"]["poly"] < MAX_POLY_LEAD and parts[i]["feats"]["n"] >= MIN_NOTES_LEAD]
    if not pool:
        return None, "heuristic", 0.0, {}
    zp = _z([parts[i]["feats"]["meanpitch"] for i in pool])
    zn = _z([parts[i]["feats"]["n"] for i in pool])
    sc = {i: float(zp[k] + 0.5 * zn[k] + FAMILY_PRIOR.get(parts[i]["family"], 0.0)) for k, i in enumerate(pool)}
    ranked = sorted(sc.items(), key=lambda kv: -kv[1])
    best = ranked[0][0]
    margin = float(ranked[0][1] - ranked[1][1]) if len(ranked) > 1 else float(ranked[0][1])
    return best, "heuristic", round(margin, 3), {i: round(v, 3) for i, v in sc.items()}


def p_name(p):
    return p.get("name") or ""


def label_roles(parts, tpq=None):
    """Assigns in place: 'role', 'lead' (bool), 'lead_rule', 'lead_conf', 'lead_scores'. Returns the parts list."""
    lead_i, rule, conf, scores = pick_lead(parts, tpq)
    for i, p in enumerate(parts):
        f = p["feats"]
        if i == lead_i:
            role = "LEAD"
        elif p["is_drum"]:
            role = "DRUMS"
        elif f["poly"] <= BASS_MAX_POLY and f["meanpitch"] < BASS_MAX_PITCH:
            role = "BASS"
        elif f["poly"] >= CHORD_MIN_POLY:
            role = "CHORD"
        else:
            role = "OTHER"
        p["role"] = role
        p["lead"] = i == lead_i
        p["lead_rule"] = rule if i == lead_i else ""
        p["lead_conf"] = conf if i == lead_i else 0.0
        p["lead_scores"] = scores
    return parts
