"""LM 5 lead (melody) classifier: learn which track carries the melody from songs whose track names say so.

Labels come ONLY from track names (lead|melody|vocal|solo|voice); features never use names. A per-track model scores
every non-drum track in a song; the song's lead is the arg-max. Compared against the hand-written heuristic (names
blanked) on held-out named songs, split by song.
"""
import os, sys, json, random, time, argparse, math, hashlib
import numpy as np
from multiprocessing import Pool
import lm5_tok as T
import lm5_roles as R

H = os.path.dirname(os.path.abspath(__file__))
LAKH = r"D:\Datasets\lakh\lmd_full"
GIGA = r"D:\Datasets\gigamidi_mid"
FAMS = list(getattr(T, "FAMILIES"))
MAX_BYTES = 3_000_000
FEAT_NAMES = []


def list_midis(root):
    out = []
    for d, _s, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith((".mid", ".midi")):
                out.append(os.path.join(d, f))
    return out


def _z(xs):
    a = np.asarray(xs, dtype=float)
    sd = a.std()
    return (a - a.mean()) / sd if sd > 1e-9 else np.zeros_like(a)


def song_feats(pd):
    """Per non-drum part feature vectors (no names). Returns (nd_indices, rows, names)."""
    tpq = int(pd["tpq"]) or 480
    step = max(tpq // 4, 1)
    parts = pd["parts"]
    nd = [(i, p) for i, p in enumerate(parts) if not p["is_drum"]]
    ends = [max(t + d for t, d, _p, _v in p["notes"]) for _, p in nd]
    n_slots = int(min(max(ends) // step + 1, 6000))
    A = np.full((len(nd), n_slots), -1, dtype=np.int16)
    for j, (_i, p) in enumerate(nd):
        row = A[j]
        for (t, d, pi, _v) in p["notes"]:
            s = t // step
            if s >= n_slots:
                continue
            e = min(n_slots, max(s + 1, (t + d + step - 1) // step))
            seg = row[s:e]
            np.maximum(seg, pi, out=seg)
    snd = A >= 0
    anyS = max(int(snd.any(0).sum()), 1)
    topv = A.max(0)
    k = len(nd)
    bar_ticks = 4 * tpq
    base = []
    for j, (_i, p) in enumerate(nd):
        notes = sorted(p["notes"])
        on = np.array([x[0] for x in notes]); du = np.array([x[1] for x in notes])
        pit = np.array([x[2] for x in notes]); vel = np.array([x[3] for x in notes])
        f = p["feats"]
        own = snd[j]
        others = np.delete(A, j, axis=0).max(0) if k > 1 else np.full(n_slots, -1, dtype=np.int16)
        cover = own.sum() / anyS
        skyline = ((A[j] >= others) & own).sum() / max(int(own.sum()), 1)
        topshare = ((A[j] == topv) & own).sum() / anyS
        iv = np.abs(np.diff(pit)) if len(pit) > 1 else np.zeros(1)
        ioi = np.diff(on) / step if len(on) > 1 else np.zeros(1)
        seen, rep, nonempty = set(), 0, 0
        bars = {}
        for t, pi in zip(on, pit):
            b = int(t // bar_ticks)
            if b < 64:
                bars.setdefault(b, []).append(int(pi) % 12)
        for b in sorted(bars):
            key = tuple(bars[b])
            nonempty += 1
            if key in seen:
                rep += 1
            seen.add(key)
        base.append([f["n"], f["meanpitch"], float(pit.std()), f["poly"], f["npb"], f["hi"] - f["lo"],
                     cover, skyline, topshare, float((iv <= 2).mean()), float((iv == 0).mean()),
                     float(iv.mean()), float((iv >= 7).mean()), float(ioi.std()),
                     len(set(du.tolist())) / max(len(du), 1), rep / max(nonempty, 1), float(vel.mean()),
                     float(vel.std())])
    B = np.array(base, dtype=float)
    zc = [0, 1, 3, 4, 6, 7, 8]
    Z = np.stack([_z(B[:, c]) for c in zc], axis=1)
    rank_pitch = (-B[:, 1]).argsort().argsort() / max(k - 1, 1)
    rows = []
    for j, (_i, p) in enumerate(nd):
        fam = [1.0 if p["family"] == fm else 0.0 for fm in FAMS]
        rows.append(list(B[j]) + list(Z[j]) + [rank_pitch[j], float(k), float(len(parts))] + fam)
    return [i for i, _ in nd], rows, [(p["name"], p["family"], p["feats"]["n"], round(p["feats"]["meanpitch"], 1))
                                      for _, p in nd]


def work(path):
    try:
        if os.path.getsize(path) > MAX_BYTES:
            return None
        pd = T.song_to_parts(path)
    except Exception:
        return None
    if not pd or pd["n_bars"] < 8:
        return None
    parts = pd["parts"]
    if sum(1 for p in parts if not p["is_drum"]) < 3:
        return None
    named = [i for i, p in enumerate(parts) if not p["is_drum"] and any(w in p["name"].lower() for w in R.LEAD_WORDS)]
    if not named:
        return {"path": path, "labeled": False}
    try:
        idxs, rows, meta = song_feats(pd)
    except Exception:
        return None
    li = max(named, key=lambda i: parts[i]["feats"]["n"])
    blank = [dict(p, name="") for p in parts]
    hi, _r, _c, _s = R.pick_lead(blank)
    return {"path": path, "labeled": True, "src": "lakh" if path.startswith(LAKH) else "giga",
            "idxs": idxs, "rows": rows, "meta": meta, "label": idxs.index(li), "heur": (idxs.index(hi) if hi in idxs else -1)}


def build(a):
    cache = os.path.join(H, "lm5_leadclf_rows.jsonl")
    done = []
    if os.path.exists(cache) and not a.rebuild:
        done = [json.loads(l) for l in open(cache, encoding="utf-8")]
        print("cache rows:", len(done), flush=True)
        return done
    t0 = time.time()
    lak, gig = list_midis(LAKH), list_midis(GIGA)
    print(f"listed lakh {len(lak):,} giga {len(gig):,} in {time.time()-t0:.0f}s", flush=True)
    rng = random.Random(a.seed)
    rng.shuffle(lak); rng.shuffle(gig)
    paths = [p for pair in zip(lak, gig) for p in pair]
    out = open(cache, "w", encoding="utf-8")
    n_lab = n_seen = 0
    t0 = time.time()
    with Pool(a.workers) as pool:
        for res in pool.imap_unordered(work, paths, chunksize=32):
            n_seen += 1
            if res and res.get("labeled"):
                done.append(res)
                out.write(json.dumps(res) + "\n")
                n_lab += 1
            if n_seen % 2000 == 0:
                print(f"scanned {n_seen:,} | labeled songs {n_lab:,} | {time.time()-t0:.0f}s", flush=True)
                out.flush()
            if n_lab >= a.target or time.time() - t0 > a.max_min * 60:
                pool.terminate()
                break
    out.close()
    print(f"built {n_lab} labeled songs from {n_seen:,} files in {time.time()-t0:.0f}s", flush=True)
    return done


def split_of(path):
    return int(hashlib.md5(path.encode()).hexdigest(), 16) % 10 < 2  # True = test (20%)


def evaluate(songs, pred_fn):
    tot = ex = fam = top2 = 0
    for s in songs:
        pr = pred_fn(s)
        if pr is None:
            tot += 1
            continue
        tot += 1
        order = pr["order"]
        ex += int(order[0] == s["label"])
        top2 += int(s["label"] in order[:2])
        fam += int(s["meta"][order[0]][1] == s["meta"][s["label"]][1])
    return {"n": tot, "exact": ex / max(tot, 1), "family": fam / max(tot, 1), "top2": top2 / max(tot, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=4000)
    ap.add_argument("--max-min", type=float, default=25)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    songs = build(a)
    if len(songs) < 200:
        sys.exit("too few labeled songs")
    from sklearn.ensemble import HistGradientBoostingClassifier
    import joblib
    tr = [s for s in songs if not split_of(s["path"])]
    te = [s for s in songs if split_of(s["path"])]
    X = np.array([r for s in tr for r in s["rows"]], dtype=float)
    y = np.array([int(j == s["label"]) for s in tr for j in range(len(s["rows"]))])
    print(f"train songs {len(tr)} rows {len(X)} pos {y.mean():.3f} | test songs {len(te)}", flush=True)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.07, max_leaf_nodes=24,
                                         l2_regularization=1.0, random_state=0)
    clf.fit(X, y)
    joblib.dump({"clf": clf, "fams": FAMS}, os.path.join(H, "lm5_leadclf.joblib"))

    def clf_pred(s):
        p = clf.predict_proba(np.array(s["rows"], dtype=float))[:, 1]
        return {"order": list(np.argsort(-p)), "p": p}

    def heur_pred(s):
        if s["heur"] < 0:
            return None
        rest = [j for j in range(len(s["rows"])) if j != s["heur"]]
        return {"order": [s["heur"]] + rest}

    res = {"n_labeled_songs": len(songs), "train_songs": len(tr), "test_songs": len(te),
           "classifier": evaluate(te, clf_pred), "heuristic_names_blanked": evaluate(te, heur_pred)}
    for src in ("lakh", "giga"):
        sub = [s for s in te if s["src"] == src]
        res[f"classifier_{src}"] = evaluate(sub, clf_pred)
        res[f"heuristic_{src}"] = evaluate(sub, heur_pred)
    res["note"] = ("labels = track names only; features never use names; test split by song path hash (20%). "
                   "Named songs may differ in style from unnamed ones, so treat as an upper bound on unnamed songs.")
    json.dump(res, open(os.path.join(H, "lm5_leadclf_results.json"), "w", encoding="utf-8"), indent=1)
    md = ["# LM 5 lead classifier vs heuristic (held-out named-lead songs)", "",
          f"{res['n_labeled_songs']} labeled songs (train {res['train_songs']}, test {res['test_songs']}).", "",
          "| model | set | songs | exact track | same family | in top 2 |", "|---|---|---|---|---|---|"]
    for name, key in (("classifier", "classifier"), ("heuristic", "heuristic_names_blanked"),
                      ("classifier", "classifier_lakh"), ("heuristic", "heuristic_lakh"),
                      ("classifier", "classifier_giga"), ("heuristic", "heuristic_giga")):
        r = res[key]
        sset = key.split("_")[-1] if key.endswith(("lakh", "giga")) else "all"
        md.append(f"| {name} | {sset} | {r['n']} | {r['exact']:.3f} | {r['family']:.3f} | {r['top2']:.3f} |")
    md += ["", res["note"]]
    open(os.path.join(H, "lm5_leadclf_results.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)

    # apply to the 50 hand-check songs
    hc = os.path.join(H, "lm5_handcheck_midi")
    lines = ["# Classifier vs current rule on the 50 hand-check songs", "",
             "| song id | current rule lead (name / family / notes) | classifier lead (name / family / notes) | p | agree |",
             "|---|---|---|---|---|"]
    agree = n = 0
    for f in sorted(os.listdir(hc)):
        if not f.endswith(".mid"):
            continue
        pd = T.song_to_parts(os.path.join(hc, f))
        if not pd:
            continue
        parts = R.label_roles([dict(p) for p in pd["parts"]])
        cur = next((i for i, p in enumerate(parts) if p.get("lead")), None)
        idxs, rows, meta = song_feats(pd)
        p = clf.predict_proba(np.array(rows, dtype=float))[:, 1]
        j = int(np.argmax(p)); pi = idxs[j]
        def d(i):
            if i is None:
                return "none"
            q = pd["parts"][i]
            return f"{q['name'] or '-'} / {q['family']} / {q['feats']['n']}"
        ok = cur == pi
        agree += int(ok); n += 1
        lines.append(f"| {f[:8]} | {d(cur)} | {d(pi)} | {p[j]:.2f} | {'yes' if ok else '**NO**'} |")
    lines += ["", f"agree on {agree}/{n}"]
    open(os.path.join(H, "lm5_leadclf_handcheck.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"handcheck agree {agree}/{n}", flush=True)


if __name__ == "__main__":
    main()
