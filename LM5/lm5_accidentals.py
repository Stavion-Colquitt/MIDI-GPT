"""Accidental (out-of-scale note) profile: real songs vs LM4 / LM4B / LM5 A / LM5 B.
Per file: share of notes outside the file's own detected key scale (non-drum tracks), duration-weighted share too.
Per set: how many files have any accidentals / >=1% / >=2% / >=5% / >=10%, and the distribution of the share.
"""
import os, sys, glob, random, json
import numpy as np
from multiprocessing import Pool
from symusic import Score
import lm5_metrics as M
import lm3_vocab as V

H = os.path.dirname(os.path.abspath(__file__))


def acc(path):
    try:
        sc = Score(path)
        key = V.controls_from_score(sc).get("key", "none")
        km = M._key_mask(key)
        if km is None:
            return {"path": path, "key": "none"}
        pcs, dur = [], []
        for tr in sc.tracks:
            if tr.is_drum or len(tr.notes) == 0:
                continue
            pcs.append(np.array([n.pitch for n in tr.notes]) % 12)
            dur.append(np.array([n.duration for n in tr.notes], dtype=float))
        if not pcs:
            return {"path": path, "key": "empty"}
        pc = np.concatenate(pcs); du = np.concatenate(dur)
        out = (km[pc] == 0)
        return {"path": path, "key": key, "n": int(len(pc)), "acc": float(out.mean()),
                "acc_dur": float((du * out).sum() / max(du.sum(), 1.0)), "ntracks": len(pcs)}
    except Exception as e:
        return {"path": path, "key": "error", "err": str(e)[:80]}


def real_files():
    vp = M.val_pool()
    rng = random.Random(1234)
    out = []
    for tag in ("lakh", "giga"):
        c = sorted(vp[tag]); rng.shuffle(c)
        out += c[:220]
    return out


def summarize(rows):
    ok = [r for r in rows if "acc" in r and r["n"] >= 100 and r["ntracks"] >= 2]
    a = np.array([r["acc"] for r in ok]); ad = np.array([r["acc_dur"] for r in ok])
    if not len(a):
        return {"n_scored": 0, "n_files": len(rows)}
    d = {"n_files": len(rows), "n_scored": len(ok),
         "key_none_or_empty": sum(1 for r in rows if r["key"] in ("none", "empty")),
         "mean_acc": round(float(a.mean()), 4), "median_acc": round(float(np.median(a)), 4),
         "p10": round(float(np.percentile(a, 10)), 4), "p90": round(float(np.percentile(a, 90)), 4),
         "mean_acc_duration_weighted": round(float(ad.mean()), 4)}
    for t, nm in ((0.0, "any"), (0.01, "ge1pct"), (0.02, "ge2pct"), (0.05, "ge5pct"), (0.10, "ge10pct"), (0.20, "ge20pct")):
        d["share_files_" + nm] = round(float((a > t).mean() if t == 0 else (a >= t).mean()), 3)
    return d


def main():
    sets = {}
    sets["real"] = real_files()
    lm4dir = M.LM4_LOCK if glob.glob(os.path.join(M.LM4_LOCK, "*.mid")) else M.LM4_FALLBACK
    sets["lm4"] = sorted(glob.glob(os.path.join(lm4dir, "*.mid")))
    sets["lm4b"] = sorted(glob.glob(os.path.join(M.LM4B_LOCK, "*.mid")))
    sets["lm5_A"] = sorted(glob.glob(os.path.join(H, "lm5_eval_A_win2048_constrained", "*.mid")))
    sets["lm5_A_free"] = sorted(glob.glob(os.path.join(H, "lm5_eval_A_win2048", "*.mid")))
    sets["lm5_B"] = sorted(glob.glob(os.path.join(H, "lm5_eval_B_win2048_constrained", "*.mid")))
    sets["lm5_B_free"] = sorted(glob.glob(os.path.join(H, "lm5_eval_B_win2048", "*.mid")))
    res, raw = {}, {}
    with Pool(4) as p:
        for name, paths in sets.items():
            rows = p.map(acc, paths, chunksize=4)
            raw[name] = rows
            res[name] = summarize(rows)
            print(name, res[name], flush=True)
    json.dump({"summary": res, "rows": raw}, open(os.path.join(H, "lm5_accidentals_final.json"), "w"))
    keys = ["n_scored", "mean_acc", "median_acc", "p10", "p90", "mean_acc_duration_weighted",
            "share_files_any", "share_files_ge1pct", "share_files_ge2pct", "share_files_ge5pct",
            "share_files_ge10pct", "share_files_ge20pct", "key_none_or_empty"]
    L = ["# Accidentals: real vs models (notes outside the file's own detected key scale)", "",
         "| metric | " + " | ".join(res) + " |", "|---|" + "---|" * len(res)]
    for k in keys:
        L.append(f"| {k} | " + " | ".join(str(res[n].get(k, "-")) for n in res) + " |")
    open(os.path.join(H, "lm5_accidentals_final.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()