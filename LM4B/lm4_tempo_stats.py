"""LM 4 tempo fix, Step 1: measure the tempo problem. CPU only, read-only on the data.

Everything about the training mix comes from the tokens themselves (exact, whole set, no re-parsing):
  (b) tempo-bin histogram: the first prefix token of every song is T0 + tempo_bin (lm3_vocab.control_ids).
  (a) multi-tempo fraction: count the tokenizer's Tempo_* tokens inside each song body. miditok REMI writes one
      Tempo token per tempo event, so that count is n_tempo_changes.
(c) does the median tempo label equal the time-weighted mean tempo (i.e. does the label miss the tempo actually
    heard)? That needs the MIDI, so it runs on a seeded random sample of the training files (dedupe_lm4/keep.txt).

Side outputs:
  lm4_tempo_songinfo.npz  (bin, ntempo arrays, song i = idx row i) - train_lm4_tempo.py reads this
  lm4_tempo_stats.json    the numbers
    py -3.12 lm4_tempo_stats.py                 # full, sample 2000 for (c)
    py -3.12 lm4_tempo_stats.py --sample 0      # skip (c)
"""
import os, sys, json, random, argparse, collections, time
import numpy as np
from pathlib import Path

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from lm3_vocab import TEMPO_NAMES, TEMPO_EDGES

DATA = os.environ.get("LM4_TOKENS", r"D:\Datasets\lakh\tokens_lm4")
KEEP = os.path.join(H, "dedupe_lm4", "keep.txt")
LAKH = r"D:\Datasets\lakh\lmd_full"
GIGA = r"D:\Datasets\gigamidi_mid"
MAX_BYTES = 1_000_000


def bin_of(tempo):
    return int(np.searchsorted(TEMPO_EDGES, tempo, side="right"))


def one_file(path):
    """(median, time-weighted mean, n_tempo_events) or None. read-only."""
    try:
        if os.path.getsize(path) > MAX_BYTES:
            return None
        from symusic import Score
        s = Score(path)
        if s.end() <= 0:
            return None
        ev = sorted(s.tempos, key=lambda t: t.time)
        qpm = [t.qpm for t in ev] or [120.0]
        med = float(np.median(qpm))
        ticks = [t.time for t in ev] + [s.end()]
        wsum = 0.0; tot = 0.0
        for i, q in enumerate(qpm):
            w = max(ticks[i + 1] - ticks[i], 0)
            wsum += w * q; tot += w
        return med, (float(wsum / tot) if tot > 0 else med), len(qpm)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(H, "lm4_tempo_stats.json"))
    a = ap.parse_args()
    t0 = time.time()

    idx = np.load(os.path.join(DATA, "train_idx.npy"))
    data = np.memmap(os.path.join(DATA, "train.bin"), dtype=np.uint16, mode="r")
    n = len(idx)
    from miditok import REMI
    tok = REMI(params=Path(os.path.join(H, "tokenizer.json")))
    tempo_ids = sorted(v for k, v in tok.vocab.items() if "Tempo_" in k)
    is_tempo = np.zeros(8192, bool); is_tempo[tempo_ids] = True
    print(f"{n:,} songs, {len(tempo_ids)} tempo token ids", flush=True)

    bins = np.zeros(n, np.int16); ntempo = np.zeros(n, np.int16)
    for i in range(n):
        st, pl, sl = (int(v) for v in idx[i])
        bins[i] = int(data[st]) - 8192
        body = np.asarray(data[st + pl: st + pl + sl], dtype=np.int64)
        ntempo[i] = int(is_tempo[body[body < 8192]].sum())
        if (i + 1) % 100000 == 0:
            print(f"  scanned {i+1:,}/{n:,} ({time.time()-t0:.0f}s)", flush=True)
    np.savez_compressed(os.path.join(H, "lm4_tempo_songinfo.npz"), bin=bins, ntempo=ntempo)

    C = collections.Counter
    out = {"songs": int(n), "source": "train.bin prefix token 0 + Tempo_* counts in the body; idx row i = song i"}
    c = C(bins.tolist())
    out["tempo_bin_counts"] = {TEMPO_NAMES[b]: int(c.get(b, 0)) for b in range(8)}
    out["tempo_bin_pct"] = {TEMPO_NAMES[b]: round(100 * c.get(b, 0) / n, 1) for b in range(8)}
    out["multi_tempo_frac"] = round(float((ntempo > 1).mean()), 3)
    out["single_tempo_songs"] = int((ntempo <= 1).sum())
    out["tempo_events_hist"] = {int(k): int(v) for k, v in sorted(C(ntempo.tolist()).items()) if k <= 6}
    keep = ntempo <= 1
    cc = C(bins[keep].tolist()); ncl = max(1, int(keep.sum()))
    out["clean_tempo_bin_pct"] = {TEMPO_NAMES[b]: round(100 * cc.get(b, 0) / ncl, 1) for b in range(8)}
    out["clean_single_tempo_share"] = round(float(keep.mean()), 3)

    # cross-check against the per-song controls written by prep_lm4.py (same write order)
    cj = os.path.join(DATA, "controls_train.jsonl")
    if os.path.exists(cj):
        srcs = []; tb = []
        with open(cj, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line); srcs.append(r["src"]); tb.append(r["tempo_bin"])
        if len(tb) == n:
            tb = np.array(tb)
            out["controls_check"] = {"rows": len(tb), "bin_mismatch": int((tb != bins).sum())}
            out["per_source"] = {}
            for src in sorted(set(srcs)):
                m = np.array([s == src for s in srcs])
                cs = C(bins[m].tolist()); nl = max(1, int(m.sum()))
                out["per_source"][src] = {"songs": int(m.sum()),
                                          "tempo_bin_pct": {TEMPO_NAMES[b]: round(100 * cs.get(b, 0) / nl, 1) for b in range(8)},
                                          "multi_tempo_frac": round(float((ntempo[m] > 1).mean()), 3)}
        else:
            out["controls_check"] = {"rows": len(tb), "note": "row count differs from train_idx, skipped"}

    # (c) label vs time-weighted tempo on a seeded sample of the training MIDIs
    if a.sample:
        files = []
        for line in open(KEEP, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            tag, rel = line.split(":", 1)
            files.append((tag, os.path.join(LAKH, rel) if tag == "lakh" else os.path.join(GIGA, rel)))
        files.sort(key=lambda t: t[1])
        random.seed(1)
        pick = random.sample(files, min(a.sample, len(files)))
        from multiprocessing import Pool
        with Pool(a.workers) as p:
            res = [r for r in p.map(one_file, [f for _, f in pick], chunksize=8) if r]
        rel = np.array([abs(t - m) / max(m, 1e-9) for m, t, _ in res])
        diffbin = sum(bin_of(t) != bin_of(m) for m, t, _ in res)
        out["sample"] = {"requested": min(a.sample, len(files)), "parsed": len(res),
                         "pool": {k: v for k, v in C(tag for tag, _ in pick).items()},
                         "multi_tempo_frac": round(float(np.mean([x > 1 for _, _, x in res])), 3),
                         "median_vs_timeweighted": {
                             "mean_abs_rel_diff": round(float(rel.mean()), 4),
                             "median_abs_rel_diff": round(float(np.median(rel)), 4),
                             "frac_within_10pct": round(float((rel <= 0.10).mean()), 3),
                             "frac_different_bin": round(diffbin / max(len(res), 1), 3)}}
    out["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))
    print("STATS DONE ->", a.out, flush=True)


if __name__ == "__main__":
    main()
