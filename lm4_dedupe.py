"""LM4 phase A2b: near-duplicate clustering over Lakh keep-set + GigaMIDI, val-safe.

Same two layers and thresholds as dedupe_lakh.py (exact 16th-grid (onset,pitch) sha1 + MinHash/LSH over
k=5 top-line interval shingles, Jaccard>=0.7, note-count ratio 0.6). fingerprint()/find()/low_priority are
imported unchanged from dedupe_lakh.py so the definition of "duplicate" is literally the same code.

Ties: a Lakh copy always beats a GigaMIDI copy; then more non-drum tracks, then more notes.
Val protection: every cluster that contains one of LM3's validation files keeps only that val file
(the other members are dropped from training) so LM4's val songs are not memorised by the train set.
Writes dedupe_lm4/{keep.txt,drop.txt,summary.json,val_files.txt}.
"""
import os, sys, json, time, pickle, argparse, collections, ctypes
import numpy as np
from multiprocessing import Pool

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from dedupe_lakh import fingerprint, find, low_priority, NPERM, BANDS, ROWS

LAKH = r"D:\Datasets\lakh\lmd_full"
GIGA = r"D:\Datasets\gigamidi_mid"
DV2 = os.path.join(H, "dedupe_v2")
LM3TOK = r"D:\Datasets\lakh\tokens_lm3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--giga-root", default=GIGA)
    ap.add_argument("--out", default=os.path.join(H, "dedupe_lm4"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--jaccard", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    low_priority(); os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    ent = []   # dicts: src, rel, abs, exact, sig, notes, tracks, status

    # ---- Lakh keep-set from the existing cache (only the 130,623 keepers)
    keep_txt = [l.strip() for l in open(os.path.join(DV2, "keep.txt")) if l.strip()]
    keep_set = {k.replace("/", "\\") for k in keep_txt}
    cache = pickle.load(open(os.path.join(DV2, "fp_cache.pkl"), "rb"))
    n_lakh = 0
    for (path, exact, sig, notes, tracks, status) in cache:
        rel = os.path.relpath(path, LAKH)
        if rel.replace("/", "\\") not in keep_set:
            continue
        ent.append(dict(src="lakh", rel=rel, abs=path, exact=exact, sig=sig,
                        notes=int(notes or 0), tracks=int(tracks or 0), status=status))
        n_lakh += 1
    print(f"Lakh keepers with fingerprints: {n_lakh:,} (keep.txt {len(keep_set):,})", flush=True)

    # ---- LM3 validation files (basenames) = the files to protect
    val_names = set()
    with open(os.path.join(LM3TOK, "controls_val.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                val_names.add(json.loads(line)["file"].lower())
    print(f"LM3 val files: {len(val_names):,}", flush=True)

    # ---- GigaMIDI fingerprints
    files = [os.path.join(a.giga_root, f) for f in sorted(os.listdir(a.giga_root)) if f.lower().endswith(".mid")]
    if a.limit:
        files = files[: a.limit]
    print(f"GigaMIDI files to fingerprint: {len(files):,}", flush=True)
    res = []
    with Pool(a.workers, initializer=low_priority) as pool:
        for i, r in enumerate(pool.imap(fingerprint, files, chunksize=32), 1):
            res.append(r)
            if i % 20000 == 0:
                print(f"  fingerprinted {i:,}/{len(files):,} {time.time()-t0:.0f}s", flush=True)
    for (path, exact, sig, notes, tracks, status) in res:
        ent.append(dict(src="giga", rel=os.path.basename(path), abs=path, exact=exact, sig=sig,
                        notes=int(notes or 0), tracks=int(tracks or 0), status=status))
    del res
    n = len(ent)
    print(f"total entries {n:,} ({time.time()-t0:.0f}s)", flush=True)

    parent = list(range(n))
    unread = [i for i in range(n) if ent[i]["exact"] is None]
    good = [i for i in range(n) if ent[i]["exact"] is not None]

    # layer 1: exact
    seen = {}; exact_merges = 0
    for i in good:
        j = seen.get(ent[i]["exact"])
        if j is None:
            seen[ent[i]["exact"]] = i
        else:
            ri, rj = find(parent, i), find(parent, j)
            if ri != rj:
                parent[ri] = rj; exact_merges += 1
    print(f"exact merges {exact_merges:,}", flush=True)

    # layer 2: MinHash LSH
    idx = [i for i in good if ent[i]["sig"] is not None]
    sigs = np.stack([ent[i]["sig"] for i in idx]) if idx else np.zeros((0, NPERM), np.int32)
    near_merges = 0
    for b in range(BANDS):
        band = sigs[:, b * ROWS:(b + 1) * ROWS]
        buckets = {}
        for pos in range(len(idx)):
            buckets.setdefault(band[pos].tobytes(), []).append(pos)
        for members in buckets.values():
            if len(members) < 2 or len(members) > 300:
                continue
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    px, py = members[x], members[y]
                    nx, ny = ent[idx[px]]["notes"], ent[idx[py]]["notes"]
                    if min(nx, ny) / max(nx, ny, 1) < 0.6:
                        continue
                    if (sigs[px] == sigs[py]).mean() >= a.jaccard:
                        ri, rj = find(parent, idx[px]), find(parent, idx[py])
                        if ri != rj:
                            parent[ri] = rj; near_merges += 1
        print(f"band {b+1}/{BANDS} near merges {near_merges:,} {time.time()-t0:.0f}s", flush=True)

    clusters = {}
    for i in range(n):
        clusters.setdefault(find(parent, i), []).append(i)

    def score(i):
        e = ent[i]
        return (1 if e["src"] == "lakh" else 0, e["tracks"], e["notes"])

    keep, drop, valkeep = [], [], []
    reasons = collections.Counter()
    per_src_keep = collections.Counter(); per_src_drop = collections.Counter()
    multi = 0; val_clusters = 0
    for members in clusters.values():
        if len(members) > 1:
            multi += 1
        valm = [i for i in members if ent[i]["src"] == "lakh"
                and os.path.basename(ent[i]["rel"]).lower() in val_names]
        if valm:
            val_clusters += 1
            for i in valm:
                valkeep.append(ent[i]["rel"])
            for i in members:
                if i in valm:
                    continue
                e = ent[i]
                tag = ("lakh:" + e["rel"]) if e["src"] == "lakh" else ("giga:" + e["rel"])
                drop.append(tag); reasons["val_cluster_mate"] += 1; per_src_drop[e["src"]] += 1
            continue
        realmem = [i for i in members if ent[i]["exact"] is not None]
        if not realmem:  # all unreadable
            continue
        best = max(realmem, key=score)
        for i in members:
            e = ent[i]
            tag = ("lakh:" + e["rel"]) if e["src"] == "lakh" else ("giga:" + e["rel"])
            if i == best:
                keep.append(tag); per_src_keep[e["src"]] += 1
            else:
                drop.append(tag); per_src_drop[e["src"]] += 1
                reasons["unreadable" if e["exact"] is None else "duplicate"] += 1

    with open(os.path.join(a.out, "keep.txt"), "w") as f:
        f.write("\n".join(sorted(keep)))
    with open(os.path.join(a.out, "drop.txt"), "w") as f:
        f.write("\n".join(sorted(drop)))
    with open(os.path.join(a.out, "val_files.txt"), "w") as f:
        f.write("\n".join(sorted(valkeep)))
    summary = {
        "lakh_keepers": n_lakh, "giga_files": len(files), "entries": n,
        "unreadable": len(unread), "no_pitched_notes": sum(1 for i in good if ent[i]["sig"] is None and ent[i]["notes"] == 0),
        "exact_merges": exact_merges, "near_merges": near_merges,
        "clusters": len(clusters), "clusters_with_dups": multi,
        "keep": len(keep), "keep_per_source": dict(per_src_keep),
        "drop": len(drop), "drop_per_source": dict(per_src_drop), "drop_reasons": dict(reasons),
        "val_files_protected": len(valkeep), "clusters_containing_val_files": val_clusters,
        "jaccard_threshold": a.jaccard, "minutes": round((time.time() - t0) / 60, 1),
    }
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1), flush=True)
    print("DEDUPE DONE", flush=True)


if __name__ == "__main__":
    main()
