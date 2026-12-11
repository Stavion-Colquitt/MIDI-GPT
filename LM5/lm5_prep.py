"""LM 5 pilot data prep: encode the pilot slice in variants A and B (block_bars 4) into lm5_data/pilot/{A,B}.

NEW file. Read-only on D:/Datasets. CPU only, <= 3 workers.

Selection: seeded (seed 2026) sample of --per-source (default 4,000) files from Lakh lmd_full and GigaMIDI mid,
then the LM 5 keep rules: song_to_parts (parts with < 20 notes dropped there) plus >= 8 bars and >= 4 parts kept.
Split: the LM 4 / LM 3 rule, is_val(p) = int(basename(p)[:2], 16) < 4 (same as prep_lm3.is_val).

Output per variant <out>/<variant>/:
    train.bin / val.bin   uint16 ids, songs concatenated, EOT (base id 2) at the end of every song
    idx.npy               int64 rows (start, len, n_parts, n_blocks), one row per song, file order
    meta.json             counts, vocab, variant, block_bars, token totals, lead-rule statistics
    songs.jsonl           one line per song (file, src, split, n_parts, n_bars, n_blocks, tokens, lead_rule)
Songs longer than 2,048 tokens are kept whole in the files; the training loader windows them on BLOCK_START
boundaries.

    py -3.12 lm5_prep.py --workers 3                       # full pilot -> <repo>/lm5_data/pilot
    py -3.12 lm5_prep.py --per-source 200 --out lm5_data/pilot_smoke --workers 3
"""
import argparse, collections, json, os, random, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

H = Path(__file__).parent
sys.path.insert(0, str(H))
import lm5_tok as T
import lm5_vocab as V

LAKH = r"D:\Datasets\lakh\lmd_full"
GIGA = r"D:\Datasets\gigamidi_mid"
MIN_BARS = 8
MIN_PARTS = 4
BLOCK_BARS = 4


def is_val(p):
    """LM 4 split rule: first hex byte of the file name < 4 = val."""
    return int(os.path.basename(p)[:2], 16) < 4


def list_midis(root):
    out = []
    for d, _s, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith((".mid", ".midi")):
                out.append(os.path.join(d, f))
    out.sort()
    return out


def work(job):
    path, block_bars = job
    try:
        pd = T.song_to_parts(path)
    except Exception as e:
        return {"path": path, "status": "error", "err": repr(e)}
    if pd is None:
        return {"path": path, "status": "skip"}
    if int(pd["n_bars"]) < MIN_BARS or len(pd["parts"]) < MIN_PARTS:
        return {"path": path, "status": "skip"}
    leads = [p for p in pd["parts"] if p.get("lead")]
    rule = leads[0]["lead_rule"] if leads else "none"
    conf = float(leads[0]["lead_conf"]) if leads else 0.0
    try:
        idsA = T.encode_song(pd, "A", block_bars=block_bars)
        idsB = T.encode_song(pd, "B", block_bars=block_bars)
    except Exception as e:
        return {"path": path, "status": "error", "err": repr(e)}
    n_blocks = sum(1 for x in idsA if x == V.BLOCK_START)
    return {"path": path, "status": "ok", "n_parts": len(pd["parts"]), "n_bars": int(pd["n_bars"]),
            "n_blocks": int(n_blocks), "lead_rule": rule, "lead_conf": round(conf, 3),
            "idsA": idsA, "idsB": idsB}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-source", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--block-bars", type=int, default=BLOCK_BARS)
    ap.add_argument("--out", default=str(H / "lm5_data" / "pilot"))
    ap.add_argument("--min-bars", type=int, default=MIN_BARS)
    ap.add_argument("--min-parts", type=int, default=MIN_PARTS)
    a = ap.parse_args()
    bb = int(a.block_bars)
    out = Path(a.out)
    if not out.is_absolute():
        out = H / out
    t0 = time.time()

    files = []
    print("[step0] listing MIDI files ...", flush=True)
    for src, root in (("lakh", LAKH), ("giga", GIGA)):
        allf = list_midis(root)
        pick = random.Random(a.seed).sample(allf, min(a.per_source, len(allf)))
        pick.sort()
        print(f"  {src}: {len(allf):,} files on disk, sampled {len(pick):,}", flush=True)
        files += [(src, p) for p in pick]
    print(f"  {len(files):,} candidates, {a.workers} workers", flush=True)

    variants = ("A", "B")
    for v in variants:
        (out / v).mkdir(parents=True, exist_ok=True)
    bins = {v: {sp: open(out / v / f"{sp}.bin", "wb") for sp in ("train", "val")} for v in variants}
    idx = {v: {"train": [], "val": []} for v in variants}
    pos = {v: {"train": 0, "val": 0} for v in variants}
    tok = {v: {"train": 0, "val": 0} for v in variants}
    counts = {v: collections.Counter() for v in variants}       # (split, src) -> songs
    lead = {v: collections.Counter() for v in variants}         # lead rule counts
    songs_f = open(out / "songs.jsonl", "w", encoding="utf-8")
    stats = collections.Counter()
    n_ok = 0
    paths_only = [p for _s, p in files]
    src_of = {p: s for s, p in files}

    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(work, [(p, bb) for p in paths_only], chunksize=8), 1):
            if r["status"] == "ok":
                n_ok += 1
                sp = "val" if is_val(r["path"]) else "train"
                src = src_of[r["path"]]
                for v in variants:
                    ids = r["idsA"] if v == "A" else r["idsB"]
                    bins[v][sp].write(np.asarray(ids, dtype=np.uint16).tobytes())
                    idx[v][sp].append((pos[v][sp], len(ids), r["n_parts"], r["n_blocks"]))
                    pos[v][sp] += len(ids)
                    tok[v][sp] += len(ids)
                    counts[v][(sp, src)] += 1
                    lead[v][r["lead_rule"]] += 1
                songs_f.write(json.dumps({"file": os.path.basename(r["path"]), "src": src, "split": sp,
                                          "n_parts": r["n_parts"], "n_bars": r["n_bars"],
                                          "n_blocks": r["n_blocks"], "lead_rule": r["lead_rule"],
                                          "lead_conf": r["lead_conf"],
                                          "lenA": len(r["idsA"]), "lenB": len(r["idsB"])}) + "\n")
            else:
                stats[r["status"]] += 1
            if i % 500 == 0 or i == len(paths_only):
                el = time.time() - t0
                print(f"  {i:,}/{len(paths_only):,} done, kept {n_ok:,}, {el:,.0f}s "
                      f"(ETA {el / i * (len(paths_only) - i):,.0f}s)", flush=True)
    songs_f.close()
    for v in variants:
        for f in bins[v].values():
            f.close()
        for sp in ("train", "val"):
            np.save(out / v / f"{sp}_idx.npy", np.asarray(idx[v][sp], dtype=np.int64))
        n_lead = sum(lead[v].values())
        meta = {
            "script": "lm5_prep.py", "variant": v, "block_bars": bb, "vocab": V.VOCAB,
            "base_vocab": 8192, "eot": V.EOT, "ctrl_end": V.CTRL_END,
            "seed": a.seed, "per_source_requested": a.per_source, "workers": a.workers,
            "min_bars": a.min_bars, "min_parts": a.min_parts,
            "val_rule": "int(basename[:2], 16) < 4 (LM 4 rule)",
            "candidates": len(paths_only), "kept": n_ok, "skipped": stats["skip"], "errors": stats["error"],
            "songs": {"train": len(idx[v]["train"]), "val": len(idx[v]["val"])},
            "songs_by_split_source": {f"{sp}_{src}": counts[v][(sp, src)]
                                      for sp in ("train", "val") for src in ("lakh", "giga")},
            "tokens": {"train": tok[v]["train"], "val": tok[v]["val"],
                       "total": tok[v]["train"] + tok[v]["val"]},
            "lead_rule": {"name": lead[v]["name"], "heuristic": lead[v]["heuristic"],
                          "none": lead[v]["none"],
                          "share_name": round(lead[v]["name"] / n_lead, 4) if n_lead else 0.0,
                          "share_heuristic": round(lead[v]["heuristic"] / n_lead, 4) if n_lead else 0.0},
            "idx_columns": ["start", "len", "n_parts", "n_blocks"],
            "minutes": round((time.time() - t0) / 60, 1),
        }
        if v == "A":
            meta["note"] = "variant A: the body carries PART_k + base tokens only (no role/family per part)"
        json.dump(meta, open(out / v / "meta.json", "w"), indent=1)
        print(f"{v}: {meta['songs']}, tokens {meta['tokens']}, lead {meta['lead_rule']}", flush=True)
    print("LM 5 PREP DONE", flush=True)


if __name__ == "__main__":
    main()
