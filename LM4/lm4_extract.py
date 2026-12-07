"""LM4 phase A2 step 1: GigaMIDI v2.0.0 parquet -> individual .mid files, filtered.

Filter (same spirit as prep_lm3.py / extract_controls.py, plus GigaMIDI metadata):
  * instrument_category != drums-only  (needs pitched notes)
  * total_notes >= NOTES_MIN           (LM3 kept songs with >= MIN_TOKENS 64 tokens; GigaMIDI has many
                                         tiny fragment/loop rows whose median is only 156 notes)
  * file bytes <= 1 MB                 (LM3 MAX_BYTES)
  * md5 not a Lakh filename            (Lakh filenames are md5 of the file; those exact copies stay with Lakh)
Output: D:\Datasets\gigamidi_mid\<md5>.mid  (flat), extract_summary.json
Resumable: existing output files are skipped.
    py -3.12 lm4_extract.py --notes-min 500
"""
import os, sys, json, time, argparse, ctypes, hashlib, collections
import pyarrow.parquet as pq

G2 = r"D:\Datasets\gigamidi\v2.0.0"
OUT = r"D:\Datasets\gigamidi_mid"
LAKH = r"D:\Datasets\lakh\lmd_full"
CAT = "instrument_category: drums-only: 0, all-instruments-with-drums: 1,no-drums: 2"
MAX_BYTES = 1_000_000


def low_priority():
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes-min", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--src", default=G2)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    low_priority()
    os.makedirs(a.out, exist_ok=True)
    lakh = set()
    for dp, _, fn in os.walk(LAKH):
        for f in fn:
            if f.lower().endswith((".mid", ".midi")):
                lakh.add(f.lower().split(".")[0])
    print(f"lakh names {len(lakh):,}", flush=True)

    c = collections.Counter()
    t0 = time.time()
    shards = []
    for split in ("train", "validation", "test"):
        d = os.path.join(a.src, split)
        if os.path.isdir(d):
            shards += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".parquet")]
    print(f"{len(shards)} shards", flush=True)
    for si, sp in enumerate(shards):
        pf = pq.ParquetFile(sp)
        for batch in pf.iter_batches(batch_size=4000, columns=["md5", "music", CAT, "total_notes"]):
            md5s = [x.lower() for x in batch.column("md5").to_pylist()]
            music = batch.column("music").to_pylist()
            cats = batch.column(CAT).to_pylist()
            nts = batch.column("total_notes").to_pylist()
            for md5, blob, cat, nt in zip(md5s, music, cats, nts):
                c["rows"] += 1
                if cat == 0:
                    c["skip_drums_only"] += 1; continue
                if nt is None or nt < a.notes_min:
                    c["skip_few_notes"] += 1; continue
                if not blob:
                    c["skip_empty"] += 1; continue
                if len(blob) > MAX_BYTES:
                    c["skip_too_big"] += 1; continue
                if md5 in lakh:
                    c["skip_lakh_copy"] += 1; continue
                p = os.path.join(a.out, md5 + ".mid")
                if os.path.exists(p):
                    c["already"] += 1; continue
                with open(p, "wb") as f:
                    f.write(blob)
                c["written"] += 1
                if a.limit and c["written"] >= a.limit:
                    break
            if a.limit and c["written"] >= a.limit:
                break
        el = time.time() - t0
        print(f"shard {si+1}/{len(shards)} written {c['written']:,} rows {c['rows']:,} {el/60:.1f} min", flush=True)
        if a.limit and c["written"] >= a.limit:
            print("limit reached", flush=True); break
    c["minutes"] = round((time.time() - t0) / 60, 2)
    c["notes_min"] = a.notes_min
    c["filter"] = "category!=drums-only, total_notes>=%d, bytes<=%d, md5 not in Lakh" % (a.notes_min, MAX_BYTES)
    json.dump(dict(c), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lm4_extract_summary.json"), "w"), indent=1)
    print(json.dumps(dict(c), indent=1), flush=True)
    print("EXTRACT DONE", flush=True)


if __name__ == "__main__":
    main()
