"""LM4 phase A4: tokenize the LM4 keep-set with LM3's tokenizer + control extraction (identical code).

Per-file work (tokenizer load, 1 MB check, controls_from_score, REMI+BPE encode, MIN_TOKENS 64) is imported
from prep_lm3.py, so LM4 tokens are produced by exactly the same code path as LM3.

Validation: tokens_lm3/val.bin, val_idx.npy and controls_val.jsonl are COPIED byte for byte, so LM4's val
loss is measured on literally LM3's val records (comparable numbers, no re-tokenisation drift).
Output: D:\Datasets\lakh\tokens_lm4 + lm4_prep_done.txt marker.
    py -3.12 prep_lm4.py --workers 6
"""
import os, sys, json, time, shutil, argparse, collections
import numpy as np
from multiprocessing import Pool

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import prep_lm3 as P3
from lm3_vocab import control_ids, VOCAB, CTRL_END

LAKH = r"D:\Datasets\lakh\lmd_full"
GIGA = r"D:\Datasets\gigamidi_mid"
LM3TOK = r"D:\Datasets\lakh\tokens_lm3"
OUT = os.environ.get("LM4_TOKENS", r"D:\Datasets\lakh\tokens_lm4")
KEEP = os.path.join(H, "dedupe_lm4", "keep.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keep", default=KEEP)
    a = ap.parse_args()
    src_of = {}
    files = []
    for line in open(a.keep, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        tag, rel = line.split(":", 1)
        p = os.path.join(LAKH, rel) if tag == "lakh" else os.path.join(GIGA, rel)
        files.append(p); src_of[p] = tag
    files.sort()
    if a.limit:
        files = files[: a.limit]
    print(f"{len(files):,} files to tokenize "
          f"(lakh {sum(1 for f in files if src_of[f]=='lakh'):,}, giga {sum(1 for f in files if src_of[f]=='giga'):,})", flush=True)

    os.makedirs(OUT, exist_ok=True)
    # ---- validation: byte-identical copy of LM3's val records
    for f in ("val.bin", "val_idx.npy", "controls_val.jsonl"):
        shutil.copy2(os.path.join(LM3TOK, f), os.path.join(OUT, f + ".copy"))
        os.replace(os.path.join(OUT, f + ".copy"), os.path.join(OUT, f + ".lm3copy"))
    print("val copied from tokens_lm3 -> val.bin.lm3copy, val_idx.npy.lm3copy, controls_val.jsonl.lm3copy", flush=True)
    shutil.copy2(os.path.join(LM3TOK, "val.bin"), os.path.join(OUT, "val.bin"))
    shutil.copy2(os.path.join(LM3TOK, "val_idx.npy"), os.path.join(OUT, "val_idx.npy"))
    shutil.copy2(os.path.join(LM3TOK, "controls_val.jsonl"), os.path.join(OUT, "controls_val.jsonl"))

    eos = None
    P3._init(); eos = P3._tok.vocab["EOS_None"]
    assert len(P3._tok) == 8192, len(P3._tok)
    bin_f = open(os.path.join(OUT, "train.bin"), "wb")
    ctrl_f = open(os.path.join(OUT, "controls_train.jsonl"), "w", encoding="utf-8")
    idx = []; pos = 0; plens = collections.Counter()
    per = collections.defaultdict(lambda: {"songs": 0, "tokens": 0}); n_ok = 0
    t = time.time()
    with Pool(a.workers, initializer=P3._init) as pool:
        for i, (p, ids, c) in enumerate(pool.imap_unordered(P3.work, files, chunksize=16), 1):
            if ids is not None:
                n_ok += 1; src = src_of[p]
                pre = control_ids(c) + [CTRL_END]; rec = pre + list(ids) + [eos]
                idx.append((pos, len(pre), len(ids) + 1)); pos += len(rec); plens[len(pre)] += 1
                bin_f.write(np.asarray(rec, dtype=np.uint16).tobytes())
                ctrl_f.write(json.dumps({"file": os.path.basename(p), "src": src, **c}) + "\n")
                per[src]["songs"] += 1; per[src]["tokens"] += len(rec)
            if i % 10000 == 0 or i == len(files):
                el = time.time() - t
                print(f"{i:,}/{len(files):,} files, {n_ok:,} kept, {pos/1e6:.0f}M train tokens, "
                      f"{el/60:.1f} min, ETA {el/i*(len(files)-i)/60:.0f} min", flush=True)
    bin_f.close(); ctrl_f.close()
    np.save(os.path.join(OUT, "train_idx.npy"), np.asarray(idx, dtype=np.int64))
    lm3 = json.load(open(os.path.join(LM3TOK, "meta.json")))
    meta = {"vocab": VOCAB, "base_vocab": 8192, "eot": eos, "ctrl_end": CTRL_END,
            "train_tokens": pos, "val_tokens": lm3["val_tokens"], "train_songs": len(idx), "val_songs": lm3["val_songs"],
            "per_source": {k: dict(v) for k, v in per.items()},
            "prefix_len_counts": dict(sorted(plens.items())),
            "tokenizer": "MidiTok REMI + BPE (LM 2) + 64 control tokens (identical to LM3)",
            "sources": "Lakh MIDI lmd_full (CC BY 4.0, dedupe_v2 keep) + GigaMIDI v2.0.0 (CC BY-NC 4.0)",
            "val": "byte-identical copy of tokens_lm3 val.bin/val_idx.npy (LM3 val split: first hex byte of filename < 4)",
            "minutes": round((time.time() - t) / 60, 1)}
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    # gate: only signal "prep done" if the result is actually bigger than LM3 and the val records are identical
    assert pos > lm3["train_tokens"], f"LM4 train tokens {pos:,} not bigger than LM3 {lm3['train_tokens']:,}"
    assert os.path.getsize(os.path.join(OUT, "val.bin")) == os.path.getsize(os.path.join(LM3TOK, "val.bin")), "val.bin copy mismatch"
    print(f"ratio LM4/LM3 train tokens {pos / lm3['train_tokens']:.2f}x", flush=True)
    open(os.path.join(H, "lm4_prep_done.txt"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    print("meta:", json.dumps(meta, indent=1), flush=True)
    print("PREP DONE", flush=True)


if __name__ == "__main__":
    main()
