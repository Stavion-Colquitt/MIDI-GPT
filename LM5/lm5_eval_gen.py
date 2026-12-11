r"""LM 5 evaluation generator + request-metrics scorer (written now, run when the pilots have checkpoints).

For N seeded requests (tempo in 70-175 snapped to the tokenizer's 32-point grid, time signature, key, density
bin, and 3-5 families drawn from families that appear in >= 50 training songs, one part marked LEAD by
lm5_roles' family-prior rule restricted to the requested families) it generates one song per request with
lm5_generate.generate(), writes the MIDI into lm5_eval_<variant>\, scores the whole folder with lm5_metrics.py,
and adds request-level metrics: parts written vs asked, all requested families present, tempo within 10% of the
snapped request (exact by construction, kept as a regression guard) and key following (share of pitched notes in
the requested key's diatonic scale, share on the tonic).

    py -3.12 lm5_eval_gen.py --variant B --ckpt checkpoints_lm5_B_small/latest.pt
    py -3.12 lm5_eval_gen.py --variant A --ckpt checkpoints_lm5_A_small/latest.pt
    py -3.12 lm5_eval_gen.py --variant B --dry-run      # tiny untrained model, 1 request, 1 block, CPU

Notes: requests carry families only (no drum part), so "parts asked" == number of requested families. Variant A
gets its families from lm5_generate.assign_instruments (role-compatible), which is exactly what the requested-
family check is meant to measure. Do NOT run the real evaluation before Stavion says the version is final.
"""
import argparse, collections, json, os, random, subprocess, sys

import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import lm3_vocab as L3
import lm5_vocab as V5
import lm5_roles as R
import lm5_generate as G

NOTE_PC = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6,
           "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}
MAJOR = (0, 2, 4, 5, 7, 9, 11)
MINOR = (0, 2, 3, 5, 7, 8, 10)
GRID_LO, GRID_HI = 70.0, 175.0


# ---------------------------------------------------------------- requests
def snap_tempo(bpm):
    vals = [v for v in V5.TEMPO_VALUES if GRID_LO <= v <= GRID_HI]
    if not vals:                                     # grid never leaves 40-250, so this is only a guard
        vals = list(V5.TEMPO_VALUES)
    return min(vals, key=lambda v: (abs(v - float(bpm)), v))


def assign_roles(fams):
    """One LEAD (lm5_roles family prior, drum/bass families penalised), Bass->BASS, polyphonic->CHORD."""
    def prior(f):
        return -99.0 if f in R.LEAD_EXCLUDE_FAMILIES else R.FAMILY_PRIOR.get(f, 0.0)
    lead = max(fams, key=lambda f: (prior(f), f))
    chord_ok = set(G.ROLE_FAMILIES.get("CHORD", []))
    parts = []
    for f in fams:
        if f == lead:
            role = "LEAD"
        elif f == "Bass":
            role = "BASS"
        elif f in chord_ok:
            role = "CHORD"
        else:
            role = "OTHER"
        parts.append({"role": role, "family": f, "name": f})
    return parts


def make_requests(n, seed, pool):
    rnd = random.Random(seed)
    timesigs = list(getattr(L3, "TIMESIGS", None) or [n[8:] for n in V5.NAMES if n.startswith("TIMESIG_")])
    keys = list(getattr(L3, "KEYS", None) or [n[4:] for n in V5.NAMES if n.startswith("KEY_")])
    reqs = []
    for i in range(n):
        k = min(rnd.choice([3, 4, 5]), len(pool))
        fams = sorted(rnd.sample(pool, k))
        reqs.append({"id": i, "seed": 1000 + i, "variant": None,
                     "tempo_bpm": snap_tempo(rnd.randint(70, 175)),
                     "time_sig": rnd.choice(timesigs), "key": rnd.choice(keys),
                     "density_bin": rnd.randint(0, 5), "parts": assign_roles(fams),
                     "requested_families": fams, "block_bars": 4})
    return reqs


def family_counts(data_root, cache, min_songs):
    """Families seen in >= min_songs training songs, from the FAMILY tokens inside each song's control prefix."""
    if os.path.exists(cache):
        counts = json.load(open(cache, encoding="utf-8"))
    else:
        idx = np.load(os.path.join(data_root, "train_idx.npy"))
        data = np.memmap(os.path.join(data_root, "train.bin"), dtype=np.uint16, mode="r")
        counts = collections.Counter()
        for row in idx:
            start = int(row[0])
            snip = np.asarray(data[start:start + 80], dtype=np.int64)
            for t in snip[(snip >= V5.F0) & (snip < V5.P0)]:
                f = int(t) - V5.F0
                if 0 <= f < len(V5.FAMILIES):
                    counts[V5.FAMILIES[f]] += 1
        counts = dict(sorted(counts.items(), key=lambda kv: -kv[1]))
        json.dump(counts, open(cache, "w", encoding="utf-8"), indent=1)
    return {f: c for f, c in counts.items() if c >= min_songs and f != "DRUMS"}


# ---------------------------------------------------------------- scoring
def key_parts(key):
    s = str(key).replace("_", " ").replace("-", " ").strip()
    toks = s.split()
    tonic = toks[0].replace("sharp", "#").replace("flat", "b")
    mode = "minor" if any("min" in t.lower() for t in toks[1:]) else "major"
    return NOTE_PC[tonic], (MINOR if mode == "minor" else MAJOR)


def midi_facts(path):
    from symusic import Score
    sc = Score(str(path))
    qpm = [float(t.qpm) for t in sc.tempos]
    fams, pcs, nnotes = [], [], 0
    for tr in sc.tracks:
        if tr.is_drum:
            fams.append("DRUMS")
        else:
            p = int(getattr(tr, "program", 0))
            fams.append(V5.FAMILIES[min(p // 8, len(V5.FAMILIES) - 1)])
        for nt in tr.notes:
            if tr.is_drum:
                continue
            pcs.append(int(nt.pitch) % 12)
            nnotes += 1
    return {"qpm": qpm, "families": fams, "pcs": pcs, "n_notes": nnotes}


def score_request(req, facts, midi_path, gen_info):
    asked = list(req["requested_families"])
    used = [f for f in facts["families"] if f != "DRUMS"]
    tonic, scale = key_parts(req["key"])
    pcs = facts["pcs"]
    in_scale = float(np.mean([1.0 if (p - tonic) % 12 in scale else 0.0 for p in pcs])) if pcs else 0.0
    tonic_share = float(np.mean([1.0 if (p - tonic) % 12 == 0 else 0.0 for p in pcs])) if pcs else 0.0
    return {"id": req["id"], "midi": midi_path, "parts_asked": len(asked), "parts_written": len(used),
            "parts_delta": len(used) - len(asked),
            "families_asked": asked, "families_written": used,
            "families_missing": [f for f in asked if f not in used],
            "all_requested_present": all(f in used for f in asked),
            "tempo_asked": req["tempo_bpm"], "tempo_written": facts["qpm"][0] if facts["qpm"] else None,
            "tempo_within_10pct": bool(facts["qpm"] and abs(facts["qpm"][0] - req["tempo_bpm"])
                                       <= 0.1 * req["tempo_bpm"]),
            "key_asked": req["key"], "in_key_scale_share": in_scale, "tonic_share": tonic_share,
            "n_notes": facts["n_notes"], "tokens": gen_info.get("tokens"), "seed": req["seed"]}


def summarise(rows):
    n = max(len(rows), 1)

    def mean(k):
        return float(np.mean([r[k] for r in rows])) if rows else 0.0
    return {"n_requests": len(rows), "mean_parts_asked": mean("parts_asked"),
            "mean_parts_written": mean("parts_written"),
            "share_parts_exact": float(np.mean([r["parts_delta"] == 0 for r in rows])) if rows else 0.0,
            "share_all_families_present": float(np.mean([r["all_requested_present"] for r in rows])) if rows else 0.0,
            "share_tempo_within_10pct": float(np.mean([r["tempo_within_10pct"] for r in rows])) if rows else 0.0,
            "mean_in_key_scale_share": mean("in_key_scale_share"), "mean_tonic_share": mean("tonic_share"),
            "mean_notes": mean("n_notes"), "n_requests_denominator": n}


# ---------------------------------------------------------------- tiny model for the dry run
def tiny_ckpt(path):
    from model import Config, GPT
    cfg = {"vocab": V5.VOCAB, "block": 2048, "n_layer": 2, "n_head": 2, "n_embd": 64}
    torch.manual_seed(0)
    model = GPT(Config(**cfg))
    torch.save({"cfg": cfg, "model": model.state_dict(), "step": 0, "note": "untrained tiny model"}, path)
    return path


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="B")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--min-songs", type=int, default=50)
    ap.add_argument("--n-blocks", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=20000)
    ap.add_argument("--no-eot", action="store_true", help="never sample EOT (song ends after --n-blocks blocks or max tokens)")
    ap.add_argument("--no-empty", action="store_true", help="a block must contain at least one part (BLOCK_END blocked right after BLOCK_START)")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--dry-run", action="store_true", help="tiny untrained model, 1 request, 1 block, CPU")
    a = ap.parse_args()

    data_root = os.path.join(H, "lm5_data", "pilot", a.variant)
    pool = family_counts(data_root, os.path.join(H, "lm5_eval_family_counts.json"), a.min_songs)
    if len(pool) < 3:
        sys.exit(f"only {len(pool)} families with >= {a.min_songs} training songs: {pool}")

    if a.dry_run:
        a.n, a.n_blocks, a.device, a.max_tokens = 1, 1, "cpu", 800
        a.ckpt = tiny_ckpt(os.path.join(H, "lm5_eval_tiny_untrained.pt"))
        a.out_dir = a.out_dir or os.path.join(H, f"lm5_eval_dryrun_{a.variant}")
    if not a.ckpt:
        sys.exit("--ckpt is required (or --dry-run)")
    out_dir = a.out_dir or os.path.join(H, f"lm5_eval_{a.variant}")
    os.makedirs(out_dir, exist_ok=True)

    reqs = make_requests(a.n, a.seed, list(pool))
    rows = []
    failures = []
    for r in reqs:
        r["variant"] = a.variant
        tag = f"req{r['id']:02d}_s{r['seed']}_{r['tempo_bpm']}_{str(r['time_sig']).replace('/', '-')}_{len(r['parts'])}p"
        mid = os.path.join(out_dir, tag + ".mid")
        try:
            info = G.generate(r, a.ckpt, mid, n_blocks=a.n_blocks, top_k=a.top_k, temperature=a.temperature,
                              seed=r["seed"], device=a.device, max_tokens=a.max_tokens, no_eot=a.no_eot, no_empty=a.no_empty)
            rows.append(score_request(r, midi_facts(mid), mid, info))
        except Exception as e:  # malformed generation: count it, keep going
            failures.append({"id": r["id"], "tag": tag, "error": f"{type(e).__name__}: {e}"})
            print(f"{tag}: DECODE FAILED ({type(e).__name__}: {e})", flush=True)
            continue
        print(f"{tag}: parts {rows[-1]['parts_written']}/{rows[-1]['parts_asked']} | "
              f"missing {rows[-1]['families_missing']} | tempo {rows[-1]['tempo_written']} "
              f"(asked {r['tempo_bpm']}) | in-key {rows[-1]['in_key_scale_share']:.2f} | "
              f"tokens {rows[-1]['tokens']}", flush=True)

    subprocess.run([sys.executable, os.path.join(H, "lm5_metrics.py"), out_dir,
                    "--out", os.path.join(out_dir, "metrics")], check=False)

    summary = summarise(rows)
    summary["n_failed_decodes"] = len(failures)
    summary["failed_decodes"] = failures
    summary.update({"script": "lm5_eval_gen.py", "variant": a.variant, "ckpt": a.ckpt, "seed": a.seed,
                    "n_blocks": a.n_blocks, "top_k": a.top_k, "temperature": a.temperature,
                    "device": a.device, "dry_run": bool(a.dry_run),
                    "family_pool": pool, "min_songs": a.min_songs})
    json.dump({"summary": summary, "requests": rows},
              open(os.path.join(out_dir, "request_metrics.json"), "w", encoding="utf-8"), indent=1)
    md = [f"# LM 5 request metrics, variant {a.variant}", "",
          f"{summary['n_requests']} requests (* seed {a.seed}), ckpt `{a.ckpt}`, "
          f"{a.n_blocks} blocks, dry_run {bool(a.dry_run)}", "",
          "| metric | value |", "|---|---|"]
    for k in ("mean_parts_asked", "mean_parts_written", "share_parts_exact", "share_all_families_present",
              "share_tempo_within_10pct", "mean_in_key_scale_share", "mean_tonic_share", "mean_notes"):
        v = summary[k]
        md.append(f"| {k} | {v:.3f} |" if isinstance(v, float) else f"| {k} | {v} |")
    md += ["", "| req | parts | families missing | tempo | in-key | notes |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['id']} | {r['parts_written']}/{r['parts_asked']} | "
                  f"{', '.join(r['families_missing']) or '-'} | {r['tempo_written']} | "
                  f"{r['in_key_scale_share']:.2f} | {r['n_notes']} |")
    open(os.path.join(out_dir, "request_metrics.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print(json.dumps(summary, indent=1))
    print("wrote", os.path.join(out_dir, "request_metrics.json"), "and lm5_metrics output in", out_dir)


if __name__ == "__main__":
    main()
