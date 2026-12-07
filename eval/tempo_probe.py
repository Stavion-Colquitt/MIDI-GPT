"""Tempo-token probe: does the model USE the tempo control token, or does it just write its prior tempo?

One forward pass per prefix (no generation, CPU is fine). Prefix = V.request(...) exactly as in eval_lm3.py.
We read the next-token distribution after CTRL_END and restrict it to the tokenizer's Tempo_* tokens:
  - p_mass(token) over tempo tokens that fall in the requested bin
  - the model's top tempo token and its bin
  - counterfactual: the same request with the tempo token replaced by the OPPOSITE bin (bin + 4 mod 8).
    If the top tempo bin follows the prefix, the model reads the token. If it does not move, it ignores it
    and the tempo comes from its prior.

    py -3.12 scripts_compare/tempo_probe.py
Writes scripts_compare/tempo_probe.json
"""
import os, sys, json, argparse, statistics
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, H)
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from model import GPT, Config
import lm3_vocab as V

SC = os.path.join(H, "scripts_compare")
OUT = os.path.join(SC, "tempo_probe.json")
CK = {"LM3": os.path.join(H, "checkpoints_lm3", "best.pt"), "LM4": os.path.join(H, "checkpoints_lm4", "best.pt")}
OTHERS = ["Piano", "Guitar", "Strings", "SynthPad", "SynthLead", "Organ", "Brass"]
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); a = ap.parse_args()
DEV = torch.device(a.device)


def build_requests(n=60):
    import random
    random.seed(0); reqs = []
    for i in range(n):
        tempo = round(random.uniform(70.0, 175.0), 1)
        key = random.choice([k for k in V.KEYS if k != "none"])
        extra = random.sample(OTHERS, random.choice([1, 2]))
        reqs.append({"index": i, "tempo_bpm": tempo, "key": key, "time_sig": "4/4",
                     "instruments": ["DRUMS", "Bass"] + extra, "density_bin": random.choice([1, 2, 3, 4])})
    return reqs


def tempo_token_ids(tok):
    """token id -> bpm value, for every vocabulary entry that is a bare Tempo_ token"""
    ids = {}
    for t, i in tok.vocab.items():
        s = t if isinstance(t, str) else str(t)
        if s.startswith("Tempo_"):
            try: ids[int(i)] = float(s[6:])
            except ValueError: pass
    return ids


def main():
    from miditok import REMI
    tok = REMI(params=Path(os.path.join(H, "tokenizer.json")))
    tid = tempo_token_ids(tok)
    out = {"note": "one forward pass per prefix; distribution restricted to the tokenizer's Tempo_* tokens",
           "n_tempo_tokens_in_vocab": len(tid), "models": {}}
    print(f"vocab {len(tok.vocab)} | Tempo_ tokens found: {len(tid)}", flush=True)
    if not tid:
        print("no Tempo_ tokens in the vocab: sample of tokens:", list(tok.vocab)[:20], flush=True)
        json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1); return
    ids = torch.tensor(sorted(tid), device=DEV)
    vals = np.array([tid[i] for i in sorted(tid)])
    reqs = build_requests()

    for name, path in CK.items():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = GPT(Config(**ck["cfg"])); m.load_state_dict(ck["model"]); m.to(DEV).eval()
        rows = []
        for rq in reqs:
            pre = V.request(tempo_bpm=rq["tempo_bpm"], time_sig=rq["time_sig"], key=rq["key"],
                            instruments=tuple(rq["instruments"]), density_bin=rq["density_bin"])
            rb = int(np.searchsorted(V.TEMPO_EDGES, rq["tempo_bpm"], side="right"))
            ab = (rb + 4) % 8
            res = {}
            for tag, prefix in (("real", pre), ("alt", [V.T0 + ab] + pre[1:])):
                with torch.no_grad():
                    lg, _ = m(torch.tensor([prefix], device=DEV))
                p = F.softmax(lg[0, -1].float(), -1)
                pt = p[ids].numpy()
                bins = np.searchsorted(V.TEMPO_EDGES, vals, side="right")
                k = int(np.argmax(pt))
                res[tag] = {"total_tempo_mass": round(float(pt.sum()), 4),
                            "top_tempo_bpm": round(float(vals[k]), 1), "top_tempo_bin": int(bins[k]),
                            "mass_in_requested_bin": round(float(pt[bins == rb].sum()), 4),
                            "mass_in_alt_bin": round(float(pt[bins == ab].sum()), 4),
                            "argmax_is_tempo_token": bool(int(torch.argmax(p)) in tid)}
            rows.append({"id": f"req_{rq['index']:02d}", "asked_bpm": rq["tempo_bpm"], "req_bin": rb, "alt_bin": ab,
                         "real": res["real"], "alt": res["alt"]})
        n = len(rows)
        d = {"n": n,
             "top1_tempo_token_rate": round(100 * statistics.mean(r["real"]["argmax_is_tempo_token"] for r in rows), 1),
             "mean_tempo_mass": round(statistics.mean(r["real"]["total_tempo_mass"] for r in rows), 4),
             "top_tempo_bin_matches_prefix_real": round(
                 100 * statistics.mean(r["real"]["top_tempo_bin"] == r["req_bin"] for r in rows), 1),
             "top_tempo_bin_matches_prefix_alt": round(
                 100 * statistics.mean(r["alt"]["top_tempo_bin"] == r["alt_bin"] for r in rows), 1),
             "top_tempo_bin_unchanged_when_token_swapped": round(
                 100 * statistics.mean(r["real"]["top_tempo_bin"] == r["alt"]["top_tempo_bin"] for r in rows), 1),
             "mean_mass_in_requested_bin_real": round(
                 statistics.mean(r["real"]["mass_in_requested_bin"] for r in rows), 4),
             "mean_mass_in_requested_bin_alt": round(
                 statistics.mean(r["alt"]["mass_in_requested_bin"] for r in rows), 4),
             "rows": rows}
        out["models"][name] = d
        print(name, {k: d[k] for k in d if k not in ("rows", "n")}, flush=True)
        del m, ck
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
