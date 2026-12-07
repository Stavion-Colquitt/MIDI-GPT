"""Protocol check + metric recomputation for lm3_eval/results.json and lm4_eval/results.json.

Read-only. Confirms both runs used the same protocol and the same 60 seeded requests, and recomputes every control
metric from the per-request scores so the comparison table can ci te a source file per column.
"""
import os, sys, json, random

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, H)
import lm3_vocab as V  # noqa: E402

FILES = {"LM3": os.path.join(H, "lm3_eval", "results.json"), "LM4": os.path.join(H, "lm4_eval", "results.json")}
PROTO = ("n_requests", "tokens_per_request", "temperature", "top_k", "block")


def build_requests(n=60):
    """Verbatim copy of build_requests() in eval_lm3.py / eval_lm4.py."""
    OTHERS = ["Piano", "Guitar", "Strings", "SynthPad", "SynthLead", "Organ", "Brass"]
    random.seed(0)
    reqs = []
    for i in range(n):
        tempo = round(random.uniform(70.0, 175.0), 1)
        key = random.choice([k for k in V.KEYS if k != "none"])
        extra = random.sample(OTHERS, random.choice([1, 2]))
        reqs.append({"index": i, "tempo_bpm": tempo, "key": key, "time_sig": "4/4",
                     "instruments": ["DRUMS", "Bass"] + extra, "density_bin": random.choice([1, 2, 3, 4])})
    return reqs


def mean(v):
    return sum(v) / len(v) if v else 0.0


def recompute(res_path):
    d = json.load(open(res_path, encoding="utf-8"))
    res = d["results"]
    g = [r["scores"] for r in res if r["scores"].get("decoded")]
    n = len(res)
    m = {
        "n_requests": n,
        "decoded_pct": round(100.0 * len(g) / n, 1),
        "tempo_ok_10pct_pct": round(100.0 * mean([x["tempo_ok_10pct"] for x in g]), 1),
        "key_exact_pct": round(100.0 * mean([x["key_exact"] for x in g]), 1),
        "key_relative_pct": round(100.0 * mean([x["key_relative_ok"] for x in g]), 1),
        "inst_all_present_pct": round(100.0 * mean([x["inst_all_present"] for x in g]), 1),
        "inst_recall_pct": round(100.0 * mean([x["inst_recall"] for x in g]), 1),
        "inst_precision_pct": round(100.0 * mean([x["inst_precision"] for x in g]), 1),
        "density_exact_pct": round(100.0 * mean([x["density_exact"] for x in g]), 1),
        "density_within1_pct": round(100.0 * mean([x["density_within1"] for x in g]), 1),
        "mean_beats": round(mean([x["beats"] for x in g]), 1),
        "mean_tracks": round(mean([x["tracks"] for x in g]), 1),
        "mean_tokens_generated": round(mean([r["tokens"] for r in res]), 1),
        "ended_early": sum(1 for r in res if r.get("ended")),
    }
    by_mode = {}
    for mode in ("major", "minor"):
        rows = [r["scores"] for r in res if r["scores"].get("decoded") and r["asked"]["key"].endswith(mode)]
        by_mode[mode] = {"n": len(rows),
                         "key_exact_pct": round(100.0 * mean([x["key_exact"] for x in rows]), 1),
                         "tempo_ok_10pct_pct": round(100.0 * mean([x["tempo_ok_10pct"] for x in rows]), 1)}
    return d, m, by_mode


out = {"protocol": {}, "metrics": {}, "by_key_mode": {}}
for name, p in FILES.items():
    d, m, bm = recompute(p)
    out["protocol"][name] = {k: d.get(k) for k in PROTO} | {"step": d.get("step"), "checkpoint": d.get("checkpoint"),
                                                           "val_loss_at_save": d.get("val_loss")}
    out["metrics"][name] = m
    out["by_key_mode"][name] = bm

# same request set?
a3 = [r["asked"] for r in json.load(open(FILES["LM3"], encoding="utf-8"))["results"]]
a4 = [r["asked"] for r in json.load(open(FILES["LM4"], encoding="utf-8"))["results"]]
gen = build_requests(60)
out["same_asked_lm3_vs_lm4"] = a3 == a4
out["asked_lm3_matches_build_requests"] = a3 == gen
out["asked_lm4_matches_build_requests"] = a4 == gen
out["same_protocol_lm3_vs_lm4"] = out["protocol"]["LM3"] == out["protocol"]["LM4"]
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(H, "scripts_compare", "protocol_check.json"), "w", encoding="utf-8"), indent=1)
