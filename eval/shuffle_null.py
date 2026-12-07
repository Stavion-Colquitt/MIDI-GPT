"""Shuffled-request null baseline: score each model's real output against ANOTHER request's controls.

No generation, no GPU. For every model file (LM 3, LM 4, LM 2) the same per-request 'got' controls are re-scored
against a random derangement of the 60 requests (no request scored against itself), n_shuffles times, using the
identical score() code from eval_lm3.py. The spread over shuffles is the chance level of each metric; the real
(unshuffled) value minus the chance mean is the model's control-following skill above chance.

    py -3.12 scripts_compare/shuffle_null.py --shuffles 200
Writes scripts_compare/shuffle_null_results.json
"""
import os, sys, json, random, argparse, statistics
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, H)
import lm3_vocab as V
import numpy as np

SC = os.path.join(H, "scripts_compare")
FILES = {"LM3": os.path.join(H, "lm3_eval", "results.json"),
         "LM4": os.path.join(H, "lm4_eval", "results.json"),
         "LM2": os.path.join(SC, "lm2_control_results.json")}
OUT = os.path.join(SC, "shuffle_null_results.json")

OTHERS = ["Piano", "Guitar", "Strings", "SynthPad", "SynthLead", "Organ", "Brass"]


def build_requests(n=60):
    random.seed(0); reqs = []
    for i in range(n):
        tempo = round(random.uniform(70.0, 175.0), 1)
        key = random.choice([k for k in V.KEYS if k != "none"])
        extra = random.sample(OTHERS, random.choice([1, 2]))
        reqs.append({"index": i, "tempo_bpm": tempo, "key": key, "time_sig": "4/4",
                     "instruments": ["DRUMS", "Bass"] + extra, "density_bin": random.choice([1, 2, 3, 4])})
    return reqs


def rel_key(key):
    name, mode = key.rsplit(" ", 1); pc = V.NAMES.index(name)
    return f"{V.NAMES[(pc + 3) % 12]} major" if mode == "minor" else f"{V.NAMES[(pc + 9) % 12]} minor"


def score(req, got, beats, tracks):
    s = {"decoded": got is not None, "beats": beats, "tracks": tracks}
    if got is None:
        s.update(score_val=0.0)
        return s
    want, have = set(req["instruments"]), set(got["instruments"])
    hit = want & have
    s["tempo_err_bpm"] = round(got["tempo"] - req["tempo_bpm"], 1)
    s["tempo_ok_10pct"] = abs(s["tempo_err_bpm"]) <= 0.10 * req["tempo_bpm"]
    s["key_exact"] = got["key"] == req["key"]
    s["key_relative_ok"] = s["key_exact"] or got["key"] == rel_key(req["key"])
    s["inst_hit"] = [f for f in V.FAMILIES if f in hit]
    s["inst_all_present"] = not (want - have)
    s["inst_recall"] = round(len(hit) / len(want), 3)
    s["inst_precision"] = round(len(hit) / len(have), 3) if have else 0.0
    s["density_exact"] = got["density_bin"] == req["density_bin"]
    s["density_within1"] = abs(got["density_bin"] - req["density_bin"]) <= 1
    return s


METRICS = ["tempo_ok_10pct", "key_exact", "key_relative_ok", "inst_all_present", "inst_recall",
           "inst_precision", "density_exact", "density_within1"]


def means(sc_rows):
    g = [r for r in sc_rows if r["decoded"]]
    return {m: sum(float(r[m]) for r in g) / len(g) for m in METRICS}


def derangement(n, rng):
    while True:
        p = list(range(n)); rng.shuffle(p)
        if all(i != p[i] for i in range(n)):
            return p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--shuffles", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    reqs = build_requests()
    out = {"method": "request i's OUTPUT scored against request j's REQUESTED controls, j != i, derangement, "
                      "same score() code as eval_lm3.py; no new generation",
           "shuffles": a.shuffles, "seed": a.seed, "files": FILES, "models": {}}
    rng = random.Random(a.seed)
    perms = [derangement(len(reqs), rng) for _ in range(a.shuffles)]
    for name, path in FILES.items():
        if not os.path.exists(path):
            out["models"][name] = {"skipped": f"missing {path}"}; print(name, "skipped, no file", flush=True); continue
        d = json.load(open(path, encoding="utf-8"))
        rows = d["results"]
        assert len(rows) == 60, (name, len(rows))
        real = {m: sum(float(score(reqs[i], rows[i]["got"], rows[i]["scores"]["beats"],
                                   rows[i]["scores"]["tracks"])[m]) for i in range(60)
                        if rows[i]["got"] is not None) / max(1, sum(1 for i in range(60) if rows[i]["got"] is not None))
                for m in METRICS}
        shuf = []
        for p in perms:
            sc = [score(reqs[p[i]], rows[i]["got"], rows[i]["scores"]["beats"], rows[i]["scores"]["tracks"])
                  for i in range(60)]
            shuf.append(means(sc))
        agg = {}
        for m in METRICS:
            vals = [s[m] for s in shuf]
            agg[m] = {"chance_mean": round(statistics.mean(vals), 4),
                      "chance_sd": round(statistics.pstdev(vals), 4),
                      "chance_min": round(min(vals), 4), "chance_max": round(max(vals), 4),
                      "real": round(real[m], 4), "real_minus_chance": round(real[m] - statistics.mean(vals), 4)}
        out["models"][name] = agg
        print(name, {m: (round(real[m] * 100, 1), round(agg[m]["chance_mean"] * 100, 1)) for m in METRICS}, flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
