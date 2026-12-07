"""Tempo-failure analysis for the next model version. Reads only existing result files (no generation).

Inputs : lm3_eval/results.json, lm4_eval/results.json, scripts_compare/lm2_control_results.json
         plus the generated .mid files in lm3_eval/, lm4_eval/, scripts_compare/lm2_control_midi/
What it computes per model:
  - ratio generated/requested tempo: distribution, within 5/10/15 %, near half time (0.45-0.55),
    near double time (1.8-2.2), exact tempo bin
  - error by requested BPM range, by key mode, by instrument count, by density bin
  - correlation between requested and generated tempo (Pearson + Spearman)
  - DECODER CHECK: how the scorer measures tempo (V.controls_from_score = median of all qpm events).
    For every generated file: number of tempo events, first qpm vs median qpm, and the 10 % hit rate
    recomputed from the first tempo event instead of the median. If the two agree, the scorer is not the cause.
    py -3.12 scripts_compare/tempo_analysis.py
Writes scripts_compare/tempo_analysis.json
"""
import os, sys, json, statistics
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, H)
import numpy as np
import lm3_vocab as V

SC = os.path.join(H, "scripts_compare")
OUT = os.path.join(SC, "tempo_analysis.json")
SRC = {"LM3": (os.path.join(H, "lm3_eval", "results.json"), os.path.join(H, "lm3_eval")),
       "LM4": (os.path.join(H, "lm4_eval", "results.json"), os.path.join(H, "lm4_eval")),
       "LM2": (os.path.join(SC, "lm2_control_results.json"), os.path.join(SC, "lm2_control_midi"))}


def pearson(x, y):
    if len(x) < 3: return None
    return round(float(np.corrcoef(x, y)[0, 1]), 3)


def spearman(x, y):
    if len(x) < 3: return None
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return round(float(np.corrcoef(rx, ry)[0, 1]), 3)


def group(rows, keyf, order=None):
    out = {}
    for r in rows:
        g = r["got"]
        if g is None: continue
        k = keyf(r)
        rat = g["tempo"] / r["asked"]["tempo_bpm"]
        out.setdefault(k, []).append({"ratio": rat, "within10": float(r["scores"]["tempo_ok_10pct"]),
                                      "bin_ok": float(g["tempo_bin"] == r["asked_tempo_bin"])})
    res = {}
    keys = order if order else sorted(out, key=lambda z: str(z))
    for k in keys:
        v = out.get(k)
        if not v: continue
        res[str(k)] = {"n": len(v), "within10": round(100 * statistics.mean(x["within10"] for x in v), 1),
                       "bin_exact": round(100 * statistics.mean(x["bin_ok"] for x in v), 1),
                       "mean_ratio": round(statistics.mean(x["ratio"] for x in v), 3),
                       "median_ratio": round(statistics.median(x["ratio"] for x in v), 3),
                       "frac_half": round(100 * statistics.mean(0.45 <= x["ratio"] <= 0.55 for x in v), 1),
                       "frac_double": round(100 * statistics.mean(1.8 <= x["ratio"] <= 2.2 for x in v), 1)}
    return res


def main():
    from symusic import Score
    out = {"scorer_tempo_definition": "lm3_vocab.controls_from_score: tempo = median of all tempo-event qpm, "
                                      "rounded to 0.1; tempo_ok_10pct = |got-asked| <= 10% of asked",
           "control_tempo_encoding": "exactly ONE token: T0 + tempo_bin over 8 bins with edges "
                                     + str(V.TEMPO_EDGES) + " (" + ", ".join(V.TEMPO_NAMES) + ")",
           "models": {}}
    for name, (path, mididir) in SRC.items():
        if not os.path.exists(path):
            out["models"][name] = {"skipped": path}; print(name, "skipped"); continue
        rows = json.load(open(path, encoding="utf-8"))["results"]
        g = [r for r in rows if r["got"] is not None]
        rat = [r["got"]["tempo"] / r["asked"]["tempo_bpm"] for r in g]
        reqt = [r["asked"]["tempo_bpm"] for r in g]
        gott = [r["got"]["tempo"] for r in g]
        err = [a - b for a, b in zip(gott, reqt)]
        d = {"n_decoded": len(g), "n_requests": len(rows),
             "ratio": {"mean": round(statistics.mean(rat), 3), "median": round(statistics.median(rat), 3),
                       "sd": round(statistics.pstdev(rat), 3), "min": round(min(rat), 3), "max": round(max(rat), 3),
                       "p10": round(float(np.percentile(rat, 10)), 3), "p90": round(float(np.percentile(rat, 90)), 3)},
             "within5": round(100 * statistics.mean(abs(x - 1) <= 0.05 for x in rat), 1),
             "within10": round(100 * statistics.mean(abs(x - 1) <= 0.10 for x in rat), 1),
             "within15": round(100 * statistics.mean(abs(x - 1) <= 0.15 for x in rat), 1),
             "bin_exact": round(100 * statistics.mean(r["got"]["tempo_bin"] == r["asked_tempo_bin"] for r in g), 1),
             "frac_half_time": round(100 * statistics.mean(0.45 <= x <= 0.55 for x in rat), 1),
             "frac_double_time": round(100 * statistics.mean(1.8 <= x <= 2.2 for x in rat), 1),
             "frac_other_ratio": round(100 * statistics.mean(0.45 <= x <= 0.55 or 1.8 <= x <= 2.2 for x in rat), 1),
             "abs_err_bpm_mean": round(statistics.mean(abs(e) for e in err), 1),
             "abs_rel_err_mean_pct": round(100 * statistics.mean(abs(x - 1) for x in rat), 1),
             "bias_bpm_mean": round(statistics.mean(err), 1),
             "pearson_req_vs_got": pearson(reqt, gott), "spearman_req_vs_got": spearman(reqt, gott),
             "got_tempo_sd_bpm": round(statistics.pstdev(gott), 1),
             "req_tempo_sd_bpm": round(statistics.pstdev(reqt), 1),
             "most_common_got_tempo": [[round(k, 1), n] for k, n in
                                       sorted({t: gott.count(t) for t in gott}.items(), key=lambda z: -z[1])[:8]],
             "by_requested_bin": group(g, lambda r: V.TEMPO_NAMES[r["asked_tempo_bin"]], V.TEMPO_NAMES),
             "by_key_mode": group(g, lambda r: r["asked"]["key"].rsplit(" ", 1)[1], ["major", "minor"]),
             "by_n_instruments": group(g, lambda r: len(r["asked"]["instruments"]), [3, 4]),
             "by_density_bin": group(g, lambda r: r["asked"]["density_bin"], [1, 2, 3, 4])}

        # ---- decoder check on the actual generated files -------------------------
        dec = {"files": 0, "multi_tempo_files": 0, "no_tempo_events": 0, "first_vs_median": [],
               "within10_first": None, "within10_median": None, "ratio_first_mean": None,
               "examples": []}
        wf, wm, rf = [], [], []
        for r in g:
            p = os.path.join(mididir, r["id"] + ".mid")
            if not os.path.exists(p): continue
            try: sc = Score(p)
            except Exception: continue
            dec["files"] += 1
            qpms = [t.qpm for t in sc.tempos]
            if not qpms:
                dec["no_tempo_events"] += 1; continue
            if len(qpms) > 1: dec["multi_tempo_files"] += 1
            first, med = float(qpms[0]), float(np.median(qpms))
            a = r["asked"]["tempo_bpm"]
            wf.append(abs(first - a) <= 0.10 * a); wm.append(abs(med - a) <= 0.10 * a)
            rf.append(first / a)
            dec["first_vs_median"].append(round(first - med, 2))
            if abs(first - med) > 1.0 and len(dec["examples"]) < 12:
                dec["examples"].append({"id": r["id"], "n_tempo_events": len(qpms), "first": round(first, 1),
                                        "median": round(med, 1), "asked": a,
                                        "within10_median": bool(abs(med - a) <= 0.1 * a),
                                        "within10_first": bool(abs(first - a) <= 0.1 * a)})
        if wf:
            dec["within10_first"] = round(100 * statistics.mean(wf), 1)
            dec["within10_median"] = round(100 * statistics.mean(wm), 1)
            dec["ratio_first_mean"] = round(statistics.mean(rf), 3)
            dec["frac_files_median_differs_by_gt_1bpm"] = round(
                100 * statistics.mean(abs(x) > 1.0 for x in dec["first_vs_median"]), 1)
            dec["frac_files_median_differs_by_gt_10pct"] = round(
                100 * statistics.mean(abs(x) > 0.1 * r["asked"]["tempo_bpm"] for x, r in
                                      zip(dec["first_vs_median"], [x for x in g if os.path.exists(
                                          os.path.join(mididir, x["id"] + ".mid"))])), 1)
        d["decoder_check"] = dec
        out["models"][name] = d
        print(name, {k: d[k] for k in ("n_decoded", "within5", "within10", "bin_exact", "frac_half_time",
                                       "frac_double_time", "spearman_req_vs_got", "abs_rel_err_mean_pct")}, flush=True)
        print("   decoder:", {k: dec[k] for k in ("files", "multi_tempo_files", "no_tempo_events",
                                                  "within10_first", "within10_median")}, flush=True)
    # ---- format ceiling: with 8 coarse control bins, can a perfect model even hit +-10 %? ----
    rows0 = json.load(open(SRC["LM3"][0], encoding="utf-8"))["results"]
    edges = V.TEMPO_EDGES
    ceil_u, ceil_c, widths = [], [], []
    for r in rows0:
        aa = r["asked"]["tempo_bpm"]; b = r["asked_tempo_bin"]
        lo = edges[b - 1] if b > 0 else max(0.0, 70.0)
        hi = edges[b] if b < len(edges) else 175.0 + 25.0
        widths.append(hi - lo)
        ov = max(0.0, min(hi, 1.1 * aa) - max(lo, 0.9 * aa))
        ceil_u.append(ov / max(1e-9, hi - lo))              # if the model lands uniformly in the right bin
        mid = 0.5 * (lo + hi)
        ceil_c.append(1.0 if abs(mid - aa) <= 0.1 * aa else 0.0)   # if it lands on the bin centre
    out["format_ceiling"] = {
        "control_bins": len(V.TEMPO_NAMES), "bin_width_bpm_median": round(statistics.median(widths), 1),
        "bin_width_bpm_min": min(widths), "bin_width_bpm_max": max(widths),
        "pct_requests_whose_10pct_window_is_narrower_than_the_bin": round(
            100 * statistics.mean(0.2 * r["asked"]["tempo_bpm"] < w for r, w in zip(rows0, widths)), 1),
        "expected_within10_if_model_lands_uniformly_in_correct_bin": round(100 * statistics.mean(ceil_u), 1),
        "expected_within10_if_model_lands_on_bin_centre": round(100 * statistics.mean(ceil_c), 1),
        "note": "the requested BPM is continuous (70-175) but the prefix carries only its bin, 15 BPM wide for most "
                "of the range, while the pass tolerance is +-10 % (+-7 to +-17.5 BPM). Perfect bin adherence "
                "therefore cannot reach 100 %."}

    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
