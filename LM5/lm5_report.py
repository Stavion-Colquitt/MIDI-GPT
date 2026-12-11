"""Collect the four in-window LM 5 evaluations (A/B x end-token allowed/blocked) into one results dict + markdown table.

    py -3.12 lm5_report.py            -> lm5_report.json, lm5_report_table.md  (next to this file)
"""
import json, os, statistics as st

H = os.path.dirname(os.path.abspath(__file__))
SETS = {("A", "eot"): "lm5_eval_A_win2048", ("B", "eot"): "lm5_eval_B_win2048",
        ("A", "noeot"): "lm5_eval_A_win2048_noeot", ("B", "noeot"): "lm5_eval_B_win2048_noeot",
        ("A", "con"): "lm5_eval_A_win2048_constrained", ("B", "con"): "lm5_eval_B_win2048_constrained"}


def load(d):
    rq = json.load(open(os.path.join(H, d, "request_metrics.json"), encoding="utf-8"))
    ms = json.load(open(os.path.join(H, d, "metrics.json"), encoding="utf-8"))["summary"]
    rows = rq["requests"]
    toks = [r["tokens"] for r in rows]
    mean = lambda k: ms[k]["mean"] if isinstance(ms.get(k), dict) else None
    return {
        "requests_asked": 40, "requests_scored": len(rows), "failed_scoring": [f["tag"] + " " + f["error"] for f in rq["summary"]["failed_decodes"]],
        "parts_asked": round(rq["summary"]["mean_parts_asked"], 2), "parts_written": round(rq["summary"]["mean_parts_written"], 2),
        "share_parts_exact": round(rq["summary"]["share_parts_exact"], 3),
        "share_all_families_present": round(rq["summary"]["share_all_families_present"], 3),
        "tempo_within_10": rq["summary"]["share_tempo_within_10pct"],
        "tokens_median": st.median(toks), "tokens_mean": round(st.mean(toks)),
        "share_ended_under_500_tokens": round(sum(t < 500 for t in toks) / len(toks), 3),
        "share_window_full": round(sum(t >= 2040 for t in toks) / len(toks), 3),
        "notes_mean": round(mean("n_notes"), 1), "notes_median": ms["n_notes"]["p50"], "beats_mean": round(mean("beats"), 1),
        "empty_files": ms["n_empty"], "tracks_mean": round(mean("n_tracks"), 2),
        "in_key_scale_share": round(rq["summary"]["mean_in_key_scale_share"], 3),
        "key_fit_pooled": round(mean("key_fit_pooled"), 3), "onset_align": round(mean("onset_align_mean"), 3),
        "has_melody": round(mean("has_melody"), 3), "has_bass": round(mean("has_bass"), 3), "has_chord": round(mean("has_chord"), 3),
        "notes_out_of_range": round(mean("share_notes_out_of_range"), 4), "dissonant_pair_share": round(mean("dissonant_pair_share"), 3),
    }


res = {f"{v}_{m}": load(d) for (v, m), d in SETS.items() if os.path.isdir(os.path.join(H, d, "..", d)) and os.path.exists(os.path.join(H, d, "metrics.json"))}
json.dump(res, open(os.path.join(H, "lm5_report.json"), "w"), indent=1)
rows = [("requests scored (of 40)", "requests_scored", "{}"), ("parts written / asked", None, None),
        ("requests with exactly the asked number of parts", "share_parts_exact", "{:.0%}"),
        ("all requested families present", "share_all_families_present", "{:.0%}"),
        ("tempo within 10% (set by the tempo token)", "tempo_within_10", "{:.0%}"),
        ("median / mean tokens (prefix included)", None, None), ("ended before 500 tokens", "share_ended_under_500_tokens", "{:.0%}"),
        ("filled the 2,048 window", "share_window_full", "{:.0%}"), ("notes per file (mean / median)", None, None),
        ("beats per file (mean)", "beats_mean", "{}"), ("empty files", "empty_files", "{}"),
        ("notes in the requested key's scale", "in_key_scale_share", "{:.1%}"), ("key fit, pooled (file's own key)", "key_fit_pooled", "{:.3f}"),
        ("onset alignment between parts", "onset_align", "{:.3f}"), ("files with a melody / bass / chord part", None, None),
        ("notes outside the instrument's range", "notes_out_of_range", "{:.1%}")]
import sys
FULL = "--full" in sys.argv
cols = [k for k in (("A_eot", "A_noeot", "A_con", "B_eot", "B_noeot", "B_con") if FULL else ("A_eot", "A_con", "B_eot", "B_con")) if k in res]
hdr = {"A_eot": "A free", "B_eot": "B free", "A_noeot": "A no end token", "B_noeot": "B no end token", "A_con": "A constrained", "B_con": "B constrained"}
out = ["| | " + " | ".join(hdr[c] for c in cols) + " |", "|---|" + "---|" * len(cols)]
for label, key, fmt in rows:
    cells = []
    for c in cols:
        r = res[c]
        if label.startswith("parts written"):
            cells.append(f"{r['parts_written']} / {r['parts_asked']}")
        elif label.startswith("median"):
            cells.append(f"{r['tokens_median']:.0f} / {r['tokens_mean']}")
        elif label.startswith("notes per file"):
            cells.append(f"{r['notes_mean']} / {r['notes_median']:.0f}")
        elif label.startswith("files with"):
            cells.append(f"{r['has_melody']:.0%} / {r['has_bass']:.0%} / {r['has_chord']:.0%}")
        elif key == "share_all_families_present" and c.startswith("A"):
            cells.append("n/a")
        else:
            cells.append(fmt.format(r[key]))
    out.append(f"| {label} | " + " | ".join(cells) + " |")
open(os.path.join(H, "lm5_report_table_full.md" if FULL else "lm5_report_table.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
