"""Why do only ~50% of LM4 requests get ALL requested instrument families?

CPU only, read-only on everything except its own two outputs.
Reads:  lm4_eval/results.json, lm4_tempo_eval/results.json, lm4_tempo_eval_latest/results.json,
        lm4_inject_eval_tempo/{results.json,body_NN.json}, lm4_inject_eval_lm4/{...}, tokenizer.json
Writes: diag_instruments.json, diag_instruments.md   (nothing else)

    py -3.12 diag_instruments.py
"""
import json, os, glob, math
from collections import Counter, defaultdict

H = os.path.dirname(os.path.abspath(__file__))
BASE = 8192
FAMILIES = ["Piano", "ChromPerc", "Organ", "Guitar", "Bass", "Strings", "Ensemble", "Brass", "Reed", "Pipe",
            "SynthLead", "SynthPad", "SynthFX", "Ethnic", "Percussive", "SFX", "DRUMS"]
ORDER = {f: i for i, f in enumerate(FAMILIES)}
PLAIN_RUNS = ["lm4_eval", "lm4_tempo_eval", "lm4_tempo_eval_latest"]
INJECT_RUNS = ["lm4_inject_eval_tempo", "lm4_inject_eval_lm4"]


def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def quant(v, p):
    if not v:
        return None
    s = sorted(v)
    k = (len(s) - 1) * p
    f = int(math.floor(k))
    c = min(f + 1, len(s) - 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 1)


def as_list(v):
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str):
        return [x for x in v.replace(",", "+").split("+") if x]
    return []


def load_token_map():
    """id -> list of base tokens, via miditok's own maps.

    tokenizer.json is miditok format (no HF vocab block). The BPE vocabulary is
    tok._vocab_learned_bytes_to_tokens (surface -> list of base tokens) and
    tok._model.id_to_token(id) gives that surface.
    """
    from pathlib import Path
    from miditok import REMI
    tok = REMI(params=Path(os.path.join(H, "tokenizer.json")))
    model = tok._model
    L = tok._vocab_learned_bytes_to_tokens
    n = model.get_vocab_size()

    def expand(i):
        return [str(x) for x in (L.get(model.id_to_token(i)) or [])]

    progs, n_unmapped = set(), 0
    for i in range(n):
        t = expand(i)
        if not t:
            n_unmapped += 1
        for s in t:
            if s.startswith("Program_"):
                try:
                    progs.add(int(s[8:]))
                except ValueError:
                    pass
    return expand, n, {"source": "miditok _vocab_learned_bytes_to_tokens", "vocab_size": n,
                       "ids_without_base_tokens": n_unmapped,
                       "program_tokens_found": len(progs),
                       "program_min": min(progs) if progs else None,
                       "program_max": max(progs) if progs else None,
                       "program_minus1_drums": -1 in progs}



def prog_family(n):
    if n < 0 or n >= 128:      # miditok writes Program_-1 for percussion tracks
        return "DRUMS"
    return FAMILIES[min(n // 8, len(FAMILIES) - 1)]


def asked_got(rec):
    """Asked/got family sets. scores.inst_hit + scores.inst_missing = asked; inst_hit + inst_extra = got."""
    sc = rec.get("scores") or {}
    a_d, g_d = [], []
    for k in ("request", "req"):
        d = rec.get(k)
        if isinstance(d, dict) and "instruments" in d:
            a_d = [f for f in as_list(d["instruments"]) if f in FAMILIES]
            break
    if not a_d:
        for k in ("asked", "asked_instruments", "instruments"):
            if k in rec:
                a_d = [f for f in as_list(rec[k]) if f in FAMILIES]
                if a_d:
                    break
    a_s = [f for f in as_list(sc.get("inst_hit")) + as_list(sc.get("inst_missing")) if f in FAMILIES]
    g_s = [f for f in as_list(sc.get("inst_hit")) + as_list(sc.get("inst_extra")) if f in FAMILIES]
    asked = a_d or a_s
    got = g_s if (sc.get("inst_hit") or sc.get("inst_extra") or sc.get("decoded")) else g_s
    return asked, got, bool(sc.get("decoded", True))


def load_run(d):
    p = os.path.join(H, d, "results.json")
    if not os.path.exists(p):
        return None
    recs = json.load(open(p, encoding="utf-8"))
    if isinstance(recs, dict):
        for k in ("results", "requests", "items"):
            if k in recs and isinstance(recs[k], list):
                recs = recs[k]
                break
    return recs


# ---------------------------------------------------------------- 1,2,3: per family / by size / by position
def analyse_plain(recs):
    per_fam = defaultdict(lambda: {"asked": 0, "present": 0})
    by_size = defaultdict(lambda: {"n": 0, "all": 0, "missed": 0})
    by_pos = defaultdict(lambda: {"asked": 0, "missed": 0})
    pos_from_end = defaultdict(lambda: {"asked": 0, "missed": 0})
    extra_fams = Counter()
    n = all_present = 0
    n_extra = 0
    n_undecoded = 0
    n_multi = 0
    sizes = Counter()
    miss_sets = Counter()
    skipped = 0
    n_sub = 0
    sizes_got = Counter()
    sum_asked = sum_got = 0
    for r in recs:
        asked, got, decoded = asked_got(r)
        if not asked:
            skipped += 1
            continue
        n += 1
        if not decoded:
            n_undecoded += 1
        A, G = set(asked), set(got)
        sizes[len(A)] += 1
        sizes_got[len(G)] += 1
        sum_asked += len(A)
        sum_got += len(G)
        miss = sorted(A - G, key=lambda f: ORDER[f])
        if not miss:
            all_present += 1
        else:
            n_multi += (len(miss) > 1)
            miss_sets["+".join(miss)] += 1
        by_size[len(A)]["n"] += 1
        by_size[len(A)]["all"] += (not miss)
        by_size[len(A)]["missed"] += len(miss)
        for f in A:
            per_fam[f]["asked"] += 1
            per_fam[f]["present"] += (f in G)
        ordered = sorted(A, key=lambda f: ORDER[f])
        for i, f in enumerate(ordered):
            by_pos[i + 1]["asked"] += 1
            by_pos[i + 1]["missed"] += (f not in G)
            d_end = len(ordered) - i
            pos_from_end[d_end]["asked"] += 1
            pos_from_end[d_end]["missed"] += (f not in G)
        extra = G - A
        if extra:
            n_extra += 1
            if miss:
                n_sub += 1
            for f in extra:
                extra_fams[f] += 1
    fam_rows = []
    for f in sorted(per_fam, key=lambda x: -per_fam[x]["asked"]):
        d = per_fam[f]
        fam_rows.append({"family": f, "asked": d["asked"], "present": d["present"],
                         "miss": d["asked"] - d["present"],
                         "miss_rate_pct": pct(d["asked"] - d["present"], d["asked"])})
    return {
        "n_requests": n, "n_undecoded": n_undecoded, "n_records_skipped_no_ask": skipped,
        "all_present": all_present, "all_present_pct": pct(all_present, n),
        "requests_with_extra": n_extra, "requests_with_extra_pct": pct(n_extra, n),
        "requests_miss_with_extra": n_sub, "requests_miss_with_extra_pct": pct(n_sub, n),
        "extra_family_counts": dict(extra_fams.most_common()),
        "requested_size_counts": dict(sorted(sizes.items())),
        "got_size_counts": dict(sorted(sizes_got.items())),
        "mean_asked_size": round(sum_asked / n, 2) if n else None,
        "mean_got_size": round(sum_got / n, 2) if n else None,
        "families": fam_rows,
        "by_n_requested": {k: {"n": v["n"], "all_present_pct": pct(v["all"], v["n"]),
                               "misses": v["missed"],
                               "miss_rate_pct": pct(v["missed"], v["n"] * k)}
                           for k, v in sorted(by_size.items())},
        "by_prefix_position": {k: {"asked": v["asked"], "missed": v["missed"],
                                   "miss_rate_pct": pct(v["missed"], v["asked"])}
                               for k, v in sorted(by_pos.items())},
        "by_position_from_end": {k: {"asked": v["asked"], "missed": v["missed"],
                                     "miss_rate_pct": pct(v["missed"], v["asked"])}
                                 for k, v in sorted(pos_from_end.items())},
        "top_missed_sets": dict(miss_sets.most_common(8)),
        "requests_with_2plus_misses": n_multi,
    }


# ---------------------------------------------------------------- 4: body token positions
def body_ids(b):
    allids = b.get("all_ids")
    gen = b.get("generated_ids")
    if isinstance(allids, list):
        return [int(x) for x in allids if int(x) < BASE], "all_ids<BASE (incl. injected opener)"
    if isinstance(gen, list):
        return [int(x) for x in gen], "generated_ids"
    for k in ("ids", "tokens", "body"):
        if isinstance(b.get(k), list):
            return [int(x) for x in b[k] if int(x) < BASE], k
    return [], "not found"


def analyse_bodies(run_dir, recs, expand):
    first_idx = []          # (request, family, idx) for present requested families
    missed_len = []
    missed_ended = 0
    present_ended = 0
    all_len = []
    ends_early = 0
    key_used = Counter()
    mismatch = 0
    n_checked = 0
    mismatch_examples = []
    last_present_idx = []   # first index of the LAST requested family that did appear
    prog_tokens_total = 0
    by_fam_idx = defaultdict(list)
    for i, r in enumerate(recs):
        p = os.path.join(H, run_dir, f"body_{i:02d}.json")
        if not os.path.exists(p):
            continue
        b = json.load(open(p, encoding="utf-8"))
        ids, used = body_ids(b)
        key_used[used] += 1
        if not ids:
            continue
        asked, got_scores, decoded = asked_got(r)
        if not isinstance(b.get("ended"), bool):
            ended = len(ids) < 1536
        else:
            ended = bool(b["ended"])
        all_len.append(len(ids))
        ends_early += ended
        # token-derived presence
        first = {}
        np_ = 0
        prog = None
        for j, t in enumerate(ids):
            if t >= BASE:
                continue
            for s in expand(t):
                if s.startswith("Program_"):
                    np_ += 1
                    try:
                        prog = (prog_family(int(s[8:])), j)
                    except ValueError:
                        prog = None
                elif s.startswith(("Note_", "Pitch_", "PitchDrum_")):
                    if prog is not None and prog[0] not in first:
                        first[prog[0]] = prog[1]
        prog_tokens_total += np_
        got_tok = set(first)
        n_checked += 1
        if got_tok != set(got_scores):
            mismatch += 1
            if len(mismatch_examples) < 5:
                mismatch_examples.append({"body": f"body_{i:02d}.json", "asked": asked,
                                          "got_scores": sorted(got_scores), "got_tokens": sorted(got_tok),
                                          "n_program_tokens": np_, "len": len(ids)})
        for f in asked:
            if f in first:
                first_idx.append((i, f, first[f]))
                by_fam_idx[f].append(first[f])
            else:
                missed_len.append(len(ids))
                missed_ended += ended
        pres = [f for f in asked if f in first]
        if pres:
            last_present_idx.append(max(first[f] for f in pres))
            present_ended += ended
    idxs = [x[2] for x in first_idx]
    return {
        "run": run_dir, "n_bodies": n_checked, "body_id_keys": dict(key_used),
        "program_tokens_total": prog_tokens_total,
        "token_vs_score_set_mismatch": mismatch,
        "mismatch_examples": mismatch_examples,
        "n_present_requested_families": len(idxs),
        "first_appearance_tokens": {
            "median": quant(idxs, 0.50), "p25": quant(idxs, 0.25), "p75": quant(idxs, 0.75),
            "p90": quant(idxs, 0.90), "p95": quant(idxs, 0.95), "max": max(idxs) if idxs else None,
            "min": min(idxs) if idxs else None},
        "share_after_1000_pct": pct(sum(1 for x in idxs if x > 1000), len(idxs)),
        "share_after_1300_pct": pct(sum(1 for x in idxs if x > 1300), len(idxs)),
        "share_after_512_pct": pct(sum(1 for x in idxs if x > 512), len(idxs)),
        "first_appearance_by_family": {f: {"n": len(v), "median": quant(v, 0.5), "p90": quant(v, 0.9)}
                                       for f, v in sorted(by_fam_idx.items(), key=lambda kv: -len(kv[1]))},
        "last_present_family_first_index": {"n": len(last_present_idx), "median": quant(last_present_idx, 0.5),
                                            "p75": quant(last_present_idx, 0.75), "p90": quant(last_present_idx, 0.9),
                                            "share_after_1300_pct": pct(sum(1 for x in last_present_idx if x > 1300), len(last_present_idx))},
        "body_length": {"n": len(all_len), "median": quant(all_len, 0.5), "min": min(all_len) if all_len else None,
                        "max": max(all_len) if all_len else None, "ended_early": ends_early,
                        "ended_early_pct": pct(ends_early, len(all_len))},
        "missed_family_body_length": {"n": len(missed_len), "median": quant(missed_len, 0.5),
                                      "mean": round(sum(missed_len) / len(missed_len), 1) if missed_len else None,
                                      "ended_early": missed_ended,
                                      "ended_early_pct": pct(missed_ended, len(missed_len))},
        "present_family_body_ended_early_pct": pct(present_ended, n_checked),
    }


def main():
    expand, n_vocab, tok_info = load_token_map()

    per_run = {}
    pooled = []
    for d in PLAIN_RUNS:
        recs = load_run(d)
        if recs is None:
            per_run[d] = {"error": "results.json missing"}
            continue
        per_run[d] = analyse_plain(recs)
        pooled.extend(recs)

    pooled_plain = analyse_plain(pooled) if pooled else {}

    bodies = {}
    for d in INJECT_RUNS:
        recs = load_run(d)
        if recs is None:
            bodies[d] = {"error": "results.json missing"}
            continue
        a = analyse_plain(recs)
        b = analyse_bodies(d, recs, expand)
        bodies[d] = {"instrument_scores": a, "token_positions": b}

    out = {"tokenizer": tok_info, "runs": per_run, "pooled_plain": pooled_plain,
           "inject_runs": bodies}
    json.dump(out, open(os.path.join(H, "diag_instruments.json"), "w", encoding="utf-8"), indent=1)

    # ---------- markdown
    M = []
    A = M.append
    A("# Why only ~50% of LM4 requests get all requested instrument families\n")
    A("Read-only analysis of the LM4 eval outputs. Script: `diag_instruments.py`, raw numbers: "
      "`diag_instruments.json`. Nothing outside those two files plus this report was written. "
      "Inferences are labelled **(inference)**.\n")
    A("## Setup facts read from the code\n")
    A("- `lm3_vocab.FAMILIES` is a fixed 17-family list; **DRUMS is last**. `request()` re-sorts the asked "
      "instruments into that order, so the prefix is always `tempo, timesig, key, instr..., density, CTRL_END` "
      "and there is no count token (set size is implicit in where density/CTRL_END falls).")
    A("- `controls_from_score` maps a track to `FAMILIES[program // 8]`, or `DRUMS` if `is_drum`, and lists "
      "the families in FAMILIES order.")
    A("- `eval_lm4.build_requests()` draws: tempo uniform(70,175), key random from 47, "
      "`instruments = ['DRUMS','Bass'] + random.sample(OTHERS, random.choice([1,2]))` with "
      "OTHERS = Piano, Guitar, Strings, SynthPad, SynthLead, Organ, Brass, density uniform 1-4. So every "
      "request asks for exactly **3 or 4** families, DRUMS and Bass always, and only 7 families are ever "
      "requested as extras (10 of the 17 families are never requested).")
    A("")

    def fam_table(block):
        if not block or "families" not in block:
            return
        A("| family | asked | present | missed | miss rate |")
        A("|---|---|---|---|---|")
        for r in block["families"]:
            A(f"| {r['family']} | {r['asked']} | {r['present']} | {r['miss']} | {r['miss_rate_pct']}% |")
        A("")

    A("## 1. Per-family miss rates\n")
    A(f"### Pooled (lm4_eval + lm4_tempo_eval + lm4_tempo_eval_latest, {pooled_plain.get('n_requests', 0)} requests)\n")
    fam_table(pooled_plain)
    A(f"All-requested-present: {pooled_plain.get('all_present')}/{pooled_plain.get('n_requests')} = "
      f"{pooled_plain.get('all_present_pct')}%.  Requests with >=1 unrequested family in the output: "
      f"{pooled_plain.get('requests_with_extra')} ({pooled_plain.get('requests_with_extra_pct')}%), "
      f"families: {pooled_plain.get('extra_family_counts')}. "
      f"Records with no recoverable asked set (skipped): {pooled_plain.get('n_records_skipped_no_ask')}. "
      f"Undecoded requests: {pooled_plain.get('n_undecoded')}.\n")
    for d in PLAIN_RUNS:
        b = per_run.get(d, {})
        if "families" not in b:
            A(f"### {d}: {b.get('error')}\n")
            continue
        A(f"### {d} ({b['n_requests']} requests, all-present {b['all_present_pct']}%, "
          f"extra {b['requests_with_extra_pct']}%)\n")
        fam_table(b)

    A("## 2. Miss rate by number of requested families\n")
    A("| n requested | requests | all present | misses | miss rate per family-slot |")
    A("|---|---|---|---|---|")
    for k, v in (pooled_plain.get("by_n_requested") or {}).items():
        A(f"| {k} | {v['n']} | {v['all_present_pct']}% | {v['misses']} | {v['miss_rate_pct']}% |")
    A("")
    A(f"Request size histogram: {pooled_plain.get('requested_size_counts')} (build_requests only ever makes 3 or 4).\n")

    A("## 3. Which families miss: last-in-prefix vs specific families, and unrequested extras\n")
    A("Prefix position (1 = first instrument token, DRUMS is always the last one):\n")
    A("| prefix position | asked | missed | miss rate |")
    A("|---|---|---|---|")
    for k, v in (pooled_plain.get("by_prefix_position") or {}).items():
        A(f"| {k} | {v['asked']} | {v['missed']} | {v['miss_rate_pct']}% |")
    A("")
    A("Distance from the end of the prefix (1 = last instrument token):\n")
    A("| position from end | asked | missed | miss rate |")
    A("|---|---|---|---|")
    for k, v in (pooled_plain.get("by_position_from_end") or {}).items():
        A(f"| {k} | {v['asked']} | {v['missed']} | {v['miss_rate_pct']}% |")
    A("")
    A(f"- Requests missing 2+ families at once: {pooled_plain.get('requests_with_2plus_misses')} of "
      f"{pooled_plain.get('n_requests')}.")
    A(f"- Requests where the miss came together with an unrequested family in the same output: "
      f"{pooled_plain.get('requests_miss_with_extra')} ({pooled_plain.get('requests_miss_with_extra_pct')}%).")
    A(f"- Most common missed sets: {pooled_plain.get('top_missed_sets')}")
    A(f"- Set sizes: mean asked {pooled_plain.get('mean_asked_size')} vs mean got "
      f"{pooled_plain.get('mean_got_size')}; got size histogram {pooled_plain.get('got_size_counts')}.")
    A("- Reading: the miss rate is nearly flat across prefix position (DRUMS is always the last instrument "
      "token and is not the worst family), but it varies by more than 5x across families (Brass worst, "
      "Guitar/Strings best). So misses are driven by which family is asked for, not by where it sits in the "
      "prefix.")
    A("")

    A("## 4. Token position of first appearance (inject runs, bodies decoded to base tokens)\n")
    A(f"Tokenizer: {tok_info['program_tokens_found']} Program_* tokens, ids {tok_info['program_min']}.."
      f"{tok_info['program_max']}; vocab size {tok_info['vocab_size']}. Program_N -> family: N = -1 (miditok's "
      "percussion marker) or N>=128 = DRUMS, else "
      "FAMILIES[N//8] (same rule as controls_from_score). A family counts as present only if a pitch token "
      "follows its Program token. Index = 0-based token id position in all_ids (2 injected opener ids included).\n")
    for d in INJECT_RUNS:
        b = bodies.get(d, {})
        t = b.get("token_positions")
        s = b.get("instrument_scores")
        if not t:
            A(f"### {d}: {b.get('error')}\n")
            continue
        A(f"### {d}\n")
        if s and "families" in s:
            A(f"Instrument follow-through: all-present {s['all_present_pct']}% of {s['n_requests']} requests, "
              f"extras {s['requests_with_extra_pct']}%.\n")
            fam_table(s)
        fi = t["first_appearance_tokens"]
        A(f"Bodies decoded: {t['n_bodies']} ({t['body_id_keys']}), program tokens total {t['program_tokens_total']}. "
          f"Token-derived family set agrees with the score-derived set in "
          f"{t['n_bodies'] - t['token_vs_score_set_mismatch']}/{t['n_bodies']} bodies.\n")
        A("First-appearance token index of every requested family that was present "
          f"(n={t['n_present_requested_families']}):\n")
        A("| stat | tokens (of 1536) |")
        A("|---|---|")
        for k in ("min", "p25", "median", "p75", "p90", "p95", "max"):
            A(f"| {k} | {fi.get(k)} |")
        A("")
        A(f"- First appearing after token 512: **{t['share_after_512_pct']}%**")
        A(f"- First appearing after token 1000: **{t['share_after_1000_pct']}%**")
        A(f"- First appearing after token 1300: **{t['share_after_1300_pct']}%**")
        lp = t["last_present_family_first_index"]
        A(f"- Last requested family that did appear: median first index {lp['median']}, p90 {lp['p90']}, "
          f"{lp['share_after_1300_pct']}% only after token 1300")
        bl = t["body_length"]
        ml = t["missed_family_body_length"]
        A(f"- Body length: median {bl['median']} tokens (min {bl['min']}, max {bl['max']}); ended early (before "
          f"1536/EOS) in {bl['ended_early']} of {bl['n']} bodies ({bl['ended_early_pct']}%)")
        A(f"- Missed families: n={ml['n']}, median body length {ml['median']} tokens, mean {ml['mean']}, "
          f"body ended early {ml['ended_early_pct']}% of the time")
        A("")
        A("Per-family first appearance:\n")
        A("| family | n present | median idx | p90 idx |")
        A("|---|---|---|---|")
        for f, v in t["first_appearance_by_family"].items():
            A(f"| {f} | {v['n']} | {v['median']} | {v['p90']} |")
        A("")
        if t["mismatch_examples"]:
            A(f"Token-vs-score mismatches (first few): {json.dumps(t['mismatch_examples'])}\n")

    A("## 5. How the requested sets are drawn, and how common they are in training\n")
    A("- `build_requests()`: DRUMS + Bass always, plus 1-2 sampled from 7 others (Piano, Guitar, Strings, "
      "SynthPad, SynthLead, Organ, Brass); tempo uniform 70-175 BPM, key uniform over 47 keys, density uniform "
      "1-4, seed 0. Size 3 with p=0.5, size 4 with p=0.5. No request ever asks for 2 or 5+ families, 8 of the 17 "
      "families (ChromPerc, Ensemble, Reed, Pipe, SynthFX, Ethnic, Percussive, SFX) are never requested at all, and "
      "Strings/SynthPad only ever appear as the single extra in a few requests.")
    A("- Training-set frequency of each requested set / family: **skipped**. The only precomputed control dump is "
      "`D:\\Datasets\\lakh\\tokens_lm4\\controls_train.jsonl` (one controls dict per training song, written by "
      "prep_lm4.py; `lm4_tempo_songinfo.npz` only holds tempo bin and tempo-event counts, no instruments). "
      "D: is outside the folders this job may read, so it was refused. To get the numbers, the same script needs "
      "read access to that jsonl (or a small in-repo job that streams it and writes family/set shares).")
    A(f"- Indirect prior from the extraction stats (`lm4_extract_summary.json`): of {2136218:,} files scanned, "
      f"{1285912:,} were skipped as drums-only and 232,912 songs were written, so the training corpus is heavily "
      "melodic; single-instrument drums-only songs were deliberately excluded.\n")

    A("## 6. How training conditions on instruments\n")
    A("- `train_lm4.batch()` builds `Y` with `Y[:pl-1] = -100`, and `lm4_loss` is "
      "`F.cross_entropy(..., ignore_index=-100)`. So **every control token is masked out of the loss**; only the "
      "last prefix token (CTRL_END) is trained to predict the first body token. The model is never asked to "
      "predict an instrument token, only to condition on it.")
    A("- The prefix is `[tempo, timesig, key, instrument tokens in FAMILIES order..., density, CTRL_END]`, a "
      "fixed-order, variable-length list with no count token. Instrument sets in training come from "
      "`controls_from_score(score)` of the file itself, so the conditioning list always matched its body exactly.")
    A("- 25% of training samples start at the song head (no crop offset), so positions right after CTRL_END are "
      "well represented. Generation blocks all control tokens and blocks EOS for the first 512 tokens; top_k 50, "
      "temperature 0.9, n_tokens 1536.\n")

    A("## Conclusion\n")
    fr = {r["family"]: r for r in (pooled_plain.get("families") or [])}
    sz = pooled_plain.get("by_n_requested") or {}
    inj = [bodies[d]["token_positions"] for d in INJECT_RUNS if (bodies.get(d) or {}).get("token_positions")]

    def m(f):
        return fr.get(f, {}).get("miss_rate_pct")

    con = []
    con.append(f"1. Pooled all-present rate {pooled_plain.get('all_present_pct')}% over "
               f"{pooled_plain.get('n_requests')} requests. Request size dominates: all-present "
               f"{sz.get(3, {}).get('all_present_pct')}% when 3 families are asked vs "
               f"{sz.get(4, {}).get('all_present_pct')}% when 4 are, with the per-slot miss rate going "
               f"{sz.get(3, {}).get('miss_rate_pct')}% -> {sz.get(4, {}).get('miss_rate_pct')}%.")
    con.append(f"2. Misses are family-specific, not positional: Brass {m('Brass')}%, SynthPad {m('SynthPad')}%, "
               f"Organ {m('Organ')}%, SynthLead {m('SynthLead')}%, Piano {m('Piano')}%, DRUMS {m('DRUMS')}%, "
               f"Bass {m('Bass')}%, Strings {m('Strings')}%, Guitar {m('Guitar')}%, against a nearly flat "
               f"prefix-position curve "
               f"{[v['miss_rate_pct'] for v in (pooled_plain.get('by_prefix_position') or {}).values()]}%.")
    if inj:
        i0 = inj[0]
        i1 = inj[1] if len(inj) > 1 else i0
        ml = i0["missed_family_body_length"]
        con.append(f"3. Truncation at 1536 explains only a small part: present requested families first appear at "
                   f"median token {i0['first_appearance_tokens']['median']} (p90 {i0['first_appearance_tokens']['p90']}), "
                   f"after token 1000 in {i0['share_after_1000_pct']}% / {i1['share_after_1000_pct']}% of cases and "
                   f"after 1300 in {i0['share_after_1300_pct']}% / {i1['share_after_1300_pct']}%; a missed family "
                   f"sits in a body of median {ml['median']} tokens, and those bodies ended early "
                   f"{ml['ended_early_pct']}% of the time vs {i0['body_length']['ended_early_pct']}% for all bodies "
                   f"of that run, so early stopping adds a little on top of plain omission but does not explain it.")
    con.append(f"4. Misses are omissions, not substitutions: outputs are usually smaller than the request "
               f"(mean {pooled_plain.get('mean_asked_size')} asked vs {pooled_plain.get('mean_got_size')} got; got "
               f"sizes {pooled_plain.get('got_size_counts')}), and an unrequested family appears in only "
               f"{pooled_plain.get('requests_with_extra_pct')}% of requests "
               f"({pooled_plain.get('requests_miss_with_extra_pct')}% pair a miss with an extra). (Inference) The "
               f"root cause is weak conditioning by construction: every control token is masked from the loss "
               f"(Y[:pl-1] = -100), the instrument set is a fixed-order variable-length list with no count token, "
               f"and training only ever showed self-consistent (set == body) examples, so the model falls back on "
               f"the training habit of emitting few families and drops the rarest asked family first (Brass, "
               f"SynthPad, Organ), which is why 4-family requests pay the price.")
    for c in con:
        A(c)
    A("")
    open(os.path.join(H, "diag_instruments.md"), "w", encoding="utf-8").write("\n".join(M))
    print("wrote diag_instruments.json and diag_instruments.md")
    print(json.dumps({"pooled_all_present_pct": pooled_plain.get("all_present_pct"),
                      "pooled_families": [(r["family"], r["asked"], r["miss_rate_pct"])
                                          for r in (pooled_plain.get("families") or [])]}, indent=1))
    for d in INJECT_RUNS:
        t = (bodies.get(d) or {}).get("token_positions")
        if t:
            print(d, "bodies", t["n_bodies"], "first-idx", t["first_appearance_tokens"],
                  ">1000", t["share_after_1000_pct"], ">1300", t["share_after_1300_pct"],
                  "len", t["body_length"], "missed_len", t["missed_family_body_length"])


if __name__ == "__main__":
    main()
