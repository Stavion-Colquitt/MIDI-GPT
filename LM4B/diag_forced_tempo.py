"""DIAG (new file, nothing else touched): where does the 121.3 BPM come from in lm4_forced_eval?

Reuses eval_lm4_forced.py's request builder, tempo-id table, allow-mask builder and generation loop
COPIED VERBATIM (eval_lm4_forced.py parses argv at import time, so it cannot be imported safely).
Same seeds (seed = request index), same checkpoint checkpoints_lm4/best.pt, same 1536 tokens, top_k 50,
temperature 0.9. GPU 0 only (CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=0).

Writes:  diag_forced_tempo.json  (this folder)  and midi files in diag_forced_tempo_out/
Run:     py -3.12 diag_forced_tempo.py
"""
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import sys, json, time, random, glob
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from model import GPT, Config
import lm3_vocab as V
from miditok import REMI
from symusic import Score

TARGETS = [30, 40, 43, 53, 56]
CK = os.path.join(H, "checkpoints_lm4", "best.pt")
OUTJSON = os.path.join(H, "diag_forced_tempo.json")
MIDDIR = os.path.join(H, "diag_forced_tempo_out")
BLOCK, TEMPERATURE, TOP_K, EOS = 2048, 0.9, 50, 2
OTHERS = ["Piano", "Guitar", "Strings", "SynthPad", "SynthLead", "Organ", "Brass"]
N_REQ, N_TOKENS = 60, 1536
TEMPO_MIN, TEMPO_MAX, TEMPO_STEPS = 40.0, 250.0, 32
TEMPO_GRID = [TEMPO_MIN + k * (TEMPO_MAX - TEMPO_MIN) / (TEMPO_STEPS - 1) for k in range(TEMPO_STEPS)]
DEV = torch.device("cuda")
os.makedirs(MIDDIR, exist_ok=True)
ID_TO_RAW = {}

# ======================= copied VERBATIM from eval_lm4_forced.py =======================
def build_requests(n=N_REQ):
    """60 seeded requests: tempo 70-175, one of the 24 keys, 4/4, DRUMS+Bass+1-2 others, density_bin 1-4."""
    random.seed(0); reqs = []
    for i in range(n):
        tempo = round(random.uniform(70.0, 175.0), 1)
        key = random.choice([k for k in V.KEYS if k != "none"])
        extra = random.sample(OTHERS, random.choice([1, 2]))
        reqs.append({"index": i, "tempo_bpm": tempo, "key": key, "time_sig": "4/4",
                     "instruments": ["DRUMS", "Bass"] + extra, "density_bin": random.choice([1, 2, 3, 4])})
    return reqs


def tempo_value_k(v):
    """Nearest grid index k (0..31) for a tempo value (float or string)."""
    f = float(v)
    return min(range(TEMPO_STEPS), key=lambda k: abs(TEMPO_GRID[k] - f))


def nearest_k(bpm):
    """Nearest grid index k for a requested BPM, clipped to 0..31."""
    return max(0, min(TEMPO_STEPS - 1, tempo_value_k(bpm)))


def build_tempo_ids(tok):
    """BPE id -> {"values": [tempo values], "base": [all base tokens]} for every id holding a Tempo_* token."""
    b2t = tok._vocab_base_byte_to_token
    lbt = tok._vocab_learned_bytes_to_tokens
    id_to_raw = {v: k for k, v in tok.vocab_model.items()}
    out = {}
    for i in range(V.BASE):
        raw = id_to_raw[i]
        got = lbt.get(raw)
        base = [str(x) for x in got] if got is not None else [b2t[c] for c in raw]
        vals = [x.split("_", 1)[1] for x in base if x.startswith("Tempo_")]
        if vals:
            out[i] = {"values": vals, "base": base}
    return out


def build_allow_mask(k, tempo_ids):
    """Boolean mask over the whole model vocab: True = allowed when the forced tempo grid index is k."""
    allow = torch.ones(V.VOCAB, dtype=torch.bool)
    blocked = []
    for i, d in tempo_ids.items():
        if not all(tempo_value_k(v) == k for v in d["values"]):
            allow[i] = False
            blocked.append(i)
    return allow, sorted(blocked)


@torch.no_grad()
def generate(model, prefix, n_tokens, seed, allow=None):
    """The samples() generation loop from train_lm3.py, plus the optional forced-tempo mask."""
    idx = torch.tensor([prefix], device=DEV); body = []; ended = False
    torch.manual_seed(seed)
    for i in range(n_tokens):
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _ = model(idx[:, -BLOCK:])
        lg = logits[:, -1].float() / TEMPERATURE
        lg[:, V.BASE:] = -float("inf")
        if allow is not None:
            lg[:, ~allow.to(lg.device)] = -float("inf")
        if i < 512: lg[:, EOS] = -float("inf")
        v, _ = torch.topk(lg, TOP_K); lg[lg < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(F.softmax(lg, -1), 1)
        if nxt.item() == EOS: ended = True; break
        body.append(nxt.item()); idx = torch.cat([idx, nxt], 1)
    return body, ended

# ======================= diagnostics helpers =======================
TOK = None


def id_to_base(i):
    raw = ID_TO_RAW[i]
    got = TOK._vocab_learned_bytes_to_tokens.get(raw)
    return [str(x) for x in got] if got is not None else [TOK._vocab_base_byte_to_token[c] for c in raw]


def bstr(i):
    return "+".join(id_to_base(i))


def decode_tempos(body, path):
    TOK.decode(body).dump_midi(path)
    sc = Score(path)
    return [(int(t.time), round(float(t.qpm), 3)) for t in sc.tempos], sc


def miditok_report():
    import miditok
    info = {"version": getattr(miditok, "__version__", "?"), "file": miditok.__file__}
    try:
        cf = {k: str(v) for k, v in vars(TOK.config).items() if "tempo" in k.lower()}
    except Exception as e:
        cf = {"introspect_error": str(e)}
    info["config_tempo_attrs"] = cf
    info["default_tempo"] = str(getattr(TOK.config, "default_tempo", "<none>"))
    print(f"miditok {info['version']} at {info['file']}", flush=True)
    print(f"tok.config tempo attrs: {cf}", flush=True)
    print(f"tok.config.default_tempo = {info['default_tempo']}", flush=True)
    src = []
    root = os.path.dirname(miditok.__file__)
    for fn in glob.glob(os.path.join(root, "**", "*.py"), recursive=True):
        try:
            txt = open(fn, encoding="utf-8").read().splitlines()
        except Exception:
            continue
        for ln, line in enumerate(txt, 1):
            st = line.strip()
            if "default_tempo" in st or "Tempo_" in st or "tempo =" in st:
                src.append(f"{os.path.basename(fn)}:{ln}: {st}")
    print(f"miditok source lines mentioning tempo/default_tempo ({len(src)}):", flush=True)
    for s in src[:45]:
        print("    " + s, flush=True)
    info["source_lines"] = src[:45]
    return info


def analyse(model, tempo_ids, rq):
    i = rq["index"]
    k = nearest_k(rq["tempo_bpm"]); forced = round(TEMPO_GRID[k], 2)
    allow, blocked = build_allow_mask(k, tempo_ids)
    pre = V.request(tempo_bpm=rq["tempo_bpm"], time_sig=rq["time_sig"], key=rq["key"],
                    instruments=tuple(rq["instruments"]), density_bin=rq["density_bin"])
    allowed_t = [t for t in sorted(tempo_ids) if bool(allow[t])]
    print(f"\n######## req {i}: asked {rq['tempo_bpm']} BPM, forced k{k} = {forced} BPM ########", flush=True)
    print(f"prefix ids: {pre}", flush=True)
    print(f"mask: {len(tempo_ids)} tempo-carrying ids, {len(blocked)} blocked; allowed: "
          f"{[(t, tempo_ids[t]['values']) for t in allowed_t]}", flush=True)
    rec = {"index": i, "request": rq, "forced_k": k, "forced_bpm": forced, "n_tempo_ids": len(tempo_ids),
           "n_blocked": len(blocked), "allowed_tempo_ids": {t: tempo_ids[t]["values"] for t in allowed_t}}

    t1 = time.time()
    body, ended = generate(model, pre, N_TOKENS, i, allow)
    print(f"MASKED gen: {len(body)} tokens, ended {ended}, {time.time()-t1:.1f}s", flush=True)
    hits = [(pos, t, tempo_ids[t]["values"]) for pos, t in enumerate(body) if t in tempo_ids]
    print(f"masked body: {len(hits)} tempo-carrying ids -> {hits}", flush=True)
    print("first 60 masked body tokens (base tokens):", flush=True)
    print("   " + " | ".join(bstr(t) for t in body[:60]), flush=True)
    ev_m, sc_m = decode_tempos(body, os.path.join(MIDDIR, f"req_{i:02d}_masked.mid"))
    got_m = V.controls_from_score(sc_m)
    print(f"masked tok.decode(body).dump_midi: tempo events (tick,qpm) = {ev_m} | "
          f"controls_from_score tempo = {(got_m or {}).get('tempo')} | "
          f"tracks with notes {sum(1 for tr in sc_m.tracks if len(tr.notes))}", flush=True)

    body_nt = [t for t in body if t not in tempo_ids]
    ev_nt, sc_nt = decode_tempos(body_nt, os.path.join(MIDDIR, f"req_{i:02d}_notempo.mid"))
    got_nt = V.controls_from_score(sc_nt)
    print(f"masked body with ALL tempo ids deleted ({len(body_nt)} tokens): tempo events = {ev_nt} | "
          f"controls_from_score tempo = {(got_nt or {}).get('tempo')}", flush=True)

    tiny = body_nt[:40]
    ev_tiny, sc_tiny = decode_tempos(tiny, os.path.join(MIDDIR, f"req_{i:02d}_tiny.mid"))
    print(f"tiny no-tempo body ({len(tiny)} tokens): tempo events = {ev_tiny} | "
          f"controls_from_score tempo = {(V.controls_from_score(sc_tiny) or {}).get('tempo')}", flush=True)
    rec["masked"] = {"n_tokens": len(body), "ended": ended, "tempo_ids": hits,
                     "tempo_events": ev_m, "controls_tempo": (got_m or {}).get("tempo"),
                     "tempo_events_no_tempo_ids": ev_nt, "controls_tempo_no_tempo_ids": (got_nt or {}).get("tempo"),
                     "tempo_events_tiny": ev_tiny, "first60": [bstr(t) for t in body[:60]],
                     "body": body}

    t2 = time.time()
    body_nm, ended_nm = generate(model, pre, N_TOKENS, i, None)
    hits_nm = [(pos, t, tempo_ids[t]["values"]) for pos, t in enumerate(body_nm) if t in tempo_ids]
    ev_nm, sc_nm = decode_tempos(body_nm, os.path.join(MIDDIR, f"req_{i:02d}_unmasked.mid"))
    print(f"UNMASKED gen: {len(body_nm)} tokens, ended {ended_nm}, {time.time()-t2:.1f}s | "
          f"{len(hits_nm)} tempo ids -> {hits_nm} | tempo events {ev_nm}", flush=True)
    rec["unmasked"] = {"n_tokens": len(body_nm), "ended": ended_nm, "tempo_ids": hits_nm,
                       "tempo_events": ev_nm, "body": body_nm}
    return rec


def main():
    global TOK, ID_TO_RAW
    t0 = time.time()
    print(f"torch {torch.__version__} | cuda available {torch.cuda.is_available()} | "
          f"CAD {os.environ.get('CUDA_DEVICE_ORDER')} CVD {os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    if torch.cuda.is_available():
        print(f"visible device 0: {torch.cuda.get_device_name(0)}", flush=True)
    ck = torch.load(CK, map_location=DEV, weights_only=False)
    cfg = Config(**ck["cfg"]); model = GPT(cfg); model.load_state_dict(ck["model"]); model.to(DEV); model.eval()
    TOK = REMI(params=Path(os.path.join(H, "tokenizer.json")))
    ID_TO_RAW = {v: k for k, v in TOK.vocab_model.items()}
    tempo_ids = build_tempo_ids(TOK)
    print(f"checkpoint best.pt step {ck.get('step')} val {ck.get('val_loss')} | cfg.vocab {cfg.vocab} | "
          f"V.BASE {V.BASE} | V.VOCAB {V.VOCAB} | tok vocab {len(TOK.vocab_model)} | "
          f"tempo-carrying ids {len(tempo_ids)}", flush=True)
    print("tempo-carrying ids (id: values | base):", flush=True)
    for t in sorted(tempo_ids):
        print(f"   {t}: {tempo_ids[t]['values']} | {tempo_ids[t]['base']}", flush=True)
    mk = miditok_report()
    reqs = {r["index"]: r for r in build_requests(N_REQ)}
    recs = []
    for i in TARGETS:
        recs.append(analyse(model, tempo_ids, reqs[i]))
    out = {"checkpoint": CK, "step": ck.get("step"), "val_loss": ck.get("val_loss"), "miditok": mk,
           "n_tempo_ids": len(tempo_ids), "tempo_ids_table": {str(t): tempo_ids[t] for t in sorted(tempo_ids)},
           "targets": TARGETS, "elapsed_s": round(time.time() - t0, 1), "records": recs}
    json.dump(out, open(OUTJSON, "w", encoding="utf-8"), indent=1)
    print(f"\nwrote {OUTJSON}", flush=True)

    print("\n===== VERDICT =====", flush=True)
    no_tempo = [r["index"] for r in recs if not r["masked"]["tempo_ids"]]
    bad_tempo = [r for r in recs for (pos, t, vals) in r["masked"]["tempo_ids"]
                 if not all(tempo_value_k(v) == r["forced_k"] for v in vals)]
    same = {r["masked"]["controls_tempo"] for r in recs}
    print(f"masked bodies with NO tempo id: {len(no_tempo)}/5 {no_tempo}; decoded tempos: "
          f"{[(r['index'], r['masked']['controls_tempo'], r['masked']['tempo_events']) for r in recs]}", flush=True)
    print(f"masked bodies with a WRONG-value tempo id: {len(bad_tempo)} -> {bad_tempo[:5]}", flush=True)
    print(f"distinct decoded tempos across the 5: {sorted(x for x in same if x is not None)}; "
          f"match forced: {[r['masked']['controls_tempo'] == r['forced_bpm'] for r in recs]}", flush=True)
    if bad_tempo:
        print("CONCLUSION: (c) bug in the masked/merged ids (a wrong-value Tempo id got through)", flush=True)
    elif len(no_tempo) == 5:
        print("CONCLUSION: (b) no Tempo token emitted; the decoder/score fills in a default tempo", flush=True)
    elif no_tempo:
        print("CONCLUSION: mixed - some bodies emitted no tempo id (b), others emitted one (a/c); see per-request lines", flush=True)
    else:
        print("CONCLUSION: (a) the model emitted a Tempo token despite the mask", flush=True)
    print(f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
