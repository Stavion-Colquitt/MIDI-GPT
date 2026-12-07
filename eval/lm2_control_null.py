"""LM 2 null-control run: the exact lm3_eval/lm4_eval protocol, but LM 2 CANNOT read the control prefix.

Same 60 seeded requests (build_requests copied from eval_lm3.py, random.seed(0)), same 1,536 tokens, temperature 0.9,
top_k 50, same generation loop (control tokens blocked, no EOS in the first 512 tokens), same scoring code
(score(), rel_key() copied from eval_lm3.py), same decode path (miditok REMI -> symusic -> controls_from_score).

Differences that are forced by the model, not chosen:
  start token : EOS_None (id 2), LM 2's native unconditioned start (generate.py: torch.tensor([[eot]]))
  context     : 1,024 = LM 2's cfg.block, sliding window idx[:, -1024:] inside the loop (exactly what
                GPT.generate() in model.py does), i.e. a sliding window over long songs
  control block: lg[:, 8192:] = -inf is a no-op because LM 2's vocabulary IS 8,192
Each request is generated with torch.manual_seed(request index), the same seed rule as LM 3 / LM 4.
Output is still SCORED against the control that request i asked for -> the chance-level baseline.

    set CUDA_VISIBLE_DEVICES=0 & py -3.12 scripts_compare/lm2_control_null.py --limit 2 --device cuda
Writes scripts_compare/lm2_control_midi/req_XX.mid and scripts_compare/lm2_control_results.json
"""
import os, sys, json, time, random, argparse, numpy as np, torch, torch.nn.functional as F
from pathlib import Path

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, H)
from model import GPT, Config
import lm3_vocab as V

CK = os.path.join(H, "checkpoints", "best.pt")
OUTDIR = os.path.join(H, "scripts_compare", "lm2_control_midi")
OUTJSON = os.path.join(H, "scripts_compare", "lm2_control_results.json")
TEMPERATURE, TOP_K, EOS, START = 0.9, 50, 2, 2
OTHERS = ["Piano", "Guitar", "Strings", "SynthPad", "SynthLead", "Organ", "Brass"]
N_REQ, N_TOKENS = 60, 1536

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=N_REQ)
ap.add_argument("--tokens", type=int, default=N_TOKENS)
ap.add_argument("--device", default="cpu")
ap.add_argument("--tag", default="")
a = ap.parse_args()
DEV = torch.device(a.device)
os.makedirs(OUTDIR, exist_ok=True)


def build_requests(n=N_REQ):
    """byte-for-byte the same generator as eval_lm3.py build_requests"""
    random.seed(0); reqs = []
    for i in range(n):
        tempo = round(random.uniform(70.0, 175.0), 1)
        key = random.choice([k for k in V.KEYS if k != "none"])
        extra = random.sample(OTHERS, random.choice([1, 2]))
        reqs.append({"index": i, "tempo_bpm": tempo, "key": key, "time_sig": "4/4",
                     "instruments": ["DRUMS", "Bass"] + extra, "density_bin": random.choice([1, 2, 3, 4])})
    return reqs


@torch.no_grad()
def generate(model, block, n_tokens, seed):
    """LM 2's own generation: start from EOS, sliding window of block tokens, no prefix of any kind."""
    idx = torch.tensor([[START]], device=DEV); body = []; ended = False
    torch.manual_seed(seed)
    for i in range(n_tokens):
        with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
            logits, _ = model(idx[:, -block:])
        lg = logits[:, -1].float() / TEMPERATURE
        lg[:, V.BASE:] = -float("inf")                        # no-op for LM 2 (vocab 8192)
        if i < 512: lg[:, EOS] = -float("inf")                # same no-instant-ending rule as LM 3/LM 4
        v, _ = torch.topk(lg, TOP_K); lg[lg < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(F.softmax(lg, -1), 1)
        if nxt.item() == EOS: ended = True; break
        body.append(nxt.item()); idx = torch.cat([idx, nxt], 1)
    return body, ended


def rel_key(key):
    name, mode = key.rsplit(" ", 1); pc = V.NAMES.index(name)
    return f"{V.NAMES[(pc + 3) % 12]} major" if mode == "minor" else f"{V.NAMES[(pc + 9) % 12]} minor"


def score(req, got, beats, tracks):
    """copied from eval_lm3.py: the requested controls come from the request, the got controls from the audio/MIDI"""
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
    s["inst_missing"] = [f for f in V.FAMILIES if f in want - have]
    s["inst_extra"] = [f for f in V.FAMILIES if f in have - want]
    s["inst_all_present"] = not (want - have)
    s["inst_recall"] = round(len(hit) / len(want), 3)
    s["inst_precision"] = round(len(hit) / len(have), 3) if have else 0.0
    s["density_exact"] = got["density_bin"] == req["density_bin"]
    s["density_within1"] = abs(got["density_bin"] - req["density_bin"]) <= 1
    s["score_val"] = round(sum([s["tempo_ok_10pct"], s["key_exact"], s["key_relative_ok"], s["inst_recall"],
                                s["inst_precision"], s["density_exact"], s["density_within1"]]), 3)
    return s


def main():
    from miditok import REMI
    from symusic import Score
    t0 = time.time()
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"]); model = GPT(cfg); model.load_state_dict(ck["model"]); model.to(DEV).eval()
    n_par = sum(p.numel() for p in model.parameters())
    tok = REMI(params=Path(os.path.join(H, "tokenizer.json")))
    print(f"device {DEV} | LM2 {n_par/1e6:.2f}M | vocab {cfg.vocab} | ctx {cfg.block} | step {ck.get('step')} "
          f"val {ck.get('val_loss')} | start token EOS(2)", flush=True)
    reqs = build_requests()[:a.limit]
    res = []
    for rq in reqs:
        body, ended = generate(model, cfg.block, a.tokens, rq["index"])
        path = os.path.join(OUTDIR, f"req_{rq['index']:02d}.mid"); got = None; beats = tracks = 0
        try:
            tok.decode(body).dump_midi(path)
            sc = Score(path); c = V.controls_from_score(sc)
            if sc is not None: beats = round(sc.end() / sc.ticks_per_quarter, 2)
            tracks = sum(1 for tr in sc.tracks if len(tr.notes))
            got = c
        except Exception as e:
            print(f"  req_{rq['index']:02d}: could not decode ({e})", flush=True)
        s = score(rq, got, beats, tracks)
        res.append({"id": f"req_{rq['index']:02d}", "asked": rq,
                    "asked_tempo_bin": int(np.searchsorted(V.TEMPO_EDGES, rq["tempo_bpm"], side="right")),
                    "got": got, "tokens": len(body), "ended": ended, "scores": s})
        print(f"[{len(res)}/{len(reqs)}] {rq['index']:02d} asked {rq['tempo_bpm']}BPM {rq['key']} d{rq['density_bin']} "
              f"| got {(got or {}).get('tempo')}BPM {(got or {}).get('key')} d{(got or {}).get('density_bin')} "
              f"| tempo_ok {s.get('tempo_ok_10pct')} key {s.get('key_exact')} | {len(body)} tok | "
              f"{time.time() - t0:.0f}s", flush=True)

    out = {"model": "LM 2 (checkpoints/best.pt)", "params": n_par, "cfg": ck["cfg"], "step": ck.get("step"),
           "val_loss": ck.get("val_loss"), "protocol": {
               "requests": "build_requests() from eval_lm3.py, random.seed(0), 60 requests 70-175 BPM",
               "tokens_per_request": a.tokens, "temperature": TEMPERATURE, "top_k": TOP_K,
               "seed": "request index (torch.manual_seed(i)), same as LM 3 / LM 4",
               "context": cfg.block, "sliding_window": True,
               "start": "EOS token id 2 (LM 2 native unconditioned start, generate.py)",
               "control_prefix": "none: LM 2 has no control tokens; scored against the request it never saw",
               "eos_block_first_tokens": 512,
               "device": str(DEV), "elapsed_s": round(time.time() - t0, 1), "tag": a.tag},
           "results": res}
    json.dump(out, open(OUTJSON, "w", encoding="utf-8"), indent=1)
    print("wrote", OUTJSON, f"in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
