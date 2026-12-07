"""Three-way validation loss (LM2, LM3, LM4) on the IDENTICAL val windows, CPU only.

Same draw as val_compare.py: tokens_lm4/val.bin + val_idx.npy, np.random.seed(0), 300 batches, micro 8, block 2048.
Each window is then scored on a common 1024-token slice (LM2's context is 1024), starting after any control prefix,
so all three models see exactly the same target tokens. Control-prefix positions stay masked (-100).

Also hashes the tokenizer files used by each HF export to show the base vocabulary is the same file for all three,
and probes the val stream for token ids >= 8192.

Read-only apart from scripts_compare/three_way_val.json.
"""
import os, sys, json, math, hashlib, numpy as np, torch, torch.nn.functional as F

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, H)
from model import GPT, Config

L = r"D:\Datasets\lakh\tokens_lm4"
ONLY = [m.strip() for m in os.environ.get("ONLY", "").split(",") if m.strip()]
OUT = os.path.join(H, "scripts_compare", "three_way_val" + ("_" + "_".join(ONLY) if ONLY else "") + ".json")
BATCHES, MICRO, FULL_BLOCK, SLICE = 300, 8, 2048, 1024
MODELS = {"LM2": os.path.join(H, "checkpoints", "best.pt"),
          "LM3": os.path.join(H, "checkpoints_lm3", "best.pt"),
          "LM4": os.path.join(H, "checkpoints_lm4", "best.pt")}
if ONLY:
    MODELS = {k: v for k, v in MODELS.items() if k in ONLY}
DEVWANT = os.environ.get("DEVICE", "cpu")
TD = torch.device("cuda" if (DEVWANT == "cuda" and torch.cuda.is_available()) else "cpu")
print("device:", TD, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


out = {"val_dir": L, "batches": BATCHES, "micro": MICRO, "window_block": FULL_BLOCK, "scored_slice": SLICE}
tok = {}
for name in ("", "hf_export", "hf_export_lm3", "hf_export_lm4"):
    p = os.path.join(H, name, "tokenizer.json") if name else os.path.join(H, "tokenizer.json")
    tok[name or "repo_root"] = {"path": p, "sha256": sha256(p) if os.path.exists(p) else None}
out["tokenizers"] = tok

data = np.memmap(os.path.join(L, "val.bin"), dtype=np.uint16, mode="r")
idx = np.load(os.path.join(L, "val_idx.npy"))
out["val_stream"] = {"tokens": int(data.shape[0]), "songs": int(idx.shape[0]),
                     "prefix_len_min": int(idx[:, 1].min()), "prefix_len_max": int(idx[:, 1].max()),
                     "prefix_len_mean": round(float(idx[:, 1].mean()), 2),
                     "max_token_id": int(data.max()), "min_token_id": int(data.min())}
print("val stream:", out["val_stream"], flush=True)

cum = np.cumsum(idx[:, 2])


def window_batch(n):
    """Exact copy of Songs.batch() from val_compare.py (block 2048)."""
    X = np.full((n, FULL_BLOCK), 2, np.int64)
    Y = np.full((n, FULL_BLOCK), -100, np.int64)
    for r in range(n):
        s = int(np.searchsorted(cum, np.random.randint(0, int(cum[-1]), dtype=np.int64), side="right"))
        st, pl, sl = (int(v) for v in idx[s])
        body = FULL_BLOCK + 1 - pl
        o = 0 if (np.random.rand() < 0.25 or sl <= body) else np.random.randint(0, sl - body + 1)
        seq = np.concatenate([data[st:st + pl], data[st + pl + o: st + pl + min(o + body, sl)]]).astype(np.int64)
        Ln = len(seq) - 1
        X[r, :Ln] = seq[:-1]
        Y[r, :Ln] = seq[1:]
        Y[r, :pl - 1] = -100
        return_slice = pl  # start after the control prefix: every context id is a base-vocab (< 8192) token
        yield X[r, return_slice:return_slice + SLICE], Y[r, return_slice:return_slice + SLICE], pl


# Pre-build the windows once (same draw for every model).
np.random.seed(0)
WINDOWS = []
for i in range(BATCHES):
    for xr, yr, pl in window_batch(MICRO):
        WINDOWS.append((xr, yr))
out["windows"] = {"count": len(WINDOWS), "tokens_per_window": SLICE}

res = {}
for name, path in MODELS.items():
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])
    m = GPT(cfg)
    m.load_state_dict(ck["model"])
    m.eval()
    m.to(TD)
    max_ctx = max(int(c[0].max()) for c in WINDOWS)
    if cfg.vocab < max_ctx + 1:
        res[name] = {"error": f"vocab {cfg.vocab} < max context token id {max_ctx}"}
        print(name, res[name], flush=True)
        del m, ck
        continue
    per, per_batch = [], []
    with torch.no_grad():
        for i in range(0, len(WINDOWS), MICRO):
            chunk = WINDOWS[i:i + MICRO]
            x = torch.from_numpy(np.stack([c[0] for c in chunk])).to(TD)
            y = torch.from_numpy(np.stack([c[1] for c in chunk])).to(TD)
            logits, _ = m(x)
            v = float(F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                                      ignore_index=-100).item())
            per_batch.append(v)
            per.append((v, int((y != -100).sum())))
            if (i // MICRO + 1) % 25 == 0:
                print(f"  {name} batch {i // MICRO + 1}/{math.ceil(len(WINDOWS) / MICRO)} "
                      f"current {v:.4f}", flush=True)
    tot = sum(n for _, n in per)
    w = sum(v * n for v, n in per) / tot
    res[name] = {"params_M": round(sum(p.numel() for p in m.parameters()) / 1e6, 2), "cfg": ck["cfg"],
                 "step": ck.get("step"), "val_loss_at_save": ck.get("val_loss"),
                 "val_loss_token_weighted": round(w, 4), "ppl": round(math.exp(w), 3),
                 "val_loss_simple_mean": round(float(np.mean(per_batch)), 4),
                 "target_tokens_scored": tot}
    print(name, res[name], flush=True)
    del m, ck

out["results"] = res
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
print("wrote", OUT)
