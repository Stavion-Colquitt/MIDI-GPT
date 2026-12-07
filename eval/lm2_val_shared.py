"""LM2 validation loss on the SAME windows used for LM3 vs LM4 (val_compare.py), plus data/tokenizer identity checks.

Read-only apart from writing scripts_compare/lm2_val_shared.json.
Runs on CPU (the 4060 is busy with another job).

Windows: tokens_lm4/val.bin, val_idx.npy, the exact batch() draw from val_compare.py (np.random.seed(0), block 2048,
micro 8, 300 batches). LM2 has context 1024, so it scores the FIRST 1024 target tokens of each of those 300 windows.
Control-prefix tokens carry no loss in LM3/LM4 (Y = -100 there); the same masked targets are used for LM2.
Cross-vocab caveat: LM3/LM4 have 8192 base + 64 control token ids; LM2 has 8192. If the base token stream is the same
file, LM2's ids are identical for real music tokens and per-token loss IS comparable (LM3/LM4 just have 64 extra rows).
"""
import os, sys, json, math, hashlib, numpy as np, torch, torch.nn.functional as F

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, H)
from model import GPT, Config

L = r"D:\Datasets\lakh\tokens_lm4"
OUT = os.path.join(H, "scripts_compare", "lm2_val_shared.json")
BATCHES, MICRO, FULL_BLOCK, LM2_BLOCK = 300, 8, 2048, 1024
out = {}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def digest(p):
    return {"path": p, "size": os.path.getsize(p), "sha256": sha256(p)} if os.path.exists(p) else {"path": p, "missing": True}


files = {}
for name, p in {
    "repo_tokenizer_json": os.path.join(H, "tokenizer.json"),
    "lm2_data_val_bin": os.path.join(H, "data", "val.bin"),
    "shared_val_bin": os.path.join(L, "val.bin"),
}.items():
    files[name] = digest(p)
out["files"] = files
out["lm2_val_equals_shared_val"] = (
    files["lm2_data_val_bin"].get("sha256") == files["shared_val_bin"].get("sha256")
)
meta_p = os.path.join(H, "data", "meta.json")
if os.path.exists(meta_p):
    out["lm2_data_meta"] = json.load(open(meta_p, encoding="utf-8"))


class Songs:
    def __init__(self, d):
        self.data = np.memmap(os.path.join(d, "val.bin"), dtype=np.uint16, mode="r")
        self.idx = np.load(os.path.join(d, "val_idx.npy"))
        self.cum = np.cumsum(self.idx[:, 2])

    def batch(self, n, block):
        X = np.full((n, block), 2, np.int64)
        Y = np.full((n, block), -100, np.int64)
        for r in range(n):
            s = int(np.searchsorted(self.cum, np.random.randint(0, int(self.cum[-1]), dtype=np.int64), side="right"))
            st, pl, sl = (int(v) for v in self.idx[s])
            body = block + 1 - pl
            o = 0 if (np.random.rand() < 0.25 or sl <= body) else np.random.randint(0, sl - body + 1)
            seq = np.concatenate([self.data[st:st + pl], self.data[st + pl + o: st + pl + min(o + body, sl)]]).astype(np.int64)
            Ln = len(seq) - 1
            X[r, :Ln] = seq[:-1]
            Y[r, :Ln] = seq[1:]
            Y[r, :pl - 1] = -100
        return X, Y


# --- LM2 checkpoint facts -------------------------------------------------
ck = torch.load(os.path.join(H, "checkpoints", "best.pt"), map_location="cpu", weights_only=False)
cfg = Config(**ck["cfg"])
m = GPT(cfg)
m.load_state_dict(ck["model"])
m.eval()
out["lm2_checkpoint"] = {"file": "checkpoints/best.pt", "cfg": ck["cfg"], "step": ck.get("step"),
                         "val_loss_at_save": ck.get("val_loss"),
                         "params_M": round(sum(p.numel() for p in m.parameters()) / 1e6, 2)}
print("LM2 ckpt:", out["lm2_checkpoint"], flush=True)

for name, p in {"LM3": os.path.join(H, "checkpoints_lm3", "best.pt"), "LM4": os.path.join(H, "checkpoints_lm4", "best.pt")}.items():
    c = torch.load(p, map_location="cpu", weights_only=False)
    g = GPT(Config(**c["cfg"]))
    out[f"{name.lower()}_checkpoint"] = {"file": os.path.basename(os.path.dirname(p)) + "/best.pt", "cfg": c["cfg"],
                                        "step": c.get("step"), "val_loss_at_save": c.get("val_loss"),
                                        "params_M": round(sum(q.numel() for q in g.parameters()) / 1e6, 2)}
    del g, c
print("LM3/LM4 ckpt:", {k: out[k] for k in ("lm3_checkpoint", "lm4_checkpoint")}, flush=True)

# --- LM2 loss on the shared windows --------------------------------------
if out["lm2_val_equals_shared_val"]:
    songs = Songs(L)
    block = min(LM2_BLOCK, cfg.block)
    np.random.seed(0)
    per = []
    with torch.no_grad():
        for i in range(BATCHES):
            X, Y = songs.batch(MICRO, FULL_BLOCK)
            x = torch.from_numpy(X[:, :block])
            y = torch.from_numpy(Y[:, :block])
            logits, _ = m(x)
            per.append(float(F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                                             ignore_index=-100).item()))
            if (i + 1) % 50 == 0:
                print(f"  batch {i + 1}/{BATCHES} running mean {np.mean(per):.4f}", flush=True)
    v = float(np.mean(per))
    out["lm2_val_on_shared_windows"] = {"block_tokens": block, "batches": BATCHES, "micro": MICRO,
                                        "val_loss": round(v, 4), "ppl": round(math.exp(v), 3),
                                        "note": "first 1024 target tokens of each of the 300 windows used in val_compare.py"}
    print("LM2 shared-window val loss:", out["lm2_val_on_shared_windows"], flush=True)
else:
    out["lm2_val_on_shared_windows"] = {"skipped": "LM2 data/val.bin is not byte-identical to tokens_lm4/val.bin"}

json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
print("wrote", OUT)
