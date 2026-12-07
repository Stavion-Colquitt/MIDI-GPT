"""Val loss of LM3 best.pt vs LM4 best.pt on the SAME held-out batches, with a paired error bar.

Validation set: tokens_lm4/val.bin, byte-identical to tokens_lm3/val.bin (2,713 Lakh songs, 19.8M tokens; LM4's prep reused LM3's split).
Sampler and loss copied from train_lm4.py: control prefix gets no loss, fp16 autocast, 2048 context.
Both models see identical batches (np.random.seed(0)), so the per-batch difference is paired.
Caveat: training data differ (LM3: Lakh dedupe_v1; LM4: Lakh dedupe_v2 + GigaMIDI), and a val song here could also sit in the other model's train data.
    py -3.12 val_compare.py --batches 300
"""
import os, sys, json, math, argparse, numpy as np, torch, torch.nn.functional as F
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from model import GPT, Config

ap = argparse.ArgumentParser(); ap.add_argument("--batches", type=int, default=300); ap.add_argument("--micro", type=int, default=8)
args = ap.parse_args()
DEV = torch.device("cuda"); BLOCK = 2048
VAL_DIR = r"D:\Datasets\lakh\tokens_lm4"
MODELS = {"LM3 best.pt": os.path.join(H, "checkpoints_lm3", "best.pt"), "LM4 best.pt": os.path.join(H, "checkpoints_lm4", "best.pt")}


class Songs:
    def __init__(self, d):
        self.data = np.memmap(os.path.join(d, "val.bin"), dtype=np.uint16, mode="r")
        self.idx = np.load(os.path.join(d, "val_idx.npy")); self.cum = np.cumsum(self.idx[:, 2])

    def batch(self, n, block):
        X = np.full((n, block), 2, np.int64); Y = np.full((n, block), -100, np.int64)
        for r in range(n):
            s = int(np.searchsorted(self.cum, np.random.randint(0, int(self.cum[-1]), dtype=np.int64), side="right"))
            st, pl, sl = (int(v) for v in self.idx[s]); body = block + 1 - pl
            o = 0 if (np.random.rand() < 0.25 or sl <= body) else np.random.randint(0, sl - body + 1)
            seq = np.concatenate([self.data[st:st + pl], self.data[st + pl + o: st + pl + min(o + body, sl)]]).astype(np.int64)
            L = len(seq) - 1; X[r, :L] = seq[:-1]; Y[r, :L] = seq[1:]; Y[r, :pl - 1] = -100
        return torch.from_numpy(X).to(DEV), torch.from_numpy(Y).to(DEV)


@torch.no_grad()
def score(model, songs):
    np.random.seed(0); per = []
    for _ in range(args.batches):
        x, y = songs.batch(args.micro, BLOCK)
        with torch.autocast("cuda", dtype=torch.float16): logits, _ = model(x)
        per.append(F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100).item())
    return float(np.mean(per)), per


out, PER = {}, {}
songs = Songs(VAL_DIR)
for mname, path in MODELS.items():
    ck = torch.load(path, map_location=DEV, weights_only=False)
    cfg = Config(**ck["cfg"]); m = GPT(cfg); m.load_state_dict(ck["model"]); m.to(DEV).eval()
    v, per = score(m, songs); PER[mname] = per
    out[mname] = {"params_M": round(sum(p.numel() for p in m.parameters()) / 1e6, 1), "ckpt_step": ck.get("step"),
                  "ckpt_val_loss_at_save": ck.get("val_loss"), "val_loss": round(v, 4), "ppl": round(math.exp(v), 3)}
    print(mname, out[mname], flush=True)
    del m; torch.cuda.empty_cache()
d = np.array(PER["LM4 best.pt"]) - np.array(PER["LM3 best.pt"]); se = float(d.std(ddof=1) / math.sqrt(len(d)))
out["paired_LM4_minus_LM3"] = {"mean": round(float(d.mean()), 4), "se": round(se, 4),
                               "ci95": [round(float(d.mean()) - 1.96 * se, 4), round(float(d.mean()) + 1.96 * se, 4)],
                               "lm4_better_batches": int((d < 0).sum()), "n_batches": len(d)}
print("paired LM4 - LM3:", out["paired_LM4_minus_LM3"], flush=True)
json.dump({"val_dir": VAL_DIR, "batches": args.batches, "micro": args.micro, "block": BLOCK, "results": out},
          open(os.path.join(H, "val_compare.json"), "w", encoding="utf-8"), indent=1)
print("wrote val_compare.json")
