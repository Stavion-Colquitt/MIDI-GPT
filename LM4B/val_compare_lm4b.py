"""Val loss of published LM 4 (checkpoints_lm4/best.pt) vs LM 4B (checkpoints_lm4_tempo/latest.pt)
on the SAME held-out windows, with a paired error bar. Adapted from val_compare.py (LM 3 vs LM 4);
val_compare.py itself is not modified.

Same validation set and sampler as val_compare.py: tokens_lm4/val.bin, np.random.seed(0), 300 batches
of 8 x 2048 tokens, control prefix gets no loss, fp16 autocast. Both models see identical windows.

    set CUDA_DEVICE_ORDER=PCI_BUS_ID && set CUDA_VISIBLE_DEVICES=0 && py -3.12 val_compare_lm4b.py --batches 300
"""
import os, sys, json, math, argparse, numpy as np, torch, torch.nn.functional as F
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from model import GPT, Config

ap = argparse.ArgumentParser(); ap.add_argument("--batches", type=int, default=300); ap.add_argument("--micro", type=int, default=8)
ap.add_argument("--out", default=os.path.join(H, "val_compare_lm4_vs_lm4b.json"))
args = ap.parse_args()
DEV = torch.device("cuda"); BLOCK = 2048
VAL_DIR = r"D:\Datasets\lakh\tokens_lm4"
MODELS = {"LM4 best.pt": os.path.join(H, "checkpoints_lm4", "best.pt"),
          "LM4B latest.pt": os.path.join(H, "checkpoints_lm4_tempo", "latest.pt")}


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
    cfgd = ck.get("cfg") or {"vocab": 8256, "block": 2048, "n_layer": 12, "n_head": 8, "n_embd": 512, "dropout": 0.0}
    m = GPT(Config(**{k: cfgd[k] for k in ("vocab", "block", "n_layer", "n_head", "n_embd", "dropout")}))
    m.load_state_dict(ck["model"]); m.to(DEV).eval()
    v, per = score(m, songs); PER[mname] = per
    out[mname] = {"params_M": round(sum(p.numel() for p in m.parameters()) / 1e6, 1), "ckpt_step": ck.get("step"),
                  "ckpt_val_loss_at_save": ck.get("val_loss", ck.get("best")), "val_loss": round(v, 4),
                  "ppl": round(math.exp(v), 3)}
    print(mname, out[mname], flush=True)
    del m; torch.cuda.empty_cache()

d = np.array(PER["LM4B latest.pt"]) - np.array(PER["LM4 best.pt"]); se = float(d.std(ddof=1) / math.sqrt(len(d)))
out["paired_LM4B_minus_LM4"] = {"mean": round(float(d.mean()), 4), "se": round(se, 4),
                                "ci95": [round(float(d.mean()) - 1.96 * se, 4), round(float(d.mean()) + 1.96 * se, 4)],
                                "lm4b_better_batches": int((d < 0).sum()), "n_batches": len(d)}
print("paired LM4B - LM4:", out["paired_LM4B_minus_LM4"], flush=True)
json.dump({"val_dir": VAL_DIR, "batches": args.batches, "micro": args.micro, "block": BLOCK,
           "same_windows": True, "results": out}, open(args.out, "w", encoding="utf-8"), indent=1)
print("wrote", args.out)
