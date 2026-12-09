"""LM 4 tempo fix, Step 2: tempo-stratified fine-tune of LM 4 (4060, <=5 GB VRAM).

NEW file. train_lm4.py and checkpoints_lm4 are not touched.

Changes vs train_lm4.py, and nothing else (same model, same vocab, same tokenizer, same val split):
  * sampling: songs are drawn with weight ~ 1/count(tempo_bin)^--alpha over the KEPT songs, so the
    115-129 BPM bin (about half of GigaMIDI) no longer dominates the batch mix.
  * clean subset: default keeps only single-tempo songs (n_tempo_changes == 1 in controls_train.jsonl),
    i.e. songs whose median tempo label is the tempo actually played. --no-clean disables.
  * loss: each sequence is weighted by (1/count(its tempo bin))^--walpha, mean-normalised. The weight is a
    function of the song's tempo control token, so this is a class-balanced loss on the tempo control.
  * fine-tune from LM 4's final checkpoint (checkpoints_lm4/latest.pt), small LR, short run.

Data is read with the same per-song index; no re-tokenising and no copies of the .bin files.
Val loss is measured exactly as in train_lm4 (plain random songs, LM 3 val split), so it stays comparable.

    py -3.12 train_lm4_tempo.py --smoke            # 30 steps, checks wiring and VRAM
    py -3.12 train_lm4_tempo.py                    # 2000 steps on the 4060
    py -3.12 train_lm4_tempo.py --resume           # continue after a pause
Pause: create pause_lm4_tempo.flag -> saves at end of step and exits.
"""
import os, sys, json, math, time, argparse, collections
import numpy as np
import torch
import torch.nn.functional as F

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from model import GPT, Config, count_params
import lm3_vocab as V

DATA = os.environ.get("LM4_TOKENS", r"D:\Datasets\lakh\tokens_lm4")
SONGINFO = os.path.join(H, "lm4_tempo_songinfo.npz")

ap = argparse.ArgumentParser()
ap.add_argument("--block", type=int, default=2048)
ap.add_argument("--micro", type=int, default=4)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--floor", type=float, default=5e-6)
ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--eval_every", type=int, default=250)
ap.add_argument("--save_every", type=int, default=250)
ap.add_argument("--eval_batches", type=int, default=8)
ap.add_argument("--alpha", type=float, default=0.7, help="sampling rebalance strength (0 = LM 4 mix, 1 = flat bins)")
ap.add_argument("--walpha", type=float, default=0.5, help="loss weight strength on the tempo bin")
ap.add_argument("--clean", dest="clean", action="store_true", default=True)
ap.add_argument("--no-clean", dest="clean", action="store_false")
ap.add_argument("--init", default=os.path.join(H, "checkpoints_lm4", "latest.pt"))
ap.add_argument("--ckdir", default=os.path.join(H, "checkpoints_lm4_tempo"))
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()

CK = args.ckdir; os.makedirs(CK, exist_ok=True)
DEV = "cuda:0"
FLAG = os.path.join(H, "pause_lm4_tempo.flag")
if args.smoke:
    args.steps, args.eval_every, args.save_every, args.accum = 30, 15, 15, 2


class MixSongs:
    """Per-song sampler with tempo-bin rebalancing; also returns a per-sequence loss weight."""

    def __init__(self, split, rows=None):
        self.data = np.memmap(os.path.join(DATA, f"{split}.bin"), dtype=np.uint16, mode="r")
        self.idx = np.load(os.path.join(DATA, f"{split}_idx.npy"))
        self.cum = np.cumsum(self.idx[:, 2])
        n = len(self.idx)
        self.uniform = split != "train"
        if self.uniform:            # val: plain random songs, no reweighting, identical to train_lm4
            self.p = np.full(n, 1.0 / n); self.w_song = np.ones(n); self.keep = np.ones(n, bool)
        else:
            si = np.load(SONGINFO)
            assert len(si["bin"]) == n, f"songinfo rows {len(si['bin'])} != idx rows {n}"
            bin_of = si["bin"].astype(np.int64); ntc = si["ntempo"].astype(np.int64)
            keep = (ntc <= 1) if args.clean else np.ones(n, bool)
            self.keep = keep
            counts = np.bincount(bin_of[keep], minlength=8).astype(np.float64)
            inv = np.where(counts > 0, counts ** (-args.alpha), 0.0)
            w = inv[bin_of] * keep
            self.p = w / w.sum()
            bw = np.where(counts > 0, counts ** (-args.walpha), 0.0)
            bw = bw / bw[counts > 0].mean()
            self.w_song = np.where(keep, bw[bin_of], 1.0)
            self.bin_of, self.counts = bin_of, counts
            print(f"mix: {int(keep.sum()):,}/{n:,} songs kept (single-tempo), bin counts of kept "
                  f"{[int(c) for c in counts]}, sampling share "
                  f"{[round(float(self.p[bin_of == b].sum()), 3) for b in range(8)]}", flush=True)
        self.cum_p = np.cumsum(self.p)

    def batch(self, n, block, weighted=False):
        X = np.full((n, block), 2, np.int64); Y = np.full((n, block), -100, np.int64)
        u = np.random.rand(n)
        songs = np.clip(np.searchsorted(self.cum_p, u, side="right"), 0, len(self.p) - 1)
        for r in range(n):
            st, pl, sl = (int(v) for v in self.idx[songs[r]])
            body = block + 1 - pl
            o = 0 if (np.random.rand() < 0.25 or sl <= body) else np.random.randint(0, sl - body + 1)
            seq = np.concatenate([self.data[st:st + pl], self.data[st + pl + o: st + pl + min(o + body, sl)]]).astype(np.int64)
            L = len(seq) - 1
            X[r, :L] = seq[:-1]; Y[r, :L] = seq[1:]; Y[r, :pl - 1] = -100
        w = self.w_song[songs] if weighted else np.ones(n)
        return (torch.from_numpy(X).pin_memory().to(DEV, non_blocking=True),
                torch.from_numpy(Y).pin_memory().to(DEV, non_blocking=True),
                torch.tensor(w, dtype=torch.float32, device=DEV))


def loss_fn(model, x, y, w=None):
    logits, _ = model(x)
    if w is None:
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
    per = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="none")
    per = per.view(x.size(0), -1).mean(1)
    return (per * w).sum() / w.sum()


@torch.no_grad()
def evaluate(model, songs, n):
    model.eval(); tot = 0.0
    for _ in range(n):
        x, y, _ = songs.batch(args.micro, args.block)
        with torch.autocast("cuda", dtype=torch.float16):
            tot += loss_fn(model, x, y).item()
    model.train(); return tot / n


def keep_awake():
    if os.name == "nt":
        import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main():
    keep_awake(); torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = Config(vocab=V.VOCAB, block=args.block, n_layer=12, n_head=8, n_embd=512)
    model = GPT(cfg)
    if not args.resume:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"init from {args.init} (step {ck.get('step')}, best val {ck.get('best')})", flush=True)
    model.to(DEV)
    total = args.steps
    tps = args.micro * args.accum * cfg.block
    print(f"device {torch.cuda.get_device_name(0)} | params {count_params(model)/1e6:.2f}M | {tps:,} tokens/step | "
          f"{total:,} steps = {total*tps/1e9:.3f}B tokens | lr {args.lr} | clean {args.clean} | alpha {args.alpha} walpha {args.walpha}",
          flush=True)
    decay = [p for p in model.parameters() if p.dim() >= 2]; nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=True)
    scaler = torch.amp.GradScaler("cuda")
    step, best = 0, float("inf")
    if args.resume and os.path.exists(os.path.join(CK, "latest.pt")):
        ck = torch.load(os.path.join(CK, "latest.pt"), map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        step, best = ck["step"], ck["best"]
        print(f"resumed at step {step}/{total}", flush=True)
    tr = MixSongs("train"); va = MixSongs("val")
    start_step = step; t0 = time.time()

    def save(name):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step,
                    "best": best, "total": total, "cfg": cfg.__dict__, "mix": {"alpha": args.alpha, "walpha": args.walpha,
                    "clean": args.clean}}, os.path.join(CK, name))

    while step < total:
        if step < args.warmup:
            lr = args.lr * (step + 1) / args.warmup
        else:
            pr = min((step - args.warmup) / max(total - args.warmup, 1), 1.0)
            lr = args.floor + 0.5 * (args.lr - args.floor) * (1 + math.cos(math.pi * pr))
        for g in opt.param_groups: g["lr"] = lr
        acc = 0.0
        for _ in range(args.accum):
            x, y, w = tr.batch(args.micro, args.block, weighted=True)
            with torch.autocast("cuda", dtype=torch.float16):
                l = loss_fn(model, x, y, w)
            scaler.scale(l / args.accum).backward(); acc += l.item() / args.accum
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0 or step == 1:
            el = time.time() - t0; sps = (step - start_step) / max(el, 1e-9)
            print(f"step {step}/{total}  loss {acc:.4f}  lr {lr:.2e}  {sps:.2f} steps/s  "
                  f"ETA {(total-step)/max(sps,1e-9)/60:.0f} min  GPU {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
        if step % args.eval_every == 0 or step == total:
            val = evaluate(model, va, args.eval_batches)
            if val < best: best = val; save("best.pt")
            print(f"EVAL step {step}: val loss {val:.4f} | best {best:.4f} | ppl {math.exp(min(val, 20)):.1f}", flush=True)
            save("latest.pt")
        elif step % args.save_every == 0:
            save("latest.pt")
        if os.path.exists(FLAG):
            save("latest.pt")
            open(os.path.join(CK, "paused_at.txt"), "w").write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} step {step}\n")
            print(f"pause flag seen, saved and exiting at step {step}/{total}", flush=True); return
    save("latest.pt")
    open(os.path.join(CK, "done.txt"), "w").write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} step {step} best {best}\n")
    print(f"FINISHED step {step}/{total}, best val {best:.4f}, {sum(p.numel() for p in model.parameters())/1e6:.1f}M params", flush=True)


if __name__ == "__main__":
    main()
