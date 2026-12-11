"""LM 5 trainer: GPT (model.py structure, vocab 8302, context 2048) on the block-aligned LM 5 token data.

NEW file. GPU job: nothing else in the repo is touched. Data comes from lm5_data/pilot/<variant>/ built by
lm5_prep.py (train.bin / val.bin uint16 + <split>_idx.npy rows (start, len, n_parts, n_blocks), EOT at the end).

Window rule: every window starts with the song's control prefix, then a body slice that begins at a BLOCK_START
boundary picked at random inside the song and is truncated to fit 2,048 tokens. Loss is masked on the prefix
(predicting control tokens is not the task) and on the padding; the first body prediction (BLOCK_START) is kept.
Padding is EOT (base id 2).

    py -3.12 train_lm5.py --variant B --size small                 # 6,000 steps, batch 16 x 2048
    py -3.12 train_lm5.py --variant B --size small --dry-run       # CPU data-loader check, 2 batches, no model
    py -3.12 train_lm5.py --variant B --size small --smoke         # 20 steps on a throw-away ckdir
    py -3.12 train_lm5.py --variant B --size small --resume        # after a pause

Sizes: small = 8 layers / 6 heads / d 384 (LM 3 size, ~18M), base = 12 layers / 8 heads / d 512 (LM 4 size).
Optimiser: AdamW lr 6e-4 (small) or 3e-4 (base) cosine to 6e-5, warmup 200, grad clip 1.0, bf16 autocast.
Checkpoints go to checkpoints_lm5_<variant>_<size>/ (latest.pt, best.pt). Pause convention as
train_lm4_count.py: create pause_lm5.flag in the repo root, the loop saves latest.pt and exits at the next step
(<CK>/paused_at.txt records the step); --resume continues from latest.pt.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from model import GPT, Config, count_params
import lm5_vocab as V

FLAG = os.path.join(H, "pause_lm5.flag")
PAD = V.EOT
SIZES = {"small": dict(n_layer=8, n_head=6, n_embd=384, lr=6e-4),
         "base": dict(n_layer=12, n_head=8, n_embd=512, lr=3e-4)}


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


class SongWindows:
    """Seeded song sampler -> batches of (x, y) windows that all begin with the song's control prefix."""

    def __init__(self, root, split, block, seed, log=print):
        self.root = root
        self.split = split
        self.block = int(block)
        self.log = log
        self.data = np.memmap(os.path.join(root, f"{split}.bin"), dtype=np.uint16, mode="r")
        self.idx = np.load(os.path.join(root, f"{split}_idx.npy"))
        self.n = len(self.idx)
        self.rng = np.random.RandomState(seed)
        self.pl = np.zeros(self.n, dtype=np.int64)
        self.starts = []
        t0 = time.time()
        for i in range(self.n):
            st, ln = int(self.idx[i][0]), int(self.idx[i][1])
            seg = np.asarray(self.data[st:st + ln])
            ce = np.where(seg == V.CTRL_END)[0]
            pl = int(ce[0]) + 1 if len(ce) else 0
            if pl <= 0 or pl >= ln:
                pl = min(ln, 8)
            self.pl[i] = pl
            bs = np.where(seg[pl:] == V.BLOCK_START)[0].astype(np.int64)
            self.starts.append(bs[bs < (ln - pl - 1)])
        self.scan_s = time.time() - t0
        self.stats = {"windows": 0, "truncated": 0, "no_body": 0, "with_complete_block": 0,
                      "sup_tokens": 0, "len_sum": 0, "prefix_sum": 0}

    def stats_line(self):
        s, n = self.stats, max(self.stats["windows"], 1)
        return (f"{self.split}: {self.n:,} songs scanned in {self.scan_s:.1f}s | windows {n:,} | "
                f"mean window len {s['len_sum'] / n:.0f} | mean prefix {s['prefix_sum'] / n:.0f} | "
                f"truncated (song ended early) {100 * s['truncated'] / n:.1f}% | no body {100 * s['no_body'] / n:.1f}% | "
                f"with >=1 complete block {100 * s['with_complete_block'] / n:.1f}% | "
                f"supervised tokens/window {s['sup_tokens'] / n:.0f}")

    def batch(self, n, reset_stats=False):
        if reset_stats:
            for k in self.stats:
                self.stats[k] = 0
        B = self.block
        X = np.full((n, B), PAD, dtype=np.int64)
        Y = np.full((n, B), -100, dtype=np.int64)
        for j in range(n):
            i = int(self.rng.randint(self.n))
            st, ln = int(self.idx[i][0]), int(self.idx[i][1])
            pl = int(self.pl[i])
            room = B - pl
            body_len = ln - pl
            bs = self.starts[i]
            if len(bs) and room > 1:
                o = int(bs[self.rng.randint(len(bs))])
                body = np.asarray(self.data[st + pl + o: st + ln])[:room]
            else:
                o, body = 0, np.zeros(0, dtype=np.uint16)
            pre = np.asarray(self.data[st: st + pl])
            seq = np.concatenate([pre, body]).astype(np.int64)
            L = len(seq)
            X[j, :L] = seq
            Y[j, max(pl, 1) - 1:L - 1] = seq[pl:]
            s = self.stats
            s["windows"] += 1
            s["len_sum"] += L
            s["prefix_sum"] += pl
            s["sup_tokens"] += max(L - pl, 0)
            if o > 0 and L - pl < room:
                s["truncated"] += 1
            if len(body) == 0:
                s["no_body"] += 1
            ids = seq[pl:L]
            if (ids == V.BLOCK_START).any() and (ids == V.BLOCK_END).any():
                s["with_complete_block"] += 1
        return torch.from_numpy(X), torch.from_numpy(Y)


def evaluate(model, samp, batches, micro, block):
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for _ in range(batches):
            x, y = samp.batch(micro)
            x, y = x.to("cuda:0"), y.to("cuda:0")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            tot += float(loss)
            cnt += 1
    model.train()
    return tot / max(cnt, 1)


def dry_run(args, root, log):
    log(f"DRY RUN (no model, no CUDA) on {root}")
    for split, seed in (("train", args.seed), ("val", args.seed + 1)):
        samp = SongWindows(root, split, args.block, seed, log=log)
        for b in range(2):
            t0 = time.time()
            x, y = samp.batch(args.micro)
            log(f"  {split} batch {b}: X {tuple(x.shape)} Y {tuple(y.shape)} "
                f"supervised {int((y != -100).sum()) / x.numel() * 100:.1f}% of positions "
                f"built in {time.time() - t0:.2f}s")
        log("  " + samp.stats_line())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["A", "B"], default="B")
    ap.add_argument("--size", choices=list(SIZES), default="small")
    ap.add_argument("--data", default=os.path.join(H, "lm5_data", "pilot"))
    ap.add_argument("--block", type=int, default=2048)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--floor", type=float, default=6e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--ckdir", default=None)
    ap.add_argument("--log", default=None, help="log path (default logs/lm5_train_<variant>_<size>.log)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sz = SIZES[args.size]
    if args.lr is None:
        args.lr = sz["lr"]
    root = os.path.join(args.data, args.variant)
    os.makedirs(os.path.join(H, "logs"), exist_ok=True)
    log = print if args.dry_run else Tee(args.log or os.path.join(
        H, "logs", f"lm5_train_{args.variant}_{args.size}" + ("_smoke" if args.smoke else "") + ".log"))

    if args.dry_run:
        dry_run(args, root, log)
        return

    if args.smoke:
        args.steps, args.eval_every, args.save_every = 20, 10, 10
    CK = args.ckdir or os.path.join(H, f"checkpoints_lm5_{args.variant}_{args.size}")
    if args.smoke and args.ckdir is None:
        CK = os.path.join(H, f"checkpoints_lm5_{args.variant}_{args.size}_smoke_{time.strftime('%Y%m%d_%H%M')}")
    os.makedirs(CK, exist_ok=True)
    meta = json.load(open(os.path.join(root, "meta.json")))
    assert int(meta["vocab"]) == V.VOCAB == 8302, meta["vocab"]
    torch.manual_seed(args.seed)
    cfg = Config(vocab=V.VOCAB, block=args.block, n_layer=sz["n_layer"], n_head=sz["n_head"], n_embd=sz["n_embd"])
    model = GPT(cfg).to("cuda:0")
    tr = SongWindows(root, "train", args.block, args.seed)
    va = SongWindows(root, "val", args.block, 12345)
    log(f"train: {tr.n:,} songs indexed in {tr.scan_s:.1f}s | val: {va.n:,} songs in {va.scan_s:.1f}s "
        f"(window stats are logged after the batches)")
    log(f"LM 5 train | variant {args.variant} | size {args.size} | {root} | data meta: "
        f"{meta['songs']} songs, {meta['tokens']['total']:,} tokens, block_bars {meta['block_bars']}")
    log(f"device {torch.cuda.get_device_name(0)} | params {count_params(model) / 1e6:.2f}M | "
        f"{args.micro * args.block:,} tokens/step | {args.steps:,} steps = "
        f"{args.steps * args.micro * args.block / 1e9:.3f}B tokens | lr {args.lr:g} -> {args.floor:g}")
    if args.smoke:
        x, y = tr.batch(args.micro)
        row = x[0].tolist()
        yrow = y[0].tolist()
        ce = [i for i, t in enumerate(row) if t == V.CTRL_END]
        pl = (ce[0] + 1) if ce else 0
        first = row[:pl] if pl else row[:16]
        masked = sum(1 for t in yrow[:max(pl - 1, 0)] if t == -100)
        log("first window prefix: " + " ".join(V.name_of(i) for i in first))
        log("first window body starts: " + " ".join(V.name_of(i) for i in row[pl:pl + 12]))
        log(f"prefix len {pl} | prefix positions masked (-100): {masked}/{max(pl - 1, 0)} | "
            f"first supervised target {V.name_of(yrow[pl - 1]) if pl else 'n/a'} "
            f"(input at that position {V.name_of(row[pl - 1]) if pl else 'n/a'})")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=True)
    step, best = 0, float("inf")
    latest = os.path.join(CK, "latest.pt")
    if args.resume and os.path.exists(latest):
        ck = torch.load(latest, map_location="cuda:0", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        log(f"resumed at step {step}/{args.steps}")

    def save(name):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best,
                    "cfg": cfg.__dict__, "variant": args.variant, "size": args.size,
                    "block_bars": meta["block_bars"]}, os.path.join(CK, name))

    t0 = time.time()
    start_step = step
    while step < args.steps:
        if step < args.warmup:
            lr = args.lr * (step + 1) / args.warmup
        else:
            pr = min((step - args.warmup) / max(args.steps - args.warmup, 1), 1.0)
            lr = args.floor + 0.5 * (args.lr - args.floor) * (1 + math.cos(math.pi * pr))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = tr.batch(args.micro)
        x, y = x.to("cuda:0"), y.to("cuda:0")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        l = float(loss.detach())
        if not math.isfinite(l):
            log(f"step {step}/{args.steps} NON-FINITE loss {l}, aborting")
            return
        if step % 10 == 0 or step == 1:
            el = time.time() - t0
            sps = (step - start_step) / max(el, 1e-9)
            log(f"step {step}/{args.steps}  loss {l:.4f}  lr {lr:.2e}  {sps:.2f} steps/s  "
                f"ETA {(args.steps - step) / max(sps, 1e-9) / 60:.0f} min  "
                f"GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        if step % args.eval_every == 0 or step == args.steps:
            val = evaluate(model, va, args.eval_batches, args.micro, args.block)
            if val < best:
                best = val
                save("best.pt")
            log(f"EVAL step {step}: val loss {val:.4f} | best {best:.4f} | ppl {math.exp(min(val, 20)):.1f}")
            save("latest.pt")
        elif step % args.save_every == 0:
            save("latest.pt")
        if os.path.exists(FLAG):
            save("latest.pt")
            open(os.path.join(CK, "paused_at.txt"), "w").write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} "
                                                               f"step {step}\n")
            log(f"pause flag seen, saved and exiting at step {step}/{args.steps}")
            return
    save("latest.pt")
    open(os.path.join(CK, "done.txt"), "w").write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} step {step} "
                                                  f"best {best}\n")
    log(f"FINISHED step {step}/{args.steps}, best val {best:.4f}, "
        f"{count_params(model) / 1e6:.1f}M params")
    log(tr.stats_line())
    log(va.stats_line())


if __name__ == "__main__":
    main()
