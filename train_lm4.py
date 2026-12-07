"""LM 4: bigger LM 3 (12 layers, 8 heads, d_model 512, ~42M params) on Lakh dedupe_v2 + GigaMIDI.

Copy of train_lm3.py with:
  * model config 12L / 8H / 512d (same vocab 8256, same block 2048, same control prefix conditioning)
  * trained from scratch (no LM 2 init)
  * total steps fixed at --epochs (default 3) epochs of the LM4 token count, cosine 3e-4 -> 3e-5, warmup 300
  * best.pt on val improvement, latest.pt every eval (500) and every 1000 steps, full resume support
  * everything else identical to LM 3: same Songs sampler, same loss (no loss on the control prefix),
    same fp16 autocast + GradScaler, same AdamW(0.1 wd, betas .9/.95), same eval samples.
    py -3.12 train_lm4.py --epochs 3
    py -3.12 train_lm4.py --resume
Pause: create pause_lm4.flag -> saves at the end of the step and exits.
"""
import os, sys, time, math, json, argparse, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from model import GPT, Config, count_params
import lm3_vocab as V

CK = os.path.join(H, "checkpoints_lm4"); os.makedirs(CK, exist_ok=True)
PAUSE = os.path.join(H, "pause_lm4.flag"); SD = os.path.join(H, "samples_lm4"); os.makedirs(SD, exist_ok=True)
DEV = torch.device("cuda")
ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=float, default=3.0)
ap.add_argument("--steps", type=int, default=None)
ap.add_argument("--micro", type=int, default=8); ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--block", type=int, default=2048)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--floor", type=float, default=3e-5)
ap.add_argument("--warmup", type=int, default=300); ap.add_argument("--eval_every", type=int, default=500)
ap.add_argument("--save_every", type=int, default=1000)
ap.add_argument("--resume", action="store_true"); ap.add_argument("--seed", type=int, default=4)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--data", default=os.environ.get("LM4_TOKENS", r"D:\Datasets\lakh\tokens_lm4"))
ap.add_argument("--ckdir", default=None)
args = ap.parse_args()
if args.ckdir:
    CK = args.ckdir; os.makedirs(CK, exist_ok=True)

REQUESTS = [dict(tempo_bpm=120, key="A minor", instruments=("DRUMS", "Bass", "Guitar", "Piano"), density_bin=3),
            dict(tempo_bpm=90, key="Eb major", instruments=("DRUMS", "Bass", "SynthPad", "SynthLead"), density_bin=2),
            dict(tempo_bpm=160, key="E minor", instruments=("DRUMS", "Bass", "Guitar"), density_bin=4)]


class Songs:
    def __init__(self, split):
        self.data = np.memmap(os.path.join(args.data, f"{split}.bin"), dtype=np.uint16, mode="r")
        self.idx = np.load(os.path.join(args.data, f"{split}_idx.npy"))
        self.cum = np.cumsum(self.idx[:, 2])

    def batch(self, n, block):
        X = np.full((n, block), 2, np.int64); Y = np.full((n, block), -100, np.int64)
        for r in range(n):
            s = int(np.searchsorted(self.cum, np.random.randint(0, int(self.cum[-1]), dtype=np.int64), side="right"))
            st, pl, sl = (int(v) for v in self.idx[s])
            body = block + 1 - pl
            o = 0 if (np.random.rand() < 0.25 or sl <= body) else np.random.randint(0, sl - body + 1)
            seq = np.concatenate([self.data[st:st + pl], self.data[st + pl + o: st + pl + min(o + body, sl)]]).astype(np.int64)
            L = len(seq) - 1
            X[r, :L] = seq[:-1]; Y[r, :L] = seq[1:]; Y[r, :pl - 1] = -100
        return (torch.from_numpy(X).pin_memory().to(DEV, non_blocking=True),
                torch.from_numpy(Y).pin_memory().to(DEV, non_blocking=True))


def lm4_loss(model, x, y):
    logits, _ = model(x)
    return F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)


@torch.no_grad()
def evaluate(model, songs, n):
    model.eval(); tot = 0.0
    for _ in range(n):
        x, y = songs.batch(args.micro, args.block)
        with torch.autocast("cuda", dtype=torch.float16): tot += lm4_loss(model, x, y).item()
    model.train(); return tot / n


@torch.no_grad()
def samples(model, tok, step, n_tokens):
    from symusic import Score
    model.eval(); out = []
    for k, rq in enumerate(REQUESTS):
        pre = V.request(**rq); idx = torch.tensor([pre], device=DEV); body = []
        torch.manual_seed(1000 + k)
        for i in range(n_tokens):
            with torch.autocast("cuda", dtype=torch.float16): logits, _ = model(idx[:, -args.block:])
            lg = logits[:, -1].float() / 0.9
            lg[:, V.BASE:] = -float("inf")
            if i < 512: lg[:, 2] = -float("inf")
            v, _ = torch.topk(lg, 50); lg[lg < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(lg, -1), 1)
            if nxt.item() == 2: break
            body.append(nxt.item()); idx = torch.cat([idx, nxt], 1)
        name = f"step{step:06d}_{k}.mid"; path = os.path.join(SD, name)
        try:
            tok.decode(body).dump_midi(path); got = V.controls_from_score(Score(path)) or {}
            want = f"{rq['tempo_bpm']} BPM, {rq['key']}, {'+'.join(rq['instruments'])}"
            have = f"{got.get('tempo')} BPM, {got.get('key')}, {'+'.join(got.get('instruments', []))}"
            out.append(f"{name}: {len(body)} tokens | asked: {want} | got: {have}")
        except Exception as e:
            out.append(f"{name}: {len(body)} tokens, could not decode ({e})")
    model.train(); return out


def keep_awake():
    if os.name == "nt":
        import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main():
    import mlflow
    from miditok import REMI
    keep_awake(); torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    meta = json.load(open(os.path.join(args.data, "meta.json"))); assert meta["vocab"] == V.VOCAB
    tok = REMI(params=Path(os.path.join(H, "tokenizer.json")))
    cfg = Config(vocab=V.VOCAB, block=args.block, n_layer=12, n_head=8, n_embd=512)
    model = GPT(cfg)
    resumed = args.resume and os.path.exists(os.path.join(CK, "latest.pt"))
    model.to(DEV)
    tps = args.micro * args.accum * cfg.block
    total = args.steps or max(1, int(round(args.epochs * meta["train_tokens"] / tps)))
    print(f"device: {torch.cuda.get_device_name(0)} | params {count_params(model) / 1e6:.2f}M | {tps:,} tokens/step | "
          f"{args.epochs} epochs of {meta['train_tokens']/1e9:.3f}B = {total:,} steps = {total*tps/1e9:.2f}B tokens", flush=True)
    decay = [p for p in model.parameters() if p.dim() >= 2]; nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=True)
    scaler = torch.amp.GradScaler("cuda")
    step, best, run_id = 0, float("inf"), None
    if resumed:
        ck = torch.load(os.path.join(CK, "latest.pt"), map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        step, best, run_id = ck["step"], ck["best"], ck.get("run_id")
        if args.steps is None and ck.get("total"): total = ck["total"]
        print(f"resumed at step {step}/{total}", flush=True)
    tr, va = Songs("train"), Songs("val")
    mlflow.set_tracking_uri("sqlite:///" + os.path.join(H, "mlflow.db").replace("\\", "/")); mlflow.set_experiment("lm4-midi-controls")

    def save_latest(run):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step,
                    "best": best, "total": total, "run_id": run.info.run_id, "cfg": cfg.__dict__}, os.path.join(CK, "latest.pt"))

    t0 = time.time(); tpm = None
    with mlflow.start_run(run_id=run_id, run_name="smoke" if args.smoke else None) as run:
        if run_id is None:
            mlflow.log_params({**cfg.__dict__, "params_M": round(count_params(model) / 1e6, 2), "lr": args.lr, "floor": args.floor,
                               "tokens_per_step": tps, "total_steps": total, "epochs": args.epochs, "init": "scratch",
                               "train_tokens": meta["train_tokens"], "val_bin": "copied from tokens_lm3",
                               "per_source": json.dumps(meta.get("per_source", {})), "precision": "fp16+GradScaler"})
        while step < total:
            if step < args.warmup: lr = args.lr * (step + 1) / args.warmup
            else:
                pr = min((step - args.warmup) / max(total - args.warmup, 1), 1.0)
                lr = args.floor + 0.5 * (args.lr - args.floor) * (1 + math.cos(math.pi * pr))
            for g in opt.param_groups: g["lr"] = lr
            for _ in range(args.accum):
                x, y = tr.batch(args.micro, cfg.block)
                with torch.autocast("cuda", dtype=torch.float16): loss = lm4_loss(model, x, y)
                scaler.scale(loss / args.accum).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1
            if step == 20: tpm = time.time()
            if step == 120 and total and not args.smoke:
                torch.cuda.synchronize(); per = (time.time() - tpm) / 100
                left = (total - step) * per
                print(f"{per:.3f} s/step = {tps/per:,.0f} tokens/s -> ETA {left/3600:.1f} h for {total-step:,} steps", flush=True)
                mlflow.log_metrics({"sec_per_step": per, "tokens_per_s": tps / per}, step=step)
            if step % 25 == 0: print(f"step {step}/{total}  loss {loss.item():.3f}  lr {lr:.2e}", flush=True)
            if step % args.eval_every == 0 or step == total:
                vl = evaluate(model, va, 5 if args.smoke else 40)
                mlflow.log_metrics({"train_loss": loss.item(), "val_loss": vl, "val_ppl": math.exp(vl), "lr": lr}, step=step)
                s = samples(model, tok, step, 256 if args.smoke else 2048)
                with open(os.path.join(H, "samples_lm4.txt"), "a", encoding="utf-8") as f:
                    f.write(f"\n===== step {step} | val loss {vl:.3f} | ppl {math.exp(vl):.1f} =====\n" + "\n".join(s) + "\n")
                print(f"EVAL step {step}: val loss {vl:.3f} | ppl {math.exp(vl):.1f} | {(time.time() - t0) / 3600:.2f} h", flush=True)
                if vl < best:
                    best = vl; torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": step, "val_loss": vl},
                                          os.path.join(CK, "best.pt")); print("  saved best", flush=True)
                save_latest(run)
            elif step % args.save_every == 0:
                save_latest(run)
            if os.path.exists(PAUSE):
                save_latest(run); print(f"paused at step {step}/{total} (pause_lm4.flag)", flush=True); return
        mlflow.log_metric("best_val_loss", best)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
