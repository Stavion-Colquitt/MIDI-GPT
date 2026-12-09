"""Package checkpoints_lm4_tempo/latest.pt (LM 4B) for Hugging Face, adapted from export_hf_lm4.py.

Builds hf_export_lm4b/ with:
  model.safetensors  fp32 weights (head.weight dropped, it is tied to tok.weight)
  config.json        LM 4's config with step 2000, the fine-tune's own readings, init text
  tokenizer.json     copy of LM 4's (sha256 checked against hf_export_lm4/tokenizer.json)
  model.py, lm3_vocab.py, check_midi.py   copies from hf_export_lm4 (unchanged)
  midi_postprocess.py                     copy of the project's
  examples/          6 highest-scoring with every instrument present + 2 lowest-scoring, from
                     lm4_tempo_eval_latest/results.json, TEMPO-LOCKED files copied from
                     lm4_tempo_eval_latest_post/lock/req_NN.mid
  (generate.py and README.md are written separately)

Refuses to run if hf_export_lm4b/ already exists. Writes nothing outside hf_export_lm4b/.
    py -3.12 export_hf_lm4b.py
"""
import os, json, shutil, hashlib, torch
from safetensors.torch import save_file

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "hf_export_lm4b")
LM4 = os.path.join(H, "hf_export_lm4")
EX = os.path.join(H, "lm4_tempo_eval_latest")
EX_POST = os.path.join(H, "lm4_tempo_eval_latest_post", "lock")

if os.path.isdir(OUT):
    raise SystemExit(f"refusing to run: {OUT} already exists")

ck = torch.load(os.path.join(H, "checkpoints_lm4_tempo", "latest.pt"), map_location="cpu", weights_only=False)
print("checkpoint keys:", sorted(ck.keys()))
sd = {k: v.contiguous().float() for k, v in ck["model"].items() if k != "head.weight"}   # head is tied to tok.weight
assert sd["tok.weight"].shape == (8256, 512) and sd["pos.weight"].shape == (2048, 512), "train_lm4.py's config"
print("ck step:", ck.get("step"), "| best:", ck.get("best"))

res = json.load(open(os.path.join(EX, "results.json"), encoding="utf-8"))["results"]
dec = [r for r in res if r["scores"]["decoded"]]
full = sorted([r for r in dec if r["scores"].get("inst_all_present")], key=lambda r: -r["scores"]["score_val"])
good = [r["id"] for r in full[:6]]
bad = [r["id"] for r in sorted(dec, key=lambda r: r["scores"]["score_val"])[:2]]
score_of = {r["id"]: r["scores"]["score_val"] for r in res}

os.makedirs(os.path.join(OUT, "examples", "failures"))
save_file(sd, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})

cfg = json.load(open(os.path.join(LM4, "config.json"), encoding="utf-8"))
cfg["step"] = 2000
cfg["init"] = "LM 4 final checkpoint (step 136738), tempo-stratified fine-tune"
cfg["val_loss_at_save"] = 1.1724
cfg["val_loss_best_during_finetune"] = 0.9367
json.dump(cfg, open(os.path.join(OUT, "config.json"), "w"), indent=2)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

shutil.copy(os.path.join(LM4, "tokenizer.json"), os.path.join(OUT, "tokenizer.json"))
h_out, h_lm4, h_src = sha(os.path.join(OUT, "tokenizer.json")), sha(os.path.join(LM4, "tokenizer.json")), sha(os.path.join(H, "tokenizer.json"))
assert h_out == h_lm4, "tokenizer.json is not byte-identical to LM 4's"
print(f"tokenizer.json sha256 {h_out} == LM 4's; == project's: {h_out == h_src}")

for f in ("model.py", "lm3_vocab.py", "check_midi.py"):
    shutil.copy(os.path.join(LM4, f), os.path.join(OUT, f))
shutil.copy(os.path.join(H, "midi_postprocess.py"), os.path.join(OUT, "midi_postprocess.py"))

for name in good:
    shutil.copy(os.path.join(EX_POST, name + ".mid"), os.path.join(OUT, "examples", name + ".mid"))
for name in bad:
    shutil.copy(os.path.join(EX_POST, name + ".mid"), os.path.join(OUT, "examples", "failures", name + ".mid"))

n = sum(v.numel() for v in sd.values())
print(f"exported LM 4B step {cfg['step']}, {n / 1e6:.1f}M params stored -> {OUT}")
print("examples:", [(g, round(score_of[g], 4)) for g in good])
print("failures:", [(b, round(score_of[b], 4)) for b in bad])
for f in sorted(os.listdir(OUT)):
    p = os.path.join(OUT, f)
    print(f"  {f:<20} {'<dir>' if os.path.isdir(p) else f'{os.path.getsize(p) / 1e6:8.2f} MB'}")
