"""Package an LM 5 base checkpoint (variant A or B) for Hugging Face: hf_export_lm5_<V>/.

  model.safetensors  fp32 weights (head.weight dropped, tied to tok.weight)
  config.json        architecture + training facts for this checkpoint
  tokenizer.json     the project's (same bytes as LM 4's)
  model.py, lm3_vocab.py, lm5_vocab.py, lm5_tok.py, lm5_roles.py   code the generator needs
  generate.py        from hf_generate_lm5.py
  (README.md and examples/ are added by make_card_lm5.py after the evaluation)

Refuses to run if the folder exists.   py -3.12 export_hf_lm5.py A     /     py -3.12 export_hf_lm5.py B
"""
import os, sys, json, shutil, hashlib, torch
from safetensors.torch import save_file

H = os.path.dirname(os.path.abspath(__file__))
V = sys.argv[1].upper()
assert V in ("A", "B")
OUT = os.path.join(H, f"hf_export_lm5_{V}")
if os.path.isdir(OUT):
    raise SystemExit(f"refusing to run: {OUT} exists")
ck = torch.load(os.path.join(H, f"checkpoints_lm5_{V}_base", "best.pt"), map_location="cpu", weights_only=False)
assert ck["variant"] == V and ck["cfg"]["vocab"] == 8302
sd = {k: v.contiguous().float() for k, v in ck["model"].items() if k != "head.weight"}
assert sd["tok.weight"].shape == (8302, 512) and sd["pos.weight"].shape == (2048, 512)
os.makedirs(OUT)
save_file(sd, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})
meta = json.load(open(os.path.join(H, "lm5_data", "full", V, "meta.json"), encoding="utf-8"))
cfg = {"vocab": 8302, "block": 2048, "n_layer": 12, "n_head": 8, "n_embd": 512, "dropout": 0.0, "variant": V,
       "architecture": "decoder-only GPT, tied embeddings, learned positions, control-prefix + 4-bar-block conditioned (LM 5)",
       "block_bars": 4, "eot": 2, "base_vocab": 8192, "ctrl_end": 8301, "step": int(ck["step"]),
       "best_val_loss": round(float(ck["best"]), 4), "tokenizer": "MidiTok REMI + BPE (tokenizer.json), tempo/program tokens off",
       "parameters_m": round(sum(v.numel() for v in sd.values()) / 1e6, 2)}
json.dump(cfg, open(os.path.join(OUT, "config.json"), "w"), indent=2)
shutil.copy(os.path.join(H, "tokenizer.json"), os.path.join(OUT, "tokenizer.json"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
assert sha(os.path.join(OUT, "tokenizer.json")) == sha(os.path.join(H, "hf_export_lm4", "tokenizer.json")), "tokenizer differs from LM 4's"
for f in ("model.py", "lm3_vocab.py", "lm5_vocab.py", "lm5_tok.py", "lm5_roles.py"):
    shutil.copy(os.path.join(H, f), os.path.join(OUT, f))
shutil.copy(os.path.join(H, "hf_generate_lm5.py"), os.path.join(OUT, "generate.py"))
print(f"LM 5 {V}: step {cfg['step']} best val {cfg['best_val_loss']} params {cfg['parameters_m']}M -> {OUT}")
for f in sorted(os.listdir(OUT)):
    print(f"  {f:<20} {os.path.getsize(os.path.join(OUT, f)) / 1e6:8.2f} MB")
print("data meta keys:", list(meta.keys())[:20])
