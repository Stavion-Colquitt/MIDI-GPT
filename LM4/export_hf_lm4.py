"""Package checkpoints_lm4/best.pt (LM 4) for Hugging Face, the same way export_hf_lm3.py did LM 3.

Builds hf_export_lm4/ with:
  model.safetensors  fp32 weights (head.weight dropped, it is tied to tok.weight)
  config.json        vocab 8256, block 2048, 12 layers / 8 heads / d_model 512
  tokenizer.json, model.py, lm3_vocab.py, generate.py (generate_lm3.py), check_midi.py   unchanged from LM 3
  README.md          model card (MODEL_CARD_LM4.md)
  examples/          3 clearest + 3 more eval songs with every requested instrument present (from lm4_eval/results.json)
  examples/failures/ the 2 lowest-scoring decoded eval songs, kept in on purpose
    py -3.12 export_hf_lm4.py
"""
import os, json, shutil, torch
from safetensors.torch import save_file

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "hf_export_lm4"); EX = os.path.join(H, "lm4_eval")

ck = torch.load(os.path.join(H, "checkpoints_lm4", "best.pt"), map_location="cpu", weights_only=False)
sd = {k: v.contiguous() for k, v in ck["model"].items() if k != "head.weight"}   # head is tied to tok.weight
assert sd["tok.weight"].shape == (8256, 512) and sd["pos.weight"].shape == (2048, 512), "train_lm4.py's config"

res = json.load(open(os.path.join(EX, "results.json"), encoding="utf-8"))["results"]
dec = [r for r in res if r["scores"]["decoded"]]
full = sorted([r for r in dec if r["scores"].get("inst_all_present")], key=lambda r: -r["scores"]["score_val"])
good = [r["id"] for r in full[:6]]
bad = [r["id"] for r in sorted(dec, key=lambda r: r["scores"]["score_val"])[:2]]

if os.path.isdir(OUT):
    shutil.rmtree(OUT)
os.makedirs(os.path.join(OUT, "examples", "failures"))
save_file(sd, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})
cfg = {"vocab": 8256, "block": 2048, "n_layer": 12, "n_head": 8, "n_embd": 512, "dropout": 0.0,
       "architecture": "decoder-only GPT, tied embeddings, control-prefix conditioned (LM 4)",
       "eot": 2, "ctrl_end": 8254, "base_vocab": 8192, "step": int(ck["step"]),
       "val_loss_at_save": round(float(ck["val_loss"]), 4), "init": "from scratch (no LM 2 init)",
       "tokenizer": "MidiTok REMI + BPE (tokenizer.json)"}
json.dump(cfg, open(os.path.join(OUT, "config.json"), "w"), indent=2)

for f in ("tokenizer.json", "model.py", "lm3_vocab.py"):
    shutil.copy(os.path.join(H, f), os.path.join(OUT, f))
shutil.copy(os.path.join(H, "hf_export", "check_midi.py"), os.path.join(OUT, "check_midi.py"))
gen = open(os.path.join(H, "generate_lm3.py"), encoding="utf-8").read().replace("MIDI GPT (LM 3)", "MIDI GPT (LM 4)")
open(os.path.join(OUT, "generate.py"), "w", encoding="utf-8").write(gen)
shutil.copy(os.path.join(H, "MODEL_CARD_LM4.md"), os.path.join(OUT, "README.md"))
for name in good: shutil.copy(os.path.join(EX, name + ".mid"), os.path.join(OUT, "examples", name + ".mid"))
for name in bad: shutil.copy(os.path.join(EX, name + ".mid"), os.path.join(OUT, "examples", "failures", name + ".mid"))

n = sum(v.numel() for v in sd.values())
print(f"exported LM 4 step {ck['step']} (val loss at save {ck['val_loss']:.3f}), {n / 1e6:.1f}M params stored -> {OUT}")
print("examples:", good, "| failures:", bad)
for f in sorted(os.listdir(OUT)):
    p = os.path.join(OUT, f)
    print(f"  {f:<20} {'<dir>' if os.path.isdir(p) else f'{os.path.getsize(p) / 1e6:8.2f} MB'}")
