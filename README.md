# MIDI GPT LM 4

Code, evaluation and results for **MIDI GPT LM 4**, a 43.1M-parameter controllable multi-instrument MIDI generator
(12 layers, 8 heads, d_model 512, context 2,048). You ask for tempo, key, instrument families and density, and it
writes the arrangement. Successor to [LM 3](https://github.com/Stavion-Colquitt/MIDI-GPT).

- Weights: [huggingface.co/Stavion-Colquitt/MIDI-GPT-LM4](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM4)
  (**CC BY-NC 4.0**, non-commercial, because it is trained on GigaMIDI).
- Full description, evaluation tables and limitations: [MODEL_CARD.md](MODEL_CARD.md).
- Code in this repository: MIT ([LICENSE](LICENSE)). Weights are not stored in git.

Headline result against LM 3 on the same 60 seeded requests: exact key 64.4% (LM 3: 37.3%), all requested
instruments present 50.8% (42.4%), tempo within 10% 52.5% (55.9%). Paired validation loss on the shared Lakh-only
validation set is 0.014 lower than LM 3's (1.0987 vs 1.1129).

## Layout

| file | what it does |
|---|---|
| `lm4_extract.py`, `lm4_dedupe.py`, `prep_lm4.py` | pull GigaMIDI files, drop near-duplicates of Lakh, tokenise with the LM 3 tokenizer and controls |
| `train_lm4.py`, `run_lm4.ps1`, `run_lm4_prep.ps1` | training and the launch scripts |
| `eval_lm4.py`, `val_compare.py` | the 60-request control evaluation and the paired validation-loss comparison |
| `export_hf_lm4.py`, `hf_push_lm4.py` | package the checkpoint and upload it to Hugging Face |
| `model.py`, `lm3_vocab.py`, `tokenizer.json`, `generate.py`, `check_midi.py` | model, control vocabulary, tokenizer, generator and checker (unchanged from LM 3 apart from model size) |
| `results/` | raw evaluation output and the validation comparison |
| `examples/` | six generated songs, plus `failures/` with the two lowest-scoring ones |

Paths in the scripts point at the author's machine (`D:\Datasets\...`); edit them before re-running.

## Quick start

```
pip install torch miditok symusic safetensors huggingface_hub
# download the weights folder from the Hugging Face repo, then from inside it:
python generate.py --bpm 120 --key "A minor" --instruments DRUMS,Bass,Guitar,Piano --density 3 --n 4 --tokens 1536
```

AI-assisted with Claude; creative and technical decisions are Stavion's.
