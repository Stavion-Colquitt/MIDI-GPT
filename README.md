# MIDI GPT: LM 2, LM 3 and LM 4

> AI-assisted with Claude; creative and technical decisions are Stavion's.

Three decoder-only GPTs trained from scratch (LM 3 is fine-tuned from LM 2) on symbolic MIDI for my "instrumental
maker" project. Every track of a song goes into one token stream (MidiTok REMI + BPE, instrument tokens say who
plays), so the models learn whole arrangements: drums, bass, guitars, keys, strings. **LM 2** writes MIDI from
nothing, **LM 3** and **LM 4** write it to a short request (tempo, time signature, key, instrument families, note
density) read from a prefix of 64 control tokens.

Weights live on Hugging Face, not in this repo:

| model | Hugging Face | weights licence |
|---|---|---|
| LM 2 | [Stavion-Colquitt/MIDI-GPT-LM2](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM2) | MIT |
| LM 3 | [Stavion-Colquitt/MIDI-GPT-LM3](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM3) | MIT |
| LM 4 | [Stavion-Colquitt/MIDI-GPT-LM4](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM4) | CC BY-NC 4.0 |

Licences: **code is MIT** (see `LICENSE`). **LM 4 weights are CC BY-NC 4.0** because its training data includes
GigaMIDI, which is non-commercial; LM 2 and LM 3 weights are MIT. The Lakh MIDI Dataset credit applies to all three.

## Comparison

Full detail, per-column source files and caveats: [`COMPARISON_LM2_LM3_LM4.md`](COMPARISON_LM2_LM3_LM4.md).
LM 3 and LM 4 were scored with the same protocol (60 seeded requests, 1,536 tokens, temperature 0.9, top_k 50,
block 2,048). LM 2 has no control tokens, so it has no control metrics.

| | LM 2 | LM 3 | LM 4 |
|---|---|---|---|
| Parameters | 17.7M | 18.2M | 43.1M |
| Layers / heads / d_model | 8 / 6 / 384 | 8 / 6 / 384 | 12 / 8 / 512 |
| Vocabulary | 8,192 | 8,256 (8,192 + 64 control) | 8,256 (8,192 + 64 control) |
| Context | 1,024 | 2,048 | 2,048 |
| Start | from scratch | fine-tuned from LM 2 | from scratch |
| Training songs | Lakh (count not recorded) | 170,570 (Lakh dedupe v1) | 402,807 (Lakh dedupe v2 + GigaMIDI) |
| Training tokens | 1.24B | 1.24B | 2.99B |
| Val loss, published protocol | n/a | 1.1129 (ppl 3.04) | 1.0987 (ppl 3.00) |
| Val loss, own held-out pass | 1.3055 (ppl 3.69) | n/a | n/a |
| Val loss, same 1,024-token windows, no prefix | 1.2730 | 2.0726 | 1.4388 |
| Decoded | n/a | 98.3% | 98.3% |
| Tempo within 10% | n/a | 55.9% | 52.5% |
| Exact key | n/a | 37.3% | 64.4% |
| Key allowing relative major/minor | n/a | 40.7% | 71.2% |
| All requested instruments present | n/a | 42.4% | 50.8% |
| Instrument recall / precision | n/a | 74.2% / 93.7% | 78.8% / 98.0% |
| Density bin exact / within 1 | n/a | 42.4% / 86.4% | 39.0% / 89.8% |
| Mean beats generated | n/a | 136.1 | 184.3 |
| Mean tracks | n/a | 3.0 | 3.1 |

Short version: LM 4 is much better at key (64.4% against 37.3% exact) and instruments, slightly worse at tempo
(52.5% against 55.9% within 10%) and at exact density, and writes longer pieces at the same token budget.

## Repo layout

```
LM2/   code, model card, results for LM 2 (from scratch, 1,024 context, unconditional)
LM3/   code, model card, results for LM 3 (fine-tuned from LM 2, control prefix)
LM4/   code, model card, results for LM 4 (43.1M, Lakh + GigaMIDI)
eval/  protocol check and three-way validation loss scripts + their JSON output
docs/  the original combined LM 2 + LM 3 README, kept as history
```

Paths inside each folder keep their original names (`train*.py`, `eval_lm*.py`, `generate*.py`, `model.py`,
`tokenizer.json`, `results/`). Files that used to sit at the repo root are now one level down, for example
`MODEL_CARD.md` became `LM2/MODEL_CARD.md`, `MODEL_CARD_LM3.md` became `LM3/MODEL_CARD_LM3.md`, and `results/`
became `LM2/results/`. LM 4 was imported from the earlier `MIDI-GPT-LM4` repo, which stays as it is; its commit
history came along.

## Running them

Each model folder has its own `model.py` and `tokenizer.json`, so a folder can be used on its own:

```
py -3.12 -m pip install torch numpy miditok symusic safetensors huggingface_hub
cd LM4
py -3.12 generate.py            # writes a MIDI from a request
py -3.12 eval_lm4.py            # the 60-request control eval
```

LM 3 and LM 4 checkpoints are ~18M and ~43M parameters (fp32 on Hugging Face).
