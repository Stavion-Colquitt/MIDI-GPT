# MIDI GPT LM 4B

Code, evaluation and results for **MIDI GPT LM 4B**: MIDI GPT LM 4 (the same 43.1M-parameter model, 12 layers,
8 heads, d_model 512, context 2,048, same tokenizer and control vocabulary) after a tempo-stratified fine-tune of
2,000 steps, plus a tempo-lock post-process that writes the requested tempo into the generated file. Key, instrument
and density control are unchanged.

- Weights: [huggingface.co/Stavion-Colquitt/MIDI-GPT-LM4B](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM4B)
  (**CC BY-NC 4.0**, non-commercial, because the training data includes GigaMIDI).
- Full description, evaluation tables and limitations: [MODEL_CARD.md](MODEL_CARD.md).
- Code in this repository: MIT ([LICENSE](LICENSE)). Weights are not stored in git.

Headline result against LM 4 on the same 60 seeded requests: tempo within 10% 52.5% -> 66.7% from the model alone
(100% with the tempo lock, which is true by construction), exact key 64.4% -> 61.7%, all requested instruments
present 50.8% -> 50.0%, paired validation loss +0.0011 worse (1.0987 -> 1.0998, 95% CI +0.0006 to +0.0016). Tempo
following is bought at a small cost in key, instruments and validation loss.

## How LM 4B differs from LM 4

LM 4B is the same 43.1M model, tokenizer and control prefix, so `generate.py` and the files are drop-in. Two
changes.

(a) Fine-tune: started from LM 4's final checkpoint (step 136,738; the published LM 4 weights are step 136,000) and
trained 2,000 more steps of 65,536 tokens (0.131B tokens) on single-tempo songs only (311,249 of 402,807), sampled
with weight 1/count^0.7 per tempo bin so the 115-129 BPM bin falls from 38.9% to 20.0% of draws, with per-sequence
loss weight 1/count^0.5; lr 5e-5 cosine to 5e-6, 100 warmup steps; about 70 minutes on an RTX 4060. Aim: reduce the
pull toward ~121 BPM.

(b) Tempo lock: after generation `midi_postprocess.py` replaces the file's tempo events with one event at the
requested BPM; notes are stored in beats so none move. Optional `--quantize N` snaps notes to a 1/N-beat grid.

### What improved, what did not

- Tempo within 10%: 52.5% -> 66.7% from the model alone (the one change clearly larger than noise on 60 requests),
  and 100% after the lock (a property of the pipeline, not model skill).
- Exact key: 64.4% -> 61.7%. Key allowing relative major/minor: 71.2% -> 63.3% (a cost).
- All requested instruments present: 50.8% -> 50.0% (unchanged; instruments are the main open problem).
- Instrument recall: 78.8% -> 81.8%.
- Density within 1: 89.8% -> 95.0%.
- Validation loss on the same 300 windows: 1.0987 -> 1.0998 (paired +0.0011, 95% CI +0.0006 to +0.0016, LM 4B
  lower on 121 of 300), so marginally worse.
- Files at exactly 121.3 BPM: 39% -> 30%.

Note n = 60 requests, so 4-6 request differences are noise.

## Results

Same 60 seeded requests, 1,536 tokens, temperature 0.9, top_k 50.

| metric | LM 4 | LM 4B model alone | LM 4B locked |
|---|---|---|---|
| decoded | 98.3% | 100% | 100% |
| tempo within 10% (chance 20.6%) | 52.5% | 66.7% | 100% by construction |
| exact key | 64.4% | 61.7% | 61.7% |
| key allowing relative | 71.2% | 63.3% | 63.3% |
| all requested instruments present | 50.8% | 50.0% | 50.0% |
| instrument recall | 78.8% | 81.8% | 81.8% |
| instrument precision | 98.0% | 98.8% | 98.8% |
| density bin exact | 39.0% | 41.7% | 41.7% |
| density within 1 | 89.8% | 95.0% | 95.0% |
| files at exactly 121.3 BPM | 39% (23 of 59) | 30% (18 of 60) | n/a |
| mean beats generated | 184.3 | 158.5 | 158.5 |
| mean tracks | 3.1 | 3.0 | 3.0 |
| validation loss (300 matched windows) | 1.0987 | 1.0998 | n/a |

Tempo within 10% by requested range (requests per range: 13, 3, 10, 4, 16, 14):

| requested BPM range | LM 4 | LM 4B model alone |
|---|---|---|
| 70-84 | 46.2% | 53.8% |
| 85-99 | 33.3% | 66.7% |
| 100-114 | 33.3% | 50.0% |
| 115-129 | 100% | 100% |
| 130-149 | 62.5% | 87.5% |
| 150-174 | 50.0% | 57.1% |

Raw files are in `results\`; the lock's 100% is not evidence the model follows tempo.

## Layout

| file | what it does |
|---|---|
| `train_lm4_tempo.py`, `lm4_tempo_stats.py` | the tempo-stratified fine-tune and the tempo statistics it is built from |
| `eval_lm4.py` | the 60-request control evaluation (patched to take `--out`) |
| `eval_lm4_inject.py`, `eval_lm4_forced.py` | the injected-tempo and forced-tempo experiments |
| `val_compare_lm4b.py` | paired validation-loss comparison against LM 4 |
| `diag_instruments.py`, `diag_parts.py`, `diag_forced_tempo.py` | diagnostics: instrument following, part and track structure, forced-tempo runs |
| `midi_postprocess.py` | quantisation, tempo lock and cleanup of generated MIDI |
| `export_hf_lm4b.py`, `hf_push_lm4b.py` | package the checkpoint and upload it to Hugging Face |
| `model.py`, `lm3_vocab.py`, `tokenizer.json`, `generate.py`, `config.json`, `check_midi.py` | model, control vocabulary, tokenizer, generator, config and checker (unchanged from LM 4) |
| `results/` | raw output: `eval_step2000_*`, `inject_step2000_*`, `inject_lm4_*`, `forced_*`, `val_compare_lm4_vs_lm4b.json`, `midi_postprocess_report.md`, `diag_*` |
| `examples/` | six generated songs, plus `failures/` with the two lowest-scoring ones |

Paths in the scripts point at the author's machine (`D:\Datasets\...`); edit them before re-running.

## What we learned

- The 121.3 BPM pile-up is partly MidiTok's decoder default of 121.29 BPM when the model emits no Tempo token.
  Much of the "tempo error" in LM 3 and LM 4 is a missing token rather than a wrong one.
- Masking tempo tokens during fine-tuning did not help.
- Injecting a tempo opener made tempo exact but cost about 10 points of instrument following.
- About 7 to 8% of notes are duplicates after 16th-note quantisation, so quantisation is optional.

AI-assisted with Claude; creative and technical decisions are Stavion's.
