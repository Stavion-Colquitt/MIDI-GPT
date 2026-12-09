---
license: cc-by-nc-4.0
library_name: pytorch
pipeline_tag: other
tags:
  - midi
  - music-generation
  - symbolic-music
  - transformer
  - gpt
  - miditok
---

# MIDI GPT (LM 4)

AI-assisted with Claude; creative and technical decisions are Stavion's.

A 43.1M-parameter GPT that writes multi-instrument MIDI to a request: tempo, time signature, key, instrument
families and note density. It is LM 3's design made bigger (12 layers, d_model 512) and trained from scratch on
about 2.4x the data: deduplicated Lakh plus GigaMIDI. **Weights are non-commercial (CC BY-NC 4.0)** because
GigaMIDI is.

## What it is

You ask for something like "120 BPM, A minor, drums + bass + guitar + piano, medium density" and it writes the
arrangement. All tracks of a song are one token stream (MidiTok REMI + BPE, 8,192 base tokens, instrument tokens say
who plays), and the request is a short prefix of 64 extra control tokens in front of that stream. The tokenizer and
control tokens are identical to LM 3, so `generate.py` and `lm3_vocab.py` are unchanged.

| | LM 3 | LM 4 |
|---|---|---|
| Parameters | 18.2M | 43.1M |
| Layers / heads / d_model | 8 / 6 / 384 | 12 / 8 / 512 |
| Context | 2,048 | 2,048 |
| Start | fine-tuned from LM 2 | from scratch |
| Training songs | 170,570 (Lakh) | 402,807 (Lakh + GigaMIDI) |
| Training tokens | 1.24B | 2.99B |

## How it works

The controls are 64 tokens with ids 8192-8255, defined in `lm3_vocab.py`: 8 tempo bins, 6 time signatures,
24 keys plus "none", 17 instrument families, 6 density bins, a control-end token at id 8254 and one reserved style
token at id 8255. A prefix is one tempo token, one time signature token, one key token, one token per instrument
family present (fixed order), one density token, then control-end.

During training the prefix was pinned in front of every window, so the model always saw the request exactly where
it sits at generation time. No loss was taken on the prefix.

## Training

- Data: Lakh MIDI (lmd_full, 130,623 files kept after near-duplicate removal, 122,577 songs tokenised) plus GigaMIDI
  v2.0.0 (280,230 songs). GigaMIDI rows were filtered to pitched material with at least 1,000 notes, under 1 MB, not
  byte-identical to a Lakh file, then near-duplicates of Lakh and of each other were removed (exact onset/pitch
  fingerprint plus MinHash). Lakh is 28% of the training tokens, GigaMIDI 72%.
- Validation: the same 2,713-song Lakh-only validation set as LM 3, byte for byte. Near-duplicates of those songs were
  removed from LM 4's training data.
- 3 epochs, 136,738 steps of 65,536 tokens, AdamW, peak lr 3e-4 cosine to 3e-5, fp16, one RTX 5070. Training was
  resumed from a checkpoint once partway through.
- Checkpoint published: step 136,000, the lowest validation loss seen during training (1.028). Validation checks
  during training use a small sample and are noisy (the last four read 1.119, 1.028, 1.118 and 1.103), so that number
  is optimistic. The fairer comparison is below.

### Validation loss against LM 3

Both models scored on the same validation songs, 300 random 2,048-token windows, same windows for both:

| model | validation loss | perplexity |
|---|---|---|
| LM 3 (step 53,000) | 1.1129 | 3.04 |
| LM 4 (step 136,000) | 1.0987 | 3.00 |

Paired difference per window: -0.0143 (95% interval -0.0166 to -0.0119), LM 4 lower on 233 of 300 windows. This is a
small gain for 2.4x the parameters. It also mixes three changes at once (bigger model, more data, cleaner and
de-leaked data), so it does not isolate any one of them, and the validation set is Lakh only while LM 4 trained
mostly on GigaMIDI.

## Evaluation

60 random but seeded control requests, 1,536 tokens each, temperature 0.9, top_k 50, seed = request index, generated
with the published checkpoint. Every output was decoded back to MIDI and its controls were measured from the file
itself with `lm3_vocab.controls_from_score`, then compared with what had been asked for. Same requests and method as
LM 3's evaluation.

| metric | LM 3 | LM 4 |
|---|---|---|
| decoded | 98.3% | 98.3% |
| tempo within 10% | 55.9% | 52.5% |
| exact key | 37.3% | 64.4% |
| key allowing relative major/minor | 40.7% | 71.2% |
| all requested instruments present | 42.4% | 50.8% |
| instrument recall (mean) | 74.2% | 78.8% |
| instrument precision (mean) | 93.7% | 98.0% |
| density bin exact | 42.4% | 39.0% |
| density bin within 1 | 86.4% | 89.8% |
| mean beats generated | 136.1 | 184.3 |
| mean tracks | 3.0 | 3.1 |

By mode of the requested key:

| metric | major (34 requests) | minor (26 requests) |
|---|---|---|
| exact key | 69.7% | 57.7% |
| key allowing relative major/minor | 78.8% | 61.5% |
| all requested instruments present | 63.6% | 34.6% |
| instrument recall (mean) | 84.8% | 71.2% |
| tempo within 10% | 60.6% | 42.3% |

With 60 requests, differences of a few points are within noise; the key-following gain (37% to 64%) is the one that
is clearly more than that. LM 3's minor-key problem (16% exact) is largely gone here.

Eight songs are in `examples/`. The six in the top folder have every requested instrument present and are the
highest-scoring of those. `examples/failures/` holds the two lowest-scoring decoded songs of the 60, kept in on
purpose. File names are the request ids from the evaluation.

## Usage

```
pip install torch miditok symusic safetensors
python generate.py --bpm 120 --key "A minor" --instruments DRUMS,Bass,Guitar,Piano --density 3 --n 4 --tokens 1536 --temp 0.9 --seed 0
python check_midi.py "generated/*.mid"
```

`--density` is a bin from 0 to 5. `--key` is one of the 24 keys, for example `"Eb major"` or `"A minor"`.
`--instruments` is a comma separated subset of Piano, ChromPerc, Organ, Guitar, Bass, Strings, Ensemble, Brass, Reed,
Pipe, SynthLead, SynthPad, SynthFX, Ethnic, Percussive, SFX and DRUMS. The script reads the model size from
`config.json`, prints the request next to what was measured in the generated file, and runs on CPU or CUDA.

| | |
|---|---|
| Architecture | decoder-only transformer, 12 layers, 8 heads, d_model 512, context 2,048, tied embeddings |
| Tokenizer | MidiTok REMI + BPE, 8,192 tokens plus 64 control tokens (`tokenizer.json`); end-of-song id 2 |
| Files | `model.safetensors` (fp32), `config.json`, `tokenizer.json`, `model.py`, `lm3_vocab.py`, `generate.py`, `check_midi.py`, `examples/` |

## Limitations

- Tempo control is no better than LM 3 (52.5% within 10%), and worst at slow tempos: 46% for 70-84 BPM and 33% for
  100-114 BPM.
- Instruments: only 50.8% of requests got every requested family, and 34.6% for minor-key requests. When it adds an
  instrument it is nearly always a requested one (precision 98.0%), but it leaves parts out.
- Density is loosely followed (39.0% exact, 89.8% within one bin).
- About a minute of music per generation (2,048-token context), and sparse arrangements.
- No genre control; the reserved style token at id 8255 is unused.
- Mostly trained on GigaMIDI, which includes many amateur and auto-transcribed files, so quality varies more than in
  LM 3. Only 60 evaluation requests were run.
- Not tested on a held-out GigaMIDI split.

## License and data

**Weights and data-derived files: CC BY-NC 4.0, non-commercial use only.** LM 4 is trained on GigaMIDI
(CC BY-NC 4.0), so the weights carry that restriction. Code in the GitHub repository is MIT. LM 3 and LM 2 remain
MIT and are trained on Lakh only.

Training data:
- Lakh MIDI Dataset (CC BY 4.0), credit Colin Raffel, *Learning-Based Methods for Comparing Sequences, with
  Applications to Audio-to-MIDI Alignment and Matching*, PhD thesis, Columbia University, 2016.
- GigaMIDI v2.0.0 (CC BY-NC 4.0), by Lee et al., Metacreation Lab.

Both are collections of MIDI transcriptions of real songs, so outputs can echo familiar material. Check anything
before releasing it.

## Links

- LM 3: [huggingface.co/Stavion-Colquitt/MIDI-GPT-LM3](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM3)
- LM 2: [huggingface.co/Stavion-Colquitt/MIDI-GPT-LM2](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM2)
- Code and training details: [github.com/Stavion-Colquitt/MIDI-GPT](https://github.com/Stavion-Colquitt/MIDI-GPT)

## Chance level and tempo (new, 2026-12-07)

> **Correction (2026-12-09).** The pile-up at 121.3 BPM described here is partly not the model's choice. When the model emits no Tempo token, MidiTok's decoder inserts its default of 121.29 BPM. In the failing cases we diagnosed (5 requests) the model had emitted no tempo token. We did not check every file. See [LM 4B](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM4B), which also fixes the tempo in the file after generation.

**How much of this is above chance.** The same 59 decoded files re-scored 200 times against shuffled requests
(`eval/shuffle_null.py`, same scoring code, no new generation): tempo within 10% is 52.5% real against a chance level
of 20.6% (sd 4.6), exact key 64.4% against 4.2%, all requested instruments present 50.8% against 6.8%, density within
1 89.8% against 62.6%. LM 2, which cannot read a request, scores 17.5% / 1.8% / 5.3% / 71.9% on the same four
metrics, i.e. at chance. Source: `eval/shuffle_null_results.json`, `eval/lm2_control_results.json`.

**Tempo did not improve with scale.** LM 4 has 2.4x the parameters and about 2.4x the training data of LM 3 and scores
52.5% tempo within 10% against LM 3's 55.9%. The failures are not octave errors (no file at half or double time), the
generated tempo collapses to 121.3 BPM in 23 of 59 files, and the mean ratio is 1.21 for requests of 70 to 84 BPM
against 0.90 for 150 to 174 BPM. Re-measuring from the first tempo event instead of the median moves the score by
under 2 points (50.8% against 52.5%), so the scorer is not the cause. Three ranked candidate fixes for the next
version are in `docs/NULL_BASELINE_AND_TEMPO.md` and section 9 of `COMPARISON_LM2_LM3_LM4.md`.
