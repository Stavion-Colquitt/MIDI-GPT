---
license: cc-by-nc-4.0
library_name: pytorch
pipeline_tag: other
base_model: Stavion-Colquitt/MIDI-GPT-LM4
tags:
  - midi
  - music-generation
  - symbolic-music
  - transformer
  - gpt
  - miditok
---

# MIDI GPT (LM 4B)

AI-assisted with Claude; creative and technical decisions are Stavion's.

LM 4B is LM 4 with two fixes aimed at tempo: a short fine-tune that rebalances the tempos the model sees, and a tempo lock applied to the generated file. It is the same 43.1M-parameter model, tokenizer, controls and files as [LM 4](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM4), so `generate.py` and `lm3_vocab.py` work the same way. **Weights are non-commercial (CC BY-NC 4.0)** because LM 4 is trained on GigaMIDI.

## What changed from LM 4

- **Fine-tune.** Started from LM 4's final checkpoint (step 136,738; the published LM 4 weights are the earlier step 136,000) and trained 2,000 more steps of 65,536 tokens (0.131B tokens) on an RTX 4060 in about 70 minutes. Only songs with a single tempo were used, drawn with weight 1/count^0.7 per tempo bin, so the 115-129 BPM bin dropped from 38.9% to 20.0% of draws, and each sequence's loss was weighted by 1/count^0.5 of its tempo bin. Learning rate 5e-5 with cosine decay to 5e-6 and 100 warmup steps. Same validation split as LM 3 and LM 4.
- **Tempo lock (on by default in `generate.py`).** After generation the file's tempo events are replaced by one tempo event at the requested BPM. Notes are stored in beats, so no note moves; only playback speed changes. `--no-lock` turns it off.
- **Optional quantize** (`--quantize N`, off by default): snaps note starts and ends to a 1/N-beat grid. At N=4 (16th notes) about 6-8% of onsets move, by at most 1/8 beat, and about 7-8% of notes are removed because snapping makes them duplicates. 92-94% of generated onsets are already on a 1/4-beat grid, so it changes little.

## What we found about tempo

- The tempo you hear comes from a MidiTok `Tempo_` token the model generates inside the song. There are 32 such values from 40 to 250 BPM, about 6.77 BPM apart. The request only reaches the model as one of 8 broad tempo bins, and the exact BPM never reaches the output file.
- When the model emits no Tempo token, MidiTok's decoder inserts its default of 121.29 BPM. This corrects the LM 4 card, which read the many files at 121.3 BPM as the model collapsing to a favourite tempo: in the failing cases we diagnosed (5 requests), the model had emitted no tempo token and the decoder filled in 121.29. We did not check every file.
- Masking wrong tempo tokens during generation did not help, because there was often no tempo token to force. Putting a tempo opener at the start of the song made the tempo exact (96.7% on LM 4, 100% on LM 4B) but cost about 10 points of "all requested instruments present" on both models, so LM 4B does not do that.
- Because of this, the 66.7% below includes some files where the decoder default happened to land near the request.

## Evaluation

The same 60 seeded requests and method as LM 4 (1,536 tokens each, temperature 0.9, top_k 50, seed = request index), controls measured from the generated file with `lm3_vocab.controls_from_score`. "Locked" is LM 4B's output after the tempo lock.

| metric | LM 4 | LM 4B (model alone) | LM 4B (locked) |
|---|---|---|---|
| decoded | 98.3% | 100% | 100% |
| tempo within 10% (chance 20.6%) | 52.5% | 66.7% | 100% by construction |
| exact key | 64.4% | 61.7% | 61.7% |
| key allowing relative major/minor | 71.2% | 63.3% | 63.3% |
| all requested instruments present | 50.8% | 50.0% | 50.0% |
| instrument recall (mean) | 78.8% | 81.8% | 81.8% |
| instrument precision (mean) | 98.0% | 98.8% | 98.8% |
| density bin exact | 39.0% | 41.7% | 41.7% |
| density bin within 1 | 89.8% | 95.0% | 95.0% |
| files at exactly 121.3 BPM | 39% (23 of 59) | 30% (18 of 60) | n/a |
| mean beats generated | 184.3 | 158.5 | 158.5 |
| mean tracks | 3.1 | 3.0 | 3.0 |

Tempo within 10% by requested range (LM 4 vs LM 4B model alone):

| requested BPM | requests | LM 4 | LM 4B |
|---|---|---|---|
| 70-84 | 13 | 46.2% | 53.8% |
| 85-99 | 3 | 33.3% | 66.7% |
| 100-114 | 10 | 33.3% | 50.0% |
| 115-129 | 4 | 100% | 100% |
| 130-149 | 16 | 62.5% | 87.5% |
| 150-174 | 14 | 50.0% | 57.1% |

With 60 requests, differences of 4-6 requests are within noise. The tempo gain (52.5% to 66.7%) is the one change that is clearly more than that; the drop in relative-key following (71.2% to 63.3%) is the one cost worth watching. The tempo lock's 100% is a property of the pipeline, not evidence that the model follows tempo.

## Validation loss against LM 4

Same 300 held-out windows (2,048 tokens, same seed, same order) for both models, fp32 logits, pairwise differences:

| model | validation loss | perplexity |
|---|---|---|
| LM 4 (step 136,000) | 1.0987 | 3.000 |
| LM 4B (step 2,000) | 1.0998 | 3.004 |

Paired difference (LM 4B minus LM 4): +0.0011, 95% interval +0.0006 to +0.0016, with LM 4B lower on 121 of the 300 windows. These are the same 300 windows for both models.

## Usage

```
pip install torch miditok symusic safetensors
python generate.py --bpm 120 --key "A minor" --instruments DRUMS,Bass,Guitar,Piano --density 3 --n 4 --tokens 1536 --temp 0.9 --seed 0
python check_midi.py "generated/*.mid"
```

Options are the same as LM 4, plus `--no-lock` (keep the model's own tempo) and `--quantize N` (snap to a 1/N-beat grid). `midi_postprocess.py` can also be used on its own: `lock_tempo(score, bpm)` and `quantize(score, steps_per_beat)` work on any symusic score.

| | |
|---|---|
| Architecture | decoder-only transformer, 12 layers, 8 heads, d_model 512, context 2,048, tied embeddings (same as LM 4) |
| Tokenizer | MidiTok REMI + BPE, 8,192 tokens plus 64 control tokens (`tokenizer.json`, identical to LM 4); end-of-song id 2 |
| Files | `model.safetensors` (fp32), `config.json`, `tokenizer.json`, `model.py`, `lm3_vocab.py`, `generate.py`, `midi_postprocess.py`, `check_midi.py`, `examples/` |

Eight songs are in `examples/` (tempo-locked): the six highest-scoring with every requested instrument present, and `examples/failures/` holds the two lowest-scoring decoded songs of the 60, kept in on purpose. File names are the request ids from the evaluation.

## Limitations

- Instruments are the biggest weakness and are not fixed here: only 50.0% of requests got every requested family. Across our evaluations of LM 4 and LM 4B, 4-instrument requests got every instrument about 22% of the time against about 64% for 3-instrument requests, and Brass, SynthPad and Organ were missed most. The model writes about 3 parts however many instruments are requested.
- Key following is somewhat lower than LM 4 (61.7% against 64.4% exact).
- The tempo lock fixes the tempo in the file; the notes were still composed with the model's own sense of tempo, and we have not listened to check how well the two match.
- Tempo from the model alone is weakest for 100-114 BPM (50%) and 70-84 BPM (54%).
- About a minute of music per generation (2,048-token context). No genre control.
- Mostly trained on GigaMIDI, which includes many amateur and auto-transcribed files. Only 60 evaluation requests were run, and nothing was tested on a held-out GigaMIDI split.

## License and data

**Weights and data-derived files: CC BY-NC 4.0, non-commercial use only.** LM 4B inherits this from LM 4, which is trained on GigaMIDI (CC BY-NC 4.0). Code in the GitHub repository is MIT.

Training data (same as LM 4):
- Lakh MIDI Dataset (CC BY 4.0), credit Colin Raffel, *Learning-Based Methods for Comparing Sequences, with Applications to Audio-to-MIDI Alignment and Matching*, PhD thesis, Columbia University, 2016.
- GigaMIDI v2.0.0 (CC BY-NC 4.0), by Lee et al., Metacreation Lab.

Both are collections of MIDI transcriptions of real songs, so outputs can echo familiar material. Check anything before releasing it.

## Links

- LM 4: [huggingface.co/Stavion-Colquitt/MIDI-GPT-LM4](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM4)
- LM 3: [huggingface.co/Stavion-Colquitt/MIDI-GPT-LM3](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM3)
- LM 2: [huggingface.co/Stavion-Colquitt/MIDI-GPT-LM2](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM2)
- Code and training details: [github.com/Stavion-Colquitt/MIDI-GPT](https://github.com/Stavion-Colquitt/MIDI-GPT)
