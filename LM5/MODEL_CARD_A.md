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

# MIDI GPT LM 5 A

AI-assisted with Claude; creative and technical decisions are Stavion's.

A 43.1M-parameter GPT that writes multi-instrument MIDI **in 4-bar blocks**, trained from scratch on Lakh MIDI and
GigaMIDI. It is one of two LM 5 models built to test one question: does it help to tell the model *who plays what*
while it writes (B), or is it enough to tell it each part's role and pick instruments afterwards (A)? This repo is
**A**; the other is [MIDI-GPT-LM5-B](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM5-B).
You can try both side by side in the [LM 5 Space](https://huggingface.co/spaces/Stavion-Colquitt/MIDI-GPT-LM5).

**Variant A** is told only the *role* of each part (lead, bass, chords, drums, other). It is never told which instrument plays a part: the instruments are assigned afterwards from your list (`generate.py` does this) and each part is octave-shifted into its instrument's range.

**Weights are non-commercial (CC BY-NC 4.0)** because GigaMIDI is. This is a research model, not a finished product:
see the limitations, which are real.

## What it is

A song is one token stream: a short control prefix, then repeated blocks. Each block is `BLOCK_START`, then for every
part a `PART_k` marker followed by that part's tokens for the next 4 bars, then `BLOCK_END`; the song ends with the
end-of-song token (id 2). Notes use the same MidiTok REMI + BPE tokenizer as LM 4 (8,192 base tokens, `tokenizer.json`,
byte-identical), with tempo and program tokens switched off: tempo, time signature, key, density and the parts come
from the prefix instead.

Prefix: `TEMPO` (32-step grid, 40 to 250 BPM), `TIMESIG` (4/4, 3/4, 6/8, 2/4, 12/8, other), `KEY` (24 keys or none),
`DENS` (6 note-density bins), `COUNT` (1 to 8 parts), then one `ROLE` per part
(parts ordered lead, bass, chords, drums, other), then `CTRL_END`. The 110 control ids are 8192 to 8301
(vocabulary 8,302) and are defined in `lm5_vocab.py`. Decoding a block back to notes is `lm5_tok.decode_song`.

| | |
|---|---|
| Parameters | 43.1M (12 layers, 8 heads, d_model 512, context 2,048, tied embeddings, learned positions) |
| Vocabulary | 8,302 (8,192 base + 110 control) |
| Training songs | 52,132 (26,746 Lakh, 25,386 GigaMIDI) with at least 8 bars and 4 parts, chosen from 70,000 candidates |
| Training tokens | 829M in the data; 50,000 steps of 16,384 tokens = 0.82B tokens, about one pass |
| Optimiser | AdamW, peak lr 3e-4 cosine to 6e-5, 200 warm-up steps, gradient clip 1.0, bf16, one GPU |
| Checkpoint | step 47,000, lowest validation loss (0.5042) |
| Validation | 780 songs (405 Lakh, 375 GigaMIDI), split by the first byte of the file name |

Each training window starts with the song's control prefix (no loss on it) followed by a block-aligned slice of the
song that fits the 2,048-token context. The validation loss is measured on LM 5's own token format and is not
comparable with LM 4's, and A's and B's differ by only 0.002, so it does not separate the two. The evaluation below does.

## Evaluation

40 seeded requests, the same for A and B (seed 4242): tempo 70 to 175 BPM, a time signature, a key, a density bin and
3 to 5 instrument families chosen from those with at least 50 training songs. **No request asked for drums**, so
drum behaviour is not measured here. Each song is generated up to 4 blocks (16 bars) inside the 2,048-token window,
temperature 0.9, top-k 50, seed = request id, then decoded and measured from the MIDI file. 39 of 40 requests are
scored: one asked for key "none", which the scoring script cannot score (the file itself decoded fine).

Two sampling settings are shown. *Free* samples the whole vocabulary. *Constrained* never samples the end-of-song
token and never allows an empty block (a block must hold at least one part); this is what `generate.py` and the
Space do by default. (A third run, end token blocked only, is in the GitHub repository.)

| | A free | A constrained | B free | B constrained |
|---|---|---|---|---|
| requests scored (of 40) | 39 | 39 | 39 | 39 |
| parts written / asked | 3.15 / 3.9 | 3.28 / 3.9 | 2.9 / 3.9 | 3.1 / 3.9 |
| requests with exactly the asked number of parts | 56% | 59% | 51% | 54% |
| all requested families present | n/a | n/a | 51% | 54% |
| tempo within 10% (set by the tempo token) | 100% | 100% | 100% | 100% |
| median / mean tokens (prefix included) | 973 / 1138 | 1069 / 1196 | 627 / 860 | 965 / 1002 |
| ended before 500 tokens | 15% | 10% | 44% | 28% |
| filled the 2,048 window | 20% | 20% | 10% | 15% |
| notes per file (mean / median) | 231.2 / 178 | 245.1 / 194 | 194.1 / 171 | 223.2 / 200 |
| beats per file (mean) | 48.6 | 51.6 | 46.3 | 53.7 |
| empty files | 2 | 1 | 1 | 0 |
| notes in the requested key's scale | 86.1% | 88.1% | 90.1% | 92.6% |
| key fit, pooled (file's own key) | 0.927 | 0.922 | 0.970 | 0.965 |
| onset alignment between parts | 0.826 | 0.816 | 0.748 | 0.736 |
| files with a melody / bass / chord part | 79% / 26% / 32% | 82% / 26% / 28% | 69% / 31% / 31% | 70% / 38% / 32% |
| notes outside the instrument's range | 0.0% | 0.0% | 2.7% | 2.9% |

How to read it:

- **Tempo is 100% by construction.** The tempo token is written straight into the MIDI; it is not a skill of the model.
- "Parts written" counts non-empty parts. A part that stays silent is a requested instrument that never played.
- **Free sampling stops early a lot**: the model emits the end-of-song token or a run of empty blocks, so many songs are
  one or two blocks long. Constraining it gives longer songs, but they are still sparse.
- "All requested families present" is only defined for B. A is never told families, so the instruments are assigned
  afterwards and the check is not meaningful.
- Key fit is how well the notes fit the key detected in the file itself; "notes in the requested key" compares with the
  key you asked for. Onset alignment is the share of note onsets of different parts that land on the same grid
  positions (0.51 in real songs, measured on LM 5's pilot data).

**A against B.** Neither wins clearly. B follows the requested key better (about 93% of notes in key against 88%
for A under the constrained setting) and tells you which family plays which part, so its parts are the instruments you
asked for (54% of requests had every family). A writes slightly more parts and notes per file and stays inside each
instrument's range because it is shifted afterwards, but its instruments are only assigned, not written for. With 39
scored requests and one seed each, differences of a few points are within noise.

Eight songs are in `examples/`: the top folder has up to six requests that got every asked part with at least 85% of
notes in key (most notes first), and `examples/failures/` has the two sparsest outputs, kept in on purpose.

- `req32_s1032_94.194_other_4p.mid`: 4/4 parts, 553 notes, 100% of notes in the requested key
- `req19_s1019_80.645_12-8_5p.mid`: 5/5 parts, 493 notes, 94% of notes in the requested key
- `req13_s1013_121.29_12-8_3p.mid`: 3/3 parts, 450 notes, 98% of notes in the requested key
- `req00_s1000_121.29_6-8_4p.mid`: 4/4 parts, 438 notes, 100% of notes in the requested key
- `req26_s1026_134.839_other_5p.mid`: 5/5 parts, 432 notes, 97% of notes in the requested key
- `req29_s1029_73.871_6-8_3p.mid`: 3/3 parts, 380 notes, 99% of notes in the requested key

Failures:

- `req18_s1018_155.161_3-4_3p.mid`: 0/3 parts, 0 notes
- `req03_s1003_141.613_other_3p.mid`: 2/3 parts, 12 notes

These files come from the evaluation script, which gives A's parts a default General MIDI sound per role; `generate.py` applies the instruments assigned from your list instead.


## Usage

```
pip install torch safetensors miditok symusic numpy
python generate.py --families Piano,Bass,Guitar,Drums --tempo 120 --key "C major" --time-sig 4/4 --density 3 --blocks 4 --seed 1 --out song.mid
```

`--families` is a comma list from Piano, ChromPerc, Organ, Guitar, Bass, Strings, Ensemble, Brass, Reed, Pipe, SynthLead,
SynthPad, SynthFX, Ethnic, Percussive, SFX and Drums; up to 8. `--lead` picks the lead family (default: automatic).
The song stays inside the 2,048-token window (about 2 to 5 blocks); `--long N` goes on for up to N tokens, but past
2,048 the oldest tokens, the control prefix first, fall out of the context. `--allow-eot` samples without the two
constraints. Runs on CPU or CUDA (CPU is slow: no KV cache in `generate.py`).

In the browser, the [LM 5 Space](https://huggingface.co/spaces/Stavion-Colquitt/MIDI-GPT-LM5) runs both models with
ONNX in WebAssembly and plays the result.

| | |
|---|---|
| Files | `model.safetensors` (fp32, `head.weight` not stored: tied to `tok.weight`), `config.json`, `tokenizer.json`, `model.py`, `lm3_vocab.py`, `lm5_vocab.py`, `lm5_tok.py`, `lm5_roles.py`, `generate.py`, `examples/` |

## Limitations

- **Short songs.** Everything above is inside the 2,048-token window (a few blocks). Longer songs were not evaluated.
  Beyond the window the control prefix leaves the context, so requests are followed less and less.
- **Sparse output and missing parts.** About half of the requests got every asked part. Files average roughly 200
  notes, and most do not contain a bass or a chord part in the sense of the role detector.
- Tempo is exact only because it is written, not learned. Key following is good (notes mostly in key). Onset alignment
  between parts is higher than in real songs (0.51 in the pilot baseline; LM 4 was 0.78), which fits sparse, simple
  arrangements. B is not octave-shifted after decoding, so about 3% of its notes fall outside the instrument's range.
- Free sampling often ends the song after a block or two. The constrained setting gives longer songs, but they stay sparse.
- Which part is the lead in the training data was labelled automatically (track-name match, then a small classifier,
  then a heuristic), not by hand.
- No listening test and no human evaluation. Only 40 requests (39 scored), one seed each.
- The 18M pilot versions of LM 5 had more out-of-key accidental notes than the real music (15 to 18% against 9%);
  this was not re-measured at 43M.
- Outputs can echo familiar songs, because the training data is crowd-sourced transcriptions.

## License and data

**Weights and data-derived files: CC BY-NC 4.0, non-commercial use only.** The model is trained on GigaMIDI
(CC BY-NC 4.0), so the weights carry that restriction. Code in the GitHub repository is MIT.

Training data:
- Lakh MIDI Dataset (CC BY 4.0), credit Colin Raffel, *Learning-Based Methods for Comparing Sequences, with
  Applications to Audio-to-MIDI Alignment and Matching*, PhD thesis, Columbia University, 2016.
- GigaMIDI (CC BY-NC 4.0), by Lee et al., Metacreation Lab.

Both are collections of MIDI transcriptions of real songs. Check anything before releasing it.

## Links

- Other variant: [MIDI-GPT-LM5-B](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM5-B)
- Try both: [LM 5 Space](https://huggingface.co/spaces/Stavion-Colquitt/MIDI-GPT-LM5)
- LM 4: [huggingface.co/Stavion-Colquitt/MIDI-GPT-LM4](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM4)
- Code and training details: [github.com/Stavion-Colquitt/MIDI-GPT](https://github.com/Stavion-Colquitt/MIDI-GPT)
