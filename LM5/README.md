# LM 5: A against B

> AI-assisted with Claude; creative and technical decisions are Stavion's.

Two 43.1M-parameter GPTs trained from scratch on Lakh MIDI + GigaMIDI (52,132 training songs, 0.82B tokens, one pass),
writing songs **in 4-bar blocks** instead of one long stream. They test one question: does it help to tell the model
*who plays what* while it writes?

| | A | B |
|---|---|---|
| Prefix says | role of each part (lead, bass, chord, drums, other) | role **and** instrument family of each part, lead first |
| Instruments | assigned after generation, notes shifted into each instrument's range | written by the model |
| Best val loss | 0.5042 (step 47,000) | 0.5020 (step 47,000) |

Weights: [LM5-A](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM5-A), [LM5-B](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM5-B)
(CC BY-NC 4.0, non-commercial because GigaMIDI is). Try both in the browser: [`space/`](space) (static Space, ONNX in WebAssembly).
Full model cards: [`MODEL_CARD_A.md`](MODEL_CARD_A.md), [`MODEL_CARD_B.md`](MODEL_CARD_B.md). Code is MIT.

## Results (40 seeded requests, 39 scored, in-window: up to 4 blocks / 2,048 tokens)

| | A free | A constrained | B free | B constrained |
|---|---|---|---|---|
| parts written / asked | 3.15 / 3.9 | 3.28 / 3.9 | 2.9 / 3.9 | 3.1 / 3.9 |
| exact part count | 56% | 59% | 51% | 54% |
| all requested families present | n/a | n/a | 51% | 54% |
| ended before 500 tokens | 15% | 10% | 44% | 28% |
| notes per file (mean) | 231 | 245 | 194 | 223 |
| notes in the requested key | 86.1% | 88.1% | 90.1% | 92.6% |
| onset alignment (real songs: 0.51) | 0.826 | 0.816 | 0.748 | 0.736 |
| notes outside instrument range | 0.0% | 0.0% | 2.7% | 2.9% |

The six-column table (with a "no end token" setting) is in `results/lm5_report_table_full.md`; per-request numbers are in `results/`.

**Read with care.**
- Tempo is 100% only because the tempo token is written straight into the MIDI.
- No request asked for drums, so drums are not measured.
- Output is sparse: about half of the requests get every asked part, files average ~200 notes.
- Free sampling often ends the song early (B: 44% under 500 tokens). *Constrained* (end token blocked, no empty blocks) is the default in `generate.py` and the Space.
- Long songs (past the 2,048 window) were not evaluated; the control prefix falls out of context there.
- One seed per request, no listening test, lead labels in the training data were automatic.
- Neither model clearly wins: B follows the key better and writes the instruments you ask for; A writes slightly more and stays in range. Differences of a few points are within noise.

## Musical data against real songs and LM 4 / LM 4B

| metric | real songs | LM 4 | LM 4B | LM 5 A | LM 5 B |
|---|---|---|---|---|---|
| tracks written per file (non-empty) | 9.0 | 3.0 | 3.0 | 3.3 | 3.1 |
| notes per beat | 12.4 | 7.1 | 10.3 | 4.9 | 4.4 |
| notes out of instrument range | 0.021 | 0.040 | 0.035 | 0.000 | 0.029 |
| files with a melody part | 0.93 | 0.30 | 0.43 | 0.82 | 0.70 |
| files with a bass part | 0.82 | 0.80 | 0.73 | 0.26 | 0.38 |
| files with a chord part | 0.45 | 0.41 | 0.45 | 0.28 | 0.33 |
| files with bass + chord + melody | 0.377 | 0.034 | 0.100 | 0.051 | 0.075 |
| dissonant pair share (lower is cleaner) | 0.080 | 0.070 | 0.096 | 0.082 | 0.084 |
| key fit, mean track | 0.901 | 0.950 | 0.933 | 0.927 | 0.949 |
| key fit, worst track | 0.763 | 0.925 | 0.894 | 0.866 | 0.879 |
| key fit, pooled | 0.910 | 0.949 | 0.941 | 0.922 | 0.965 |
| bass on chord (few files: LM 5 A 2, B 5) | 0.831 | 0.865 | 0.708 | 1.000 | 0.383 |
| onset alignment between parts | 0.513 | 0.776 | 0.798 | 0.816 | 0.736 |

Musical data, same scoring code for every column (`lm5_metrics.py`; means over files). Real songs are 300 held-out
validation songs (150 Lakh, 150 GigaMIDI, at least 3 non-empty tracks); LM 4 and LM 4B are the 60 locked outputs of the
60-request run; LM 5 A and B are the 40 constrained-sampling outputs (39 to 40 scored). **Read with care:** the sets are
not alike. LM 4 and LM 4B files are short 8-bar, 4-part requests; LM 5 files are up to 4 blocks (16 bars) inside a
2,048-token window with **no drums requested**, and real songs are whole songs with about 9 tracks, so counts
(tracks, notes per beat) are not comparable and only shares and per-note metrics are. Bass on chord needs both a bass and
a chord track in the file, so it rests on 2 (A) and 5 (B) files and is close to meaningless for LM 5. Onset alignment
of real songs is 0.51; higher means the parts sit on one grid more than a human arrangement does.

## Accidentals (notes outside the key's scale)

Share of non-drum notes outside the scale of the file's own detected key, per file. This replaces the numbers from the
18M pilots (LM 5 A 18.4%, B 15.5%), which were far above real songs; the finished 43M models are not.

| | real songs | LM 4 | LM 4B | LM 5 A | LM 5 B |
|---|---|---|---|---|---|
| Mean accidental share of notes | 9.4% | 5.3% | 6.5% | 7.6% | 3.4% |
| Median | 6.7% | 2.6% | 6.6% | 3.1% | 0.7% |
| Files with any accidental | 94% | 71% | 83% | 74% | 68% |
| Files with at least 5% | 59% | 42% | 54% | 44% | 21% |
| Files with at least 10% | 39% | 21% | 25% | 32% | 11% |
| Files with at least 20% | 14% | 4% | 2% | 12% | 4% |
| Files scored | 387 | 48 | 48 | 34 | 28 |

Real songs: 387 held-out validation songs (Lakh and GigaMIDI). LM 4 and LM 4B: their 60-request outputs. LM 5 A and B:
the 40 constrained-sampling outputs (up to 4 blocks, no drums asked for). Free sampling gives the same picture (A 7.3%,
B 3.5% mean); all columns are in `results/lm5_accidentals_final.md`. **Read with care:**
- A file only counts if it has at least 100 notes, 2 or more non-drum tracks and a detected key, so few LM 5 files are scored, B fewest
  (28 of 40; four of its sparse files had no detectable key). The sets are small and the numbers move by a few points between seeds.
- The key is detected from the notes themselves, so this is a soft measure.
- LM 5 files are short and sparse, real songs are whole songs; fewer accidentals is not automatically better, real
  arrangements use chromatic notes on purpose. LM 5 B writes clearly fewer than real music (3.4% against 9.4%), A is close to real (7.6%).
- Source: `lm5_accidentals.py` (same script, sets changed).

## Files

| | |
|---|---|
| `lm5_vocab.py`, `lm5_tok.py`, `lm5_roles.py`, `lm5_leadclf.py`, `lm5_prep.py` | token format, block encode/decode, roles, lead classifier, data prep |
| `model.py`, `train_lm5.py` | GPT and training |
| `lm5_generate.py`, `generate.py` | generation (research code / standalone CLI) |
| `lm5_eval_gen.py`, `lm5_metrics.py`, `lm5_report.py`, `lm5_eval_*_chain.ps1` | evaluation |
| `export_hf_lm5.py`, `make_card_lm5.py`, `hf_push_lm5.py`, `export_onnx_lm5.py`, `make_ref5.py` | Hugging Face export, model cards, upload, ONNX export |
| `space/` | browser test page (JS port of the decoder, verified note-for-note against Python) |
| `examples/A`, `examples/B` | generated MIDI (best and worst) |
