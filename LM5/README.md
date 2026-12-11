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
