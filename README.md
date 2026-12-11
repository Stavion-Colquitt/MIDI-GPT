# MIDI GPT: LM 2, LM 3, LM 4, LM 4B and LM 5

> AI-assisted with Claude; creative and technical decisions are Stavion's.

Decoder-only GPTs (LM 4B is LM 4 plus a short fine-tune; LM 5 is a pair, A and B, in a new 4-bar-block format) trained from scratch (LM 3 is fine-tuned from LM 2)
on symbolic MIDI for my "instrumental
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
| LM 4B | [Stavion-Colquitt/MIDI-GPT-LM4B](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM4B) | CC BY-NC 4.0 |
| LM 5 A | [Stavion-Colquitt/MIDI-GPT-LM5-A](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM5-A) | CC BY-NC 4.0 |
| LM 5 B | [Stavion-Colquitt/MIDI-GPT-LM5-B](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM5-B) | CC BY-NC 4.0 |

**LM 5** (two models, 4-bar-block format, A tells roles, B tells roles and instruments) is in [LM5/](LM5) with its own results, which use a different protocol from the table below and are not comparable with it. The Hugging Face links for LM 5 work once the repos are made public.

Licences: **code is MIT** (see `LICENSE`). **LM 4 weights are CC BY-NC 4.0** because its training data includes
GigaMIDI, which is non-commercial; LM 2 and LM 3 weights are MIT. The Lakh MIDI Dataset credit applies to all three.

## Comparison

Full detail, per-column source files and caveats: [`COMPARISON_LM2_LM3_LM4.md`](COMPARISON_LM2_LM3_LM4.md).
LM 3 and LM 4 were scored with the same protocol (60 seeded requests, 1,536 tokens, temperature 0.9, top_k 50,
block 2,048). LM 2 has no control tokens, so it has no control metrics.

| | LM 2 | LM 3 | LM 4 | LM 4B | LM 5 A | LM 5 B |
|---|---|---|---|---|---|---|
| Parameters | 17.7M | 18.2M | 43.1M | 43.1M | 43.1M | 43.1M |
| Layers / heads / d_model | 8 / 6 / 384 | 8 / 6 / 384 | 12 / 8 / 512 | 12 / 8 / 512 | 12 / 8 / 512 | 12 / 8 / 512 |
| Vocabulary | 8,192 | 8,256 (8,192 + 64 control) | 8,256 (8,192 + 64 control) | 8,256 (8,192 + 64 control) | 8,302 (8,192 + 110 control) | 8,302 (8,192 + 110 control) |
| Context | 1,024 | 2,048 | 2,048 | 2,048 | 2,048 | 2,048 |
| Start | from scratch | fine-tuned from LM 2 | from scratch | fine-tuned from LM 4 (step 136,738) | from scratch | from scratch |
| Training songs | Lakh (count not recorded) | 170,570 (Lakh dedupe v1) | 402,807 (Lakh dedupe v2 + GigaMIDI) | 311,249 single-tempo songs of LM 4's 402,807 | 52,132 (Lakh 26,746 + GigaMIDI 25,386, at least 4 parts) | 52,132 (same) |
| Training tokens | 1.24B | 1.24B | 2.99B | 2.99B + 0.131B | 0.82B (50,000 steps, about 1 pass) | 0.82B (same) |
| Val loss, published protocol | n/a | 1.1129 (ppl 3.04) | 1.0987 (ppl 3.00) | 1.0998 (ppl 3.00) | n/a (new token format) | n/a (new token format) |
| Val loss, own held-out pass | 1.3055 (ppl 3.69) | n/a | n/a | n/a | 0.5042 (own format; not comparable) | 0.5020 (own format; not comparable) |
| Val loss, same 1,024-token windows, no prefix | 1.2730 | 2.0726 | 1.4388 | n/a | n/a | n/a |
| Decoded | 57 of 60 | 98.3% | 98.3% | 100% | 40 of 40 files | 40 of 40 files |
| Tempo within 10% | 17.5% (chance 19.0%) | 55.9% (chance 21.0%) | 52.5% (chance 20.6%) | 66.7% (100% after tempo lock) | 100% (set by the tempo token, not learned) | 100% (same) |
| Exact key | 1.8% (4.4%) | 37.3% (3.5%) | 64.4% (4.2%) | 61.7% | n/a (88.1% of notes in the requested key) | n/a (92.6% of notes in the requested key) |
| Key allowing relative major/minor | 7.0% (7.6%) | 40.7% (6.5%) | 71.2% (8.2%) | 63.3% | n/a | n/a |
| All requested instruments present | 5.3% (6.7%) | 42.4% (5.5%) | 50.8% (6.8%) | 50.0% | n/a (instruments assigned after writing) | 54% (families asked for are all present) |
| Instrument recall / precision | 41.2% / 49.7% (42.1 / 51.4) | 74.2% / 93.7% (51.4 / 63.6) | 78.8% / 98.0% (56.4 / 70.1) | 81.8% / 98.8% | n/a | n/a |
| Density bin exact / within 1 | 28.1% / 71.9% (22.0 / 58.2) | 42.4% / 86.4% (25.4 / 66.6) | 39.0% / 89.8% (22.3 / 62.6) | 41.7% / 95.0% | not scored | not scored |
| Mean beats generated | n/a | 136.1 | 184.3 | 158.5 | 51.6 (4-block window) | 53.7 (4-block window) |
| Mean tracks | n/a | 3.0 | 3.1 | 3.0 | 3.3 | 3.12 |

**LM 5 columns (new, 2026-12-11).** LM 5 A and B read a different request (tempo, time signature, key, density and one role, or role plus instrument family, per part) in a 4-block token format, so most control rows do not apply. They were scored on 40 seeded requests of their own (3 to 5 instrument families, no drums, up to 4 blocks in the 2,048-token window, temperature 0.9, top_k 50, constrained sampling: no end token, no empty blocks), so these two columns are not on the same protocol as the first four. Tempo is 100% only because the tempo token is written straight into the MIDI. Free-sampling numbers, the other settings and caveats: `LM5/README.md`.

LM 4B uses the same 60 requests as LM 4, so the chance levels carry over approximately; they were not re-computed
for its outputs.

**New (2026-12-07), the LM 2 column and the numbers in brackets.** LM 2 has no control tokens, so it cannot read a
request. Its column is a null baseline: LM 2 was run through the same protocol (`eval/lm2_control_null.py`: the same
60 seeded requests, 1,536 tokens, temperature 0.9, top_k 50, same scoring code, start token EOS, sliding window of
1,024) and its unconditioned output was scored against the request it never saw. The number in brackets is the
shuffled-request chance level (`eval/shuffle_null.py`: the same outputs re-scored 200 times against a random
derangement of the 60 requests, same scoring code, no new generation). LM 2 sits on its chance level everywhere,
which is the check that the harness does not leak the request. Sources: `eval/lm2_control_results.json`,
`eval/shuffle_null_results.json`, `LM3/results/`, `LM4/results/`.

Short version: LM 4 is much better at key (64.4% against 37.3% exact) and instruments, slightly worse at tempo
(52.5% against 55.9% within 10%) and at exact density, and writes longer pieces at the same token budget. LM 4B (LM 4
plus a tempo-stratified fine-tune and a tempo lock) lifts tempo within 10% to 66.7% from the model alone (100%
locked) at the cost of some key following; see `LM4B/README.md`.

## Musical data: real songs against every model (new, 2026-12-11)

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

Sources: `LM5/results/`, `eval/` baselines.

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

## Tempo: why the bigger model did not help (new, 2026-12-07)

Full analysis in `docs/NULL_BASELINE_AND_TEMPO.md` and `COMPARISON_LM2_LM3_LM4.md` (sections 6 to 9); numbers from
`eval/tempo_analysis.json` and `eval/tempo_probe.json`, computed on the existing LM 3, LM 4 and LM 2 output files.

- Tempo errors are **not** octave errors: 0 of 59 files half time, 0 of 59 double time, for both models. Ratios stay
  between about 0.6 and 1.7.
- Generated tempo is **pulled toward 121.3 BPM**: that one value is 21 of 59 LM 3 files and 23 of 59 LM 4 files,
  whatever the request. Mean ratio is 1.15 (LM 3) / 1.21 (LM 4) for requests of 70 to 84 BPM and 0.91 / 0.90 for
  requests of 150 to 174 BPM, so the error grows with distance from the middle of the range.
- The measurement is not the problem: re-measuring the same files from their first tempo event instead of the median
  moves the score by under 4 points (59.3% against 57.6% for LM 3, 50.8% against 52.5% for LM 4). Only 5 and 6 of 59
  files contain more than one tempo event.
- The coarse control bin is not the binding limit either: 8 bins with a median width of 17.5 BPM could still reach
  89.8% within 10% if the model landed anywhere inside the right bin; the models are at 52.5 to 55.9%.
- The model does read the tempo token, but weakly: restricted to the 32 tempo tokens in the vocabulary, the most
  probable tempo token falls in the requested bin 80.0% (LM 3) / 70.0% (LM 4) of the time and always changes when the
  prefix's tempo token is swapped, yet all tempo tokens together carry only 0.38% / 0.24% of the probability mass.

**Scale did not change tempo following** (2.4x parameters and about 2.4x data, 52.5% against 55.9%, chance about 21%),
so the fix is probably not more parameters or more data. Three candidate fixes are ranked in section 9 of
`COMPARISON_LM2_LM3_LM4.md` (a loss on the tempo itself, finer or two-part tempo conditioning, tempo-balanced data
sampling). None of them has been run yet.

Update (2026-12-09): the 121.3 BPM pile-up is partly MidiTok's decoder default (121.29 BPM) when the model emits no
Tempo token; see LM4B/README.md.

## Repo layout

```
LM2/   code, model card, results for LM 2 (from scratch, 1,024 context, unconditional)
LM3/   code, model card, results for LM 3 (fine-tuned from LM 2, control prefix)
LM4/   code, model card, results for LM 4 (43.1M, Lakh + GigaMIDI)
LM4B/  LM 4 plus a tempo-stratified fine-tune and a tempo-lock post-process (tempo within 10%: 52.5% -> 66.7%, 100% locked)
eval/  protocol check, three-way validation loss, LM 2 null-control run, shuffled-request null, tempo analysis
       and tempo probe scripts + their JSON output
docs/  the original combined LM 2 + LM 3 README, kept as history; NULL_BASELINE_AND_TEMPO.md (LM 2 control and
       tempo analysis write-up)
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
