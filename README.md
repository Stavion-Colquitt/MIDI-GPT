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

| | LM 2 | LM 3 | LM 4 | LM 4B |
|---|---|---|---|---|
| Parameters | 17.7M | 18.2M | 43.1M | 43.1M |
| Layers / heads / d_model | 8 / 6 / 384 | 8 / 6 / 384 | 12 / 8 / 512 | 12 / 8 / 512 |
| Vocabulary | 8,192 | 8,256 (8,192 + 64 control) | 8,256 (8,192 + 64 control) | 8,256 (8,192 + 64 control) |
| Context | 1,024 | 2,048 | 2,048 | 2,048 |
| Start | from scratch | fine-tuned from LM 2 | from scratch | fine-tuned from LM 4 (step 136,738) |
| Training songs | Lakh (count not recorded) | 170,570 (Lakh dedupe v1) | 402,807 (Lakh dedupe v2 + GigaMIDI) | 311,249 single-tempo songs of LM 4's 402,807 |
| Training tokens | 1.24B | 1.24B | 2.99B | 2.99B + 0.131B |
| Val loss, published protocol | n/a | 1.1129 (ppl 3.04) | 1.0987 (ppl 3.00) | 1.0998 (ppl 3.00) |
| Val loss, own held-out pass | 1.3055 (ppl 3.69) | n/a | n/a | n/a |
| Val loss, same 1,024-token windows, no prefix | 1.2730 | 2.0726 | 1.4388 | n/a |
| Decoded | 57 of 60 | 98.3% | 98.3% | 100% |
| Tempo within 10% | 17.5% (chance 19.0%) | 55.9% (chance 21.0%) | 52.5% (chance 20.6%) | 66.7% (100% after tempo lock) |
| Exact key | 1.8% (4.4%) | 37.3% (3.5%) | 64.4% (4.2%) | 61.7% |
| Key allowing relative major/minor | 7.0% (7.6%) | 40.7% (6.5%) | 71.2% (8.2%) | 63.3% |
| All requested instruments present | 5.3% (6.7%) | 42.4% (5.5%) | 50.8% (6.8%) | 50.0% |
| Instrument recall / precision | 41.2% / 49.7% (42.1 / 51.4) | 74.2% / 93.7% (51.4 / 63.6) | 78.8% / 98.0% (56.4 / 70.1) | 81.8% / 98.8% |
| Density bin exact / within 1 | 28.1% / 71.9% (22.0 / 58.2) | 42.4% / 86.4% (25.4 / 66.6) | 39.0% / 89.8% (22.3 / 62.6) | 41.7% / 95.0% |
| Mean beats generated | n/a | 136.1 | 184.3 | 158.5 |
| Mean tracks | n/a | 3.0 | 3.1 | 3.0 |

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
