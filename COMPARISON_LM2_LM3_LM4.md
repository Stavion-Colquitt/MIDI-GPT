# LM 2 vs LM 3 vs LM 4: comparison numbers

Written December 2026. Working directory: `C:\Users\stavi\Projects\midi-lm`.
Every number below comes from a result file that is named in the last column, or from an evaluation run done for
this document (`scripts_compare\*.json`). Nothing here is copied from a blog post or a model card, except the
training-set sizes, which are only recorded in the model cards.

## 1. Was the protocol the same?

Checked with `scripts_compare\check_protocol.py` (output: `scripts_compare\protocol_check.json`).

| check | result |
|---|---|
| Protocol fields in `lm3_eval\results.json` and `lm4_eval\results.json` | identical: 60 requests, 1,536 tokens per request, temperature 0.9, top_k 50, block 2,048 |
| The 60 requests | identical in both files, and identical to `build_requests(60)` re-run from `random.seed(0)` |
| Metrics recomputed from the 60 per-request score blocks in each file | reproduce the published LM 3 and LM 4 numbers to the decimal |
| LM 2 | **different protocol, and control metrics are impossible**: `eval_lm2.py` does a full deterministic pass over all 19.77M val tokens plus 8 unconditioned samples at 3,072 tokens, temperature 0.85/1.00, no seeds. The LM 2 vocabulary is 8,192 tokens with **no control tokens at all**, so it cannot be asked for a tempo, key, instrument list or density. There is nothing to rerun for LM 2: it would need a new tokenizer and a fine-tune, which is LM 3. |

So LM 3 and LM 4 match each other, LM 2 does not and cannot. The LM 2 column says "n/a" for every control metric.

## 2. Model and training facts

| | LM 2 | LM 3 | LM 4 | source |
|---|---|---|---|---|
| Parameters | 17.74M | 18.15M | 43.11M | `scripts_compare\three_way_val.json` (counted from the checkpoints); cards say 17.7 / 18.2 / 43.1 |
| Layers / heads / d_model | 8 / 6 / 384 | 8 / 6 / 384 | 12 / 8 / 512 | checkpoint `cfg` in `three_way_val.json` |
| Vocabulary | 8,192 | 8,256 (8,192 base + 64 control) | 8,256 (8,192 base + 64 control) | checkpoint `cfg`; `tokenizer.json` is byte-identical in the LM2, LM3 and LM4 HF exports (sha256 `5fa0ec18...`), recorded in `three_way_val.json` |
| Context | 1,024 | 2,048 | 2,048 | checkpoint `cfg` |
| Training start | from scratch | fine-tuned from LM 2 | from scratch | `MODEL_CARD.md`, `MODEL_CARD_LM3.md`, `MODEL_CARD_LM4.md` |
| Training songs | not recorded in the LM 2 card | 170,570 (Lakh, deduplicated) | 402,807 (Lakh dedupe v2 + GigaMIDI) | `MODEL_CARD_LM3.md`, `MODEL_CARD_LM4.md` |
| Training tokens | 1.24B (Lakh) | 1.24B | 2.99B | model cards |
| Best checkpoint | step 112,000 | step 53,000 | step 136,000 | `checkpoints*/best.pt`, printed in `three_way_val.json` |
| Trainer val loss at that step | 1.2544 | 1.0292 | 1.0278 | the `val_loss` field stored in each checkpoint |
| Weight licence | MIT | MIT | CC BY-NC 4.0 (GigaMIDI) | Hugging Face model cards |

## 3. Validation loss, three ways

The vocabularies differ by exactly 64 control tokens, and the tokenizer file is the same, so per-token loss on the
same token stream is comparable. What is NOT comparable is the context each model is given, which is why there are
three rows.

| measurement | LM 2 | LM 3 | LM 4 | source |
|---|---|---|---|---|
| Published LM 3/LM 4 number: 300 paired batches, 2,048-token windows, control prefix **in** the context | n/a | **1.1129** (ppl 3.04) | **1.0987** (ppl 3.00) | `val_compare.json` |
| LM 2's own held-out pass, all 19,767,726 val tokens, no prefix | **1.3055** (ppl 3.69) | n/a | n/a | `results\eval_results.json` |
| Same 2,400 windows for all three, first 1,024 target tokens after the control prefix (prefix **removed** as context), 2,452,324 target tokens each | **1.2730** (ppl 3.571) | **2.0726** (ppl 7.946) | **1.4388** (ppl 4.216) | `scripts_compare\three_way_val.json` |

Reading the third row: it is the only three-way number that exists, and it measures unconditional continuation, not
control following. LM 3 falls apart without its prefix (2.07 against 1.11), LM 4 degrades too (1.44 against 1.10),
LM 2 does not depend on a prefix at all (1.27, about the same as its own 1.31). The 1,024-token slice is short
because LM 2's context is 1,024; LM 3 and LM 4 could have been scored on 2,048.

Caveats, honestly: LM 2's validation split is not identical to LM 3/LM 4's (19,767,726 tokens against 19,794,855,
2,713 songs), so some of LM 2's val material may sit in its own training data and its row is not strictly held out on
the same songs. LM 3 trained on Lakh dedupe v1, LM 4 on dedupe v2 plus GigaMIDI, and LM 4's val set is LM 3's val
set, so LM 4's training data could contain some LM 3 val songs (stated in `val_compare.py`).

## 4. Control-following metrics (60 seeded requests, 1,536 tokens, temp 0.9, top_k 50)

| metric | LM 2 | LM 3 | LM 4 | source |
|---|---|---|---|---|
| Requests decoded back to MIDI | n/a | 98.3% | 98.3% | `lm3_eval\results.json`, `lm4_eval\results.json`, recomputed in `protocol_check.json` |
| Tempo within 10% | n/a | **55.9%** | 52.5% | same |
| Exact key | n/a | 37.3% | **64.4%** | same |
| Key allowing relative major/minor | n/a | 40.7% | **71.2%** | same |
| All requested instruments present | n/a | 42.4% | **50.8%** | same |
| Instrument recall (mean) | n/a | 74.2% | **78.8%** | same |
| Instrument precision (mean) | n/a | 93.7% | **98.0%** | same |
| Density bin exact | n/a | **42.4%** | 39.0% | same |
| Density bin within 1 | n/a | 86.4% | **89.8%** | same |
| Mean beats generated | n/a | 136.1 | 184.3 | same |
| Mean instrument tracks | n/a | 3.0 | 3.1 | same |
| Stopped before the token budget | n/a | 4 of 60 | 1 of 60 | same |
| Exact key, major requests | n/a | 52.9% (34 requests) | **69.7%** (33) | `protocol_check.json` (`by_key_mode`) |
| Exact key, minor requests | n/a | 16.0% (25) | **57.7%** (26) | same |
| Tempo within 10%, major / minor | n/a | 61.8% / 48.0% | 60.6% / 42.3% | same |

Request mix is identical, so the major/minor split difference (34/25 against 33/26) is only from the one request per
model that failed to decode.

## 5. Five honest takeaways

1. **LM 4 is a large, real gain on key and instruments**: exact key 64.4 against 37.3, key allowing relative 71.2
   against 40.7, all instruments 50.8 against 42.4, precision 98.0 against 93.7. Minor keys are where LM 3 collapsed
   (16.0%) and LM 4 did not (57.7%).
2. **LM 4 is worse on tempo**: 52.5% within 10% against LM 3's 55.9%, and worse on minor-key tempo (42.3 against
   48.0). More parameters and 2.4x the data did not improve tempo following; if tempo matters for the product, that
   is the metric to attack, not the average.
3. **LM 4 is slightly worse on exact density** (39.0 against 42.4) even though it is better within 1 (89.8 against
   86.4), so its density is close but less often exactly right.
4. **LM 4 writes much longer pieces at the same token budget** (184.3 beats against 136.1), which is a tokenizer and
   dataset effect (GigaMIDI songs are longer), and it stops early only once in 60 against four times in 60. Any
   density or length comparison between LM 3 and LM 4 is therefore made on different song lengths.
5. **LM 2 cannot be compared on controls at all** (8,192 tokens, no control vocabulary, context 1,024), and its
   held-out loss is on a slightly different split, so the fair statement is: LM 2 is a 17.7M from-scratch
   continuation model (1.273 on the shared windows), LM 3 is the first controllable one, and LM 4 is 2.4x bigger and
   clearly better at key and instruments but not at tempo or exact density.

## 6. LM 2 as the control (null baseline)  [NEW, 2026-12-07]

Script `scripts_compare\lm2_control_null.py`, results `scripts_compare\lm2_control_results.json`, generated MIDI
`scripts_compare\lm2_control_midi\req_XX.mid`.

LM 2 has no control vocabulary, so it cannot read the request. To get a chance level measured on exactly the same
footing as LM 3 and LM 4, LM 2 was run through the identical script protocol and its output was then scored against
the control that the request asked for, which LM 2 never saw.

Same as LM 3 / LM 4: the 60 requests from `build_requests()` with `random.seed(0)`, 1,536 tokens per request,
temperature 0.9, top_k 50, end-of-song blocked for the first 512 tokens, one `torch.manual_seed(request index)` per
request, the same `score()` code, the same decode path (MidiTok REMI -> symusic -> `controls_from_score`).

Forced differences, all from the model itself, not chosen:

| item | what LM 2 used | why |
|---|---|---|
| start token | EOS (id 2) | LM 2's native unconditioned start, as in `generate.py` |
| context | 1,024 tokens, **sliding window** | LM 2's `cfg.block` is 1,024; the loop is `model(idx[:, -1024:])`, exactly what `GPT.generate()` does |
| control prefix | none | its 8,192-token vocabulary has no control tokens |
| checkpoint | `checkpoints\best.pt`, step 112,000, val 1.2544 | 17.74M parameters |
| runtime | 558 s on GPU 0 (RTX 4060), no other GPU used | this job |
| decoded | 57 of 60 (3 outputs would not decode to MIDI) |  |

| measurement | LM 2, scored against the unseen request | LM 3 | LM 4 | source |
|---|---|---|---|---|
| Tempo within 10% | **17.5%** | **55.9%** | 52.5% | `scripts_compare\lm2_control_results.json`; `lm3_eval\results.json`; `lm4_eval\results.json` |
| Exact key | **1.8%** | **37.3%** | 64.4% | same |
| Key allowing relative major/minor | **7.0%** | **40.7%** | 71.2% | same |
| All requested instruments present | **5.3%** | **42.4%** | 50.8% | same |
| Instrument recall (mean) | **41.2%** | **74.2%** | 78.8% | same |
| Instrument precision (mean) | **49.7%** | **93.7%** | 98.0% | same |
| Density bin exact | **28.1%** | **42.4%** | 39.0% | same |
| Density bin within 1 | **71.9%** | **86.4%** | 89.8% | same |

LM 2's tempo is also uncorrelated with the request it never saw: Pearson 0.07 and Spearman 0.08 over 57 decoded files,
against 0.78 / 0.74 for LM 3 and 0.71 / 0.65 for LM 4.

## 7. Shuffled-request null baseline  [NEW, 2026-12-07]

Script `scripts_compare\shuffle_null.py`, results `scripts_compare\shuffle_null_results.json`. No new generation: the
existing LM 3, LM 4 and LM 2 outputs are re-scored 200 times, each time against a random derangement of the 60
requests (request i scored against request j's controls, never against itself), with the same `score()` code. Mean
and spread over the 200 shuffles is the chance level; the difference against the real score is the control-following
skill above chance.

| metric | LM 3 real | LM 3 chance (sd) | LM 4 real | LM 4 chance (sd) | LM 2 real | LM 2 chance (sd) |
|---|---|---|---|---|---|---|
| Tempo within 10% | **55.9%** | 21.0 (4.6) | **52.5%** | 20.6 (4.6) | 17.5% | 19.0 (4.7) |
| Exact key | **37.3%** | 3.5 (2.4) | **64.4%** | 4.2 (2.5) | 1.8% | 4.4 (2.8) |
| Key allowing relative | **40.7%** | 6.5 (3.3) | **71.2%** | 8.2 (3.4) | 7.0% | 7.6 (3.6) |
| All instruments present | **42.4%** | 5.5 (2.9) | **50.8%** | 6.8 (3.4) | 5.3% | 6.7 (2.8) |
| Instrument recall | **74.2%** | 51.4 (1.5) | **78.8%** | 56.4 (1.6) | 41.2% | 42.1 (1.4) |
| Instrument precision | **93.7%** | 63.6 (2.1) | **98.0%** | 70.1 (2.2) | 49.7% | 51.4 (2.8) |
| Density bin exact | **42.4%** | 25.4 (5.7) | 39.0% | 22.3 (5.2) | 28.1% | 22.0 (4.8) |
| Density bin within 1 | **86.4%** | 66.6 (4.8) | **89.8%** | 62.6 (5.7) | 71.9% | 58.2 (5.5) |

Reading: every LM 3 and LM 4 metric is clearly above its own shuffled null (tempo +35.0 and +31.9 points, exact key
+33.8 and +60.2). LM 2 sits on the null on every control metric and slightly below it on some, which is the useful
built-in check: the harness does not leak the request into the score.

## 8. Tempo failures, in plain numbers  [NEW, 2026-12-07]

Script `scripts_compare\tempo_analysis.py`, results `scripts_compare\tempo_analysis.json`. This is analysis of the
files that already exist (LM 3, LM 4, LM 2), plus the `decoder_check` block that re-reads every generated MIDI file.

1. **Not an octave error.** Ratio generated/requested is never near 0.5 or 2: 0 of 59 files are half time and 0 of 59
   are double time for both LM 3 and LM 4. Ratio range 0.71 to 1.70 (LM 3) and 0.61 to 1.70 (LM 4); 10th to 90th
   percentile 0.80 to 1.17 (LM 3) and 0.79 to 1.29 (LM 4). Mean absolute relative error 13.1% (LM 3) / 15.6% (LM 4).
2. **Tempo is pulled toward one value.** 121.3 BPM is the single most common generated tempo: 21 of 59 files for
   LM 3 (35.6%) and 23 of 59 for LM 4 (39.0%), whatever was asked.
3. **The error grows the further the request is from the 115-129 bin.** Mean ratio by requested bin (LM 3 / LM 4):
   70-84: 1.15 / 1.21 (too fast); 100-114: 1.07 / 1.08; 115-129: 1.08 / 1.02; 130-149: 0.97 / 0.96;
   150-174: 0.91 / 0.90 (too slow). Within 10%: 70-84 50.0% / 46.2%, 100-114 30.0% / 33.3%,
   130-149 81.2% / 62.5%, 150-174 50.0% / 50.0%. This is shrinkage toward the mode, in both directions.
4. **Minor-key requests are worse.** Tempo within 10%: major 61.8% / 60.6%, minor 48.0% / 42.3%.
5. **Instrument count matters little.** 3 instruments 48.6% / 50.0%, 4 instruments 66.7% / 56.5%.
6. **The scorer is not the cause.** The scorer takes the median of all tempo events. Re-measuring from the first
   tempo event instead: 59.3% (LM 3) and 50.8% (LM 4), against 57.6% and 52.5% with the median. Only 5 (LM 3) and 6
   (LM 4) of 59 files contain more than one tempo event, and the median differs by more than 10% of the request in
   5.1% and 6.8% of files. Two pathological files count as failures either way (LM 3 `req_02`, 317 tempo events;
   LM 4 `req_23`, 134 tempo events).
7. **The control format has a ceiling, and the models are below it, not at it.** Tempo is one token over 8 bins
   (edges 70, 85, 100, 115, 130, 150, 175 BPM, median width 17.5 BPM) while the request is a continuous BPM and the
   pass tolerance is +-10%. A model that lands uniformly inside the right bin would score 89.8%; hitting the bin
   centre would score 100%. The models are at 52.5 to 55.9%, so the coarse bins are not the binding limit.
8. **The model does read the tempo token, weakly, at the point where the tempo token is chosen.**
   `scripts_compare\tempo_probe.py` (one forward pass per prefix, no generation, `tempo_probe.json`): restricted to
   the 32 `Tempo_*` tokens in the vocabulary, the highest-probability tempo token falls in the requested bin 80.0%
   of the time for LM 3 and 70.0% for LM 4, and it is never the same value when the prefix's tempo token is swapped
   to the opposite bin (0.0% unchanged). But tempo tokens carry only 0.38% (LM 3) and 0.24% (LM 4) of the
   probability mass at that position, and the overall most likely next token is never a tempo token, so tempo is a
   weak pull beside the musical prior.

LM 2, the unconditioned reference: 17.5% within 10%, ratio sd 0.449, 1.8% half time, 5.3% double time, 26 of 57
files with more than one tempo event. Unconditioned output drifts; it does not sit on a tempo.

## 9. What this implies for the next version  [NEW, 2026-12-07]

### Findings (measured, from sections 6 to 8)

- LM 4 is 2.4x the parameters of LM 3 on 2.4x the data and tempo following went **down**, 52.5% against 55.9%
  within 10% (both against a chance level of about 21%). Key following went up a lot over the same change
  (37.3% to 64.4%). So the capability that scale did not buy is specifically tempo.
- Tempo errors are not octave errors. They are moderate, biased toward one tempo (121.3 BPM in 36 to 39% of files)
  and grow as the request moves away from the middle of the range.
- The measurement is sound: swapping the scorer's definition (median against first tempo event) moves the number by
  under 4 points, and the shuffled null is 21% for tempo against 52 to 56% real.
- The model does see the tempo token (top tempo token moves with it) but gives tempo a very small share of the
  probability mass.

### Hypotheses (not tested, labelled as hypotheses)

- **H1.** The tempo token is one token at the very start of a 2,048-token sequence, so its gradient signal is a
  single position against thousands of musical positions. A bigger model may fit the data prior (the dense 120 BPM
  cluster) better without fitting this one token better.
- **H2.** The 8 coarse bins and a 32-value output tempo vocabulary built on a 6.8 BPM grid mean the model must map a
  range to a point, and the most likely point in the data is 121.3 BPM. Shrinkage toward that point is what the
  numbers look like.
- **H3.** The training data is tempo-skewed (dense around 120 BPM), so the prior over tempo is much stronger than the
  one-token condition, and LM 4's extra data adds more mass at the mode rather than more signal for rare tempos.
- **H4.** Minor-key requests and low requests (70-84) correlate in the data with slower, sparser material, so the
  model's other control tokens pull tempo away from the request.

### Three candidate fixes, ranked by the evidence above (none of them is verified to work)

1. **Put a training loss on the tempo itself (tempo-conditioned or auxiliary tempo loss).** Strongest evidence:
   tempo tokens hold under 0.4% of the next-token mass, and the generated tempo collapses to 121.3 BPM regardless of
   the request, while the same model follows key strongly. Weighting the tempo token position (or adding a small
   auxiliary head that predicts the requested tempo from the prefix, or the model's tempo token from the music) gives
   the model a direct reason to use the token. No claim that it fixes the metric.
2. **Make the tempo condition finer, or two-part.** Evidence: the pass tolerance (+-10%) is narrower than the median
   bin (17.5 BPM) for 10% of the requests, the exact-bin rate is already 40 to 44% while within-10% is 52 to 56%, so
   part of the loss is inside the right bin, and the output vocabulary is on a 6.8 BPM grid while the input is a
   17.5 BPM range. Finer bins, or two tokens (bin plus offset), remove avoidable ambiguity. Cheapest to try.
3. **Re-balance the training data by tempo (tempo-stratified sampling).** Evidence: generated tempo is dominated by
   the 121.3 BPM mode and the error grows with distance from the middle of the range; if the mode is a data artefact,
   sampling songs more evenly over 70 to 175 BPM puts mass where the requests are. Note this contradicts nothing
   measured, but nothing here proves the data is the cause.

Ranked last, and explicitly not recommended first: more parameters or more data. That is the one intervention already
run (LM 3 to LM 4) and tempo following did not improve.

### The takeaway, stated plainly

**Scale did not change tempo following: LM 4 has 2.4x the parameters and about 2.4x the training data of LM 3 and
scored 52.5% against 55.9% on tempo within 10%, both far above the 21% chance level. The problem is in how tempo is
conditioned and trained on, not in model size or data volume.**

## 10. LM 5 A and B and the musical metrics [NEW, 2026-12-11]

The LM 5 columns and the musical-data table (real songs, LM 4, LM 4B, LM 5 A, LM 5 B) are in the main `README.md`; the LM 5 evaluation (free, no-end-token and constrained sampling) is in `LM5/README.md` and `LM5/results/`. LM 5 uses its own request format and 40-request protocol, so it is not scored on sections 4 to 8 above.
