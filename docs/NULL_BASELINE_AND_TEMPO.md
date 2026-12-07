# LM 2 as a control, and the tempo failure analysis

Written 2026-12-07. Companion to `COMPARISON_LM2_LM3_LM4.md` (sections 6 to 9 hold the same numbers in the full
comparison). Everything here comes from a result file named next to it; no number is estimated.

## 1. Why LM 2 is a control

LM 2 has no control vocabulary (its vocabulary is the base 8,192 tokens, LM 3 and LM 4 add 64 control tokens), so it
cannot read a request. That makes it the null baseline Stavion asked for: run it through the same protocol, score its
unconditioned output against the request it never saw, and the score is chance level for a model that knows nothing
about the request. A second, cheaper null re-scores the LM 3 and LM 4 outputs against shuffled requests.

## 2. Protocol (scripts in `eval/`)

`eval/lm2_control_null.py` -> `eval/lm2_control_results.json`, MIDI in `scripts_compare/lm2_control_midi/` in the
working tree. LM 2 checkpoint `checkpoints/best.pt`, step 112,000, val 1.2544, 17.74M parameters.

Same as LM 3 and LM 4: the 60 requests from `build_requests()` with `random.seed(0)` (70 to 175 BPM, key, 3 or 4
instrument families, density bin), 1,536 tokens per request, temperature 0.9, top_k 50, end-of-song blocked for the
first 512 tokens, `torch.manual_seed(request index)` per request, the same `score()` code and the same decode path
(MidiTok REMI -> symusic -> `controls_from_score`).

Forced differences, because of the model:

| item | LM 2 | note |
|---|---|---|
| start token | EOS (id 2) | LM 2's native unconditioned start, as used by `LM2/generate.py` |
| context | 1,024 tokens, sliding window | LM 2's `cfg.block` is 1,024; the loop is `model(idx[:, -1024:])`, which is what `GPT.generate()` does |
| control prefix | none | no control tokens exist in its vocabulary |
| runtime | 558 s on GPU 0 (RTX 4060) | 60 requests |
| decoded | 57 of 60 | 3 outputs could not be decoded to MIDI |

## 3. Result: LM 2 is at chance on every control metric

Column 2 is LM 2 scored against the request it never saw (its null baseline). Column 3 is the shuffled-request
chance level (`eval/shuffle_null.py`, 200 derangements of the same outputs, no new generation). LM 3 and LM 4 are the
published 60-request numbers.

| metric | LM 2 (no controls) | shuffled chance | LM 3 | LM 4 |
|---|---|---|---|---|
| Tempo within 10% | 17.5% | 19.0% | 55.9% | 52.5% |
| Exact key | 1.8% | 4.4% | 37.3% | 64.4% |
| Key allowing relative | 7.0% | 7.6% | 40.7% | 71.2% |
| All instruments present | 5.3% | 6.7% | 42.4% | 50.8% |
| Instrument recall | 41.2% | 42.1% | 74.2% | 78.8% |
| Instrument precision | 49.7% | 51.4% | 93.7% | 98.0% |
| Density bin exact | 28.1% | 22.0% | 42.4% | 39.0% |
| Density bin within 1 | 71.9% | 58.2% | 86.4% | 89.8% |

LM 2's tempo is also uncorrelated with the unseen request (Pearson 0.07, Spearman 0.08 over 57 files, against 0.78 /
0.74 for LM 3 and 0.71 / 0.65 for LM 4). LM 2 scores at or slightly below the shuffled chance on the control metrics,
which is what a null should do, and confirms the harness does not leak the request.

Skill above chance: tempo +35.0 points (LM 3) and +31.9 (LM 4), exact key +33.8 and +60.2, all instruments +36.9 and
+44.0, density within 1 +19.9 and +27.2.

## 4. Tempo: what actually fails (`eval/tempo_analysis.py` -> `eval/tempo_analysis.json`)

Analysis of the files that already exist for LM 3 (59 decoded), LM 4 (59) and LM 2 (57).

| | LM 3 | LM 4 | LM 2 |
|---|---|---|---|
| within 5% / 10% / 15% | 18.6 / 55.9 / 69.5% | 20.3 / 52.5 / 62.7% | 10.5 / 17.5 / 28.1% |
| exact tempo bin | 44.1% | 40.7% | 14.0% |
| ratio generated/requested, mean (sd) | 1.018 (0.18) | 1.023 (0.218) | 1.041 (0.449) |
| ratio 10th to 90th percentile | 0.80 to 1.17 | 0.79 to 1.29 | 0.58 to 1.62 |
| half time (0.45 to 0.55) | 0% | 0% | 1.8% |
| double time (1.8 to 2.2) | 0% | 0% | 5.3% |
| mean absolute relative error | 13.1% | 15.6% | 33.3% |
| Spearman requested vs generated | 0.739 | 0.645 | 0.082 |
| most common generated tempo | 121.3 BPM (21/59) | 121.3 BPM (23/59) | 121.3 BPM (8/57) |

1. Errors are not octave errors. Nothing sits at half or double time for LM 3 and LM 4.
2. Tempo collapses toward one value, 121.3 BPM, in 36% (LM 3) and 39% (LM 4) of files.
3. Error grows with distance from the middle of the range. Mean ratio for requests of 70 to 84 BPM: 1.15 (LM 3) /
   1.21 (LM 4). For 150 to 174 BPM: 0.91 / 0.90. Within 10%: 50.0 / 46.2% at 70 to 84, 30.0 / 33.3% at 100 to 114,
   81.2 / 62.5% at 130 to 149.
4. Minor requests are worse: 48.0% / 42.3% against 61.8% / 60.6% for major.
5. Instrument count has little effect: 3 instruments 48.6 / 50.0%, 4 instruments 66.7 / 56.5%.

### Is it the model ignoring the token, or the scorer mis-measuring tempo?

- The scorer takes the median of all tempo events (`controls_from_score` in `LM3/lm3_vocab.py`). Re-measuring the
  same files from their first tempo event: 59.3% (LM 3) and 50.8% (LM 4), against 57.6% and 52.5% with the median.
  Only 5 (LM 3) and 6 (LM 4) of 59 files have more than one tempo event. Two files are pathological and fail either
  way (LM 3 `req_02` with 317 tempo events, LM 4 `req_23` with 134). **The scorer is not the cause.**
- Tempo in the prefix is one token over 8 bins with edges 70, 85, 100, 115, 130, 150, 175 BPM (median bin width
  17.5 BPM), while the requested BPM is continuous and the tolerance is +-10%. A model landing anywhere inside the
  correct bin would score 89.8%; hitting the bin centre would score 100%. **The coarse bin is a ceiling, but the
  models are far below it, so it is not the binding limit.**
- `eval/tempo_probe.py` (one forward pass per prefix, no generation): restricted to the 32 `Tempo_*` tokens in the
  vocabulary, the most probable tempo token falls in the requested bin 80.0% (LM 3) and 70.0% (LM 4) of the time, and
  it never stays the same when the prefix's tempo token is swapped to the opposite bin. **The model does read the
  token**, but tempo tokens carry only 0.38% (LM 3) and 0.24% (LM 4) of the probability mass at that position and the
  overall most likely next token is never a tempo token. Tempo is a weak pull beside the musical prior.

## 5. What this implies for the next version

Findings: scale did not change tempo following (2.4x parameters and about 2.4x data, 52.5% against 55.9%, chance
about 21%), while key followed scale strongly (37.3% to 64.4%). The failures are moderate, biased toward 121.3 BPM
and grow with distance from the middle of the range; they are not octave errors and not a measurement artefact.

Hypotheses (not tested): one control token at the start of a 2,048-token sequence has a tiny share of the gradient
(H1); a 17.5 BPM range has to be mapped to a 6.8 BPM output grid and the most likely point is 121.3 BPM (H2); the
training data is tempo-skewed around 120 BPM, so more data adds mass at the mode (H3); minor and slow requests may be
pulled by other control tokens (H4).

Candidate fixes, ranked by the evidence, none verified to work:

1. A loss on the tempo itself (weight the tempo token position, or add an auxiliary tempo-prediction loss). The
   evidence: tempo tokens hold under 0.4% of the next-token mass and the output collapses to 121.3 BPM even though
   the model demonstrably reads the token.
2. Finer or two-part tempo conditioning (bin plus offset, or 16 bins). The evidence: the +-10% window is narrower
   than the median bin for 10% of requests, exact-bin (40 to 44%) is well below within-10% (52 to 56%), and the input
   says 17.5 BPM where the output vocabulary is a 6.8 BPM grid. Cheapest to try.
3. Tempo-stratified data sampling. The evidence: the generated tempo distribution has a strong mode at 121.3 BPM and
   the error grows with distance from the middle of the range; if the mode is a data artefact, sampling songs evenly
   over 70 to 175 BPM puts training mass where the requests are. Nothing measured proves the data is the cause.

Not recommended first: more parameters or more data. That is the intervention already run (LM 3 to LM 4) and tempo
following did not improve.
