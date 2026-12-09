# Why only ~50% of LM4 requests get all requested instrument families

Read-only analysis of the LM4 eval outputs. Script: `diag_instruments.py`, raw numbers: `diag_instruments.json`. Nothing outside those two files plus this report was written. Inferences are labelled **(inference)**.

## Setup facts read from the code

- `lm3_vocab.FAMILIES` is a fixed 17-family list; **DRUMS is last**. `request()` re-sorts the asked instruments into that order, so the prefix is always `tempo, timesig, key, instr..., density, CTRL_END` and there is no count token (set size is implicit in where density/CTRL_END falls).
- `controls_from_score` maps a track to `FAMILIES[program // 8]`, or `DRUMS` if `is_drum`, and lists the families in FAMILIES order.
- `eval_lm4.build_requests()` draws: tempo uniform(70,175), key random from 47, `instruments = ['DRUMS','Bass'] + random.sample(OTHERS, random.choice([1,2]))` with OTHERS = Piano, Guitar, Strings, SynthPad, SynthLead, Organ, Brass, density uniform 1-4. So every request asks for exactly **3 or 4** families, DRUMS and Bass always, and only 7 families are ever requested as extras (10 of the 17 families are never requested).

## 1. Per-family miss rates

### Pooled (lm4_eval + lm4_tempo_eval + lm4_tempo_eval_latest, 179 requests)

| family | asked | present | missed | miss rate |
|---|---|---|---|---|
| DRUMS | 179 | 140 | 39 | 21.8% |
| Bass | 179 | 153 | 26 | 14.5% |
| SynthLead | 42 | 31 | 11 | 26.2% |
| Piano | 42 | 31 | 11 | 26.2% |
| Brass | 41 | 20 | 21 | 51.2% |
| Organ | 36 | 25 | 11 | 30.6% |
| Guitar | 35 | 32 | 3 | 8.6% |
| Strings | 30 | 27 | 3 | 10.0% |
| SynthPad | 24 | 15 | 9 | 37.5% |

All-requested-present: 85/179 = 47.5%.  Requests with >=1 unrequested family in the output: 8 (4.5%), families: {'Brass': 3, 'Reed': 2, 'Strings': 1, 'ChromPerc': 1, 'Guitar': 1, 'Organ': 1}. Records with no recoverable asked set (skipped): 1. Undecoded requests: 0.

### lm4_eval (59 requests, all-present 50.8%, extra 6.8%)

| family | asked | present | missed | miss rate |
|---|---|---|---|---|
| DRUMS | 59 | 47 | 12 | 20.3% |
| Bass | 59 | 53 | 6 | 10.2% |
| SynthLead | 14 | 10 | 4 | 28.6% |
| Piano | 14 | 10 | 4 | 28.6% |
| Brass | 13 | 7 | 6 | 46.2% |
| Organ | 12 | 7 | 5 | 41.7% |
| Guitar | 11 | 10 | 1 | 9.1% |
| Strings | 10 | 8 | 2 | 20.0% |
| SynthPad | 8 | 3 | 5 | 62.5% |

### lm4_tempo_eval (60 requests, all-present 41.7%, extra 1.7%)

| family | asked | present | missed | miss rate |
|---|---|---|---|---|
| DRUMS | 60 | 47 | 13 | 21.7% |
| Bass | 60 | 49 | 11 | 18.3% |
| SynthLead | 14 | 9 | 5 | 35.7% |
| Brass | 14 | 5 | 9 | 64.3% |
| Piano | 14 | 9 | 5 | 35.7% |
| Organ | 12 | 9 | 3 | 25.0% |
| Guitar | 12 | 10 | 2 | 16.7% |
| Strings | 10 | 10 | 0 | 0.0% |
| SynthPad | 8 | 5 | 3 | 37.5% |

### lm4_tempo_eval_latest (60 requests, all-present 50.0%, extra 5.0%)

| family | asked | present | missed | miss rate |
|---|---|---|---|---|
| Bass | 60 | 51 | 9 | 15.0% |
| DRUMS | 60 | 46 | 14 | 23.3% |
| SynthLead | 14 | 12 | 2 | 14.3% |
| Brass | 14 | 8 | 6 | 42.9% |
| Piano | 14 | 12 | 2 | 14.3% |
| Organ | 12 | 9 | 3 | 25.0% |
| Guitar | 12 | 12 | 0 | 0.0% |
| Strings | 10 | 9 | 1 | 10.0% |
| SynthPad | 8 | 7 | 1 | 12.5% |

## 2. Miss rate by number of requested families

| n requested | requests | all present | misses | miss rate per family-slot |
|---|---|---|---|---|
| 3 | 108 | 63.9% | 51 | 15.7% |
| 4 | 71 | 22.5% | 83 | 29.2% |

Request size histogram: {3: 108, 4: 71} (build_requests only ever makes 3 or 4).

## 3. Which families miss: last-in-prefix vs specific families, and unrequested extras

Prefix position (1 = first instrument token, DRUMS is always the last one):

| prefix position | asked | missed | miss rate |
|---|---|---|---|
| 1 | 179 | 36 | 20.1% |
| 2 | 179 | 32 | 17.9% |
| 3 | 179 | 48 | 26.8% |
| 4 | 71 | 18 | 25.4% |

Distance from the end of the prefix (1 = last instrument token):

| position from end | asked | missed | miss rate |
|---|---|---|---|
| 1 | 179 | 39 | 21.8% |
| 2 | 179 | 44 | 24.6% |
| 3 | 179 | 28 | 15.6% |
| 4 | 71 | 23 | 32.4% |

- Requests missing 2+ families at once: 33 of 179.
- Requests where the miss came together with an unrequested family in the same output: 5 (2.8%).
- Most common missed sets: {'Brass': 16, 'DRUMS': 14, 'Bass+DRUMS': 9, 'Bass': 9, 'SynthPad': 6, 'SynthLead+DRUMS': 6, 'Piano': 6, 'Organ': 6}
- Set sizes: mean asked 3.4 vs mean got 2.7; got size histogram {1: 19, 2: 39, 3: 100, 4: 19, 5: 2}.
- Reading: the miss rate is nearly flat across prefix position (DRUMS is always the last instrument token and is not the worst family), but it varies by more than 5x across families (Brass worst, Guitar/Strings best). So misses are driven by which family is asked for, not by where it sits in the prefix.

## 4. Token position of first appearance (inject runs, bodies decoded to base tokens)

Tokenizer: 129 Program_* tokens, ids -1..127; vocab size 8192. Program_N -> family: N = -1 (miditok's percussion marker) or N>=128 = DRUMS, else FAMILIES[N//8] (same rule as controls_from_score). A family counts as present only if a pitch token follows its Program token. Index = 0-based token id position in all_ids (2 injected opener ids included).

### lm4_inject_eval_tempo

Instrument follow-through: all-present 40.0% of 60 requests, extras 10.0%.

| family | asked | present | missed | miss rate |
|---|---|---|---|---|
| Bass | 60 | 45 | 15 | 25.0% |
| DRUMS | 60 | 44 | 16 | 26.7% |
| SynthLead | 14 | 13 | 1 | 7.1% |
| Brass | 14 | 7 | 7 | 50.0% |
| Piano | 14 | 10 | 4 | 28.6% |
| Organ | 12 | 9 | 3 | 25.0% |
| Guitar | 12 | 11 | 1 | 8.3% |
| Strings | 10 | 6 | 4 | 40.0% |
| SynthPad | 8 | 6 | 2 | 25.0% |

Bodies decoded: 60 ({'all_ids<BASE (incl. injected opener)': 60}), program tokens total 42367. Token-derived family set agrees with the score-derived set in 60/60 bodies.

First-appearance token index of every requested family that was present (n=151):

| stat | tokens (of 1536) |
|---|---|
| min | 1 |
| p25 | 2.0 |
| median | 5.0 |
| p75 | 20.0 |
| p90 | 191.0 |
| p95 | 328.0 |
| max | 1342 |

- First appearing after token 512: **4.0%**
- First appearing after token 1000: **1.3%**
- First appearing after token 1300: **0.7%**
- Last requested family that did appear: median first index 22.0, p90 425.1, 1.7% only after token 1300
- Body length: median 1537.0 tokens (min 557, max 1538); ended early (before 1536/EOS) in 20 of 60 bodies (33.3%)
- Missed families: n=53, median body length 1537.0 tokens, mean 1345.4, body ended early 43.4% of the time

Per-family first appearance:

| family | n present | median idx | p90 idx |
|---|---|---|---|
| Bass | 45 | 6.0 | 178.2 |
| DRUMS | 44 | 8.5 | 376.5 |
| SynthLead | 13 | 2.0 | 6.2 |
| Guitar | 11 | 7.0 | 25.0 |
| Piano | 10 | 2.0 | 52.6 |
| Organ | 9 | 7.0 | 217.6 |
| Brass | 7 | 2.0 | 93.2 |
| Strings | 6 | 12.5 | 78.5 |
| SynthPad | 6 | 7.5 | 43.0 |

### lm4_inject_eval_lm4

Instrument follow-through: all-present 38.3% of 60 requests, extras 6.7%.

| family | asked | present | missed | miss rate |
|---|---|---|---|---|
| DRUMS | 60 | 43 | 17 | 28.3% |
| Bass | 60 | 43 | 17 | 28.3% |
| SynthLead | 14 | 11 | 3 | 21.4% |
| Brass | 14 | 8 | 6 | 42.9% |
| Piano | 14 | 10 | 4 | 28.6% |
| Organ | 12 | 8 | 4 | 33.3% |
| Guitar | 12 | 9 | 3 | 25.0% |
| Strings | 10 | 8 | 2 | 20.0% |
| SynthPad | 8 | 4 | 4 | 50.0% |

Bodies decoded: 60 ({'all_ids<BASE (incl. injected opener)': 60}), program tokens total 44670. Token-derived family set agrees with the score-derived set in 60/60 bodies.

First-appearance token index of every requested family that was present (n=144):

| stat | tokens (of 1536) |
|---|---|
| min | 1 |
| p25 | 2.0 |
| median | 6.0 |
| p75 | 17.2 |
| p90 | 181.4 |
| p95 | 463.6 |
| max | 1196 |

- First appearing after token 512: **4.2%**
- First appearing after token 1000: **2.8%**
- First appearing after token 1300: **0.0%**
- Last requested family that did appear: median first index 15.5, p90 480.6, 0.0% only after token 1300
- Body length: median 1537.0 tokens (min 848, max 1538); ended early (before 1536/EOS) in 6 of 60 bodies (10.0%)
- Missed families: n=60, median body length 1537.0 tokens, mean 1503.3, body ended early 13.3% of the time

Per-family first appearance:

| family | n present | median idx | p90 idx |
|---|---|---|---|
| Bass | 43 | 10.0 | 145.0 |
| DRUMS | 43 | 11.0 | 183.4 |
| SynthLead | 11 | 2.0 | 7.0 |
| Piano | 10 | 2.0 | 47.5 |
| Guitar | 9 | 3.0 | 67.8 |
| Strings | 8 | 2.0 | 285.6 |
| Organ | 8 | 14.0 | 729.8 |
| Brass | 8 | 5.0 | 31.2 |
| SynthPad | 4 | 6.0 | 30.6 |

## 5. How the requested sets are drawn, and how common they are in training

- `build_requests()`: DRUMS + Bass always, plus 1-2 sampled from 7 others (Piano, Guitar, Strings, SynthPad, SynthLead, Organ, Brass); tempo uniform 70-175 BPM, key uniform over 47 keys, density uniform 1-4, seed 0. Size 3 with p=0.5, size 4 with p=0.5. No request ever asks for 2 or 5+ families, 8 of the 17 families (ChromPerc, Ensemble, Reed, Pipe, SynthFX, Ethnic, Percussive, SFX) are never requested at all, and Strings/SynthPad only ever appear as the single extra in a few requests.
- Training-set frequency of each requested set / family: **skipped**. The only precomputed control dump is `D:\Datasets\lakh\tokens_lm4\controls_train.jsonl` (one controls dict per training song, written by prep_lm4.py; `lm4_tempo_songinfo.npz` only holds tempo bin and tempo-event counts, no instruments). D: is outside the folders this job may read, so it was refused. To get the numbers, the same script needs read access to that jsonl (or a small in-repo job that streams it and writes family/set shares).
- Indirect prior from the extraction stats (`lm4_extract_summary.json`): of 2,136,218 files scanned, 1,285,912 were skipped as drums-only and 232,912 songs were written, so the training corpus is heavily melodic; single-instrument drums-only songs were deliberately excluded.

## 6. How training conditions on instruments

- `train_lm4.batch()` builds `Y` with `Y[:pl-1] = -100`, and `lm4_loss` is `F.cross_entropy(..., ignore_index=-100)`. So **every control token is masked out of the loss**; only the last prefix token (CTRL_END) is trained to predict the first body token. The model is never asked to predict an instrument token, only to condition on it.
- The prefix is `[tempo, timesig, key, instrument tokens in FAMILIES order..., density, CTRL_END]`, a fixed-order, variable-length list with no count token. Instrument sets in training come from `controls_from_score(score)` of the file itself, so the conditioning list always matched its body exactly.
- 25% of training samples start at the song head (no crop offset), so positions right after CTRL_END are well represented. Generation blocks all control tokens and blocks EOS for the first 512 tokens; top_k 50, temperature 0.9, n_tokens 1536.

## Conclusion

1. Pooled all-present rate 47.5% over 179 requests. Request size dominates: all-present 63.9% when 3 families are asked vs 22.5% when 4 are, with the per-slot miss rate going 15.7% -> 29.2%.
2. Misses are family-specific, not positional: Brass 51.2%, SynthPad 37.5%, Organ 30.6%, SynthLead 26.2%, Piano 26.2%, DRUMS 21.8%, Bass 14.5%, Strings 10.0%, Guitar 8.6%, against a nearly flat prefix-position curve [20.1, 17.9, 26.8, 25.4]%.
3. Truncation at 1536 explains only a small part: present requested families first appear at median token 5.0 (p90 191.0), after token 1000 in 1.3% / 2.8% of cases and after 1300 in 0.7% / 0.0%; a missed family sits in a body of median 1537.0 tokens, and those bodies ended early 43.4% of the time vs 33.3% for all bodies of that run, so early stopping adds a little on top of plain omission but does not explain it.
4. Misses are omissions, not substitutions: outputs are usually smaller than the request (mean 3.4 asked vs 2.7 got; got sizes {1: 19, 2: 39, 3: 100, 4: 19, 5: 2}), and an unrequested family appears in only 4.5% of requests (2.8% pair a miss with an extra). (Inference) The root cause is weak conditioning by construction: every control token is masked from the loss (Y[:pl-1] = -100), the instrument set is a fixed-order variable-length list with no count token, and training only ever showed self-consistent (set == body) examples, so the model falls back on the training habit of emitting few families and drops the rarest asked family first (Brass, SynthPad, Organ), which is why 4-family requests pay the price.
