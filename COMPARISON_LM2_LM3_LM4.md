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
