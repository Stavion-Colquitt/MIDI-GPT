# MIDI post-process report (lm4_eval / lm4_tempo_eval)

Tool: `C:\Users\stavi\Projects\midi-lm\midi_postprocess.py`
Runtime: `py -3.12`, symusic 0.6.0, CPU only (`CUDA_VISIBLE_DEVICES=-1`, no GPU touched).
Date: 2026-12-09. Inputs and checkpoints were read only; nothing was written inside `lm4_eval`, `lm4_tempo_eval`, `lm4_tempo_eval_latest`, and no board or code change was made.

## Why locking the tempo is safe

In symusic, note data is stored in beats (ticks per quarter), not seconds. Replacing the whole tempo map with one fixed BPM therefore leaves every note start, end and duration tick identical; only playback speed changes. So tempo locking is a post-process applied to a finished file, not the model following a tempo. It repairs absolute BPM only; it cannot repair rhythmic content. Quantization snaps to a grid coarser than the native LM4 1/8-beat grid (steps_per_beat 4 = 16th notes, 2 = 8th notes).

## Exact commands

```
cd C:\Users\stavi\Projects\midi-lm
set CUDA_VISIBLE_DEVICES=-1

py -3.12 midi_postprocess.py lm4_eval lm4_eval_post\lock --lock-from-results lm4_eval\results.json --stats-out _stats\lm4_eval_lock.json
py -3.12 midi_postprocess.py lm4_eval lm4_eval_post\lock_q4 --lock-from-results lm4_eval\results.json --steps-per-beat 4 --stats-out _stats\lm4_eval_lock_q4.json
py -3.12 midi_postprocess.py lm4_eval lm4_eval_post\q2 --steps-per-beat 2 --stats-out _stats\lm4_eval_q2.json

py -3.12 midi_postprocess.py lm4_tempo_eval lm4_tempo_eval_post\lock --lock-from-results lm4_tempo_eval\results.json --stats-out _stats\lm4_tempo_eval_lock.json
py -3.12 midi_postprocess.py lm4_tempo_eval lm4_tempo_eval_post\lock_q4 --lock-from-results lm4_tempo_eval\results.json --steps-per-beat 4 --stats-out _stats\lm4_tempo_eval_lock_q4.json
py -3.12 midi_postprocess.py lm4_tempo_eval lm4_tempo_eval_post\q2 --steps-per-beat 2 --stats-out _stats\lm4_tempo_eval_q2.json

py -3.12 _pp_test.py      # single-file acceptance test
py -3.12 _pp_analyze.py   # independent read-back of every output file
```

Machine-readable results: `_stats\analysis.json` (plus one JSON per pass). Scratch test outputs: `_pp_test\`.

## Before vs after: measured tempo within 10% of asked

Measured tempo = median qpm of the tempo events re-read from the written MIDI file.

| Set | Files | Before (results.json `tempo_ok_10pct`) | After lock | After lock+q4 | q2 only |
|---|---|---|---|---|---|
| lm4_eval | 60 | 51.7% | 100.0% | 100.0% | 51.7% (tempo not locked) |
| lm4_tempo_eval | 60 | 63.3% | 100.0% | 100.0% | 61.7% (tempo not locked) |

Caveat: after locking, the output holds a single tempo event equal to the asked BPM, so the 100% is near-tautological. It confirms the lock lands exactly on the asked value for all 120 files; it is not a tempo-estimation accuracy claim. The q2 column differs slightly from "before" because `tempo_ok_10pct` in results.json is scored on the decoded `got.tempo` token, while this column re-reads the tempo map of the written file.

## Per set and pass

### lm4_eval (results.json step 136000, 60 requests, 60 files)

| Pass | Files | Failures | Tempo events before -> after | Notes in -> out | Onsets changed | Max shift | Duplicates removed | Lock-only ticks unchanged |
|---|---|---|---|---|---|---|---|---|
| lock | 60 | 0 | 969 -> 60 (1/file) | 45579 -> 45579 | 0 (0.00%) | 0 ticks / 0.00 beats | 0 | yes, all 60 files |
| lock_q4 (16th) | 60 | 0 | 969 -> 60 | 45579 -> 42381 | 3725 (8.17%) | 2 ticks / 0.125 beats | 3198 | n/a (quantized) |
| q2 (8th) | 60 | 0 | 969 -> 969 (untouched) | 45579 -> 39483 | 8692 (19.07%) | 4 ticks / 0.25 beats | 6096 | n/a |

Note resolution: ticks_per_quarter = 16 in these files, so 2 ticks = 1/8 beat, 4 ticks = 1/4 beat.

### lm4_tempo_eval (results.json step 1000, 60 requests, 60 files)

| Pass | Files | Failures | Tempo events before -> after | Notes in -> out | Onsets changed | Max shift | Duplicates removed | Lock-only ticks unchanged |
|---|---|---|---|---|---|---|---|---|
| lock | 60 | 0 | 61 -> 60 (1/file) | 42655 -> 42655 | 0 (0.00%) | 0 ticks / 0.00 beats | 0 | yes, all 60 files |
| lock_q4 (16th) | 60 | 0 | 61 -> 60 | 42655 -> 39196 | 2951 (6.92%) | 2 ticks / 0.125 beats | 3459 | n/a (quantized) |
| q2 (8th) | 60 | 0 | 61 -> 61 (untouched) | 42655 -> 36842 | 8329 (19.53%) | 4 ticks / 0.25 beats | 5813 | n/a |

## Onsets already on a 1/4-beat grid before any change

- lm4_eval: 41854 / 45579 = 91.83%
- lm4_tempo_eval: 39704 / 42655 = 93.08%

This is the complement of the q4 onset-change rate (100 - 91.83 = 8.17% changed at a 1/4-beat grid), so the two measurements agree. The generated notes are already almost entirely on a 1/4-beat grid; only 8.2% and 6.9% of onsets are off it.

## lm4_tempo_eval_latest: SKIPPED

Both gating conditions failed, so the set was not processed and `lm4_tempo_eval_latest_post` was not created:
- `.mid` files present: 53 at final check (48 at first check), required 60.
- `logs\eval_lm4_tempo_latest.log` does not end with `done in`; last line is `[53/60] 52 asked 166.0BPM ... | 689s`, i.e. the eval is still running and incomplete.
- There is also no `results.json` in that folder, so no asked tempos would be available for the lock pass.

## Single-file acceptance test (`_pp_test.py`, req_00.mid, tpq 16, 590 notes)

- Lock only: output has exactly 1 tempo event at tick 0 = 158.7 qpm; all 590 note ticks identical to input; reopens cleanly.
- Lock + q4: 590 -> 588 notes (exactly 2 duplicates reported), every start and end on the 16th grid, reopens cleanly with 588 notes.
- Idempotence: re-running lock+q4 on its own output changed 0 onsets and removed 0 duplicates; note list identical to the first output.
- Quantize only at q2 on the raw file: 293 onsets changed (49.66%), 77 duplicates, tempo events untouched.
- Safety: writing to the input dir refused (exit 2), writing into a dir that already contains .mid refused (exit 2).

## Failures

None. 6 passes x 60 files = 360 files written, 0 failed conversions, 0 missing `req_NN` -> asked-tempo mappings.

## Notes / observations

- `lock_q4` drops ~7-8% of notes as duplicates: collapsing onto a 4-tick grid sends several same-track, same-pitch notes to the same start. A few duplicates already exist in the raw output (2 on req_00 with zero onsets moved).
- q2 (8th grid) is much more destructive: ~19% of onsets move and ~13% of notes are removed. Fine for onset statistics, not recommended as a default output.
- tempo locking collapses 969 -> 60 tempo events on lm4_eval, i.e. the model emits many mid-piece tempo changes; lm4_tempo_eval emitted only one extra across the whole set.

## lm4_tempo_eval_latest (added 2026-12-09, after the eval finished)

Gating now passed, so the set was processed. The `## lm4_tempo_eval_latest: SKIPPED` section above is left
unchanged as the record of the state at the earlier check; it no longer describes the folder.

- `logs\eval_lm4_tempo_latest.log` last line: `done in 785s`.
- `lm4_tempo_eval_latest`: 60 `req_NN.mid` + `results.json` + `summary.md`; results.json checkpoint `latest.pt`,
  step 2000, 60 requests, elapsed_s 784.6.
- Nothing was written inside `lm4_tempo_eval_latest`, and the input files were only read.

### Exact commands

```
cd C:\Users\stavi\Projects\midi-lm
set CUDA_VISIBLE_DEVICES=-1

py -3.12 midi_postprocess.py lm4_tempo_eval_latest lm4_tempo_eval_latest_post\lock --lock-from-results lm4_tempo_eval_latest\results.json --stats-out _stats\lm4_tempo_eval_latest_lock.json
py -3.12 midi_postprocess.py lm4_tempo_eval_latest lm4_tempo_eval_latest_post\lock_q4 --lock-from-results lm4_tempo_eval_latest\results.json --steps-per-beat 4 --stats-out _stats\lm4_tempo_eval_latest_lock_q4.json
py -3.12 midi_postprocess.py lm4_tempo_eval_latest lm4_tempo_eval_latest_post\q2 --steps-per-beat 2 --stats-out _stats\lm4_tempo_eval_latest_q2.json

py -3.12 _pp_latest_stats.py     # per-tempo-bin + exact-BPM counts from results.json
py -3.12 _pp_latest_analyze.py   # independent read-back of the 3 new output dirs -> _stats\analysis_latest.json
```

`_pp_analyze.py` was not modified; `_pp_latest_analyze.py` performs the same read-back for this third set.

### Before vs after: measured tempo within 10% of asked

| Set | Files | Before (results.json `tempo_ok_10pct`) | After lock | After lock+q4 | q2 only |
|---|---|---|---|---|---|
| lm4_tempo_eval_latest | 60 | 66.7% | 100.0% | 100.0% | 65.0% (tempo not locked) |

Same caveat as above: after locking, the 100% confirms the lock landed on the asked BPM for all 60 files; it is not
a tempo-estimation accuracy claim. The q2 column is measured from the written tempo map, so it differs slightly from
the token-scored 66.7% (39 of 60 files within 10% instead of 40).

### Per set and pass

| Pass | Files | Failures | Tempo events before -> after | Notes in -> out | Onsets changed | Max shift | Duplicates removed | Lock-only ticks unchanged |
|---|---|---|---|---|---|---|---|---|
| lock | 60 | 0 | 61 -> 60 (1/file) | 43579 -> 43579 | 0 (0.00%) | 0 ticks / 0.00 beats | 0 | yes, all 60 files |
| lock_q4 (16th) | 60 | 0 | 61 -> 60 | 43579 -> 40449 | 2675 (6.14%) | 2 ticks / 0.125 beats | 3130 | n/a (quantized) |
| q2 (8th) | 60 | 0 | 61 -> 61 (untouched) | 43579 -> 38692 | 7469 (17.14%) | 4 ticks / 0.25 beats | 4887 | n/a |

### Onsets already on a 1/4-beat grid before any change

- lm4_tempo_eval_latest: 40904 / 43579 = 93.86% (complement: 6.14% changed by q4, matching the table above)

### Failures

None. 3 passes x 60 files = 180 files written, 0 failed conversions, 0 missing `req_NN` -> asked-tempo mappings.

### Notes / observations (this set)

- `lock_q4` drops 3130 notes (7.18% of notes) as duplicates; `q2` drops 4887 (11.22%) and moves 17.14% of onsets.
- Like `lm4_tempo_eval`, this set emits almost no mid-piece tempo changes: 61 tempo events across 60 files, so locking
  collapses 61 -> 60.
- Tempo mode: 18 of 60 generations (30.0%) decode to exactly 121.3 BPM, the most common value; next is 101.0 with 8
  and 80.7 with 5. No file matches its asked BPM exactly (0 of 60), so "tempo within 10%" is carried entirely by the
  tolerance. Per-tempo-bin and per-key numbers for the eval itself are in `lm4_tempo_eval_latest\summary.md`.
