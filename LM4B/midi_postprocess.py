#!/usr/bin/env python3
"""MIDI post-process tool for LM4 generated samples (CPU only, symusic 0.6.0).

Why locking the tempo is safe
-----------------------------
In a symusic score all note data is stored relative to the score's beats
(ticks per quarter), not to seconds: a note's start/end/duration are tick counts.
Replacing every tempo event with one fixed BPM therefore leaves the music
itself intact - it only changes how fast those beats are played back.

So tempo locking here is a *post-process* applied to an already generated file,
not the model following a tempo: the model still generates whatever tempo map it
wants; we then overwrite that map with the requested BPM. It fixes absolute BPM
error, it cannot fix rhythmic content.

Quantization snaps every note start and end to a coarser grid than the native
LM4 output grid (LM4 tokens sit on a 1/8-beat grid): steps_per_beat=4 gives a
16th-note grid, steps_per_beat=2 an 8th-note grid.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import median

import symusic
from symusic import Score, Tempo

__all__ = ["lock_tempo", "quantize", "process", "main"]


# ----------------------------------------------------------------------------- io
def _load(path: Path) -> Score:
    """Read a MIDI file into a symusic Score (verified API: Score.from_file / Score(path))."""
    try:
        return Score.from_file(str(path))
    except AttributeError:
        return Score(str(path))


def _save(score: Score, path: Path) -> None:
    """Write a score back to MIDI (verified API: Score.dump_midi)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    score.dump_midi(str(path))


def _set_notes(track, notes) -> None:
    """Replace a track's note list, tolerating either setter-style or list-style API."""
    try:
        track.notes = notes
    except Exception:
        track.notes.clear()
        track.notes.extend(notes)


def _tempo_events(score: Score) -> int:
    return len(score.tempos)


def _all_notes(score: Score):
    for ti, track in enumerate(score.tracks):
        for note in track.notes:
            yield ti, note


# ------------------------------------------------------------------------ operations
def lock_tempo(score: Score, bpm: float) -> Score:
    """Replace ALL tempo events with a single tempo of `bpm` at tick 0.

    Notes are untouched: their ticks are identical before and after.
    """
    bpm = float(bpm)
    new = [Tempo(0, bpm)]
    try:
        score.tempos = new
    except Exception:
        score.tempos.clear()
        score.tempos.append(new[0])
    return score


def quantize(score: Score, steps_per_beat: int) -> dict:
    """Snap note starts and ends to a 1/steps_per_beat-of-a-beat grid.

    g = ticks_per_quarter / steps_per_beat. Start -> round(start/g)*g, end ->
    round(end/g)*g, duration forced to >= g. Duplicates created by the snap
    (same track, same pitch, same new start) are dropped and counted. Drums and
    pitched tracks are handled identically. Tempos / time signatures untouched.
    """
    if steps_per_beat is None or steps_per_beat < 1:
        raise ValueError("steps_per_beat must be >= 1")
    tpq = score.ticks_per_quarter
    g = float(tpq) / float(steps_per_beat)

    notes_in = 0
    onsets_changed = 0
    max_shift = 0
    duplicates_removed = 0
    notes_out = 0

    for track in score.tracks:
        notes_in += len(track.notes)
        kept = []
        seen = set()
        # preserve original order so "first occurrence wins" is deterministic
        for note in track.notes:
            start = int(note.time)
            end = start + int(note.duration)
            new_start = int(round(start / g) * g)
            new_end = int(round(end / g) * g)
            if new_end - new_start < g:
                new_end = new_start + int(round(g))
            if new_start != start:
                onsets_changed += 1
            shift = abs(new_start - start)
            if shift > max_shift:
                max_shift = shift
            key = (int(note.pitch), new_start)
            if key in seen:
                duplicates_removed += 1
                continue
            seen.add(key)
            note.time = new_start
            note.duration = int(new_end - new_start)
            kept.append(note)
        _set_notes(track, kept)
        notes_out += len(kept)

    return {
        "notes_in": notes_in,
        "notes_out": notes_out,
        "onsets_changed": onsets_changed,
        "max_shift_ticks": max_shift,
        "duplicates_removed": duplicates_removed,
        "grid_ticks": g,
    }


# ------------------------------------------------------------------------ pipeline
def process(in_path, out_path, bpm=None, steps_per_beat=None) -> dict:
    """Lock tempo and/or quantize one MIDI file. Returns a stats dict."""
    in_path = Path(in_path)
    out_path = Path(out_path)
    score = _load(in_path)

    tpq = int(score.ticks_per_quarter)
    quarter_tick = tpq / 4.0  # a 1/4-beat grid (for the "already quantized?" stat)

    before_ticks = [(ti, int(n.time), int(n.duration), int(n.pitch)) for ti, n in _all_notes(score)]
    notes_in = len(before_ticks)
    onsets_on_qbeat = sum(1 for _, st, _, _ in before_ticks if abs(st / quarter_tick - round(st / quarter_tick)) < 1e-9)
    tempo_events_before = _tempo_events(score)

    stats = {
        "file": in_path.name,
        "quarternote_ticks": tpq,
        "bpm": bpm,
        "steps_per_beat": steps_per_beat,
        "notes_in": notes_in,
        "notes_out": notes_in,
        "onsets_changed": 0,
        "onsets_changed_frac": 0.0,
        "max_shift_ticks": 0,
        "max_shift_beats": 0.0,
        "duplicates_removed": 0,
        "tempo_events_before": tempo_events_before,
        "tempo_events_after": tempo_events_before,
        "onsets_on_quarterbeat_grid_in": onsets_on_qbeat,
        "note_ticks_identical_to_input": True,
    }

    if bpm is not None:
        lock_tempo(score, bpm)

    if steps_per_beat is not None:
        q = quantize(score, int(steps_per_beat))
        for k in ("notes_in", "notes_out", "onsets_changed", "max_shift_ticks", "duplicates_removed"):
            stats[k] = q[k]
        stats["grid_ticks"] = q["grid_ticks"]
        stats["onsets_changed_frac"] = (q["onsets_changed"] / q["notes_in"]) if q["notes_in"] else 0.0

    # tempo events after (and confirm the lock actually collapsed them)
    stats["tempo_events_after"] = _tempo_events(score)
    if len(score.tempos):
        stats["output_qpm_median"] = float(median([float(t.qpm) for t in score.tempos]))
    else:
        stats["output_qpm_median"] = None

    # did the lock alone leave every note tick untouched? (true when no quantize pass)
    if steps_per_beat is None:
        after_ticks = [(ti, int(n.time), int(n.duration), int(n.pitch)) for ti, n in _all_notes(score)]
        stats["note_ticks_identical_to_input"] = after_ticks == before_ticks
        stats["max_shift_beats"] = stats["max_shift_ticks"] / tpq if tpq else 0.0
    else:
        stats["max_shift_beats"] = stats["max_shift_ticks"] / tpq if tpq else 0.0
        # ticks match the quantized grid rather than the input, so compare durations only
        stats["note_ticks_identical_to_input"] = False

    _save(score, out_path)

    # re-open by the caller in the report analysis; here just record success
    stats["written"] = str(out_path)
    return stats


# ----------------------------------------------------------------------------- cli
def _asked_tempo_map(results_json: Path) -> dict:
    """req_NN -> asked tempo_bpm from an eval results.json."""
    data = json.loads(results_json.read_text(encoding="utf-8"))
    rows = data["results"] if isinstance(data, dict) else data
    out = {}
    for row in rows:
        rid = row.get("id")
        asked = (row.get("asked") or {}).get("tempo_bpm")
        if rid is not None and asked is not None:
            out[rid] = float(asked)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Lock tempo and/or quantize a folder of MIDI files (CPU only).")
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--lock-from-results", default=None, help="results.json providing req_NN asked tempo_bpm")
    ap.add_argument("--steps-per-beat", type=int, default=None, help="quantization grid, e.g. 4 = 16th notes")
    ap.add_argument("--stats-out", default=None, help="optional JSON file with per-file stats")
    args = ap.parse_args(argv)

    in_dir = Path(args.in_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    if not in_dir.is_dir():
        print(f"ERROR: input dir not found: {in_dir}", file=sys.stderr)
        return 2
    if out_dir == in_dir:
        print("ERROR: refusing to write into the input directory", file=sys.stderr)
        return 2
    if out_dir.exists() and any(out_dir.glob("*.mid")):
        print("ERROR: refusing to write into a directory that already contains .mid files", file=sys.stderr)
        return 2

    tempo_map = {}
    if args.lock_from_results:
        tempo_map = _asked_tempo_map(Path(args.lock_from_results))

    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(in_dir.glob("*.mid"))
    per_file, failures = [], []

    for path in files:
        bpm = None
        if args.lock_from_results:
            bpm = tempo_map.get(path.stem)
            if bpm is None:
                failures.append({"file": path.name, "error": "no asked tempo_bpm in results.json"})
                print(f"[FAIL] {path.name}: no asked tempo in results.json", file=sys.stderr)
                continue
        try:
            st = process(path, out_dir / path.name, bpm=bpm, steps_per_beat=args.steps_per_beat)
            per_file.append(st)
            print(f"[ok] {path.name} notes {st['notes_in']}->{st['notes_out']} "
                  f"tempo {st['tempo_events_before']}->{st['tempo_events_after']} "
                  f"onsets_changed {st['onsets_changed']} dups {st['duplicates_removed']}")
        except Exception as exc:  # noqa: BLE001 - report, never abort the batch
            failures.append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[FAIL] {path.name}: {type(exc).__name__}: {exc}", file=sys.stderr)

    agg = {}
    if per_file:
        n_in = sum(s["notes_in"] for s in per_file)
        oc = sum(s["onsets_changed"] for s in per_file)
        agg = {
            "files_processed": len(per_file),
            "failures": len(failures),
            "notes_in": n_in,
            "notes_out": sum(s["notes_out"] for s in per_file),
            "onsets_changed": oc,
            "onsets_changed_frac": (oc / n_in) if n_in else 0.0,
            "max_shift_ticks": max(s["max_shift_ticks"] for s in per_file),
            "max_shift_beats": max(s["max_shift_beats"] for s in per_file),
            "duplicates_removed": sum(s["duplicates_removed"] for s in per_file),
            "tempo_events_before": sum(s["tempo_events_before"] for s in per_file),
            "tempo_events_after": sum(s["tempo_events_after"] for s in per_file),
            "onsets_on_quarterbeat_grid_in": sum(s["onsets_on_quarterbeat_grid_in"] for s in per_file),
            "note_ticks_identical_all": all(s["note_ticks_identical_to_input"] for s in per_file),
        }
        print(json.dumps(agg, indent=1))

    if args.stats_out:
        Path(args.stats_out).write_text(json.dumps({
            "in_dir": str(in_dir),
            "out_dir": str(out_dir),
            "lock_from_results": args.lock_from_results,
            "steps_per_beat": args.steps_per_beat,
            "aggregate": agg,
            "failures": failures,
            "files": per_file,
        }, indent=1), encoding="utf-8")

    if failures:
        print(f"FAILURES: {len(failures)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
