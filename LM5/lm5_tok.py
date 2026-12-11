r"""LM 5 tokenizer: song -> parts -> token sequence -> symusic Score.

Base tokens come from the project tokenizer.json (MidiTok REMI + BPE). Each (part, block) segment is encoded on its
own from a score that starts at that block's first bar, and the Tempo / TimeSig / Program tokens are stripped from
it: those live in the prefix and the part header instead. (MidiTok still needs a TimeSig event to build the bar
grid, so decode_song puts the song's TIMESIG token back in front of every segment before decoding.)

    parts = song_to_parts(path)            # None if skipped (< 4 bars, no parts, no notes)
    ids   = encode_song(parts, "B", block_bars=4)
    score = decode_song(ids, "B", block_bars=4)
"""
import math
from pathlib import Path

import numpy as np
from symusic import Score, Track, Note, Tempo, TimeSignature
from miditok import REMI
from miditok.classes import TokSequence

import lm5_vocab as V
import lm5_roles as R
from lm3_vocab import FAMILIES, TIMESIGS, DENSITY_EDGES, key_of  # noqa: F401

H = Path(__file__).parent
MIN_NOTES = 20
MAX_PARTS = 8
MIN_BARS = 4
STRIP = ("Tempo_", "TimeSig_", "Program_")
DEFAULT_PROGRAM = {"DRUMS": 0, "BASS": 32, "CHORD": 0, "LEAD": 80, "OTHER": 0}
FAMILY_PROGRAM = {"Piano": 0, "ChromPerc": 8, "Organ": 16, "Guitar": 24, "Bass": 32, "Strings": 40,
                  "Ensemble": 48, "Brass": 56, "Reed": 64, "Pipe": 72, "SynthLead": 80, "SynthPad": 88,
                  "SynthFX": 96, "Ethnic": 104, "Percussive": 112, "SFX": 120, "DRUMS": 0}
_TOK = None


def tok():
    """Tokenizer with Tempo and Program tokens switched off (TimeSig stays on: MidiTok needs it for the bar grid;
    it is stripped from the token stream right after encoding)."""
    global _TOK
    if _TOK is None:
        t = REMI(params=H / "tokenizer.json")
        t.config.use_tempos = False
        t.config.use_programs = False
        _TOK = t
    return _TOK


def _ids(out):
    return list(out.ids) if hasattr(out, "ids") else list(out)


def time_sig_parts(ts):
    try:
        num, den = str(ts).split("/")
        num, den = int(num), int(den)
        if num > 0 and den > 0:
            return num, den
    except Exception:
        pass
    return 4, 4


def ticks_per_bar(tpq, ts):
    num, den = time_sig_parts(ts)
    return int(round(tpq * 4 * num / den))


def tempo_weighted_median(sc):
    tps = sorted(sc.tempos, key=lambda t: t.time)
    if not tps:
        return 120.0
    end = max(int(sc.end()), int(tps[-1].time) + 1)
    pairs = []
    for i, t in enumerate(tps):
        nxt = int(tps[i + 1].time) if i + 1 < len(tps) else end
        pairs.append((float(t.qpm), max(nxt - int(t.time), 1)))
    total = sum(w for _, w in pairs)
    acc = 0
    for qpm, w in sorted(pairs):
        acc += w
        if acc >= total / 2.0:
            return qpm
    return pairs[-1][0] if pairs else 120.0


def _fam(program, is_drum):
    if is_drum or program < 0 or program > 127:
        return "DRUMS"
    return FAMILIES[min(int(program) // 8, 15)]


def _part_score(notes, shift, tpq, ts, program=0, is_drum=False, name="part", bpm=120.0):
    s = Score(int(tpq))
    try:
        num, den = time_sig_parts(ts)
        s.time_signatures.append(TimeSignature(0, num, den))
    except Exception:
        pass
    try:
        s.tempos.append(Tempo(0, float(bpm)))
    except Exception:
        pass
    tr = Track(program=int(program), is_drum=bool(is_drum), name=(name or "part")[:60])
    for (on, dur, pitch, vel) in notes:
        t = int(on) - int(shift)
        if t < 0:
            continue
        tr.notes.append(Note(t, max(1, int(dur)), int(pitch), int(vel)))
    s.tracks.append(tr)
    return s


def encode_segment(notes, shift, tpq, ts, bpm=120.0, name="part"):
    """One (part, block) segment -> base token ids, with Tempo / TimeSig / Program tokens removed."""
    s = _part_score(notes, shift, tpq, ts, 0, False, name, bpm)
    t = tok()
    seq = t.encode(s)
    toks = list(seq.tokens)
    keep = [x for x in toks if not x.startswith(STRIP)]
    if not keep:
        return []
    if len(keep) == len(toks):
        return list(seq.ids)
    tsq = TokSequence(tokens=keep)
    t.complete_sequence(tsq)
    return list(tsq.ids)


def decode_segment(ids, ts, tpq_hint=None):
    """Base token ids -> symusic Score (the song's TimeSig token is put back in front so bars line up)."""
    t = tok()
    tsid = t.vocab.get(f"TimeSig_{ts}")
    if tsid is None:
        tsid = t.vocab.get("TimeSig_4/4")
    return t.decode([int(tsid)] + [int(i) for i in ids])


def reference_part(part, tpq, ts, bpm=120.0):
    """The tokenizer's own quantised round-trip of one whole part: (notes, q_tpq)."""
    s = _part_score(part["notes"], 0, tpq, ts, part["program"], part["is_drum"], part["role"], bpm)
    t = tok()
    seq = t.encode(s)
    toks = [x for x in seq.tokens if not x.startswith(STRIP)]
    tsq = TokSequence(tokens=toks) if len(toks) != len(seq.tokens) else TokSequence(tokens=list(seq.tokens))
    t.complete_sequence(tsq)
    dec = decode_segment(tsq.ids, ts)
    notes = []
    for tr in dec.tracks:
        notes += [(int(n.time), int(n.duration), int(n.pitch), int(n.velocity)) for n in tr.notes]
    notes.sort()
    return notes, int(dec.ticks_per_quarter)


def song_to_parts(midi_path):
    """Read a MIDI file. Returns dict(meta=..., parts=[...], tpq, n_bars) or None if skipped."""
    try:
        sc = Score(str(midi_path))
    except Exception:
        return None
    tpq = int(sc.ticks_per_quarter) or 480
    if sum(len(tr.notes) for tr in sc.tracks) == 0:
        return None
    ts = (f"{sc.time_signatures[0].numerator}/{sc.time_signatures[0].denominator}"
          if len(sc.time_signatures) else "4/4")
    ts = ts if ts in TIMESIGS else "other"
    tpb = ticks_per_bar(tpq, ts)
    end = max(int(sc.end()), 1)
    n_bars = int(math.ceil(end / float(tpb)))
    if n_bars < MIN_BARS:
        return None
    bpm = tempo_weighted_median(sc)
    pc = np.zeros(12)
    n_all = 0
    for tr in sc.tracks:
        if len(tr.notes) == 0:
            continue
        n_all += len(tr.notes)
        if tr.is_drum:
            continue
        for nt in tr.notes:
            pc[nt.pitch % 12] += nt.duration
    key, kconf = key_of(pc)
    dens = n_all / max(end / float(tpq), 1.0)
    density_bin = int(np.searchsorted(DENSITY_EDGES, dens, side="right"))
    raw = []
    for ti, tr in enumerate(sc.tracks):
        if len(tr.notes) < MIN_NOTES:
            continue
        feats = R.track_feats(tr.notes, tpq, n_bars=n_bars)
        if feats is None:
            continue
        raw.append({"track_index": ti, "name": (tr.name or "").strip(), "program": int(tr.program),
                    "is_drum": bool(tr.is_drum), "family": _fam(int(tr.program), bool(tr.is_drum)),
                    "notes": [(int(n.time), int(n.duration), int(n.pitch), int(n.velocity)) for n in tr.notes],
                    "feats": feats})
    if not raw:
        return None
    raw.sort(key=lambda p: -p["feats"]["n"])
    parts = raw[:MAX_PARTS]
    R.label_roles(parts, tpq)
    order = {r: i for i, r in enumerate(V.ROLE_ORDER)}
    parts.sort(key=lambda p: (order[p["role"]], -p["feats"]["n"]))
    meta = {"tempo_bpm": round(float(bpm), 3), "time_sig": ts, "key": key if kconf >= 0.6 else "none",
            "key_conf": round(float(kconf), 3), "density": round(dens, 3), "density_bin": density_bin,
            "parts": parts}
    return {"meta": meta, "parts": parts, "tpq": tpq, "n_bars": n_bars, "source": str(midi_path)}


def encode_song(parts_dict, variant="B", block_bars=4):
    """Song dict from song_to_parts -> list of token ids (prefix + blocks + EOT)."""
    meta = parts_dict["meta"]
    parts = parts_dict["parts"]
    tpq = parts_dict["tpq"]
    ts = meta["time_sig"]
    bpm = meta["tempo_bpm"]
    block_ticks = int(block_bars) * ticks_per_bar(tpq, ts)
    max_end = max([max((n[0] + n[1]) for n in p["notes"]) for p in parts] or [1])
    n_blocks = max(1, int(math.ceil(max_end / float(block_ticks))))
    ids = list(V.control_prefix(meta, variant))
    for b in range(n_blocks):
        lo, hi = b * block_ticks, (b + 1) * block_ticks
        # BLOCK_START / BLOCK_END are always emitted, even for a block with no notes: decode_song derives each
        # block's bar offset from its block index, so an empty block must still be counted.
        ids.append(V.BLOCK_START)
        for k, p in enumerate(parts):
            seg = [n for n in p["notes"] if lo <= n[0] < hi]
            if not seg:
                continue
            ids.append(V.part_token(k))
            seg_ids = encode_segment(seg, lo, tpq, ts, bpm, p["role"])
            if not seg_ids:
                ids.pop()
                continue
            ids += seg_ids
        ids.append(V.BLOCK_END)
    ids.append(V.EOT)
    return ids


def parse_header(ids, variant="B"):
    """Splits a sequence into the prefix header and the blocks (list of [{part, ids}, ...])."""
    i = 0
    hdr = {"tempo_id": ids[i], "timesig_id": ids[i + 1], "key_id": ids[i + 2], "dens_id": ids[i + 3]}
    i += 4
    hdr["count"] = int(ids[i] - V.C0 + 1)
    i += 1
    parts = []
    for _ in range(hdr["count"]):
        role = V.ROLES[int(ids[i] - V.R0)]
        i += 1
        fam = None
        if str(variant).upper() == "B":
            fam = FAMILIES[int(ids[i] - V.F0)]
            i += 1
        parts.append({"role": role, "family": fam})
    assert ids[i] == V.CTRL_END, f"expected CTRL_END at {i}, got {V.name_of(ids[i])}"
    i += 1
    hdr["parts"] = parts
    blocks, cur = [], None
    while i < len(ids):
        t = int(ids[i])
        if t == V.EOT:
            break
        if t == V.BLOCK_START:
            cur = []
            blocks.append(cur)
            i += 1
            continue
        if t == V.BLOCK_END:
            cur = None
            i += 1
            continue
        if V.P0 <= t < V.P0 + V.N_PARTS:
            if cur is None:  # part token outside a block: open an implicit block
                cur = []
                blocks.append(cur)
            cur.append({"part": int(t - V.P0), "ids": []})
            i += 1
            continue
        if cur:
            cur[-1]["ids"].append(t)
        i += 1
    return hdr, blocks


def decode_song(ids, variant="B", family_to_program=None, block_bars=4):
    """Tokens -> symusic Score. One track per part, named P<k>_<ROLE> (+ _<FAMILY> if known)."""
    hdr, blocks = parse_header(ids, variant)
    f2p = dict(FAMILY_PROGRAM)
    if family_to_program:
        f2p.update({k: int(v) for k, v in family_to_program.items()})
    bpm = V.TEMPO_VALUES[max(0, min(V.N_TEMPO - 1, int(hdr["tempo_id"] - V.T0)))]
    ts_id = max(0, min(len(V.TIMESIGS) - 1, int(hdr["timesig_id"] - V.S0)))
    ts = V.TIMESIGS[ts_id]
    per_part = {k: [] for k in range(len(hdr["parts"]))}
    q_tpq = None
    for b, blk in enumerate(blocks):
        for seg in blk:
            if not seg["ids"] or seg["part"] not in per_part:
                continue
            try:
                s = decode_segment(seg["ids"], ts if ts != "other" else "4/4")
            except Exception:
                continue
            if q_tpq is None:
                q_tpq = int(s.ticks_per_quarter)
            if len(s.tracks) == 0:
                continue
            off = b * int(block_bars) * ticks_per_bar(q_tpq, ts)
            for nt in s.tracks[0].notes:
                per_part[seg["part"]].append((int(nt.time) + off, int(nt.duration), int(nt.pitch),
                                              int(nt.velocity)))
    out = Score(int(q_tpq or 480))
    num, den = time_sig_parts(ts)
    try:
        out.time_signatures.append(TimeSignature(0, num, den))
    except Exception:
        pass
    try:
        out.tempos.append(Tempo(0, float(bpm)))
    except Exception:
        pass
    for k, info in enumerate(hdr["parts"]):
        role, fam = info["role"], info["family"]
        prog = DEFAULT_PROGRAM.get(role, 0) if fam is None else f2p.get(fam, DEFAULT_PROGRAM.get(role, 0))
        tr = Track(program=int(prog), is_drum=(role == "DRUMS"),
                   name=f"P{k + 1}_{role}" + (f"_{fam}" if fam else ""))
        for (on, dur, pitch, vel) in sorted(per_part[k]):
            tr.notes.append(Note(on, max(1, dur), pitch, vel))
        out.tracks.append(tr)
    return out
