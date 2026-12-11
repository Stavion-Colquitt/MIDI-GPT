"""Generate a MIDI file with MIDI-GPT LM 5 (variant A or B, whichever this folder holds).

    pip install torch safetensors miditok symusic numpy
    python generate.py --families Piano,Bass,Guitar,Drums --tempo 120 --key "C major" --time-sig 4/4 --density 3 --blocks 4 --seed 1 --out song.mid

The song is written in 4-bar blocks. By default the whole song stays inside the model's 2,048-token window (control
prefix included), which is where the model was trained and where it is most reliable: about 2 to 5 blocks. Pass
--long N to keep going for up to N tokens; past 2,048 tokens the oldest tokens (the control prefix first) fall out
of the context, so requests are followed less and less.

Variant A is only told each part's role (lead, bass, chords, drums, other); instruments are assigned afterwards from
your --families list and every part is octave-shifted into its instrument's range. Variant B is told the role and
the instrument family of each part, lead first.
"""
import argparse, json, os, sys

import numpy as np
import torch
from safetensors.torch import load_file

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import lm5_vocab as V
import lm5_tok as T
from model import GPT, Config

FAMILY_PRIOR = {"SynthLead": 1.0, "Reed": 0.6, "Pipe": 0.6, "Piano": 0.3, "Guitar": 0.2, "Ensemble": 0.2, "Brass": 0.1}
ROLE_FAMILIES = {"LEAD": ["SynthLead", "Reed", "Pipe", "Piano", "Guitar", "Brass", "Strings", "Organ"], "BASS": ["Bass"],
                 "CHORD": ["Guitar", "Piano", "Organ", "Strings", "Ensemble", "SynthPad"], "DRUMS": ["DRUMS"], "OTHER": None}
GM_RANGES = {"Piano": (21, 108), "ChromPerc": (48, 84), "Organ": (36, 96), "Guitar": (40, 88), "Bass": (28, 67),
             "Strings": (36, 103), "Ensemble": (36, 96), "Brass": (34, 82), "Reed": (36, 96), "Pipe": (48, 96),
             "SynthLead": (24, 108), "SynthPad": (24, 108), "SynthFX": (24, 108), "Ethnic": (36, 96),
             "Percussive": (24, 108), "SFX": (24, 108)}


def ui_parts(fams, lead=None):
    cand = [f for f in fams if f not in ("Bass", "DRUMS")]
    if lead is None and cand:
        lead = max(cand, key=lambda f: (FAMILY_PRIOR.get(f, 0.0), f))
    chord = set(ROLE_FAMILIES["CHORD"])
    return [{"family": f, "role": "LEAD" if f == lead else "DRUMS" if f == "DRUMS" else "BASS" if f == "Bass"
             else "CHORD" if f in chord else "OTHER"} for f in fams]


def assign_instruments(parts, requested):
    taken = set()
    for p in parts:
        allowed = ROLE_FAMILIES.get(p["role"])
        if allowed is None:
            allowed = [f for f in requested if f not in taken] or \
                      [f for f in ["Piano", "Guitar", "Strings", "Ensemble", "Organ", "SynthPad"] if f not in taken]
        want = [f for f in allowed if f in requested and f not in taken]
        p["family"] = (want or [f for f in allowed if f not in taken] or allowed)[0]
        taken.add(p["family"])
    return parts


def build_prefix(variant, tempo, time_sig, key, density, families, lead=None):
    parts = ui_parts(families, lead)
    rank = {r: i for i, r in enumerate(V.ROLE_ORDER)}
    parts = sorted(parts, key=lambda p: rank[p["role"]])[:V.N_PARTS]
    if variant == "A":
        parts = assign_instruments(parts, list(families))
    snapped = min(V.TEMPO_VALUES, key=lambda v: abs(v - float(tempo)))
    meta = {"tempo_bpm": snapped, "time_sig": time_sig, "key": key, "density_bin": int(density),
            "parts": [{"role": p["role"], "family": p["family"]} for p in parts]}
    return meta, V.control_prefix(meta, variant)


@torch.no_grad()
def sample(model, prefix, n_blocks, max_tokens, top_k, temperature, device, window=2048, no_eot=True):
    ids = [int(i) for i in prefix]
    ends = 0
    while len(ids) < max_tokens:
        x = torch.tensor([ids[-window:]], dtype=torch.long, device=device)
        logits = model(x)[0][0, -1].float() / max(temperature, 1e-6)
        if no_eot:
            logits[V.EOT] = float("-inf")
            if ids[-1] == V.BLOCK_START:                       # a block must hold at least one part
                logits[V.BLOCK_END] = float("-inf")
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)
        nxt = int(torch.multinomial(torch.softmax(logits, dim=-1), 1).item())
        ids.append(nxt)
        if nxt == V.EOT:
            break
        if nxt == V.BLOCK_END:
            ends += 1
            if ends >= n_blocks:
                break
    return ids


def shift_into_range(score, families):
    for tr, fam in zip(score.tracks, families):
        if tr.is_drum or fam not in GM_RANGES or not len(tr.notes):
            continue
        lo, hi = GM_RANGES[fam]
        ps = np.array([n.pitch for n in tr.notes])
        shift = 0
        while ps.max() + shift > hi and shift > -48:
            shift -= 12
        while ps.min() + shift < lo and shift < 48:
            shift += 12
        if shift:
            for n in tr.notes:
                n.pitch = int(n.pitch) + shift
    return score


def load_model(folder, device):
    cfg = json.load(open(os.path.join(folder, "config.json"), encoding="utf-8"))
    m = GPT(Config(vocab=cfg["vocab"], block=cfg["block"], n_layer=cfg["n_layer"], n_head=cfg["n_head"],
                   n_embd=cfg["n_embd"], dropout=0.0))
    sd = load_file(os.path.join(folder, "model.safetensors"))
    sd["head.weight"] = sd["tok.weight"]                  # tied head, not stored
    m.load_state_dict(sd)
    return m.to(device).eval(), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=H)
    ap.add_argument("--families", default="Piano,Bass,Guitar,Drums", help="comma list from: " + ", ".join(V.FAMILIES))
    ap.add_argument("--lead", default=None, help="family that plays the lead (default: automatic)")
    ap.add_argument("--tempo", type=float, default=120)
    ap.add_argument("--time-sig", default="4/4", choices=[t for t in V.TIMESIGS if t != "other"])
    ap.add_argument("--key", default="C major")
    ap.add_argument("--density", type=int, default=3, help="0 sparse .. 5 dense")
    ap.add_argument("--blocks", type=int, default=4, help="4-bar blocks to write")
    ap.add_argument("--long", type=int, default=0, help="allow up to this many tokens (past 2048 the prefix is cropped)")
    ap.add_argument("--allow-eot", action="store_true",
                    help="sample freely: by default the end-of-song token and empty blocks are blocked so you get --blocks real blocks")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="song.mid")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    model, cfg = load_model(a.folder, a.device)
    variant = cfg["variant"]
    fams = [("DRUMS" if f.lower() == "drums" else f) for f in a.families.split(",")]
    meta, prefix = build_prefix(variant, a.tempo, a.time_sig, a.key, a.density, fams, a.lead)
    ids = sample(model, prefix, a.blocks, a.long or cfg["block"], a.top_k, a.temperature, a.device, cfg["block"],
                 no_eot=not a.allow_eot)
    score = T.decode_song(ids, variant, block_bars=4)
    if variant == "A":
        score = shift_into_range(score, [p["family"] for p in meta["parts"]])
        for tr, p in zip(score.tracks, meta["parts"]):         # play with the assigned instrument
            if not tr.is_drum:
                tr.program = T.FAMILY_PROGRAM.get(p["family"], tr.program)
    score.dump_midi(a.out)
    n = sum(len(t.notes) for t in score.tracks)
    print(f"wrote {a.out}: variant {variant}, {len(ids)} tokens, {n} notes, parts {[p['role'] + ':' + p['family'] for p in meta['parts']]}")


if __name__ == "__main__":
    main()
