"""LM 5 generation skeleton (written, NOT run yet).

Request -> control prefix -> autoregressive block sampling -> lm5_tok.decode_song -> MIDI.

    py -3.12 lm5_generate.py --ckpt checkpoints_lm5_B_small/latest.pt --request req.json --out out.mid

Run order in main(): normalise the request (tempo snapped to the 32-value grid, parts ordered by ROLE_ORDER with
exactly one LEAD first), assign instruments for variant A (roles only), build the prefix with lm5_vocab, sample
blocks with top_k 50 / temperature 0.9 until BLOCK_END x n_blocks / EOT / max tokens, decode, dump MIDI.

midi_postprocess lock is skipped on purpose: the tempo written in the prefix is exactly one of the tokenizer's
32 tempo bins, so the decoded file already sits on the same tick grid (no tempo snapping to lose).

What is still a stub (marked TODO):
  * choose_lead() only ranks parts by name hint + lm5_roles.FAMILY_PRIOR; the real lead rule in lm5_roles.pick_lead
    needs note features, which do not exist before generation.
  * octave shifting is applied per track after decoding; the drum track is never touched.
"""
import argparse, json, os, sys

import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import lm5_vocab as V
import lm5_tok as T
import lm5_roles as R
from lm5_metrics import GM_RANGES
from model import GPT, Config

# role -> families a part in that role can be played by (LM 5 brief)
ROLE_FAMILIES = {
    "LEAD": ["SynthLead", "Reed", "Pipe", "Piano", "Guitar", "Brass", "Strings", "Organ"],
    "BASS": ["Bass"],
    "CHORD": ["Guitar", "Piano", "Organ", "Strings", "Ensemble", "SynthPad"],
    "DRUMS": ["DRUMS"],
    "OTHER": None,                                   # anything not taken yet
}


def snap_tempo(bpm):
    """Nearest value on the tokenizer's 32-point tempo grid (40..250)."""
    return min(V.TEMPO_VALUES, key=lambda v: abs(v - float(bpm)))


def name_hint(part):
    n = str(part.get("name", "")).lower()
    return any(w in n for w in R.LEAD_WORDS)


def choose_lead(parts):
    """Index of the lead part: explicit request first, then a track-name hint, then the family prior."""
    for i, p in enumerate(parts):
        if str(p.get("role", "")).upper() == "LEAD" or p.get("lead"):
            return i
    hinted = [i for i, p in enumerate(parts) if name_hint(p)]
    if hinted:
        return hinted[0]
    scored = [(R.FAMILY_PRIOR.get(p.get("family", ""), 0.0), i) for i, p in enumerate(parts)]
    scored.sort(reverse=True)
    return scored[0][1] if scored and scored[0][0] > 0 else None      # TODO: no lead if nothing is melody-like


def order_parts(parts):
    """One LEAD first, then the rest in V.ROLE_ORDER order (same order the tokenizer stores)."""
    lead = choose_lead(parts)
    out = []
    for i, p in enumerate(parts):
        p = dict(p)
        p["role"] = "LEAD" if i == lead else str(p.get("role", "OTHER")).upper()
        out.append(p)
    rank = {r: i for i, r in enumerate(V.ROLE_ORDER)}
    out.sort(key=lambda p: rank.get(p["role"], 99))
    return out[:V.N_PARTS]


def assign_instruments(parts, requested_families):
    """Variant A helper: give every role-only part a concrete family, compatible with its role.

    requested_families: families the caller wants used (may be partial or empty). Used families are not reused
    while a compatible alternative is free.
    """
    taken = set()
    for p in parts:
        role = str(p.get("role", "OTHER")).upper()
        allowed = ROLE_FAMILIES.get(role)
        if allowed is None:
            allowed = [f for f in requested_families if f not in taken] or \
                      [f for f in ["Piano", "Guitar", "Strings", "Ensemble", "Organ", "SynthPad"] if f not in taken]
        want = [f for f in allowed if f in requested_families and f not in taken]
        fam = (want or [f for f in allowed if f not in taken] or allowed)[0]
        taken.add(fam)
        p["family"] = fam
    return parts


def build_prefix(request):
    """Request dict -> (meta, prefix ids). Tempo is snapped to the 32 grid; parts are role-ordered with one lead."""
    parts = order_parts(request["parts"])
    if request.get("variant", "B").upper() == "A":
        parts = assign_instruments(parts, request.get("requested_families", []))
    meta = {"tempo_bpm": snap_tempo(request["tempo_bpm"]),
            "time_sig": request.get("time_sig", "4/4"),
            "key": request.get("key", "C major"),
            "density_bin": int(request.get("density_bin", 3)),
            "parts": [{"role": p["role"], "family": p.get("family", "DRUMS")} for p in parts]}
    return meta, V.control_prefix(meta, request.get("variant", "B"))


@torch.no_grad()
def sample_song(model, prefix, block=2048, n_blocks=32, top_k=50, temperature=0.9, device="cuda:0",
                max_tokens=20000, no_eot=False, no_empty=False):
    """Sample body tokens from the prefix until n_blocks BLOCK_ENDs, EOT, or max_tokens."""
    ids = list(int(i) for i in prefix)
    model.eval()
    ends = 0
    while len(ids) < max_tokens:
        x = torch.tensor([ids[-block:]], dtype=torch.long, device=device)     # no KV cache: crop to context
        logits, _ = model(x)
        logits = logits[0, -1].float() / max(temperature, 1e-6)
        if no_eot:                                   # the caller asked for n_blocks: never end the song early
            logits[V.EOT] = float("-inf")
        if no_empty and ids[-1] == V.BLOCK_START:    # a block must hold at least one part
            logits[V.BLOCK_END] = float("-inf")
        if top_k and top_k > 0:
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
    """Octave-shift each non-drum track into its family's playable range (GM_RANGES in lm5_metrics.py)."""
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


def generate(request, ckpt, out_path, n_blocks=32, top_k=50, temperature=0.9, seed=0, device="cuda:0",
             max_tokens=20000, no_eot=False, no_empty=False):
    torch.manual_seed(seed)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = Config(**{k: v for k, v in ck["cfg"].items()})
    model = GPT(cfg).to(device)
    model.load_state_dict(ck["model"])
    meta, prefix = build_prefix(request)
    ids = sample_song(model, prefix, block=cfg.block, n_blocks=n_blocks, top_k=top_k,
                      temperature=temperature, device=device, max_tokens=max_tokens, no_eot=no_eot, no_empty=no_empty)
    score = T.decode_song(ids, request.get("variant", "B"), block_bars=int(request.get("block_bars", 4)))
    fams = [p.get("family", "DRUMS") for p in meta["parts"]]
    if request.get("variant", "B").upper() == "A":
        score = shift_into_range(score, fams)          # exact tempo: midi_postprocess lock not needed
    score.dump_midi(out_path)
    return {"out": out_path, "tokens": len(ids), "prefix": len(prefix), "meta": meta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--request", required=True, help="JSON file with tempo_bpm, time_sig, key, density_bin, parts")
    ap.add_argument("--out", default="lm5_gen.mid")
    ap.add_argument("--n-blocks", type=int, default=32)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    req = json.load(open(a.request, encoding="utf-8"))
    print(json.dumps(generate(req, a.ckpt, a.out, a.n_blocks, a.top_k, a.temperature, a.seed), indent=1)[:800])


if __name__ == "__main__":
    main()
