"""LM 5 control vocabulary: base BPE ids 0-8191 stay the project tokenizer.json (MidiTok REMI + BPE, as in
lm3_vocab/generate.py). New control ids are appended from 8192.

Layout (fixed order):
    TEMPO32  x32   8192-8223   the tokenizer's own tempo grid (num_tempos=32, tempo_range 40-250, linear)
    TIMESIG  x6    8224-8229   same list as lm3_vocab.TIMESIGS
    KEY      x25   8230-8254   same list as lm3_vocab.KEYS
    DENS     x6    8255-8260   same bins as lm3_vocab.DENSITY_EDGES
    COUNT    x8    8261-8268   number of parts, 1..8
    ROLE     x5    8269-8273   DRUMS, BASS, CHORD, LEAD, OTHER
    FAMILY   x17   8274-8290   same list/order as lm3_vocab.FAMILIES
    PART     x8    8291-8298   PART_1..PART_8 slot markers
    BLOCK_START    8299
    BLOCK_END      8300
    CTRL_END       8301
    (EOT is the existing base id 2)

Sequence layout:
    prefix: TEMPO32, TIMESIG, KEY, DENS, COUNT, then per part in order: ROLE (+FAMILY if variant B), CTRL_END
    body  : repeated [BLOCK_START, then per part: PART_k + that part's tokens for the block's bars, BLOCK_END]
    EOT at the end.

Variants: 'B' parts carry ROLE and FAMILY (instrument family known); 'A' parts carry ROLE only.
"""
from lm3_vocab import FAMILIES, KEYS, TIMESIGS, DENSITY_EDGES  # noqa: F401  (same lists/order as LM 3)

BASE = 8192
EOT = 2

TEMPO_MIN, TEMPO_MAX, N_TEMPO = 40.0, 250.0, 32
TEMPO_VALUES = [round(TEMPO_MIN + i * (TEMPO_MAX - TEMPO_MIN) / (N_TEMPO - 1), 3) for i in range(N_TEMPO)]
ROLES = ["DRUMS", "BASS", "CHORD", "LEAD", "OTHER"]
ROLE_ORDER = ["LEAD", "BASS", "CHORD", "DRUMS", "OTHER"]        # part order in the sequence
N_PARTS = 8
COUNT_VALUES = list(range(1, N_PARTS + 1))
DENS_NAMES = ["lt1", "1-2", "2-4", "4-8", "8-16", "ge16"]

T0 = BASE
S0 = T0 + N_TEMPO
K0 = S0 + len(TIMESIGS)
D0 = K0 + len(KEYS)
C0 = D0 + 6
R0 = C0 + N_PARTS
F0 = R0 + len(ROLES)
P0 = F0 + len(FAMILIES)
BLOCK_START = P0 + N_PARTS
BLOCK_END = BLOCK_START + 1
CTRL_END = BLOCK_END + 1
VOCAB = CTRL_END + 1
assert VOCAB == 8302, VOCAB

# id -> name
NAMES = {}
for _i, _v in enumerate(TEMPO_VALUES):
    NAMES[T0 + _i] = f"TEMPO32_{_i}_{int(round(_v))}"
for _i, _k in enumerate(TIMESIGS):
    NAMES[S0 + _i] = f"TIMESIG_{_k}"
for _i, _k in enumerate(KEYS):
    NAMES[K0 + _i] = f"KEY_{_k.replace(' ', '_')}"
for _i, _k in enumerate(DENS_NAMES):
    NAMES[D0 + _i] = f"DENS_{_k}"
for _i in range(N_PARTS):
    NAMES[C0 + _i] = f"COUNT_{_i + 1}"
for _i, _r in enumerate(ROLES):
    NAMES[R0 + _i] = f"ROLE_{_r}"
for _i, _f in enumerate(FAMILIES):
    NAMES[F0 + _i] = f"FAMILY_{_f}"
for _i in range(N_PARTS):
    NAMES[P0 + _i] = f"PART_{_i + 1}"
NAMES[BLOCK_START] = "BLOCK_START"
NAMES[BLOCK_END] = "BLOCK_END"
NAMES[CTRL_END] = "CTRL_END"
NAMES[EOT] = "EOT"


def name_of(i):
    """Name of any id in the LM 5 vocabulary (base ids become BASE_<i>)."""
    return NAMES.get(int(i), f"BASE_{int(i)}")


def id_to_name():
    return {i: name_of(i) for i in range(VOCAB)}


def tempo_bin(bpm):
    step = (TEMPO_MAX - TEMPO_MIN) / (N_TEMPO - 1)
    return max(0, min(N_TEMPO - 1, int(round((float(bpm) - TEMPO_MIN) / step))))


def time_sig_token(ts):
    return S0 + TIMESIGS.index(ts if ts in TIMESIGS else "other")


def key_token(key):
    return K0 + KEYS.index(key if key in KEYS else "none")


def dens_token(bin_):
    return D0 + max(0, min(5, int(bin_)))


def count_token(n):
    return C0 + max(0, min(N_PARTS - 1, int(n) - 1))


def role_token(role):
    return R0 + ROLES.index(role)


def family_token(fam):
    return F0 + FAMILIES.index(fam)


def part_token(k):
    """k is the 0-based part index (PART_1 is 0)."""
    return P0 + int(k)


def part_header(role, family, variant="B"):
    """Control ids in front of one part in the prefix."""
    ids = [role_token(role)]
    if str(variant).upper() == "B":
        ids.append(family_token(family))
    return ids


def control_prefix(meta, variant="B"):
    """Prefix tokens: TEMPO32, TIMESIG, KEY, DENS, COUNT, per part ROLE (+FAMILY), CTRL_END.

    meta keys: tempo_bpm, time_sig, key, density_bin, parts (list of dicts with 'role' and 'family').
    """
    parts = meta["parts"]
    ids = [T0 + tempo_bin(meta["tempo_bpm"]), time_sig_token(meta["time_sig"]),
           key_token(meta["key"]), dens_token(meta["density_bin"]), count_token(len(parts))]
    for p in parts:
        ids += part_header(p["role"], p.get("family", "DRUMS"), variant)
    ids.append(CTRL_END)
    return ids
