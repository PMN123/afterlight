"""A discrete generative model with an active sensing policy.

Each latent state is the onset of a periodic light cue. A state deterministically
emits a 24-frame clean track. Sensor readings can flip independently. No fitted
weights, external inference or access to the film. The only input is token IDs.
"""

from collections import defaultdict
from dataclasses import dataclass
from math import log2, prod

MODEL = "beacon-cycle-24-v1"
FPS = 24
FIRST = 96
FRAMES = tuple(range(FIRST, FIRST + FPS))
GAP = tuple(range(105, 111))
MAX_READS = 6
FLIP = 0.01
THRESHOLD = 0.97

# A single vocabulary shared between the encoder, policy and patch decoder.
VOCAB = (
    ("REPAIR", "PROBE", "DARK", "LIT", "PATCH", "HOLD")
    + tuple(f"F{f:03d}" for f in FRAMES)
    + tuple(f"LIMIT_{b}" for b in range(1, MAX_READS + 1))
)
REPAIR, PROBE, DARK, LIT, PATCH, HOLD = range(6)
TOK = {word: i for i, word in enumerate(VOCAB)}
POSITION = {f: TOK[f"F{f:03d}"] for f in FRAMES}
INDEX = {v: k for k, v in POSITION.items()}
Tokens = tuple[int, ...]


def words(tokens: Tokens) -> str:
    return " ".join(VOCAB[i] for i in tokens)


def prompt(budget: int) -> Tokens:
    if type(budget) is not int or not 1 <= budget <= MAX_READS:
        raise ValueError("Read budget must be an integer from 1 to 6")
    return (REPAIR, TOK[f"LIMIT_{budget}"], *(POSITION[f] for f in GAP))


def _parse(tokens: Tokens) -> tuple[int, dict[int, int]]:
    if len(tokens) < 8 or any(type(t) is not int or not 0 <= t < len(VOCAB) for t in tokens):
        raise ValueError("Invalid token sequence")
    budget = tokens[1] - TOK["LIMIT_1"] + 1
    if tokens[:8] != prompt(budget) or (len(tokens) - 8) % 3:
        raise ValueError("Invalid task or incomplete observation")
    observed = {}
    for i in range(8, len(tokens), 3):
        op, pos, value = tokens[i : i + 3]
        frame = INDEX.get(pos)
        if (
            op != PROBE
            or frame is None
            or frame in GAP
            or frame in observed
            or value not in (DARK, LIT)
            or len(observed) >= budget
        ):
            raise ValueError("Invalid observation")
        observed[frame] = value
    return budget, observed


def emit(phase: int, frame: int) -> int:
    """Finite-state emission for the latent 12-on, 12-off cycle."""
    return LIT if (frame - FIRST - phase) % FPS < FPS // 2 else DARK


def _entropy(p: float) -> float:
    return -(p * log2(p) + (1 - p) * log2(1 - p)) if 0 < p < 1 else 0.0


@dataclass(frozen=True)
class Generation:
    tokens: Tokens
    probability: float
    gain: float = 0.0


def generate(tokens: Tokens) -> Generation:
    """Decode the most probable whole patch or request a useful observation."""
    budget, observed = _parse(tokens)
    # A uniform prior cancels in normalization. Marginalize phases that
    # generate the same patch before deciding how confident the model is.
    weights = [
        prod(1 - FLIP if emit(h, f) == v else FLIP for f, v in observed.items()) for h in range(FPS)
    ]
    total = sum(weights)
    weights = [w / total for w in weights]
    patches = [tuple(emit(h, f) for f in GAP) for h in range(FPS)]
    mass = defaultdict(float)
    for patch, weight in zip(patches, weights, strict=True):
        mass[patch] += weight
    best = max(mass, key=mass.get)
    p = mass[best]
    if p >= THRESHOLD:
        return Generation((PATCH, *best), p)
    if len(observed) >= budget:
        return Generation((HOLD,), p)

    def value(frame: int) -> float:
        # I(patch ; sensor) = H(sensor) - E_patch[H(sensor | patch)].
        joint = defaultdict(float)
        for h, weight in enumerate(weights):
            joint[patches[h]] += weight * (1 - FLIP if emit(h, frame) == LIT else FLIP)
        gain = _entropy(sum(joint.values())) - sum(
            prob * _entropy(joint[patch] / prob) for patch, prob in mass.items()
        )
        return round(gain, 10)  # equivalent choices break toward earlier frames

    choices = ((value(f), -f) for f in FRAMES if f not in GAP and f not in observed)
    gain, negative = max(choices)
    if gain <= 0:
        return Generation((HOLD,), p)
    return Generation((PROBE, POSITION[-negative]), p, gain)
