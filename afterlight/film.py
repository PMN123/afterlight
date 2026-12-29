"""Synthetic footage, the actual PNG-reading tool and its three cache policies."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageStat

from .model import FIRST, FPS, FRAMES, GAP

ART = Path(__file__).resolve().parents[1] / "static" / "art"
MODES = ("before", "guard", "fixed")
ROI = (702, 126, 707, 131)  # lamp, 5 x 5 pixels, right/bottom exclusive


def fixture(phase: int) -> tuple[dict[int, bytes], str]:
    """Return intact PNGs and a separate withheld answer. Never include gap PNGs."""
    if type(phase) is not int or not 0 <= phase < FPS:
        raise ValueError("Phase must be an integer from 0 to 23")
    cycle = "1" * 12 + "0" * 12
    track = cycle[-phase:] + cycle[:-phase]
    cels = {
        key: (ART / name).read_bytes() for key, name in (("1", "light-on.png"), ("0", "light-off.png"))
    }
    source = {f: cels[track[f - FIRST]] for f in FRAMES if f not in GAP}
    return source, "".join(track[f - FIRST] for f in GAP)


def brightness(png: bytes) -> float:
    with Image.open(BytesIO(png), formats=["PNG"]) as image:
        if image.size != (960, 540) or image.mode != "RGB":
            raise ValueError("Expected a 960 by 540 RGB cel")
        return round(ImageStat.Stat(image.crop(ROI).convert("L")).mean[0], 2)


@dataclass(frozen=True)
class Sample:
    requested: int
    served: int
    key: str
    hit: bool
    luma: float

    @property
    def lit(self) -> bool:
        return self.luma >= 128


class FrameMismatch(Exception):
    def __init__(self, sample: Sample):
        super().__init__("Cache returned a different frame")
        self.sample = sample


class Scanner:
    """One per clip and run. There is no cross-clip cache."""

    def __init__(self, source: dict[int, bytes], mode: str):
        if mode not in MODES:
            raise ValueError("Unknown cache policy")
        self.source = source
        self.mode = mode
        self.cache: dict[str, tuple[int, float]] = {}

    def read(self, frame: int) -> Sample:
        if type(frame) is not int or frame in GAP or frame not in self.source:
            raise ValueError("Frame unavailable")
        # The reproduced regression is flooring to seconds before memoizing.
        key = f"frame:{frame}" if self.mode == "fixed" else f"sec:{frame // FPS}"
        hit = key in self.cache
        if not hit:
            self.cache[key] = (frame, brightness(self.source[frame]))
        served, luma = self.cache[key]
        result = Sample(frame, served, key, hit, luma)
        if self.mode != "before" and served != frame:
            raise FrameMismatch(result)
        return result
