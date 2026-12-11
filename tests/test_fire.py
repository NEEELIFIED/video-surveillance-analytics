import numpy as np

from sentinel.detectors import FireSmokeDetector


def frames(flicker: bool, n: int = 8):
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        f = np.full((240, 320, 3), 60, np.uint8)
        if flicker:
            top = 110 - int(rng.integers(-8, 9))
            f[top:150, 140:180] = (0, 140 + int(rng.integers(0, 60)), 255)  # orange to yellow, changing
        else:
            f[110:150, 140:180] = (0, 160, 255)
        out.append(f)
    return out


def test_static_orange_object_is_not_fire():
    detector = FireSmokeDetector()
    assert not any(detector(f) for f in frames(flicker=False))


def test_flickering_flame_is_fire():
    detector = FireSmokeDetector()
    hits = [detector(f) for f in frames(flicker=True)]
    assert any(kind == "fire" for found in hits for kind, _, _ in found)


def test_people_are_masked_out():
    detector = FireSmokeDetector()
    hits = [detector(f, exclude=[(120, 80, 200, 170)]) for f in frames(flicker=True)]
    assert not any(hits)
