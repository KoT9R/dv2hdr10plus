import numpy as np
import pytest

import reference
from dv2hdr10plus import core

WIDTH, HEIGHT = 960, 544
HALF = (HEIGHT // 2, WIDTH // 2)


def flat(code):
    return np.full(HALF, code)


def pictures():
    chance = np.random.default_rng(1)
    sparse = np.full((HEIGHT, WIDTH), 64)
    sparse.flat[chance.choice(sparse.size, 400, replace=False)] = chance.integers(700, 941, 400)
    return {
        "grey ramp": [(np.resize(np.arange(64, 941), WIDTH * HEIGHT).reshape(HEIGHT, WIDTH), flat(512), flat(512))],
        "coloured noise": [(chance.integers(210, 801, (HEIGHT, WIDTH)), flat(440), flat(600))],
        "varying chroma": [(chance.integers(300, 701, (HEIGHT, WIDTH)), chance.integers(472, 553, HALF), chance.integers(472, 553, HALF))],
        "outside the gamut": [(chance.integers(64, 941, (HEIGHT, WIDTH)), chance.integers(64, 961, HALF), chance.integers(64, 961, HALF))],
        "sparse highlights": [(sparse, flat(512), flat(512))],
        "two different frames": [(chance.integers(100, 400, (HEIGHT, WIDTH)), flat(500), flat(530)),
                                 (chance.integers(500, 900, (HEIGHT, WIDTH)), flat(520), flat(505))],
    }


@pytest.mark.parametrize("mode", ["strict", "studio"])
@pytest.mark.parametrize("name", pictures())
def test_gpu_agrees_with_an_exact_calculation(tmp_path, name, mode):
    frames, raw = pictures()[name], tmp_path / "frames.yuv"
    raw.write_bytes(b"".join(plane.astype("<u2").tobytes() for frame in frames for plane in frame))
    stats = core.ShotStats(65535, [(0, len(frames))], with_y=True)
    core.measure_gpu(["--raw", str(WIDTH), str(HEIGHT), str(raw)], stats, "left")
    expected, stored = reference.scene(frames), core.scene_entries([stats.shot_values(0)], mode)[0]["LuminanceParameters"]
    values = dict(zip(core.DIST_INDEX, stored["LuminanceDistributions"]["DistributionValues"]))
    levels = expected["levels" if mode == "studio" else "scene_levels"]
    pairs = [(expected["average"], stored["AverageRGB"]), *zip(expected["peaks"], stored["MaxScl"]),
             *((nits, values[slot]) for slot, nits in levels.items())]
    for nits, units in pairs:
        assert abs(reference.to_pq12(nits) - reference.to_pq12(units / 10)) <= 1 or abs(nits * 10 - units) <= 1
    if mode == "strict":
        assert (values[5], values[10]) == (0, 255)
    else:
        assert abs(reference.to_pq12(expected["brightest_99_99"]) - reference.to_pq12(values[5] / 10)) <= 1
        assert abs(expected["percent_below_100"] - values[10]) <= 1
