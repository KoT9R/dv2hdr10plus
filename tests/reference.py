import numpy as np

PERCENTILES = {1: 1.0, 25: 25.0, 50: 50.0, 75: 75.0, 90: 90.0, 95: 95.0, 99: 99.98}


def to_nits(signal):
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    powered = np.power(np.clip(signal, 0, 1), 1 / m2)
    return 10000 * np.power(np.maximum(powered - c1, 0) / (c2 - c3 * powered), 1 / m1)


def to_pq12(nits):
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    powered = np.power(np.clip(np.asarray(nits, float), 0, 10000) / 10000, m1)
    return np.power((c1 + c2 * powered) / (1 + c3 * powered), m2) * 4095


def upsampled(chroma):
    chroma = chroma.astype(float)
    wide = np.empty((chroma.shape[0], 2 * chroma.shape[1]))
    wide[:, 0::2] = chroma
    wide[:, 1::2] = 0.5 * (chroma + np.concatenate([chroma[:, 1:], chroma[:, -1:]], 1))
    above, below = np.concatenate([wide[:1], wide[:-1]]), np.concatenate([wide[1:], wide[-1:]])
    full = np.empty((2 * chroma.shape[0], wide.shape[1]))
    full[0::2], full[1::2] = 0.75 * wide + 0.25 * above, 0.75 * wide + 0.25 * below
    return full


def light(luma, cb, cr):
    y, b_y, r_y = (luma.astype(float) - 64) / 876, (upsampled(cb) - 512) / 896, (upsampled(cr) - 512) / 896
    red, blue = y + 2 * (1 - 0.2627) * r_y, y + 2 * (1 - 0.0593) * b_y
    green = (y - 0.2627 * red - 0.0593 * blue) / (1 - 0.2627 - 0.0593)
    return [to_nits(channel).ravel() for channel in (red, green, blue)]


def rank(values, percent):
    return np.percentile(values, percent, method="inverted_cdf")


def scene(frames):
    rgb = [light(*frame) for frame in frames]
    brightest = [np.max(frame, axis=0) for frame in rgb]
    pooled, luminance = np.concatenate(brightest), [0.2627 * r + 0.6780 * g + 0.0593 * b for r, g, b in rgb]
    levels = {slot: [rank(frame, percent) for frame in brightest] for slot, percent in PERCENTILES.items()}
    return {
        "average": pooled.mean(),
        "peaks": [max(frame[channel].max() for frame in rgb) for channel in range(3)],
        "levels": {slot: np.max(found) if slot == 99 else np.mean(found) for slot, found in levels.items()},
        "scene_levels": {slot: rank(pooled, percent) for slot, percent in PERCENTILES.items()},
        "brightest_99_99": max(rank(frame, 99.99) for frame in luminance),
        "percent_below_100": 100 * np.mean(pooled <= 100),
    }
