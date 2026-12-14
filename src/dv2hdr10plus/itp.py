import subprocess
import numpy as np

M1, M2 = 2610 / 16384, 2523 / 4096 * 128
C1, C2, C3 = 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32
RGB2LMS = np.array([[1688, 2146, 262], [683, 2951, 462], [99, 309, 3688]]) / 4096       # BT.2100
LMS2ICTCP = np.array([[2048, 2048, 0], [6610, -13613, 7003], [17933, -17390, -543]]) / 4096


def eotf(e):
    p = np.power(np.clip(e, 0.0, 1.0), 1 / M2)
    return np.power(np.maximum(p - C1, 0.0) / (C2 - C3 * p), 1 / M1)


def oetf(l):
    y = np.power(np.clip(l, 0.0, 1.0), M1)
    return np.power((C1 + C2 * y) / (1 + C3 * y), M2)


def itp(rgb_pq):
    ictcp = oetf(eotf(rgb_pq) @ RGB2LMS.T) @ LMS2ICTCP.T
    ictcp[..., 1] *= 0.5  # T = 0.5 Ct
    return ictcp


def delta_e(a, b):
    """Per-pixel Delta E ITP; a, b: (..., 3) R'G'B' PQ in [0, 1]."""
    return 720.0 * np.sqrt(np.sum((itp(a) - itp(b)) ** 2, axis=-1))


def ycbcr10_to_rgb(y, cb, cr, chroma_position=(0, 128)):
    """Limited-range BT.2020 NCL Y'CbCr (10 bit, 4:2:0, left siting by default) -> R'G'B' PQ, bilinear chroma."""
    h, w = y.shape

    def up(c):
        def axis(n_out, n_in, d):
            u = (np.arange(n_out) - d) / 2.0
            i0 = np.floor(u).astype(np.int64)
            f = u - i0
            return np.clip(i0, 0, n_in - 1), np.clip(i0 + 1, 0, n_in - 1), f
        x0, x1, fx = axis(w, c.shape[1], chroma_position[0] / 256)
        y0, y1, fy = axis(h, c.shape[0], chroma_position[1] / 256)
        rows = c[y0] * (1 - fy)[:, None] + c[y1] * fy[:, None]
        return rows[:, x0] * (1 - fx) + rows[:, x1] * fx

    yn = (y - 64.0) / 876.0
    cbn, crn = (up(cb.astype(float)) - 512.0) / 896.0, (up(cr.astype(float)) - 512.0) / 896.0
    r = yn + 1.4746 * crn
    b = yn + 1.8814 * cbn
    g = (yn - 0.2627 * r - 0.0593 * b) / 0.6780
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


def decode(video, ks, w, h):
    sel = "+".join(f"eq(n\\,{k})" for k in ks)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-noautorotate", "-i", str(video), "-map", "0:v:0",
                          "-vf", f"select='{sel}'", "-fps_mode", "passthrough", "-pix_fmt", "yuv420p10le", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    n = w * h * 3 // 2
    d = np.frombuffer(raw, "<u2").astype(np.int64)
    for i, k in enumerate(sorted(ks)):
        f = d[i * n:(i + 1) * n]
        yield k, f[:w * h].reshape(h, w), f[w * h:w * h * 5 // 4].reshape(h // 2, w // 2), f[w * h * 5 // 4:].reshape(h // 2, w // 2)
