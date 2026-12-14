import tempfile
from pathlib import Path

import numpy as np

from dv2hdr10plus import core, itp, transcode
from dv2hdr10plus.core import log

CUTS, CUT_SECONDS, BLOCK = 12, 2, 16
JUST_NOTICEABLE = 1.0


def make_cuts(src, folder):
    length = float(core.out(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)]))
    cuts = []
    for i in range(CUTS):
        start, place = length * (i + 0.5) / CUTS, folder / f"{i:02d}"
        place.mkdir()
        core.run(["ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-y", "-ss", f"{start:.3f}", "-i", str(src),
                  "-map", "0:v:0", "-t", str(CUT_SECONDS), "-c", "copy", str(place / "cut.mkv")])
        transcode.extract_rpu(place / "cut.mkv", place, "7 FEL")
        cuts.append((start, place, list(core.iter_rpus(place / "RPU.json"))))
    return cuts


def active_window(rpu, width, height):
    area = transcode.ext_block(rpu, "Level5") or {}
    top, bottom, left, right = (area.get(f"active_area_{side}_offset", 0) for side in ("top", "bottom", "left", "right"))
    return slice(top, height - bottom), slice(left, width - right)


def block_means(planes, siting, window):
    rgb = itp.ycbcr10_to_rgb(*planes, core.CHROMA_POS[siting])[window]
    rows, columns = (n // BLOCK for n in rgb.shape[:2])
    return rgb[:rows * BLOCK, :columns * BLOCK].reshape(rows, BLOCK, columns, BLOCK, 3).mean((1, 3))


def dumped_frame(folder, k, width, height):
    luma = np.fromfile(folder / f"f{k}_out_y.u16", "<u2").reshape(height, width)
    chroma = np.fromfile(folder / f"f{k}_out_c.u16", "<u2").reshape(height // 2, width // 2, 2)
    return [plane.astype(np.int64) >> 6 for plane in (luma, chroma[..., 0], chroma[..., 1])]


def decoded_frame(path, k, width, height):
    return next(itp.decode(path, [k], width, height))[1:]


def measure_cut(task, place, rpus, siting, bitrate, size):
    k = len(rpus) // 2
    static = transcode.static_metadata(rpus, core.read_l1(place))
    encoded, before, _, _ = transcode.compose_encode(
        place / "cut.mkv", place, siting, task.encoder, bitrate, task.quality, static, False, size,
        extra=["--el", "--dump", str(k), str(place), "--dump-out-only"])
    window = active_window(rpus[k + len(rpus) - len(before.refresh)], *size)
    composed = block_means(dumped_frame(place, k, *size), transcode.OUT_SITING, window)
    difference = lambda planes, where: round(float(np.median(itp.delta_e(block_means(planes, where, window), composed))), 3)
    return {"without_second_layer": difference(decoded_frame(place / "cut.mkv", k, *size), siting),
            "after_reencode": difference(decoded_frame(encoded, k, *size), transcode.OUT_SITING)}


def choose(task, st):
    with tempfile.TemporaryDirectory(prefix="dv2hdr10plus_") as folder, task.stage("Comparing layers", CUTS, "cuts") as progress:
        cuts = make_cuts(task.input, Path(folder))
        if not any(rpu.get("el_type") == "FEL" for _, _, rpus in cuts for rpu in rpus):
            return {"choice": "convert", "reason": "the second layer carries no picture"}
        if task.profile7 == "compose":
            return {"choice": "compose", "reason": "asked for"}
        size, (_, siting) = (st["width"], st["height"]), core.chroma_siting(st)
        bitrate = task.bitrate * 1e6 if task.bitrate else (None if task.quality else transcode.video_bitrate(task.input))
        points = []
        for start, place, rpus in cuts:
            points.append({"start_s": round(start, 1), **measure_cut(task, place, rpus, siting, bitrate, size)})
            progress.add(1)
    without, after = (float(np.median([p[key] for p in points])) for key in ("without_second_layer", "after_reencode"))
    result = {"choice": "compose" if without - after > JUST_NOTICEABLE else "keep",
              "reason": "distance to the full two-layer picture, median over the cuts of the median delta E ITP of 16x16 blocks; "
                        f"compose if it shrinks by more than {JUST_NOTICEABLE} (just noticeable, BT.2124)",
              "without_second_layer": round(without, 3), "after_reencode": round(after, 3), "cuts": points}
    log(f"7 FEL: without the second layer {without:.2f}, after a re-encode {after:.2f} -> {result['choice']}")
    return result
