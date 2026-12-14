import csv
import functools
import hashlib
import json
import logging
import math
import mmap
import os
import re
import shutil
import subprocess
import sysconfig
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from dv2hdr10plus import __version__ as TOOL_VERSION


class ConversionError(Exception):
    pass


def log(*parts):
    logging.getLogger("dv2hdr10plus").info(" ".join(str(part) for part in parts))

# SMPTE ST 2084 constants
M1, M2 = 2610 / 16384, 2523 / 4096 * 128
C1, C2, C3 = 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32

PQ12 = 4095            # histogram bins and DV L1 share the 12-bit PQ code scale
Y_WEIGHTS = (0.2627, 0.6780, 0.0593)  # BT.2020 luminance from linear R, G, B

DIST_INDEX = [1, 5, 10, 25, 50, 75, 90, 95, 99]
# CDF entries: slot -> percentage. ST 2094-40:2020: use 99.98 whenever "99" appears.
CDF_SLOTS = {1: 1.0, 25: 25.0, 50: 50.0, 75: 75.0, 90: 90.0, 95: 95.0, 99: 99.98}
# ST 2094-40:2020 §8.5.4:
# V1 = 0.00000, V2 = 0.00255 (normalized, 1.0 = 10000 cd/m2) = 0 and 255 in 0.1-nit units.
V1_STRICT, V2_STRICT = 0, 255
V1_PERCENT = 99.99     # Nit99y, experimental mode only

# 4:2:0 chroma sample position in the luma grid, 1/256 units, per AVChromaLocation.
CHROMA_POS = {"left": (0, 128), "center": (128, 128), "topleft": (0, 0), "top": (128, 0),
              "bottomleft": (0, 256), "bottom": (128, 256)}

IRAP, RASL, CRA_BLA = range(16, 22), (8, 9), (16, 17, 18, 21)


def pq_eotf(e):
    """Normalized PQ signal (0..1) -> nits."""
    p = np.power(np.clip(e, 0.0, 1.0), 1 / M2)
    return 10000.0 * np.power(np.maximum(p - C1, 0) / (C2 - C3 * p), 1 / M1)


def pq_oetf(nits):
    y = np.power(np.clip(nits, 0.0, 10000.0) / 10000.0, M1)
    return np.power((C1 + C2 * y) / (1 + C3 * y), M2)


def run(cmd, allowed=(0,), stdin=None, stdout=subprocess.PIPE):
    cmd = [str(part) for part in cmd]
    log("+", *cmd)
    result = subprocess.run(cmd, stdin=stdin, stdout=stdout, stderr=subprocess.PIPE, text=True, errors="replace")
    said = "\n".join(part.strip() for part in (result.stdout, result.stderr) if part and part.strip())
    if result.returncode not in allowed:
        raise ConversionError(f"{Path(cmd[0]).name} failed: {said or f'exit code {result.returncode}'}")
    if said:
        log(said)
    return said


class Child:
    def __init__(self, cmd, bufsize=-1, stdout=subprocess.PIPE):
        self.cmd = [str(part) for part in cmd]
        log("+", *self.cmd)
        self.errors = tempfile.TemporaryFile()
        self.process = subprocess.Popen(self.cmd, stdout=stdout, stderr=self.errors, bufsize=bufsize)
        self.stdout = self.process.stdout

    def finish(self):
        code = self.process.wait()
        self.errors.seek(0)
        said = self.errors.read().decode(errors="replace").strip()
        if code != 0:
            raise ConversionError(f"{Path(self.cmd[0]).name} failed: {said or f'exit code {code}'}")
        if said:
            log(said)
        return said


def out(cmd):
    result = subprocess.run([str(part) for part in cmd], capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        raise ConversionError(f"{Path(cmd[0]).name} failed: {result.stderr.strip() or f'exit code {result.returncode}'}")
    return result.stdout


def probe(src):
    info = json.loads(out(["ffprobe", "-v", "error", "-select_streams", "v:0",
                           "-show_entries", "stream=width,height,chroma_location:stream_side_data",
                           "-of", "json", str(src)]))
    st = info["streams"][0]
    dovi = next((sd for sd in st.get("side_data_list", [])
                 if sd.get("side_data_type") == "DOVI configuration record"), None)
    if dovi is None:
        raise ConversionError("This film has no Dolby Vision")
    return st, dovi


def chroma_siting(st):
    """VUI chroma location; absent VUI means chroma_sample_loc_type 0 = left in HEVC."""
    vui = st.get("chroma_location", "unspecified")
    used = "left" if vui in ("unspecified", "unknown") else vui
    if used not in CHROMA_POS:
        raise ConversionError(f"Unsupported chroma location {vui}")
    return vui, used


def check_profile(dovi, rpu_summary):
    prof, compat = dovi["dv_profile"], dovi["dv_bl_signal_compatibility_id"]
    if prof == 8 and compat in (1, 6):
        return f"8.{compat}"
    if prof == 7:
        m = re.search(r"Profile: 7 \(([^)]*)\)", rpu_summary)
        if not m:
            raise ConversionError("Profile 7: dovi_tool does not say whether the enhancement layer is MEL or FEL")
        return "7 MEL" if m.group(1) == "MEL" else "7 FEL"
    raise ConversionError(f"Dolby Vision profile {prof}.{compat} is not supported")


def iter_rpus(path):
    decoder, text, at = json.JSONDecoder(), "", 0
    with open(path) as f:
        while chunk := f.read(1 << 24):
            text, at = text[at:] + chunk, 0
            while (start := text.find("{", at)) >= 0:
                try:
                    rpu, at = decoder.raw_decode(text, start)
                except json.JSONDecodeError:
                    break
                yield rpu


def read_l1(work):
    with open(work / "L1.csv") as f:
        rows = list(csv.DictReader(f))
    return np.array([[int(r["min_pq"]), int(r["max_pq"]), int(r["avg_pq"])] for r in rows])


def iter_nals(mm):
    """(start, end, nal_unit_type, nuh_layer_id) of every NAL in an Annex-B buffer.

    end excludes the next start code and trailing zero bytes (the zero_byte of a 4-byte
    start code), so the same NAL compares equal whichever start code precedes it.
    """
    j = mm.find(b"\x00\x00\x01")
    while j >= 0:
        s = j + 3
        n = mm.find(b"\x00\x00\x01", s)
        e = len(mm) if n < 0 else n
        while e > s and mm[e - 1] == 0:
            e -= 1
        if e - s >= 3:
            yield s, e, (mm[s] >> 1) & 0x3F, ((mm[s] & 1) << 5) | (mm[s + 1] >> 3)
        j = n


def nal_digest(nal):
    return hashlib.blake2b(nal, digest_size=16).digest()


def extradata_nals(container):
    """NAL units of the container's hvcC (CodecPrivate) as {nal_type: set(digest)}.

    hevc_mp4toannexb inserts these before every IRAP when the stream is extracted, so
    a SEI that mkvmerge copied into hvcC shows up once more at each IRAP.
    """
    dump = json.loads(out(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=extradata", "-show_data", "-of", "json", str(container)]))["streams"][0]
    hexs = "".join(m.replace(" ", "") for m in
                   re.findall(r"^[0-9a-f]{8}: ((?:[0-9a-f]{2,4} ?)+)", dump.get("extradata", ""), re.M))
    b, nals = bytes.fromhex(hexs), {}
    if len(b) < 23 or b[0] != 1:
        return nals
    i = 23
    for _ in range(b[22]):
        t, n = b[i] & 0x3F, int.from_bytes(b[i + 1:i + 3], "big")
        i += 3
        for _ in range(n):
            ln = int.from_bytes(b[i:i + 2], "big")
            nals.setdefault(t, set()).add(nal_digest(b[i + 2:i + 2 + ln].rstrip(b"\x00")))
            i += 2 + ln
    return nals


def scan_hevc(path, irap_sei=frozenset()):
    """Decode-order summary of the base layer (nuh_layer_id 0) of an Annex-B stream.

    au_types: first-slice NAL type per access unit; vcl: digest of every slice NAL;
    ps: digests of VPS/SPS/PPS; rpu / sei: (AU index, digest) of DV RPU NALs and of SEI
    NALs other than HDR10+; hdr10plus: HDR10+ parsed from the prefix SEI of each AU.
    Same slices and parameter sets => same decoded pixels (HEVC decoding is deterministic).
    irap_sei: digests of hvcC SEI; one copy per IRAP access unit is dropped from "sei"
    because the extraction inserted it (see extradata_nals).
    """
    s = {"au_types": [], "vcl": [], "ps": set(), "rpu": [], "el": [], "sei": [], "hdr10plus": []}
    pending = None
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for a, b, t, layer in iter_nals(mm):
            if layer != 0:
                continue
            nal = mm[a:b]
            if t < 32:
                if nal[2] & 0x80:  # first_slice_segment_in_pic_flag: a new access unit
                    s["au_types"].append(t)
                    s["hdr10plus"].append(pending)
                    pending = None
                s["vcl"].append(nal_digest(nal))
            elif t in (32, 33, 34):
                s["ps"].add(nal_digest(nal))
            elif t == 62:
                s["rpu"].append((len(s["au_types"]) - 1, nal_digest(nal)))
            elif t == 63:
                s["el"].append((len(s["au_types"]) - 1, nal_digest(nal)))
            elif t in (39, 40):
                h = parse_hdr10plus_sei(nal[2:].replace(b"\x00\x00\x03", b"\x00\x00"))
                if h is not None and t == 39:
                    pending = h
                else:
                    au = len(s["au_types"]) - (t == 40)
                    s["sei"].append((au, nal_digest(nal) if h is None else b"suffix-hdr10plus"))
    s["sei_set"] = {d for _, d in s["sei"]}
    dropped, keep = set(), []
    for au, d in s["sei"]:
        if d in irap_sei and au < len(s["au_types"]) and s["au_types"][au] in IRAP and (au, d) not in dropped:
            dropped.add((au, d))
        else:
            keep.append((au, d))
    s["sei"] = keep
    return s


class Bits:
    def __init__(self, data):
        self.v, self.n, self.pos = int.from_bytes(data, "big"), len(data) * 8, 0

    def u(self, k):
        self.pos += k
        if self.pos > self.n:
            raise ValueError("HDR10+ payload too short")
        return (self.v >> (self.n - self.pos)) & ((1 << k) - 1)


def parse_hdr10plus_sei(rbsp):
    """ST 2094-40 (T.35, B5 003C 0001 04) from an SEI RBSP, or None. Third parser, independent
    of hdr10plus_tool and FFmpeg; follows the syntax of ST 2094-40 Annex / CTA-861-G."""
    i = 0
    while i + 2 < len(rbsp) and rbsp[i] != 0x80:  # 0x80 = rbsp_trailing_bits
        ptype = psize = 0
        while rbsp[i] == 0xFF:
            ptype += 255
            i += 1
        ptype += rbsp[i]
        i += 1
        while rbsp[i] == 0xFF:
            psize += 255
            i += 1
        psize += rbsp[i]
        i += 1
        payload = rbsp[i:i + psize]
        i += psize
        if ptype != 4 or payload[:6] != b"\xb5\x00\x3c\x00\x01\x04":
            continue
        r = Bits(payload[6:])
        h = {"application_version": r.u(8), "num_windows": r.u(2)}
        if h["num_windows"] != 1:
            return h
        h["targeted_system_display_maximum_luminance"] = r.u(27)
        h["targeted_peak_flag"] = r.u(1)
        if h["targeted_peak_flag"]:
            return h
        h["maxscl"] = [r.u(17), r.u(17), r.u(17)]
        h["average_maxrgb"] = r.u(17)
        n = r.u(4)
        dist = [(r.u(7), r.u(17)) for _ in range(n)]
        h["percentages"], h["percentiles"] = [p for p, _ in dist], [v for _, v in dist]
        h["fraction_bright_pixels"] = r.u(10)
        h["mastering_peak_flag"] = r.u(1)
        if h["mastering_peak_flag"]:
            return h
        h["tone_mapping_flag"] = r.u(1)
        if h["tone_mapping_flag"]:
            h["knee_point"] = [r.u(12), r.u(12)]
            h["anchors"] = [r.u(10) for _ in range(r.u(4))]
        h["color_saturation_mapping_flag"] = r.u(1)
        return h
    return None


def hdr10plus_errors(h, entry):
    """Every field of one parsed HDR10+ message against the expected LuminanceParameters."""
    if h is None:
        return ["no HDR10+"]
    lp, curve = entry["LuminanceParameters"], entry.get("BezierCurveData")
    exp = {"application_version": 1, "num_windows": 1,
           "targeted_system_display_maximum_luminance": entry["TargetedSystemDisplayMaximumLuminance"],
           "targeted_peak_flag": 0, "maxscl": lp["MaxScl"], "average_maxrgb": lp["AverageRGB"],
           "percentages": DIST_INDEX, "percentiles": lp["LuminanceDistributions"]["DistributionValues"],
           "fraction_bright_pixels": 0, "mastering_peak_flag": 0, "tone_mapping_flag": int(curve is not None),
           "color_saturation_mapping_flag": 0}
    if curve is not None:
        exp |= {"knee_point": [curve["KneePointX"], curve["KneePointY"]], "anchors": curve["Anchors"]}
    return [k for k, v in exp.items() if h.get(k) != v]

SHOWINFO_FRAME = re.compile(r"\] n:\s*(\d+) pts:\s*(-?\d+) pts_time:\S+.*?type:(\w)")
SHOWINFO_HDR = re.compile(r"HDR10\+\): application version: (\d+), num_windows: (\d+), .*?maxscl: \{([\d.,]+)\}, "
                          r"average_maxrgb: ([\d.]+), distribution_maxrgb: \{(.*?)\}, fraction_bright_pixels: ([\d.]+)")
SHOWINFO_REFRESH = re.compile(r"scene_refresh_flag=(\d)")


def decoded_frames(path, hwaccel=True, decoder=()):
    """Per decoded frame, in FFmpeg's output order: pts, picture type, HDR10+ as FFmpeg parsed
    it (showinfo prints 4 decimals, i.e. steps of 10 units of 0.1 nit) and DV scene_refresh_flag.

    VideoToolbox decode with frames left on the GPU: no pixels are copied, only side data read.
    """
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-nostdin"]
    if hwaccel:
        cmd += ["-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld"]
    cmd += [*decoder, "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough", "-vf", "showinfo=checksum=0",
            "-enc_time_base", "demux", "-f", "null", "-"]
    proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True)
    frames = []
    for line in proc.stderr:
        if m := SHOWINFO_FRAME.search(line):
            frames.append({"n": int(m[1]), "pts": int(m[2]), "type": m[3], "hdr": None, "refresh": None})
        elif frames and (m := SHOWINFO_HDR.search(line)):
            frames[-1]["hdr"] = {"application_version": int(m[1]), "num_windows": int(m[2]),
                                 "maxscl": m[3].split(","), "average_maxrgb": m[4],
                                 "dist": re.findall(r"\((\d+),([\d.]+)\)", m[5]), "fbp": m[6]}
        elif frames and (m := SHOWINFO_REFRESH.search(line)):
            frames[-1]["refresh"] = int(m[1])
    if proc.wait() != 0:
        raise ConversionError(f"decode of {path} failed")
    if [f["n"] for f in frames] != list(range(len(frames))):
        raise ConversionError(f"showinfo frame numbering broken for {path}")
    return frames


def showinfo_errors(hdr, entry):
    """FFmpeg's own parse, compared at its print precision (%.4f of value / 100000)."""
    if hdr is None:
        return ["no HDR10+"]
    lp = entry["LuminanceParameters"]
    f = lambda v: f"{v / 100000:.4f}"
    vals = lp["LuminanceDistributions"]["DistributionValues"]
    err = []
    if hdr["application_version"] != 1 or hdr["num_windows"] != 1:
        err.append("version/windows")
    if hdr["maxscl"] != [f(v) for v in lp["MaxScl"]] or hdr["average_maxrgb"] != f(lp["AverageRGB"]):
        err.append("maxscl/average")
    if hdr["dist"] != [(str(p), f(v)) for p, v in zip(DIST_INDEX, vals)] or hdr["fbp"] != "0.0000":
        err.append("distribution/fbp")
    return err


def undecodable_leading(types):
    """RASL pictures of a CRA/BLA that starts the stream are never output by a decoder."""
    if not types or types[0] not in CRA_BLA:
        return 0
    n = 0
    for t in types[1:]:
        if t in IRAP:
            break
        n += t in RASL
    return n


def inject(hevc, json_path, dst):
    said = run(["hdr10plus_tool", "inject", "-i", hevc, "-j", json_path, "-o", dst])
    # The injector only warns on a length mismatch and then duplicates or skips metadata.
    if "warning" in said.lower():
        raise ConversionError(f"hdr10plus_tool warned about {json_path.name}: {said}")


def index_stream(hevc, work, n_au, scan_in):
    """The calibration's index stream: hdr10plus_tool injects a JSON whose entry j encodes j.

    hdr10plus_tool assigns JSON entry j by its own display-order parser; FFmpeg may order or
    drop frames differently (RASL of a leading CRA, RADL), and inject -> extract cannot see
    that. Decoding this stream tells, per decoded frame k, which slot q(k) it carries.
    Returns the stream and the access unit of each slot (our parser, exact, decode order).
    """
    # showinfo prints values / 100000 with 4 decimals, so j is encoded in steps of 10 units.
    zero = {"DistributionIndex": DIST_INDEX, "DistributionValues": [0] * 9}
    idx = [{"LuminanceParameters": {"AverageRGB": j % 10000 * 10, "LuminanceDistributions": zero,
                                    "MaxScl": [j // 10000 * 10, 0, 0]},
            "NumberOfWindows": 1, "TargetedSystemDisplayMaximumLuminance": 0} for j in range(n_au)]
    path = work / "calib_index.json"
    path.write_text(json.dumps(build_json(idx, list(range(n_au)))))
    calib = work / "calib.hevc"
    inject(hevc, path, calib)
    scan = scan_hevc(calib)
    # The GPU path measures the pixels of this stream instead of the input: same slices and
    # parameter sets => same decoded pixels.
    if scan["vcl"] != scan_in["vcl"] or scan["ps"] != scan_in["ps"] or scan["au_types"] != scan_in["au_types"]:
        raise ConversionError(f"calibration: slices of {calib.name} differ from {hevc.name} "
                 f"(first VCL difference {first_diff(scan_in['vcl'], scan['vcl'])})")
    au_of_slot = {}
    for au, h in enumerate(scan["hdr10plus"]):
        if h is None or h.get("maxscl") is None:
            raise ConversionError(f"calibration: access unit {au} has no HDR10+")
        au_of_slot[index_slot(h["maxscl"][0], h["average_maxrgb"])] = au
    return calib, au_of_slot


def index_slot(maxscl0, average_maxrgb):
    """Slot j encoded by the index JSON, from coded values (units of 0.1 nit)."""
    return maxscl0 // 10 * 10000 + average_maxrgb // 10


def frame_order(slots, refresh, au_of_slot, n_au, n_skip, work):
    """Checks the slot and DV shot flag of every decoded frame and writes order.json:
    q(k) = slot of decoded frame k, and the access unit that decodes to frame k."""
    if len(set(slots)) != len(slots) or not all(0 <= j < n_au for j in slots):
        raise ConversionError("calibration: decoded frames carry repeated or invalid slots")
    missing = sorted(set(range(n_au)) - set(slots))
    # Only the RASL of a leading CRA may be missing, and they are displayed before it.
    if missing != list(range(n_skip)):
        raise ConversionError(f"calibration: slots without a decoded frame {missing[:10]} "
                 f"(expected only {n_skip} leading RASL)")
    # Decoded frame k comes from access unit au_of_decoded[k]. FFmpeg's frame pts cannot tell this:
    # with leading RASL dropped it re-stamps frames (best-effort pts). Decoding is deterministic, so
    # the map holds for any stream with the same slices.
    order = {"slot_of_decoded": slots, "au_of_decoded": [au_of_slot[j] for j in slots],
             "scene_refresh": refresh, "undecodable_slots": missing,
             "is_shifted_identity": slots == list(range(n_skip, n_au))}
    (work / "order.json").write_text(json.dumps(order))
    return order


def shots_from_refresh(refresh):
    starts = [k for k, r in enumerate(refresh) if k == 0 or r]
    return list(zip(starts, starts[1:] + [len(refresh)]))


class ShotStats:
    """Per-pixel statistics, pooled per shot (frames add counts, never percentiles).

    Frames come in decoded order and are added to the open shot. A frame starts a new shot when
    the calibration says so (shots given) or, when shots is None, when its own DV
    scene_refresh_flag is set (GPU path: the flag arrives with the frame's statistics). The flag
    sits on the first frame of a shot, so a frame's shot is known when the frame arrives and
    nothing per frame has to be kept; sums run in the same frame order either way.
    """

    def __init__(self, white, shots, with_y):
        e = np.minimum(np.arange(65536) / white, 1.0)   # 16-bit code -> normalized PQ
        self.e = e
        self.nits = pq_eotf(e)                           # 16-bit code -> linear nits
        self.bin12 = np.rint(e * PQ12).astype(np.intp)   # 16-bit code -> 12-bit PQ bin
        self.starts = None if shots is None else {s for s, _ in shots}
        self.shots, self.shot_of = [], []         # (first, end) per shot; shot of each frame
        self.n_px, self.sum_lin = [], []          # pixels; sum of linear maxRGB, nits
        self.ch_max, self.hist_m = [], []         # R, G, B max, nits; PQ(maxRGB), 4096 bins
        self.frame_mean_pq = []                   # observation vs L1 avg only
        self.with_y = with_y
        self.frame_cdf, self.frame_nit99y, self.below_100 = [], [], []
        if with_y:
            self.nits32 = self.nits.astype(np.float32)
            # Bin k holds PQ codes that round to k: upper edge at (k + 0.5) / 4095, in nits.
            self.y_edges = pq_eotf((np.arange(PQ12) + 0.5) / PQ12).astype(np.float32)
            self.hist_y, self.y_max = [], []      # PQ(linear Y), 4096 bins; max Y

    def shot(self, i, refresh=None):
        """Shot of frame i, opening a new one if frame i starts it."""
        if i != len(self.shot_of):
            raise ConversionError(f"frame {i} arrived out of order")
        if i == 0 or (i in self.starts if self.starts is not None else refresh == 1):
            self.shots.append((i, i + 1))
            self.n_px.append(0)
            self.sum_lin.append(0.0)
            self.ch_max.append(np.zeros(3))
            self.hist_m.append(np.zeros(4096, np.int64))
            if self.with_y:
                self.hist_y.append(np.zeros(4096, np.int64))
                self.y_max.append(0.0)
                self.frame_cdf.append(dict.fromkeys(CDF_SLOTS, 0.0))
                self.frame_nit99y.append(0.0)
                self.below_100.append(0)
        else:
            self.shots[-1] = (self.shots[-1][0], i + 1)
        self.shot_of.append(len(self.shots) - 1)
        self.frame_mean_pq.append(0.0)
        return self.shot_of[i]

    def add(self, i, g, b, r):
        """numpy path: one frame of 16-bit R'G'B' planes."""
        m = np.maximum(np.maximum(r, g), b)
        h16 = np.bincount(m.ravel(), minlength=65536)
        hy, y_max = None, 0.0
        if self.with_y:
            n = self.nits32
            y = Y_WEIGHTS[0] * n[r] + Y_WEIGHTS[1] * n[g] + Y_WEIGHTS[2] * n[b]
            hy = np.bincount(np.searchsorted(self.y_edges, y.ravel(), side="right"), minlength=4096)
            y_max = float(y.max())
        self.add_counts(i, h16, (r.max(), g.max(), b.max()), hy, y_max)

    def add_kernel(self, i, hist12, sum_lin, sum_code, ch_codes, hy=None, y_max=0.0, refresh=None):
        """Rust and GPU paths: 4096 bins and exact per-pixel sums per frame."""
        k = self.shot(i, refresh)
        n = int(hist12.sum())
        self.sum_lin[k] += sum_lin
        self.n_px[k] += n
        self.hist_m[k] += hist12
        self.ch_max[k] = np.maximum(self.ch_max[k], self.nits[list(ch_codes)])
        self.frame_mean_pq[i] = sum_code / 65535 / n * PQ12
        if self.with_y:
            self.hist_y[k] += hy
            self.y_max[k] = max(self.y_max[k], y_max)
            self.add_frame_levels(k, hist12, hy)

    def add_counts(self, i, h16, ch_codes, hy=None, y_max=0.0):
        """Python path: maxRGB code histogram, max code per channel, Y histogram."""
        k = self.shot(i)
        n = int(h16.sum())
        # A pixel's 16-bit code maps to exactly one value, so h16 @ nits is the per-pixel
        # sum, not a binned approximation.
        self.sum_lin[k] += h16 @ self.nits
        self.n_px[k] += n
        self.hist_m[k] += np.bincount(self.bin12, weights=h16, minlength=4096).astype(np.int64)
        self.ch_max[k] = np.maximum(self.ch_max[k], self.nits[list(ch_codes)])
        self.frame_mean_pq[i] = h16 @ self.e / n * PQ12
        if self.with_y:
            self.hist_y[k] += hy
            self.y_max[k] = max(self.y_max[k], y_max)
            self.add_frame_levels(k, np.bincount(self.bin12, weights=h16, minlength=4096).astype(np.int64), hy)

    def add_frame_levels(self, k, hist, hist_y):
        levels = {slot: hist_percentile(hist, p) for slot, p in CDF_SLOTS.items()}
        for slot, x in levels.items():
            self.frame_cdf[k][slot] = max(self.frame_cdf[k][slot], x) if slot == 99 else self.frame_cdf[k][slot] + x
        self.frame_nit99y[k] = max(self.frame_nit99y[k], hist_percentile(hist_y, V1_PERCENT))
        self.below_100[k] += int(hist[:BINS_TO_100_NITS].sum())

    def studio_values(self, k, top):
        first, end = self.shots[k]
        cdf = {slot: min(x if slot == 99 else x / (end - first), top) for slot, x in self.frame_cdf[k].items()}
        return {"cdf": cdf, "nit99y": min(self.frame_nit99y[k], top), "percent_below_100_nits": 100 * self.below_100[k] / self.n_px[k]}

    def shot_values(self, k):
        """Unrounded shot statistics in nits."""
        top = float(self.ch_max[k].max())  # max(maxscl); a bin centre may not exceed it
        v = {
            "average_maxrgb": float(self.sum_lin[k] / self.n_px[k]),
            "maxscl": [float(x) for x in self.ch_max[k]],
            "cdf": {s: min(hist_percentile(self.hist_m[k], p), top) for s, p in CDF_SLOTS.items()},
            "p9999_maxrgb": min(hist_percentile(self.hist_m[k], V1_PERCENT), top),
        }
        if self.with_y:
            v["nit99y"] = min(hist_percentile(self.hist_y[k], V1_PERCENT), float(self.y_max[k]), top)
            v["studio"] = self.studio_values(k, top)
        return v

BINS_TO_100_NITS = int(pq_oetf(100.0) * PQ12) + 1


def hist_percentile(hist, pct):
    """Nearest rank: bin of the ceil(n * pct / 100)-th pixel, back to linear nits."""
    cum = np.cumsum(hist)
    b = int(np.searchsorted(cum, cum[-1] * pct / 100.0))  # first bin with cum >= n*pct/100
    return float(pq_eotf(min(b, PQ12) / PQ12))

def gpu_tool():
    beside = Path(sysconfig.get_path("scripts")) / "dvgpu"
    found = os.environ.get("DVGPU") or (str(beside) if beside.exists() else shutil.which("dvgpu"))
    if found is None:
        raise ConversionError("The GPU part (dvgpu) is not installed. Run: dv2hdr10plus doctor")
    return found


def gpu_records(stream, with_y):
    """Per-frame records of dvgpu: (hist, sum_lin, sum_code, (R, G, B) max codes, Y hist, max Y,
    (HDR10+ maxscl[0], average_maxrgb, DV scene_refresh_flag) of the frame, -1 = absent)."""
    size = 4096 * 4 + 8 + 8 + 16 + 12 + (4096 * 4 if with_y else 0)
    while rec := stream.read(size):
        if len(rec) != size:
            raise ConversionError("truncated dvgpu record")
        mx = np.frombuffer(rec[16400:16416], "<u4")
        yield (np.frombuffer(rec[:16384], "<u4"), float(np.frombuffer(rec[16384:16392], "<f8")[0]),
               int(np.frombuffer(rec[16392:16400], "<u8")[0]), tuple(int(v) for v in mx[:3]),
               np.frombuffer(rec[16428:], "<u4") if with_y else None, float(mx[3:4].view(np.float32)[0]),
               tuple(int(v) for v in np.frombuffer(rec[16416:16428], "<i4")))


def measure_gpu(source_args, stats, chroma_loc, progress=None):
    """dvgpu decodes with VideoToolbox in its own process, the frame stays in video memory, and only per-frame
    numbers come back (16 KB, 32 KB with Y). Each record also brings the frame's HDR10+ slot fields and the Dolby
    Vision scene_refresh_flag; the flag opens shots when stats was built without them."""
    h_pos, v_pos = CHROMA_POS[chroma_loc]
    cmd = [gpu_tool(), "stats", *source_args, "--chroma", str(h_pos), str(v_pos)] + (["--y"] if stats.with_y else [])
    t0 = time.perf_counter()
    proc = Child(cmd)
    meta = []
    for i, (hist, sum_lin, sum_code, ch, hy, y_max, m) in enumerate(gpu_records(proc.stdout, stats.with_y)):
        stats.add_kernel(i, hist.astype(np.int64), sum_lin, sum_code, ch,
                         None if hy is None else hy.astype(np.int64), y_max, refresh=m[2])
        meta.append(m)
        if progress is not None:
            progress.add(1)
    proc.finish()
    return len(meta), time.perf_counter() - t0, meta


def nits10(x):
    """nits -> HDR10+ 0.1-nit integer units, 0..100000."""
    return int(min(max(round(float(x) * 10), 0), 100000))


STUDIO_CURVE = json.loads(Path(__file__).with_name("studio_curve.json").read_text())
LINEAR_CURVE = {"Anchors": [102, 205, 307, 410, 512, 614, 717, 819, 922], "KneePointX": 0, "KneePointY": 0}


def scene_peak(luminance):
    return luminance["LuminanceDistributions"]["DistributionValues"][DIST_INDEX.index(99)] / 10


def tone_curve(luminance):
    peak, target = scene_peak(luminance), STUDIO_CURVE["target"]
    if peak <= target:
        return LINEAR_CURVE
    values = dict(zip(DIST_INDEX, luminance["LuminanceDistributions"]["DistributionValues"]))
    levels = [values[25], values[50], values[75], values[90], values[95], luminance["AverageRGB"]]
    top = float(pq_oetf(peak))
    shape = np.array([np.log(peak / target), *(min(float(pq_oetf(x / 10)), top) / top for x in levels)])
    features = np.concatenate([[1], shape, shape[0] * shape, shape[1:] ** 2])
    scaled = (features - np.array(STUDIO_CURVE["mean"])) / np.array(STUDIO_CURVE["std"])
    anchors = np.rint(scaled @ np.array(STUDIO_CURVE["weights"]))
    anchors = np.maximum.accumulate(np.clip(anchors, 0, STUDIO_CURVE["anchor_ceiling"]))
    knee = STUDIO_CURVE["knee_y"]
    return {"Anchors": [int(a) for a in anchors], "KneePointX": round(knee * target / peak), "KneePointY": knee}


def studio_entry(v):
    s = v["studio"]
    dist = {slot: nits10(x) for slot, x in s["cdf"].items()} | {5: nits10(s["nit99y"]), 10: round(s["percent_below_100_nits"])}
    luminance = {"AverageRGB": nits10(v["average_maxrgb"]),
                 "LuminanceDistributions": {"DistributionIndex": DIST_INDEX, "DistributionValues": [dist[i] for i in DIST_INDEX]},
                 "MaxScl": [nits10(x) for x in v["maxscl"]]}
    return {"BezierCurveData": tone_curve(luminance), "LuminanceParameters": luminance, "NumberOfWindows": 1,
            "TargetedSystemDisplayMaximumLuminance": STUDIO_CURVE["target"]}


def scene_entries(vals, mode):
    if mode != "studio":
        return [scene_entry(v, mode) for v in vals]
    return [studio_entry(v) for v in vals]


def scene_entry(v, mode):
    dist = {s: nits10(x) for s, x in v["cdf"].items()}
    dist[5] = nits10(v["nit99y"]) if mode == "experimental" else V1_STRICT
    dist[10] = V2_STRICT
    return {
        "LuminanceParameters": {
            "AverageRGB": nits10(v["average_maxrgb"]),
            "LuminanceDistributions": {
                "DistributionIndex": DIST_INDEX,
                "DistributionValues": [dist[i] for i in DIST_INDEX],
            },
            "MaxScl": [nits10(x) for x in v["maxscl"]],
        },
        "NumberOfWindows": 1,
        "TargetedSystemDisplayMaximumLuminance": 0,
    }


def build_json(slot_entries, scene_key):
    """Injector-order JSON. scene_key[j] groups consecutive slots into SceneId runs.

    application_version has no JSON field: hdr10plus_tool writes 1 (metadata_json.rs);
    JSONInfo.Version says the same and the output is checked for "application version=1".
    """
    frames, first, sid = [], [], -1
    for j, e in enumerate(slot_entries):
        if j == 0 or scene_key[j] != scene_key[j - 1]:
            sid += 1
            first.append(j)
        frames.append(dict(e, SceneFrameIndex=j - first[-1], SceneId=sid, SequenceFrameIndex=j))
    return {
        "JSONInfo": {"HDR10plusProfile": "B" if any("BezierCurveData" in e for e in slot_entries) else "A", "Version": "1.0"},
        "SceneInfo": frames,
        "SceneInfoSummary": {
            "SceneFirstFrameIndex": first,
            "SceneFrameNumbers": [b - a for a, b in zip(first, first[1:] + [len(frames)])],
        },
        "ToolInfo": {"Tool": "dv2hdr10plus", "Version": TOOL_VERSION},
    }


def checked_entries(values, mode):
    entries = scene_entries(values, mode)
    wrong = {k: e for k, entry in enumerate(entries) if (e := format_errors(entry["LuminanceParameters"], mode))}
    if wrong:
        raise ConversionError(f"The measured values do not fit HDR10+: {dict(list(wrong.items())[:3])}")
    return entries


def format_errors(lp, mode):
    """ST 2094-40 app_ver 1 / Profile A constraints on one frame's LuminanceParameters."""
    err = []
    d = lp["LuminanceDistributions"]
    vals = d["DistributionValues"]
    if d["DistributionIndex"] != DIST_INDEX:
        err.append(f"DistributionIndex {d['DistributionIndex']}")
    if any(not 0 <= x <= 100000 for x in vals + lp["MaxScl"] + [lp["AverageRGB"]]):
        err.append("value outside 0..100000")
    if mode == "studio" and not 0 <= vals[2] <= 100:
        err.append(f"V2 {vals[2]} is not a percentage")
    if mode != "studio" and vals[2] != V2_STRICT:
        err.append(f"V2 {vals[2]} != {V2_STRICT}")
    if mode == "strict" and vals[1] != V1_STRICT:
        err.append(f"V1 {vals[1]} != {V1_STRICT}")
    cdf = [vals[DIST_INDEX.index(s)] for s in CDF_SLOTS]
    if cdf != sorted(cdf):
        err.append(f"CDF not monotonic {cdf}")
    # Percentiles are clipped to max(MaxScl); V2 is a fixed constant and may exceed a dark scene's max.
    if max(cdf + [vals[1]]) > max(lp["MaxScl"]):
        err.append("a percentile is above max(MaxScl)")
    return err


def video_packets(path):
    stat = os.stat(path)
    return read_video_packets(str(path), stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=4)
def read_video_packets(path, _modified, _size):
    return json.loads(out(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "packet=size,pts_time,duration_time", "-of", "json", path]))["packets"]


def count_packets(path):
    return len(video_packets(path))


def packet_pts(path):
    """Presentation timestamps of the video packets, sorted (= display order), seconds."""
    packets = video_packets(path)
    if any("pts_time" not in p for p in packets):
        raise ConversionError(f"{path}: packets without pts")
    return sorted(float(p["pts_time"]) for p in packets)

MATROSKA = bytes.fromhex("1a45dfa3")
HEADER_CHECK = "container: video track header == source"
TRACK_FIELDS = {
    "language": ["language"],
    "language_ietf": ["language-ietf"],
    "track_name": ["name"],
    "default_track": ["flag-default"],
    "forced_track": ["flag-forced"],
    "flag_original": ["flag-original"],
}
PICTURE_FIELDS = {
    "color_matrix_coefficients": ["color-matrix-coefficients"],
    "color_primaries": ["color-primaries"],
    "color_transfer_characteristics": ["color-transfer-characteristics"],
    "color_range": ["color-range"],
    "chroma_siting": ["chroma-siting-horizontal", "chroma-siting-vertical"],
    "max_content_light": ["max-content-light"],
    "max_frame_light": ["max-frame-light"],
    "max_luminance": ["max-luminance"],
    "min_luminance": ["min-luminance"],
    "chromaticity_coordinates": [f"chromaticity-coordinates-{c}-{a}" for c in ("red", "green", "blue") for a in "xy"],
    "white_color_coordinates": ["white-coordinates-x", "white-coordinates-y"],
    "cropping": [f"pixel-crop-{side}" for side in ("left", "top", "right", "bottom")],
    "display_dimensions": ["display-width", "display-height"],
}


def video_header(path):
    tracks = json.loads(out(["mkvmerge", "-J", str(path)]))["tracks"]
    return next(t["properties"] for t in tracks if t["type"] == "video")


def frame_rates(path):
    stream = json.loads(out(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                             "stream=r_frame_rate,avg_frame_rate", "-of", "json", str(path)]))["streams"][0]
    return Fraction(stream["r_frame_rate"]), Fraction(stream["avg_frame_rate"])


def expected_video_header(src, fields):
    header = video_header(src)
    expected = {k: header[k] for k in fields if header.get(k) is not None}
    duration = header.get("default_duration")
    if duration is None:
        nominal, average = frame_rates(src)
        duration = round(1_000_000_000 / nominal) if nominal == average else None
    if duration is not None:
        expected["default_duration"] = duration
    return expected


def header_values(value):
    if isinstance(value, bool):
        return [str(int(value))]
    if isinstance(value, float):
        return [f"{value:.12f}"]
    return re.split("[,x]", value) if re.fullmatch(r"[\d.]+([,x][\d.]+)+", str(value)) else [str(value)]


def restore_video_header(src, dst, fields):
    names = {**fields, "default_duration": ["default-duration"]}
    edits = []
    for key, value in expected_video_header(src, fields).items():
        values = [str(value)] if key == "track_name" else header_values(value)
        for name, item in zip(names[key], values, strict=True):
            edits += ["--set", f"{name}={item}"]
    if edits:
        run(["mkvpropedit", "-q", str(dst), "--edit", "track:v1", *edits])


def header_differences(src, dst, fields):
    actual = video_header(dst)
    diff = {}
    for key, want in expected_video_header(src, fields).items():
        got = actual.get(key)
        same = math.isclose(got or 0, want, rel_tol=1e-6) if isinstance(want, float) else got == want
        if not same:
            diff[key] = [want, got]
    nominal, average = frame_rates(src)
    if nominal == average and frame_rates(dst)[0] != nominal:
        diff["ffprobe r_frame_rate"] = [str(nominal), str(frame_rates(dst)[0])]
    return diff


def is_matroska(path):
    with open(path, "rb") as film:
        return film.read(4) == MATROSKA


def streams_of(path, kinds):
    found = json.loads(out(["ffprobe", "-v", "error", "-show_entries", "stream=index,codec_type,codec_name", "-of", "json", path]))
    return [(stream["index"], stream.get("codec_name")) for stream in found["streams"] if stream.get("codec_type") in kinds]


def as_matroska(src, dst, kinds):
    chosen = streams_of(src, kinds)
    codecs = [part for k, (_, codec) in enumerate(chosen) if codec == "mov_text" for part in (f"-c:{k}", "srt")]
    run(["ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-y", "-i", src,
         *(part for index, _ in chosen for part in ("-map", f"0:{index}")), "-c", "copy", *codecs, dst])


def side_tracks(src, work):
    if is_matroska(src) or not streams_of(src, ("audio", "subtitle")):
        return src
    tracks = work / "tracks.mkv"
    if not tracks.exists():
        as_matroska(src, tracks, ("audio", "subtitle"))
    return tracks


def track_hashes(path, kinds=("audio", "subtitle")):
    maps = [part for index, _ in streams_of(path, kinds) for part in ("-map", f"0:{index}")]
    if not maps:
        return []
    hashes = out(["ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-i", path, *maps, "-c", "copy", "-f", "streamhash", "-hash", "md5", "-"])
    return [line.split(",", 1)[1] for line in hashes.splitlines()]


def mux(src, work, injected, dst):
    # Keep the source presentation timestamps instead of assuming a constant frame rate.
    ts = work / "timestamps.txt"
    ts.write_text("# timestamp format v2\n" + "".join(f"{t * 1000:.6f}\n" for t in packet_pts(src)))
    run(["mkvmerge", "-q", "-o", str(dst), "--timestamps", f"0:{ts}", str(injected), "-D", side_tracks(src, work)], allowed=(0, 1))
    restore_video_header(src, dst, TRACK_FIELDS | PICTURE_FIELDS)


def extract_hevc(container, dst):
    run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", str(container), "-map", "0:v:0",
         "-c:v", "copy", "-bsf:v", "hevc_mp4toannexb", "-f", "hevc", str(dst)])


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def layer_record(dovi):
    return {k: dovi[k] for k in ("dv_profile", "bl_present_flag", "el_present_flag", "rpu_present_flag",
                                 "dv_bl_signal_compatibility_id")}


def video_track(path):
    tracks = json.loads(out(["mkvmerge", "-J", str(path)]))["tracks"]
    return next(track["id"] for track in tracks if track["type"] == "video")
