"""Profiles without an HDR10 base layer (5, 8.4, 10.0, 10.4) and 7 FEL films whose second layer is worth it.

The picture is rebuilt by the Dolby Vision composer on the GPU and encoded again as HEVC Main 10, HDR10. The HDR10+
statistics come from the encoder's output, decoded while it encodes. The result carries no Dolby Vision.
"""
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from dv2hdr10plus import av1obu, core
from dv2hdr10plus.core import ConversionError, log

KINDS = {(5, 0): "5", (8, 4): "8.4", (10, 0): "10.0", (10, 4): "10.4"}
DOVI_TOOL_PROFILE = {"5": "5", "7 FEL": "7", "8.4": "8", "10.0": "5", "10.4": "8", "10.1": "8"}
D65 = (0.3127, 0.3290)
# L9 source_primary_index -> (name, (G, B, R) xy)
PRIMARIES = {0: ("DCI-P3 D65", ((0.265, 0.690), (0.150, 0.060), (0.680, 0.320))),
             1: ("BT.709", ((0.300, 0.600), (0.150, 0.060), (0.640, 0.330))),
             2: ("BT.2020", ((0.170, 0.797), (0.131, 0.046), (0.708, 0.292)))}
HEADER_CHECK = "container: video track language, name, flags and frame rate == source"
OUT_SITING = "left"  # the composer's [1 2 1] x two rows down-sampling


def kind_of(dovi):
    return KINDS.get((dovi["dv_profile"], dovi["dv_bl_signal_compatibility_id"]))


# ---------------------------------------------------------------- RPU and static metadata

def is_av1(kind):
    return kind.startswith("10.")


def source_chroma_siting(src, st, kind):
    if is_av1(kind):
        st = dict(st, chroma_location=av1obu.chroma_location(av1obu.first_sequence_header(src)))
    return core.chroma_siting(st)


def extract_hevc_rpu(src, rpu):
    ff = core.Child(["ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-i", src, "-map", "0:v:0",
                     "-c:v", "copy", "-bsf:v", "hevc_mp4toannexb", "-f", "hevc", "-"])
    core.run(["dovi_tool", "extract-rpu", "-", "-o", str(rpu)], stdin=ff.stdout)
    ff.stdout.close()
    ff.finish()


def extract_av1_rpu(src, rpu):
    with open(rpu, "wb") as out:
        for index, sample in enumerate(av1obu.iter_samples(src)):
            found = av1obu.rpus_of_temporal_unit(sample)
            if len(found) != 1:
                raise ConversionError(f"temporal unit {index} carries {len(found)} RPUs")
            out.write(av1obu.dovi_tool_rpu_file([b"\x19" + found[0]]))


def extract_rpu(src, work, kind):
    rpu = work / "RPU.bin"
    (extract_av1_rpu if is_av1(kind) else extract_hevc_rpu)(src, rpu)
    summary = core.out(["dovi_tool", "info", "-i", str(rpu), "--summary"])
    log(summary)
    if f"Profile: {DOVI_TOOL_PROFILE[kind]}" not in summary:
        raise ConversionError(f"RPU summary does not say profile {kind}")
    core.run(["dovi_tool", "export", "-i", str(rpu), "-d", f"all={work / 'RPU.json'}",
              "-l", f"level1={work / 'L1.csv'}"])
    rpus = []
    for r in core.iter_rpus(work / "RPU.json"):
        if kind != "7 FEL" and not r["header"]["disable_residual_flag"]:
            raise ConversionError(f"an RPU of profile {kind} has a residual")
        rpus.append(static_blocks(r) if rpus else r)
    return rpu, rpus


def static_blocks(rpu):
    dm = rpu["vdr_dm_data"]
    return {"vdr_dm_data": {key: {"ext_metadata_blocks": [b for b in dm[key].get("ext_metadata_blocks", [])
                                                          if "Level6" in b or "Level9" in b]}
                            for key in ("cmv29_metadata", "cmv40_metadata") if dm.get(key)}}


def ext_block(rpu, level):
    for key in ("cmv29_metadata", "cmv40_metadata"):
        for b in (rpu["vdr_dm_data"].get(key) or {}).get("ext_metadata_blocks", []):
            if level in b:
                return b[level]
    return None


def static_metadata(rpus, l1):
    """MDCV and CLL for the HDR10 layer.

    Primaries: L9 source_primary_index (P3 D65 assumed if absent). Luminance and CLL: L6 when it
    is present and non-zero; otherwise mastering from source_min/max_pq and CLL from L1 (max over
    frames of PQ^-1(max_pq) and of PQ^-1(avg_pq), dovi_tool's definition). The measured content
    light level of the composed frames is reported next to it as an observation.
    """
    first = rpus[0]
    notes = []
    l9 = ext_block(first, "Level9")
    idx = l9["source_primary_index"] if l9 else 0
    if idx not in PRIMARIES:
        raise ConversionError(f"L9 source_primary_index {idx} not supported")
    if not l9:
        notes.append("no L9: mastering primaries assumed DCI-P3 D65")
    name, gbr = PRIMARIES[idx]
    l6 = ext_block(first, "Level6")
    dm = first["vdr_dm_data"]
    to_nits = lambda pq: float(core.pq_eotf(pq / core.PQ12))
    if l6 and l6["max_display_mastering_luminance"] > 0:
        lmax, lmin = l6["max_display_mastering_luminance"] * 10000, l6["min_display_mastering_luminance"]
        src_lum = "L6"
    else:
        lmax = round(to_nits(dm["source_max_pq"]) * 10000)
        lmin = round(to_nits(dm["source_min_pq"]) * 10000)
        src_lum = "source_min_pq/source_max_pq"
    if l6 and l6["max_content_light_level"] > 0:
        cll, src_cll = [l6["max_content_light_level"], l6["max_frame_average_light_level"]], "L6"
    else:
        cll = [round(to_nits(l1[:, 1].max())), round(to_nits(l1[:, 2].max()))]
        src_cll = "L1 (max over frames of max_pq, avg_pq)"
    varying = sorted({lv for lv in ("Level6", "Level9") if any(ext_block(r, lv) != ext_block(first, lv) for r in rpus)})
    if varying:
        notes.append(f"{varying} change between frames; the first frame's values are used")
    q = lambda v: round(v / 0.00002)
    mdcv = [q(c) for xy in gbr for c in xy] + [q(D65[0]), q(D65[1]), int(lmax), int(lmin)]
    return {"mdcv": mdcv, "cll": cll, "primaries": name, "luminance_from": src_lum, "cll_from": src_cll,
            "max_nits": lmax / 10000, "min_nits": lmin / 10000, "notes": notes}


# ---------------------------------------------------------------- compose + encode

def video_bitrate(src):
    """Average video bit rate from packet sizes and the timeline, bit/s."""
    pk = core.video_packets(src)
    t0 = min(float(p["pts_time"]) for p in pk)
    end = max(float(p["pts_time"]) + float(p.get("duration_time", 0) or 0) for p in pk)
    return sum(int(p["size"]) for p in pk) * 8 / (end - t0)


def frame_rate(src):
    num, den = core.out(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                         "-of", "csv=p=0", str(src)]).strip().split(",")[0].split("/")  # MOV: "93480/1559,"
    return int(num), int(den)


class PreEncode:
    """Statistics of the composed frames before the encoder, plus per-frame DV side data."""

    def __init__(self, with_y):
        self.stats = core.ShotStats(65535, None, with_y)
        self.refresh, self.l1, self.frame_avg, self.frame_max = [], [], [], []

    def add(self, i, rec):
        hist, sum_lin, sum_code, ch, hy, y_max, m = rec
        hist = hist.astype(np.int64)
        self.stats.add_kernel(i, hist, sum_lin, sum_code, ch, None if hy is None else hy.astype(np.int64), y_max,
                              refresh=m[2])
        self.refresh.append(m[2])
        self.l1.append((m[0], m[1]))
        self.frame_avg.append(sum_lin / int(hist.sum()))
        self.frame_max.append(float(self.stats.nits[max(ch)]))


def compose_encode(src, work, chroma_loc, enc_name, bitrate, quality, static, with_y, size, overlap=False, extra=(),
                   progress=None):
    """dvgpu compose; returns (encoded HEVC, PreEncode, seconds, dvgpu's summary line).

    overlap: the output is also decoded and analysed inside dvgpu while it encodes (--analyse, --samples)."""
    h_pos, v_pos = core.CHROMA_POS[chroma_loc]
    enc = work / "encoded.hevc"
    cmd = [core.gpu_tool(), "compose", "--chroma", str(h_pos), str(v_pos), "--input", str(src)]
    cmd += ["--y"] if with_y else []
    cmd += extra
    x265 = None
    if enc_name == "x265":
        pipes = tempfile.TemporaryDirectory(prefix="dv2hdr10plus_")
        fifo = os.path.join(pipes.name, "frames.fifo")
        os.mkfifo(fifo)
        m, (num, den) = static["mdcv"], frame_rate(src)
        params = (f"colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:chromaloc=0:"
                  f"master-display=G({m[0]},{m[1]})B({m[2]},{m[3]})R({m[4]},{m[5]})WP({m[6]},{m[7]})L({m[8]},{m[9]}):"
                  f"max-cll={static['cll'][0]},{static['cll'][1]}:hdr10=1:repeat-headers=1:aud=0:"
                  f"keyint={round(2 * num / den)}")
        rate = ["-crf", str(quality)] if quality else ["-b:v", str(round(bitrate))]
        xcmd = ["ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p10le",
                "-s", f"{size[0]}x{size[1]}", "-framerate", f"{num}/{den}", "-i", str(fifo), "-c:v", "libx265",
                "-preset", "medium", *rate, "-x265-params", params, "-f", "hevc", str(enc)]
        x265 = core.Child(xcmd, stdout=None)
        cmd += ["--encode", str(fifo), "--encoder", "x265"]
    else:
        cmd += ["--encode", str(enc), "--encoder", enc_name]
        cmd += ["--quality", str(quality)] if quality else ["--bitrate", f"{bitrate / 1e6:.6f}"]
        cmd += ["--mdcv", *map(str, static["mdcv"]), "--cll", *map(str, static["cll"])]
        if overlap:
            cmd += ["--analyse", str(work / "analysis.bin"), "--samples", str(work / "samples.txt")]
    t0 = time.perf_counter()
    proc = core.Child(cmd)
    pre = PreEncode(with_y)
    for i, rec in enumerate(core.gpu_records(proc.stdout, with_y)):
        pre.add(i, rec)
        if progress is not None:
            progress.add(1)
    err = proc.finish()
    if x265 is not None:
        x265.finish()
        pipes.cleanup()
    summary = [ln for ln in err.splitlines() if ln.startswith("dvgpu compose:")][-1]
    return enc, pre, time.perf_counter() - t0, summary


def read_analysis(path, stats, with_y):
    """Statistics of the output frames that dvgpu compose analysed while encoding, in frame order."""
    n = 0
    with open(path, "rb") as f:
        for i, (hist, sum_lin, sum_code, ch, hy, y_max, m) in enumerate(core.gpu_records(f, with_y)):
            stats.add_kernel(i, hist.astype(np.int64), sum_lin, sum_code, ch, None if hy is None else hy.astype(np.int64),
                             y_max)
            n += 1
    return n


def output_frame_aus(path, scan, n):
    """Access unit (file position, decode order) of each output frame k, from the encoder's own sample log.

    VideoToolbox carries sourceFrameRefcon from the frame handed in (index k, presentation order) to the sample it
    produces, and the analysis decoder carries it on to the decoded frame; dvgpu writes the samples in the order it
    wrote them to the file. Checked against our parser: one sample per access unit, sync samples = IRAP access units,
    every frame index once, pts rising with k.
    """
    rows = [tuple(int(x) for x in line.split()) for line in open(path)]
    if [r[0] for r in rows] != list(range(len(rows))) or len(rows) != len(scan["au_types"]) or len(rows) != n:
        raise ConversionError(f"sample log: {len(rows)} samples, {len(scan['au_types'])} access units, {n} frames")
    if any(bool(sync) != (t in core.IRAP) for (_, _, _, sync), t in zip(rows, scan["au_types"])):
        raise ConversionError("sample log: sync samples are not the IRAP access units of the stream")
    au_of_frame = [-1] * n
    pts_of_frame = [0] * n
    for pos, idx, pts, _ in rows:
        if not 0 <= idx < n or au_of_frame[idx] != -1:
            raise ConversionError(f"sample log: frame index {idx} invalid or repeated")
        au_of_frame[idx], pts_of_frame[idx] = pos, pts
    if any(b <= a for a, b in zip(pts_of_frame, pts_of_frame[1:])):
        raise ConversionError("sample log: pts do not rise with the frame index")
    return au_of_frame


# ---------------------------------------------------------------- mux

def source_rotation(src):
    sd = json.loads(core.out(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream_side_data",
                              "-of", "json", str(src)]))["streams"][0].get("side_data_list", [])
    return next((int(s["rotation"]) for s in sd if s.get("side_data_type") == "Display Matrix"), 0)


def mux(src, work, injected, dst, static, rotation):
    ts = work / "timestamps.txt"
    ts.write_text("# timestamp format v2\n" + "".join(f"{t * 1000:.6f}\n" for t in core.packet_pts(src)))
    m = [v * 0.00002 for v in static["mdcv"][:8]]
    cmd = ["mkvmerge", "-q", "-o", str(dst), "--timestamps", f"0:{ts}",
           "--colour-matrix-coefficients", "0:9", "--colour-range", "0:1", "--colour-transfer-characteristics", "0:16",
           "--colour-primaries", "0:9", "--chroma-siting", "0:1,2",
           "--max-content-light", f"0:{static['cll'][0]}", "--max-frame-light", f"0:{static['cll'][1]}",
           "--chromaticity-coordinates", f"0:{m[4]:.5f},{m[5]:.5f},{m[0]:.5f},{m[1]:.5f},{m[2]:.5f},{m[3]:.5f}",
           "--white-colour-coordinates", f"0:{m[6]:.5f},{m[7]:.5f}",
           "--max-luminance", f"0:{static['max_nits']:g}", "--min-luminance", f"0:{static['min_nits']:g}"]
    if rotation:
        # FFmpeg reads Matroska ProjectionPoseRoll back as the display matrix rotation (checked in verify)
        cmd += ["--projection-type", "0:0", "--projection-pose-roll", f"0:{rotation}"]
    cmd += [injected, "-D", core.side_tracks(src, work)]
    core.run(cmd, allowed=(0, 1))
    core.restore_video_header(src, dst, core.TRACK_FIELDS)


# ---------------------------------------------------------------- verify

def nal_counts(path, types):
    """NALs of the given types in any layer."""
    import mmap
    n = 0
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for _, _, t, _ in core.iter_nals(mm):
            n += t in types
    return n


def first_frame_static(path):
    fr = json.loads(core.out(["ffprobe", "-v", "error", "-read_intervals", "%+#1", "-select_streams", "v:0",
                              "-show_frames", "-show_entries", "frame=side_data_list", "-of", "json", str(path)]))["frames"][0]
    got = {}
    for sd in fr.get("side_data_list", []):
        if sd.get("side_data_type") == "Mastering display metadata":
            num = lambda k: int(sd[k].split("/")[0])
            got["mdcv"] = [num(k) for k in ("green_x", "green_y", "blue_x", "blue_y", "red_x", "red_y",
                                            "white_point_x", "white_point_y", "max_luminance", "min_luminance")]
        elif sd.get("side_data_type") == "Content light level metadata":
            got["cll"] = [sd["max_content"], sd["max_average"]]
    return got


def tracks(path):
    d = json.loads(core.out(["mkvmerge", "-J", str(path)]))
    return [t["type"] for t in d["tracks"]], len(d.get("chapters") or [])


TRACKS_CHECK = "audio and subtitles identical"


def tracks_identical(src, work, dst):
    copied = core.track_hashes(dst)
    return copied == core.track_hashes(core.side_tracks(src, work)) and core.track_hashes(src, ("audio",)) == core.track_hashes(dst, ("audio",))


def verify(src, work, dst, scan_enc, doc, expected_by_decoded, order, static, rotation, n_src):
    checks, fails = {}, []

    def check(name, ok, detail):
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            fails.append(name)

    out_hevc = work / "out.hevc"
    with ThreadPoolExecutor(2) as ex:
        f_frames = ex.submit(core.decoded_frames, dst, True)
        core.extract_hevc(dst, out_hevc)
        xd = core.extradata_nals(dst)
        scan_out = core.scan_hevc(out_hevc, frozenset(xd.get(39, set())))

        check("bitstream: slices (VCL NAL) identical to the encoder output", scan_out["vcl"] == scan_enc["vcl"],
              {"vcl_nals": [len(scan_enc["vcl"]), len(scan_out["vcl"])],
               "first_diff": core.first_diff(scan_enc["vcl"], scan_out["vcl"])})
        check("bitstream: VPS/SPS/PPS identical to the encoder output", scan_out["ps"] == scan_enc["ps"],
              {"distinct": [len(scan_enc["ps"]), len(scan_out["ps"])]})
        check("bitstream: other SEI (MDCV, CLL, encoder's own) preserved in the same access units",
              scan_out["sei"] == scan_enc["sei"], {"sei_nals": [len(scan_enc["sei"]), len(scan_out["sei"])]})
        dv_nals = nal_counts(out_hevc, (62, 63))
        check("no Dolby Vision in the output: no RPU/EL NAL (types 62, 63), no DV configuration record",
              dv_nals == 0 and not scan_out["rpu"] and "DOVI" not in core.out(
                  ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream_side_data", "-of", "json", str(dst)]),
              {"nal_62_63": dv_nals})

        got_json = work / "out_hdr10plus.json"
        core.run(["hdr10plus_tool", "extract", "-i", str(dst), "-o", str(got_json)])
        exp = [f["LuminanceParameters"] for f in doc["SceneInfo"]]
        back = [f["LuminanceParameters"] for f in json.loads(got_json.read_text())["SceneInfo"]]
        bad = [i for i, (a, b) in enumerate(zip(exp, back)) if a != b]
        check("hdr10plus_tool extract == JSON (injector order)", len(back) == len(exp) and not bad,
              {"slots": len(back), "mismatched": bad[:10]})

        src_pts, dst_pts = core.packet_pts(src), core.packet_pts(dst)
        dmax = max((abs(a - b) for a, b in zip(src_pts, dst_pts)), default=0.0)
        check("timeline: per-frame pts within MKV 1 ms rounding", len(src_pts) == len(dst_pts) and dmax <= 0.0005,
              {"packets": [len(src_pts), len(dst_pts)], "max_abs_diff_ms": round(dmax * 1000, 4)})

        frames = f_frames.result()
        same_aus = scan_out["au_types"] == scan_enc["au_types"]
        errs = {}
        for k, (f, lp) in enumerate(zip(frames, expected_by_decoded)):
            e = core.hdr10plus_errors(scan_out["hdr10plus"][order["au_of_decoded"][k]] if same_aus else None, lp)
            e += [f"ffmpeg:{x}" for x in core.showinfo_errors(f["hdr"], lp)]
            if e:
                errs[k] = e
        pts = [f["pts"] for f in frames]
        check("E_final = 0: HDR10+ on every decoded frame == its own statistics",
              same_aus and len(frames) == len(expected_by_decoded) == n_src and not errs and pts == sorted(pts),
              {"decoded": len(frames), "source_frames": n_src, "E_final": len(errs), "same_access_units": same_aus,
               "first_errors": dict(list(errs.items())[:5])})

    st = json.loads(core.out(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=profile,pix_fmt,color_range,color_space,color_transfer,color_primaries,chroma_location",
                              "-of", "json", str(dst)]))["streams"][0]
    want = {"profile": "Main 10", "pix_fmt": "yuv420p10le", "color_range": "tv", "color_space": "bt2020nc",
            "color_transfer": "smpte2084", "color_primaries": "bt2020", "chroma_location": "left"}
    check("colour: HEVC Main10, BT.2020 / PQ / NCL, limited range, left chroma",
          all(st.get(k) == v for k, v in want.items()), {k: st.get(k) for k in want})
    got = first_frame_static(dst)
    check("static HDR10 metadata (MDCV, CLL SEI) == intended", got == {"mdcv": static["mdcv"], "cll": static["cll"]},
          {"got": got, "want": {"mdcv": static["mdcv"], "cll": static["cll"]}})
    rot = source_rotation(dst)
    check("rotation (display matrix) == source", rot == rotation, {"source": rotation, "output": rot})
    t_src, t_dst = tracks(src), tracks(dst)
    check("audio / subtitle tracks and chapters copied",
          sorted(t for t in t_src[0] if t != "video") == sorted(t for t in t_dst[0] if t != "video")
          and t_src[1] == t_dst[1], {"source": t_src, "output": t_dst})
    check(TRACKS_CHECK, tracks_identical(src, work, dst), {})
    lost = core.header_differences(src, dst, core.TRACK_FIELDS)
    check(HEADER_CHECK, not lost, lost)
    return checks, fails


def alignment(pre, post):
    """Output frame k must be composed frame k: per-frame mean PQ(maxRGB) closest at shift 0."""
    a, b = np.array(pre), np.array(post)
    res = {}
    for s in range(-3, 4):
        x, y = (a[s:], b[:len(b) - s]) if s >= 0 else (a[:s], b[-s:])
        n = min(len(x), len(y))
        res[s] = float(np.mean(np.abs(x[:n] - y[:n]))) if n else float("inf")
    return res


def run(task, st, kind, work, layer_choice=None):
    width, height = st["width"], st["height"]
    vui_loc, chroma_loc = source_chroma_siting(task.input, st, kind)
    with_y = task.mode != "strict"
    rpu, rpus = extract_rpu(task.input, work, kind)
    static = static_metadata(rpus, core.read_l1(work))
    rotation = source_rotation(task.input)
    bitrate = task.bitrate * 1e6 if task.bitrate else (None if task.quality else video_bitrate(task.input))
    log(f"Dolby Vision {kind} -> HDR10 + HDR10+ ({task.encoder}), {width}x{height}, chroma {vui_loc} -> {chroma_loc}, "
        f"rotation {rotation}, mode {task.mode}; static {static}")

    overlap = task.encoder != "x265"
    with task.stage("Encoding", len(rpus), "frames") as progress:
        enc, pre, _, encoder_summary = compose_encode(
            task.input, work, chroma_loc, task.encoder, bitrate, task.quality, static, with_y, (width, height), overlap,
            ["--el"] if kind == "7 FEL" else [], progress)
    n = len(pre.refresh)

    scan_enc = core.scan_hevc(enc)
    n_au, n_skip = len(scan_enc["au_types"]), core.undecodable_leading(scan_enc["au_types"])
    calib, au_of_slot = core.index_stream(enc, work, n_au, scan_enc)
    stats = core.ShotStats(65535, core.shots_from_refresh(pre.refresh), with_y)
    if overlap:
        # The output was decoded and analysed inside dvgpu compose while it encoded. The slot of output frame k:
        # frame k -> its access unit (encoder sample log) -> the index slot our parser found in that access unit of
        # the index stream (same injector, same parse as the sequential path; the index stream is not decoded).
        n_meas = read_analysis(work / "analysis.bin", stats, with_y)
        au_of_frame = output_frame_aus(work / "samples.txt", scan_enc, n)
        slot_of_au = {au: j for j, au in au_of_slot.items()}
        if len(slot_of_au) != n_au:
            raise ConversionError("calibration: access units without an index slot")
        slots = [slot_of_au[au] for au in au_of_frame]
    else:
        with task.stage("Measuring", n, "frames") as progress:
            n_meas, _, meta = core.measure_gpu(["--input", str(calib)], stats, OUT_SITING, progress)
        if any(m0 < 0 or m1 < 0 for m0, m1, _ in meta):
            raise ConversionError("calibration: a decoded frame of the index stream lacks HDR10+")
        slots = [core.index_slot(m0, m1) for m0, m1, _ in meta]
    calib.unlink()
    if n_meas != n or n_skip:
        raise ConversionError(f"output decodes to {n_meas} frames ({n_skip} undecodable leading RASL), composed {n}")
    order = core.frame_order(slots, pre.refresh, au_of_slot, n_au, n_skip, work)

    align = alignment(pre.stats.frame_mean_pq, stats.frame_mean_pq)
    if min(align, key=align.get) != 0 or any(v <= align[0] for s, v in align.items() if s):
        raise ConversionError(f"output frames do not line up with composed frames: mean |d PQ12| by shift {align}")

    slots = order["slot_of_decoded"]
    vals = [stats.shot_values(k) for k in range(len(stats.shots))]
    shot_entries = core.checked_entries(vals, task.mode)
    slot_shot = [int(stats.shot_of[0])] * n_au
    for k, j in enumerate(slots):
        slot_shot[j] = int(stats.shot_of[k])
    doc = core.build_json([shot_entries[s] for s in slot_shot], slot_shot)
    json_path = work / "hdr10plus.json"
    json_path.write_text(json.dumps(doc, indent=1))
    n_src = core.count_packets(task.input)
    counts = {"source_packets": n_src, "rpu": len(rpus), "composed": n, "encoded_access_units": n_au,
              "decoded_output": n_meas, "json": len(doc["SceneInfo"])}
    if len(set(counts.values())) != 1:
        raise ConversionError(f"The numbers of frames differ, nothing was written: {counts}")

    injected, film = work / "injected.hevc", work / "film.mkv"
    with task.stage("Writing", None):
        core.inject(enc, json_path, injected)
        mux(task.input, work, injected, film, static, rotation)
        injected.unlink()
    with task.stage("Checking", None):
        expected_by_decoded = [shot_entries[s] for s in stats.shot_of]
        checks, _ = verify(task.input, work, film, scan_enc, doc, expected_by_decoded, order, static, rotation, n_src)
    return film, {
        "profile": kind, "result": "HDR10 + HDR10+, encoded again, no Dolby Vision", "frames": n, "shots": len(stats.shots),
        "encoder": {"name": task.encoder, "target_mbit": None if bitrate is None else round(bitrate / 1e6, 3),
                    "quality": task.quality, "summary": encoder_summary},
        "static_hdr10": static, "layer_choice": layer_choice, "values": vals,
        "checks": {name: check["ok"] for name, check in checks.items()},
        "details": {name: check["detail"] for name, check in checks.items()},
    }
