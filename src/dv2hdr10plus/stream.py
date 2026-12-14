import json
import os
import queue
import tempfile
import threading
from pathlib import Path

from dv2hdr10plus import av1obu, core, mkv_insert
from dv2hdr10plus.core import ConversionError, is_matroska, log

CHUNK = 8 << 20
BLOCK = 4 << 20
READ_AHEAD = 64 << 20
INDEX_SAMPLE = 50
START_CODE = b"\x00\x00\x00\x01"
PREFIX_SEI, SUFFIX_SEI, RPU, ENHANCEMENT_LAYER = 39, 40, 62, 63
TRUE_PTS = "setts=pts=PTS:dts=N-1000000000"


def stream_nals(stream):
    data = b""
    while True:
        chunk = stream.read(CHUNK)
        data = data + chunk if data else chunk
        codes, code = [], data.find(START_CODE[1:])
        while code >= 0:
            codes.append(code)
            code = data.find(START_CODE[1:], code + 3)
        for start, end in zip(codes, codes[1:] if chunk else codes[1:] + [len(data)]):
            nal = data[start + 3:end].rstrip(b"\x00")
            if len(nal) >= 3:
                yield nal, (nal[0] >> 1) & 63, (nal[0] & 1) << 5 | nal[1] >> 3
        if not chunk:
            return
        data = data[codes[-1]:] if codes else data


def hdr10plus_sei(entry):
    payload = av1obu.hdr10plus_t35(entry)
    body = bytes([4]) + b"\xff" * (len(payload) // 255) + bytes([len(payload) % 255]) + payload + b"\x80"
    return bytes([PREFIX_SEI << 1, 1]) + av1obu.with_emulation_prevention(body)


def index_sei(unit):
    silent = {"DistributionIndex": core.DIST_INDEX, "DistributionValues": [0] * 9}
    return hdr10plus_sei({"TargetedSystemDisplayMaximumLuminance": 0, "LuminanceParameters": {
        "AverageRGB": unit % 10000 * 10, "MaxScl": [unit // 10000 * 10, 0, 0], "LuminanceDistributions": silent}})


class Scan:
    def __init__(self):
        self.types, self.slices, self.parameter_sets = [], [], set()
        self.rpus, self.layer, self.sei, self.hdr10plus, self.pending = [], [], [], [], None
        self.repeated = 0

    def add(self, nal, kind, layer):
        unit = len(self.types)
        if layer != 0:
            return False
        if kind < 32:
            opens = bool(nal[2] & 0x80)
            if opens:
                self.types.append(kind)
                self.hdr10plus.append(self.pending)
                self.pending = None
            self.slices.append(core.nal_digest(nal))
            return opens
        if kind in (32, 33, 34):
            self.parameter_sets.add(core.nal_digest(nal))
        elif kind == RPU:
            self.rpus.append((unit - 1, nal))
        elif kind == ENHANCEMENT_LAYER:
            self.layer.append((unit - 1, core.nal_digest(nal)))
        elif kind in (PREFIX_SEI, SUFFIX_SEI):
            hdr10plus = core.parse_hdr10plus_sei(nal[2:].replace(b"\x00\x00\x03", b"\x00\x00"))
            if hdr10plus is not None and kind == PREFIX_SEI:
                self.repeated += self.pending is not None
                self.pending = hdr10plus
            else:
                self.sei.append((unit - (kind == SUFFIX_SEI), core.nal_digest(nal)))
        return False


class ReadAhead:
    def __init__(self, stream, size):
        self.stream, self.blocks = stream, queue.Queue(max(size // BLOCK, 1))
        threading.Thread(target=self.fill, daemon=True).start()

    def fill(self):
        block = None
        while block != b"":
            block = self.stream.read(BLOCK)
            self.blocks.put(block)

    def read(self, _):
        return self.blocks.get()


class FilmReader:
    def __init__(self, path, folder, name):
        self.timeline, self.other = folder / f"{name}.framecrc", folder / f"{name}.streamhash"
        self.process = core.Child(
            ["ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-y", "-copyts", "-i", str(path),
             "-map", "0:v:0", "-c", "copy", "-bsf:v", "hevc_mp4toannexb", "-f", "hevc", "pipe:1",
             "-map", "0:v:0", "-c", "copy", "-bsf:v", TRUE_PTS, "-f", "framecrc", str(self.timeline),
             "-map", "0:a?", "-map", "0:s?", "-c", "copy", "-f", "streamhash", "-hash", "md5", str(self.other)],
            bufsize=CHUNK)

    def nals(self):
        yield from stream_nals(ReadAhead(self.process.stdout, READ_AHEAD))
        self.process.finish()

    def timestamps(self):
        lines = self.timeline.read_text().splitlines()
        base = next(line for line in lines if line.startswith("#tb 0:")).split(":")[1]
        numerator, denominator = map(int, base.split("/"))
        return sorted(int(line.split(",")[2]) * numerator / denominator for line in lines if not line.startswith("#"))

    def other_tracks(self, kinds):
        tracks = (line.split(",", 1)[1] for line in self.other.read_text().splitlines())
        return [track for track in tracks if track[0] in kinds]


def feed_analysis(reader, scan, fifo, progress, failures):
    try:
        with open(fifo, "wb", buffering=CHUNK) as out:
            for nal, kind, layer in reader.nals():
                opens = scan.add(nal, kind, layer)
                if scan.pending is not None:
                    raise ConversionError("This film already has HDR10+")
                if opens:
                    out.write(START_CODE + index_sei(len(scan.types) - 1))
                out.write(START_CODE + nal)
                progress.add(len(nal) + 4)
    except BaseException as error:
        failures.append(error)


def analyse(task, st, folder):
    _, siting = core.chroma_siting(st)
    reader, scan, failures = FilmReader(task.input, folder, "source"), Scan(), []
    stats, fifo = core.ShotStats(65535, None, task.mode != "strict"), folder / "index.fifo"
    os.mkfifo(fifo)
    with task.stage("Measuring", task.input.stat().st_size) as progress:
        feeder = threading.Thread(target=feed_analysis, daemon=True, args=(reader, scan, fifo, progress, failures))
        feeder.start()
        try:
            _, _, marks = core.measure_gpu(["--input", str(fifo)], stats, siting)
        except ConversionError as error:
            failures.append(error)
        feeder.join(timeout=60)
    reasons = [failure for failure in failures if not isinstance(failure, BrokenPipeError)]
    if reasons:
        raise ConversionError(str(reasons[0])) from reasons[0]
    if failures or feeder.is_alive():
        raise ConversionError("The film was not read to the end")
    return reader, scan, stats, [core.index_slot(first, second) for first, second, _ in marks]


def check_frames(scan, units, timestamps):
    count, lost = len(scan.types), core.undecodable_leading(scan.types)
    leading = set()
    for unit, kind in enumerate(scan.types[1:], 1):
        if len(leading) == lost:
            break
        if kind in core.RASL:
            leading.add(unit)
    if sorted(units) != sorted(set(range(count)) - leading):
        raise ConversionError(f"{count} frames in the file, but only {len(units)} can be decoded: the film is damaged or was cut and joined")
    if not count == len(timestamps) == len(scan.rpus) or [unit for unit, _ in scan.rpus] != list(range(count)):
        raise ConversionError(f"{count} frames, but {len(timestamps)} times and {len(scan.rpus)} pieces of Dolby Vision metadata")


def rpu_file(nals):
    return b"".join(START_CODE + nal[2:] for nal in nals)


def converted_rpus(nals, folder):
    original, edit, converted = (folder / name for name in ("RPU.bin", "mode.json", "RPU_8.1.bin"))
    original.write_bytes(rpu_file(nals))
    edit.write_text(json.dumps({"mode": 2}))
    core.run(["dovi_tool", "editor", "-i", str(original), "-j", str(edit), "-o", str(converted)])
    result = [bytes([RPU << 1, 1]) + rpu for rpu in converted.read_bytes().split(START_CODE)[1:]]
    if len(result) != len(nals):
        raise ConversionError(f"{len(nals)} RPUs became {len(result)} after the conversion")
    return result


def dolby_kind(dovi, nals, folder):
    path = folder / "RPU_all.bin"
    path.write_bytes(rpu_file(nals))
    return core.check_profile(dovi, core.out(["dovi_tool", "info", "-i", str(path), "--summary"]))


def length_prefixed(records):
    return b"".join(len(record).to_bytes(4, "big") + record for record in records)


def write_job(job, plan, sei, sei_of_unit, rpus, timestamps):
    (job / "plan.json").write_text(json.dumps(plan))
    (job / "sei.bin").write_bytes(length_prefixed(sei))
    (job / "sei_of_unit.bin").write_bytes(b"".join(k.to_bytes(4, "big") for k in sei_of_unit))
    (job / "timestamps.txt").write_text("# timestamp format v2\n" + "".join(f"{t * 1000:.6f}\n" for t in timestamps))
    if rpus is not None:
        (job / "rpus.bin").write_bytes(length_prefixed(rpus))


def seen_by_decoder(scan):
    units = {}
    for unit, digest in scan.sei:
        units.setdefault(unit, set()).add(digest)
    return units


def other_content(path):
    info = json.loads(core.out(["mkvmerge", "-J", str(path)]))
    fields = ("language", "track_name", "default_track", "forced_track", "codec_id")
    tracks = [(t["type"], *(t["properties"].get(f) for f in fields)) for t in info["tracks"] if t["type"] != "video"]
    return {"tracks": tracks, "chapters": [c["num_entries"] for c in info["chapters"]],
            "attachments": [(a["file_name"], a["size"]) for a in info["attachments"]]}


def has_no_index(path):
    return is_matroska(path) and mkv_insert.index_state(path, 1)[0] == 0


def same_content(source, film):
    before, after = other_content(source), other_content(film)
    if is_matroska(source):
        return before == after
    stated = all(old is None or old == new for pair in zip(before["tracks"], after["tracks"]) for old, new in zip(*pair))
    return stated and len(before["tracks"]) == len(after["tracks"]) and before["chapters"] == after["chapters"]


def verify(task, film, dovi, before, source_reader, rpus, entry_of_unit, folder):
    source, reader, after = task.input, FilmReader(film, folder, "result"), Scan()
    with task.stage("Checking", film.stat().st_size) as progress:
        for nal, nal_kind, layer in reader.nals():
            after.add(nal, nal_kind, layer)
            progress.add(len(nal) + 4)
    compared = "as" if is_matroska(source) else "a"
    expected_rpus = list(enumerate(rpus)) if rpus is not None else before.rpus
    expected_layer = [] if rpus is not None else before.layer
    wrong = [unit for unit, (found, entry) in enumerate(zip(after.hdr10plus, entry_of_unit)) if core.hdr10plus_errors(found, entry)]
    old, new = source_reader.timestamps(), reader.timestamps()
    entries, misplaced = mkv_insert.index_state(film, INDEX_SAMPLE)
    stored = core.extradata_nals(film).get(PREFIX_SEI, set()) - {digest for _, digest in before.sei}
    lost = core.header_differences(source, film, core.TRACK_FIELDS | core.PICTURE_FIELDS)
    record = core.layer_record(core.probe(film)[1])
    expected_record = core.layer_record(dovi)
    if rpus is not None:
        expected_record |= {"dv_profile": 8, "el_present_flag": 0, "dv_bl_signal_compatibility_id": 1}
    return {
        "picture slices identical": after.slices == before.slices and after.types == before.types,
        "parameter sets identical": after.parameter_sets == before.parameter_sets,
        "Dolby Vision metadata as expected": after.rpus == expected_rpus,
        "enhancement layer as expected": after.layer == expected_layer,
        "other SEI identical": seen_by_decoder(after) == seen_by_decoder(before),
        "HDR10+ on every frame": len(after.hdr10plus) == len(entry_of_unit) and not wrong and not after.repeated,
        "no foreign SEI in the header": not stored,
        "frame times": len(old) == len(new) and max(abs(a - b) for a, b in zip(old, new)) <= 0.0005,
        "audio and subtitles identical": reader.other_tracks(compared) == source_reader.other_tracks(compared),
        "tracks, chapters, attachments": same_content(source, film),
        "jump index": not misplaced and (entries > 0 or has_no_index(source)),
        "video header": not lost,
        "Dolby Vision record": record == expected_record,
    }


def run(task, st, dovi, place, work, second_layer):
    with tempfile.TemporaryDirectory(prefix="dv2hdr10plus_") as small:
        return converted(task, st, dovi, place, work, second_layer, Path(small))


def converted(task, st, dovi, place, work, second_layer, small):
    reader, scan, stats, units = analyse(task, st, small)
    timestamps = reader.timestamps()
    check_frames(scan, units, timestamps)
    nals = [nal for _, nal in scan.rpus]
    kind = dolby_kind(dovi, nals, small)
    rpus = converted_rpus(nals, small) if kind == "7 MEL" and second_layer == "convert" else None
    values = [stats.shot_values(k) for k in range(len(stats.shots))]
    entries = core.checked_entries(values, task.mode)
    shot_of_unit = [int(stats.shot_of[0])] * len(scan.types)
    for frame, unit in enumerate(units):
        shot_of_unit[unit] = int(stats.shot_of[frame])
    log(f"Dolby Vision {kind}: {len(scan.types)} frames, {len(entries)} shots")
    plan = {"source": str(place.path(task.input)), "video_track": core.video_track(task.input), "convert_to_8.1": rpus is not None}
    write_job(work, plan, [hdr10plus_sei(entry) for entry in entries], shot_of_unit, rpus, timestamps)
    assembled, film = place.assemble(work, task.input, task.stage), work / "film.mkv"
    if rpus is not None or "container" in assembled:
        core.restore_video_header(task.input, film, core.TRACK_FIELDS | core.PICTURE_FIELDS)
    checks = verify(task, film, dovi, scan, reader, rpus, [entries[k] for k in shot_of_unit], small)
    profile = "8.1" if rpus is not None else kind
    return film, {"profile": kind, "result": f"Dolby Vision {profile} + HDR10+, picture untouched", "frames": len(scan.types),
                  "shots": len(entries), "assembled": assembled, "values": values, "checks": checks}
