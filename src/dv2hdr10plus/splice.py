#!/usr/bin/env python3
import json
import os
import select
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

try:
    from dv2hdr10plus import mkv_insert
except ImportError:
    import mkv_insert

CHUNK = 8 << 20
START_CODE = b"\x00\x00\x00\x01"
PREFIX = START_CODE[1:]
RPU, ENHANCEMENT_LAYER = 62, 63


class Splicer:
    def __init__(self, output, sei, sei_of_unit, rpus):
        self.output, self.sei, self.sei_of_unit, self.rpus = output, sei, sei_of_unit, rpus
        self.units = self.replaced = self.dropped = 0

    def nal(self, data, start, end):
        header = start + (4 if data[start:start + 4] == START_CODE else 3)
        kind, layer = (data[header] >> 1) & 63, (data[header] & 1) << 5 | data[header + 1] >> 3
        if layer == 0 and kind < 32 and data[header + 2] & 0x80:
            self.output.write(START_CODE + self.sei[self.sei_of_unit[self.units]])
            self.units += 1
        elif kind == ENHANCEMENT_LAYER:
            self.dropped += 1
            return
        elif kind == RPU:
            self.output.write(START_CODE + self.rpus[self.units - 1])
            self.replaced += 1
            return
        self.output.write(memoryview(data)[start:end])


def nal_start(data, code):
    return code - 1 if code and data[code - 1] == 0 else code


def splice(stream, splicer):
    data = b""
    while True:
        chunk = stream.read(CHUNK)
        data = data + chunk if data else chunk
        starts, code = [], data.find(PREFIX)
        while code >= 0 and code + 6 <= len(data):
            starts.append(nal_start(data, code))
            code = data.find(PREFIX, code + 3)
        if starts and starts[0] != 0:
            raise ValueError("the stream does not begin with a start code")
        for start, end in zip(starts, starts[1:]):
            splicer.nal(data, start, end)
        if not chunk:
            if starts:
                splicer.nal(data, starts[-1], len(data))
            return
        data = data[starts[-1]:] if starts else data


def length_prefixed(path):
    data, records, at = path.read_bytes(), [], 0
    while at < len(data):
        size = int.from_bytes(data[at:at + 4], "big")
        records.append(data[at + 4:at + 4 + size])
        at += 4 + size
    return records


def units_of(job):
    units = (job / "sei_of_unit.bin").read_bytes()
    return [int.from_bytes(units[i:i + 4], "big") for i in range(0, len(units), 4)]


def opened_by(writer, pipe):
    descriptor = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
    while not select.select([descriptor], [], [], 1)[0]:
        if writer.poll() is not None:
            break
    os.set_blocking(descriptor, True)
    return open(descriptor, "rb", buffering=CHUNK)


def spliced_video(plan, job, destination):
    sei_of_unit, rpus = units_of(job), length_prefixed(job / "rpus.bin")
    folder = tempfile.mkdtemp(prefix="dv2hdr10plus_")
    pipe = os.path.join(folder, "video.fifo")
    os.mkfifo(pipe)
    extract = subprocess.Popen(["mkvextract", "-q", plan["source"], "tracks", f"{plan['video_track']}:{pipe}"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        with open(destination, "wb", buffering=CHUNK) as output, opened_by(extract, pipe) as stream:
            splicer = Splicer(output, length_prefixed(job / "sei.bin"), sei_of_unit, rpus)
            splice(stream, splicer)
        said, _ = extract.communicate()
        if extract.returncode != 0:
            raise RuntimeError(f"mkvextract failed: {said.strip()}")
    finally:
        extract.kill()
        os.unlink(pipe)
        os.rmdir(folder)
    if splicer.units != len(sei_of_unit):
        raise RuntimeError(f"{splicer.units} access units in the film, {len(sei_of_unit)} in the plan")
    return {"units": splicer.units, "rpus_replaced": splicer.replaced, "layer_nals_dropped": splicer.dropped}


def inserted(plan, job, written):
    started = time.time()
    counts = mkv_insert.insert(plan["source"], plan["video_track"], length_prefixed(job / "sei.bin"), units_of(job),
                               job / "film.mkv", written)
    return {**counts, "seconds": round(time.time() - started)}


def rebuilt(plan, job):
    video, film, started = job / "video.hevc", job / "film.mkv", time.time()
    counts = spliced_video(plan, job, video)
    spliced = time.time()
    merge = subprocess.run(["mkvmerge", "-q", "-o", film, "--timestamps", f"0:{job / 'timestamps.txt'}", video,
                            "-D", plan["source"]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if merge.returncode > 1:
        raise RuntimeError(f"mkvmerge failed: {merge.stdout.strip()}")
    video.unlink()
    return {**counts, "seconds": round(time.time() - started), "seconds_to_splice": round(spliced - started)}


def assemble(plan, job, written=lambda _position: None):
    return rebuilt(plan, job) if plan["convert_to_8.1"] else inserted(plan, job, written)


def main():
    job = Path(sys.argv[1])
    try:
        plan = json.loads((job / "plan.json").read_text())
        status = {"ok": True, **assemble(plan, job)}
    except BaseException:
        status = {"ok": False, "error": traceback.format_exc()}
    partial = job / "status.partial"
    partial.write_text(json.dumps(status))
    partial.rename(job / "status.json")


if __name__ == "__main__":
    main()
