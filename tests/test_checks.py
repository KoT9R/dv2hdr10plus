import subprocess

import pytest

from dv2hdr10plus import core, mkv_insert, stream
from dv2hdr10plus.task import Task

START_CODE = stream.START_CODE


def flipped(nal):
    changed = bytearray(nal)
    changed[-9] ^= 1
    return bytes(changed)


def kind_of(nal):
    return (nal[0] >> 1) & 63


class Finished:
    def __init__(self, film, folder):
        self.film, self.folder, self.result = film, folder, folder / "result.mkv"
        self.task = Task(film, self.result)
        st, self.dovi = core.probe(film)
        self.reader, self.scan, self.stats, self.units = stream.analyse(self.task, st, folder)
        self.timestamps = self.reader.timestamps()
        self.shots = core.scene_entries([self.stats.shot_values(k) for k in range(len(self.stats.shots))], "studio")
        self.shot_of_unit = [0] * len(self.scan.types)
        for frame, unit in enumerate(self.units):
            self.shot_of_unit[unit] = int(self.stats.shot_of[frame])
        self.raw = folder / "raw.hevc"
        subprocess.run(["mkvextract", "-q", film, "tracks", f"0:{self.raw}"], check=True)

    def entries(self):
        return [self.shots[k] for k in self.shot_of_unit]

    def access_units(self):
        unit, head = -1, []
        with open(self.raw, "rb") as raw:
            for nal, kind, _ in stream.stream_nals(raw):
                if kind < 32 and nal[2] & 0x80:
                    unit += 1
                    yield unit, "head", [*head, stream.hdr10plus_sei(self.entries()[unit])]
                    yield unit, "body", [nal]
                    head = []
                elif kind in (32, 33, 34, 35, stream.PREFIX_SEI):
                    head.append(nal)
                else:
                    yield unit, "body", [nal]

    def rebuild(self, change=lambda unit, part, nals: nals, timestamps=None, options=()):
        video, times = self.folder / "video.hevc", self.folder / "timestamps.txt"
        with open(video, "wb") as output:
            for unit, part, nals in self.access_units():
                output.writelines(START_CODE + nal for nal in change(unit, part, nals))
        times.write_text("# timestamp format v2\n" + "".join(f"{t * 1000:.6f}\n" for t in timestamps or self.timestamps))
        subprocess.run(["mkvmerge", "-q", "-o", self.result, "--timestamps", f"0:{times}", video, "-D", *options, self.film], check=True)
        core.restore_video_header(self.film, self.result, core.TRACK_FIELDS | core.PICTURE_FIELDS)

    def insert(self):
        mkv_insert.insert(self.film, 0, [stream.hdr10plus_sei(entry) for entry in self.shots], self.shot_of_unit, self.result)

    def failed(self):
        checks = stream.verify(self.task, self.result, self.dovi, self.scan, self.reader, None, self.entries(), self.folder)
        return [name for name, passed in checks.items() if not passed]


@pytest.fixture(scope="module")
def finished(film, tmp_path_factory):
    return Finished(film, tmp_path_factory.mktemp("finished"))


FRAME = 20


def at(part, edit):
    return lambda unit, where, nals: edit(nals) if unit == FRAME and where == part else nals


def body(wanted, edit):
    return at("body", lambda nals: edit(nals) if wanted(kind_of(nals[0])) else nals)


def without_static(_unit, part, nals):
    return nals if part == "body" else [nal for nal in nals[:-1] if kind_of(nal) != stream.PREFIX_SEI] + nals[-1:]


CHANGES = {
    "a byte of the picture": (body(lambda kind: kind < 32, lambda nals: [flipped(nals[0])]), "picture slices identical"),
    "no HDR10+ on one frame": (at("head", lambda nals: nals[:-1]), "HDR10+ on every frame"),
    "HDR10+ twice": (at("head", lambda nals: nals + nals[-1:]), "HDR10+ on every frame"),
    "no Dolby Vision on one frame": (body(lambda kind: kind == stream.RPU, lambda nals: []), "Dolby Vision metadata as expected"),
    "a byte of Dolby Vision": (body(lambda kind: kind == stream.RPU, lambda nals: [flipped(nals[0])]), "Dolby Vision metadata as expected"),
    "no static HDR10": (without_static, "other SEI identical"),
}


def test_untouched_film_passes(finished):
    finished.rebuild()
    assert finished.failed() == []


@pytest.mark.parametrize("name", CHANGES)
def test_damaged_video_is_noticed(finished, name):
    change, expected = CHANGES[name]
    finished.rebuild(change)
    assert expected in finished.failed()


def test_hdr10plus_of_another_scene_is_noticed(finished):
    other = next(entry for entry in finished.entries() if entry["LuminanceParameters"] != finished.entries()[FRAME]["LuminanceParameters"])
    finished.rebuild(at("head", lambda nals: [*nals[:-1], stream.hdr10plus_sei(other)]))
    assert "HDR10+ on every frame" in finished.failed()


def test_late_frames_are_noticed(finished):
    half = len(finished.timestamps) // 2
    finished.rebuild(timestamps=finished.timestamps[:half] + [t + 0.005 for t in finished.timestamps[half:]])
    assert "frame times" in finished.failed()


@pytest.mark.parametrize("option, expected", [("-A", "audio and subtitles identical"), ("-S", "audio and subtitles identical"),
                                              ("--no-chapters", "tracks, chapters, attachments")])
def test_lost_tracks_are_noticed(finished, option, expected):
    finished.rebuild(options=[option])
    assert expected in finished.failed()


def test_broken_jump_index_is_noticed(finished):
    finished.insert()
    assert finished.failed() == []
    source = mkv_insert.Source(finished.result)
    _, _, head_end = source.element(0)
    _, origin, _ = source.element(head_end)
    _, start, stop = source.element(mkv_insert.indexed_positions(source, origin, origin)[mkv_insert.CUES])
    cues = bytearray(source.read(start, stop))
    first = next(mkv_insert.cue_fields(cues))[mkv_insert.CUE_CLUSTER]
    for _, _, a, b, _ in mkv_insert.children(cues, 0, len(cues)):
        for kind, _, c, d, _ in mkv_insert.children(cues, a, b):
            if kind == mkv_insert.CUE_TRACK_POSITIONS:
                for field, _, e, f, _ in mkv_insert.children(cues, c, d):
                    if field == mkv_insert.CUE_CLUSTER:
                        cues[e:f] = (first + 5).to_bytes(f - e, "big")
    with open(finished.result, "r+b") as film:
        film.seek(start)
        film.write(cues)
    assert "jump index" in finished.failed()
