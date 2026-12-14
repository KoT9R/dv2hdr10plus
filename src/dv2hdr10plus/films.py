import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

from dv2hdr10plus import av1_hdr10plus, core, mkv_insert, transcode
from dv2hdr10plus.core import ConversionError

CONTAINERS = {".mkv", ".mp4", ".m4v", ".mov"}
DOLBY_VISION, HDR10PLUS = "DOVI configuration record", "HDR Dynamic Metadata SMPTE2094-40 (HDR10+)"
KEPT_PICTURE = {(8, 1), (8, 6), (7, 1), (7, 6)}
OUTCOMES = {
    "7 MEL": "HDR10+ added, Dolby Vision 7 becomes 8.1, picture untouched",
    "7 FEL": "HDR10+ added, picture untouched; encoded again only if the second layer is worth it",
    "10.1": "HDR10+ added, picture untouched",
}


@dataclass(frozen=True)
class Film:
    path: Path
    size: int
    seconds: float
    width: int
    height: int
    codec: str
    dovi: dict | None
    hdr10plus: bool

    @property
    def profile(self):
        return self.dovi and (self.dovi["dv_profile"], self.dovi["dv_bl_signal_compatibility_id"])

    @property
    def encoded_again(self):
        return self.dovi and transcode.kind_of(self.dovi)

    @property
    def av1(self):
        return self.dovi and av1_hdr10plus.kind_of(self.dovi)

    @property
    def refusal(self):
        if self.dovi is None:
            return "no Dolby Vision"
        if self.hdr10plus:
            return "already has HDR10+"
        if self.profile not in KEPT_PICTURE and not self.encoded_again and not self.av1:
            return f"Dolby Vision {self.profile[0]}.{self.profile[1]} is not supported"
        return None

    @property
    def dolby_name(self):
        if self.dovi is None:
            return "none"
        return "7" if self.profile[0] == 7 else f"{self.profile[0]}" if self.profile[0] == 5 else "{}.{}".format(*self.profile)


def matroska_end(path):
    source = mkv_insert.Source(path, 1 << 16)
    _, _, head_end = source.element(0)
    try:
        return source.element(head_end)[2]
    except ValueError:
        return source.size


def mp4_end(path):
    at, size = 0, path.stat().st_size
    with open(path, "rb") as film:
        while at < size:
            film.seek(at)
            head = film.read(16)
            length = int.from_bytes(head[:4], "big")
            if length == 1:
                length = int.from_bytes(head[8:], "big")
            if length < 8:
                return size
            at += length
    return at


def is_cut_short(path):
    return (matroska_end if core.is_matroska(path) else mp4_end)(path) > path.stat().st_size


def examine(path):
    if not path.is_file():
        raise ConversionError(f"There is no file {path}")
    found = json.loads(core.out(["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#3", "-show_frames",
                                 "-show_entries", "format=duration:stream=codec_name,width,height:stream_side_data:"
                                 "frame=side_data_list", "-of", "json", path]))
    if not found.get("streams"):
        raise ConversionError(f"{path.name} has no video")
    video = found["streams"][0]
    record = next((data for data in video.get("side_data_list", []) if data.get("side_data_type") == DOLBY_VISION), None)
    frame_data = {data.get("side_data_type") for frame in found.get("frames", []) for data in frame.get("side_data_list", [])}
    return Film(path, path.stat().st_size, float(found["format"].get("duration", 0)), video["width"], video["height"],
                video.get("codec_name", "av1" if record and record["dv_profile"] == 10 else "unknown"), record,
                HDR10PLUS in frame_data)


def layers_of(film):
    with tempfile.TemporaryDirectory() as folder:
        start, rpu = Path(folder) / "start.hevc", Path(folder) / "RPU.bin"
        core.run(["ffmpeg", "-v", "error", "-nostdin", "-i", film.path, "-map", "0:v:0", "-t", "1", "-c:v", "copy",
                  "-bsf:v", "hevc_mp4toannexb", "-f", "hevc", start])
        core.run(["dovi_tool", "extract-rpu", start, "-o", rpu])
        return core.check_profile(film.dovi, core.out(["dovi_tool", "info", "-i", rpu, "--summary"]))


def outcome(film, kind):
    if film.refusal:
        return film.refusal
    if film.encoded_again:
        return "encoded again as HDR10 + HDR10+, Dolby Vision is lost"
    return OUTCOMES.get(kind, "HDR10+ added, picture untouched")


def found_in(folder):
    return sorted(path for path in folder.rglob("*") if path.suffix.lower() in CONTAINERS and path.is_file()
                  and not any(part.startswith(".") for part in path.relative_to(folder).parts))
