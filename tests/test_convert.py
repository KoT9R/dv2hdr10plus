import json
import os
import subprocess

import pytest

import clip
import reference
from dv2hdr10plus import films, stream
from dv2hdr10plus.convert import convert
from dv2hdr10plus.core import ConversionError
from dv2hdr10plus.places import WORKSPACE, Here
from dv2hdr10plus.task import Task

SLOTS = [1, 5, 10, 25, 50, 75, 90, 95, 99]


def metadata(path, folder):
    extracted = folder / "extracted.json"
    subprocess.run(["hdr10plus_tool", "extract", "-i", str(path), "-o", str(extracted)], check=True, capture_output=True)
    return [frame["LuminanceParameters"] for frame in json.loads(extracted.read_text())["SceneInfo"]]


def close(nits, stored, codes=1.0):
    off = abs(float(reference.to_pq12(nits)) - float(reference.to_pq12(stored / 10)))
    return off <= codes or abs(nits * 10 - stored) <= 1


def check_against_picture(path, folder):
    found, frames, at = metadata(path, folder), list(clip.decoded(path)), 0
    assert len(found) == len(frames) == clip.FRAMES
    for length, *_ in clip.SCENES:
        expected, stored = reference.scene(frames[at:at + length]), found[at]
        assert all(frame == stored for frame in found[at:at + length])
        values = dict(zip(SLOTS, stored["LuminanceDistributions"]["DistributionValues"]))
        assert close(expected["average"], stored["AverageRGB"])
        assert all(close(nits, value) for nits, value in zip(expected["peaks"], stored["MaxScl"]))
        assert all(close(nits, values[slot]) for slot, nits in expected["levels"].items())
        assert close(expected["brightest_99_99"], values[5])
        assert abs(expected["percent_below_100"] - values[10]) <= 1
        at += length


def packets(path, *streams):
    return subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), *streams, "-c", "copy", "-f", "streamhash", "-hash", "md5", "-"],
                          check=True, capture_output=True, text=True).stdout


def test_profile_81_keeps_everything_and_measures_the_picture(film, tmp_path):
    result = tmp_path / "result.mkv"
    before = film.read_bytes()
    report = convert(Task(film, result), Here())
    assert film.read_bytes() == before
    assert (report["frames"], report["shots"]) == (clip.FRAMES, len(clip.SCENES))
    assert all(report["checks"].values()) and "container" not in report["assembled"]
    assert packets(film, "-map", "0:a", "-map", "0:s") == packets(result, "-map", "0:a", "-map", "0:s")
    assert films.examine(result).dolby_name == "8.1" and films.examine(result).hdr10plus
    assert list(tmp_path.iterdir()) == [result]
    check_against_picture(result, tmp_path)


@pytest.mark.parametrize("mode, profile", [("strict", "A"), ("experimental", "A"), ("studio", "B")])
def test_only_studio_mode_writes_a_curve(film, tmp_path, mode, profile):
    result = tmp_path / "result.mkv"
    assert all(convert(Task(film, result, mode=mode), Here())["checks"].values())
    extracted = tmp_path / "all.json"
    subprocess.run(["hdr10plus_tool", "extract", "-i", str(result), "-o", str(extracted)], check=True, capture_output=True)
    document = json.loads(extracted.read_text())
    assert document["JSONInfo"]["HDR10plusProfile"] == profile
    assert {"BezierCurveData" in frame for frame in document["SceneInfo"]} == {mode == "studio"}


@pytest.mark.parametrize("name, profile", [("hlg_film", "8.4"), ("profile5_film", "5")])
def test_profiles_without_hdr10_are_encoded_again(request, tmp_path, name, profile):
    result, source = tmp_path / "result.mkv", request.getfixturevalue(name)
    report = convert(Task(source, result, bitrate=20), Here())
    assert report["profile"] == profile and all(report["checks"].values())
    made = films.examine(result)
    assert made.hdr10plus and made.dovi is None
    assert packets(source, "-map", "0:a", "-map", "0:s") == packets(result, "-map", "0:a", "-map", "0:s")
    check_against_picture(result, tmp_path)


def as_mp4(film, folder):
    result = folder / "film.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(film), "-map", "0:v", "-map", "0:a", "-map", "0:s", "-c", "copy", "-c:s", "mov_text",
                    "-strict", "unofficial", "-tag:v", "hvc1", str(result)], check=True)
    return result


def subtitles(path):
    return subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:s", "-f", "srt", "-"],
                          check=True, capture_output=True, text=True).stdout


def test_mp4_goes_through_a_rebuilt_container(film, tmp_path):
    source, result = as_mp4(film, tmp_path), tmp_path / "result.mkv"
    report = convert(Task(source, result), Here())
    assert all(report["checks"].values()) and report["assembled"]["container"] == "rebuilt"
    assert packets(source, "-map", "0:a") == packets(result, "-map", "0:a")
    assert subtitles(result) == subtitles(film)


def test_mp4_that_is_encoded_again_keeps_its_tracks(profile5_film, tmp_path):
    source, result = as_mp4(profile5_film, tmp_path), tmp_path / "result.mkv"
    assert all(convert(Task(source, result, bitrate=20), Here())["checks"].values())
    assert packets(source, "-map", "0:a") == packets(result, "-map", "0:a")
    assert subtitles(result) == subtitles(profile5_film)


def test_film_without_jump_index(film, tmp_path):
    source, result = tmp_path / "source.mkv", tmp_path / "result.mkv"
    subprocess.run(["mkvmerge", "-q", "-o", source, "--no-cues", film], check=True)
    assert all(convert(Task(source, result), Here())["checks"].values())


@pytest.mark.parametrize("name, encoder", [("film", "vt-quality"), ("profile5_film", "x265")])
def test_output_disk_without_named_pipes(request, tmp_path, monkeypatch, name, encoder):
    real = os.mkfifo

    def mkfifo(path):
        if str(path).startswith(str(tmp_path)):
            raise OSError(45, "Operation not supported")
        real(path)

    monkeypatch.setattr(os, "mkfifo", mkfifo)
    result = tmp_path / "result.mkv"
    assert all(convert(Task(request.getfixturevalue(name), result, encoder=encoder, bitrate=8), Here())["checks"].values())


def test_mp4_without_sound(profile5_film, tmp_path):
    source = tmp_path / "film.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(profile5_film), "-map", "0:v", "-c", "copy", "-strict", "unofficial",
                    "-tag:v", "dvh1", str(source)], check=True)
    assert all(convert(Task(source, tmp_path / "result.mkv", bitrate=20), Here())["checks"].values())


def test_converted_film_is_refused(film, tmp_path):
    first = tmp_path / "first.mkv"
    convert(Task(film, first), Here())
    with pytest.raises(ConversionError, match="already has HDR10"):
        convert(Task(first, tmp_path / "second.mkv"), Here())


def test_existing_file_is_not_replaced(film, tmp_path):
    result = tmp_path / "result.mkv"
    result.write_text("mine")
    with pytest.raises(ConversionError, match="already exists"):
        convert(Task(film, result), Here())
    assert result.read_text() == "mine"


@pytest.mark.parametrize("make", [lambda film, folder: film, as_mp4])
def test_unfinished_copy_is_refused(film, tmp_path, make):
    whole = make(film, tmp_path)
    part = tmp_path / f"part{whole.suffix}"
    part.write_bytes(whole.read_bytes()[:-1000])
    assert films.is_cut_short(part) and not films.is_cut_short(whole)
    with pytest.raises(ConversionError, match="cut short"):
        convert(Task(part, tmp_path / "result.mkv"), Here())


def test_failure_leaves_nothing_behind(film, tmp_path, monkeypatch):
    monkeypatch.setattr(stream, "verify", lambda *_: {"picture slices identical": False})
    with pytest.raises(ConversionError, match="picture slices identical"):
        convert(Task(film, tmp_path / "result.mkv"), Here())
    assert not list(tmp_path.iterdir())


def test_work_folder_is_kept_on_request(film, tmp_path):
    convert(Task(film, tmp_path / "result.mkv"), Here(), keep_work=True)
    assert list((tmp_path / WORKSPACE).glob("*/plan.json"))
