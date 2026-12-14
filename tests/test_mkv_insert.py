import random
import re
import subprocess
from collections import Counter

import pytest

import clip
from dv2hdr10plus import core, mkv_insert, stream

LAYOUTS = {
    "plain": [],
    "block groups": ["--engage", "no_simpleblocks"],
    "no block positions in the index": ["--engage", "no_cue_relative_position"],
    "index of clusters": ["--clusters-in-meta-seek"],
    "tiny clusters": ["--cluster-length", "3"],
    "one huge cluster": ["--cluster-length", "32000ms"],
    "no index": ["--no-cues"],
}


def access_units(path):
    reader = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-bsf:v", "hevc_mp4toannexb",
                             "-f", "hevc", str(path.with_suffix(".hevc")), "-y"], check=True)
    assert reader.returncode == 0
    units, head = [], []
    with open(path.with_suffix(".hevc"), "rb") as video:
        for nal, kind, _ in stream.stream_nals(video):
            digest = core.nal_digest(nal)
            if kind < 32 and nal[2] & 0x80:
                units.append(Counter([*head, digest]))
                head = []
            elif 32 <= kind <= 35 or kind == stream.PREFIX_SEI:
                head.append(digest)
            else:
                units[-1][digest] += 1
    return units


def blocks(path):
    said = subprocess.run(["mkvinfo", "-v", "-v", "--checksums", "--ui-language", "en_US", str(path)],
                          check=True, capture_output=True, text=True).stdout
    order = re.findall(r"(?:Simple block|Block).*?track number (\d+).*?timestamp ([\d:.]+)", said)
    return order, re.findall(r"adler[^0-9a-fx]*(0x[0-9a-f]+)", said)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_only_the_video_blocks_grow(film, tmp_path, layout):
    source, result, chance = tmp_path / "source.mkv", tmp_path / "result.mkv", random.Random(1)
    subprocess.run(["mkvmerge", "-q", "-o", source, *LAYOUTS[layout], film], check=True)
    messages = [bytes([78, 1, 4, size]) + bytes(chance.randrange(1, 255) for _ in range(size)) + b"\x80" for size in (40, 60, 90, 120)]
    plan = [chance.randrange(len(messages)) for _ in range(clip.FRAMES)]
    mkv_insert.insert(source, 0, messages, plan, result)
    before, after = access_units(source), access_units(result)
    assert len(before) == len(after) == clip.FRAMES
    assert all(new - old == Counter([core.nal_digest(messages[k])]) and not old - new for old, new, k in zip(before, after, plan))
    (old_order, old_sums), (new_order, new_sums) = blocks(source), blocks(result)
    assert old_order == new_order
    assert sum(old != new for old, new in zip(old_sums, new_sums)) == clip.FRAMES
    entries, misplaced = mkv_insert.index_state(result, 1)
    assert misplaced == 0 and (entries > 0) == (layout != "no index")


@pytest.mark.parametrize("extra", [-1, 1])
def test_wrong_number_of_frames_is_refused(film, tmp_path, extra):
    with pytest.raises((ValueError, IndexError)):
        mkv_insert.insert(film, 0, [b"\x4e\x01\x04\x01\x01\x80"], [0] * (clip.FRAMES + extra), tmp_path / "result.mkv")
