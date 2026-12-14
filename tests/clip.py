import json
import subprocess

import numpy as np

WIDTH, HEIGHT, RATE = 1280, 720, 24
SCENES = [(16, 180, 420, 0.0), (12, 300, 790, 0.4), (20, 80, 300, 0.1)]
FRAMES = sum(length for length, *_ in SCENES)
SUBTITLES = "1\n00:00:00,200 --> 00:00:00,900\nfirst\n\n2\n00:00:01,100 --> 00:00:01,600\nsecond\n"
CHAPTERS = "CHAPTER01=00:00:00.000\nCHAPTER01NAME=One\nCHAPTER02=00:00:01.000\nCHAPTER02NAME=Two\n"
SIGNALS = {
    "8.1": "colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:hdr10=1:"
           "master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=1000,400",
    "8.4": "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:range=limited",
    "5": "range=full",
}


def run(*command):
    subprocess.run([str(part) for part in command], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def picture(path):
    random = np.random.default_rng(3)
    across, down = np.linspace(0, 1, WIDTH), np.linspace(0, 1, HEIGHT // 2)
    with open(path, "wb") as raw:
        for length, dark, bright, colour in SCENES:
            grain = random.integers(-6, 7, (HEIGHT, WIDTH))
            for frame in range(length):
                luma = dark + (bright - dark) * np.roll(across, 8 * frame)[None, :] + grain
                cb = np.broadcast_to(512 + 120 * colour * (down[:, None] - 0.5), (HEIGHT // 2, WIDTH // 2))
                cr = np.broadcast_to(512 + 200 * colour * (across[None, ::2] - 0.5), (HEIGHT // 2, WIDTH // 2))
                for plane in (luma, cb, cr):
                    raw.write(np.clip(np.rint(plane), 64, 940).astype("<u2").tobytes())


def dolby_vision(folder, profile):
    settings = {"cm_version": "V29", "length": FRAMES, "level6": {
        "max_display_mastering_luminance": 1000, "min_display_mastering_luminance": 1,
        "max_content_light_level": 1000, "max_frame_average_light_level": 400},
        "shots": [{"start": sum(scene[0] for scene in SCENES[:k]), "duration": length,
                   "metadata_blocks": [{"Level1": {"min_pq": 0, "max_pq": 2800 + 100 * k, "avg_pq": 1200}}]}
                  for k, (length, *_) in enumerate(SCENES)]}
    (folder / "rpu.json").write_text(json.dumps(settings))
    run("dovi_tool", "generate", "-j", folder / "rpu.json", "-p", profile, "-o", folder / "RPU.bin")


def make(folder, profile="8.1", options=()):
    folder.mkdir(parents=True, exist_ok=True)
    raw, base, video, film = (folder / name for name in ("picture.yuv", "base.hevc", "video.hevc", f"film_{profile}.mkv"))
    picture(raw)
    run("ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", f"{WIDTH}x{HEIGHT}", "-r", RATE, "-i", raw,
        "-c:v", "libx265", "-preset", "ultrafast", "-crf", "12", "-x265-params",
        f"log-level=error:repeat-headers=1:keyint={RATE}:{SIGNALS[profile]}", "-f", "hevc", base)
    raw.unlink()
    dolby_vision(folder, profile)
    run("dovi_tool", "inject-rpu", "-i", base, "--rpu-in", folder / "RPU.bin", "-o", video)
    sound, words, chapters = (folder / name for name in ("sound.flac", "words.srt", "chapters.txt"))
    run("ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=440:duration={FRAMES / RATE}", sound)
    words.write_text(SUBTITLES)
    chapters.write_text(CHAPTERS)
    run("mkvmerge", "-q", "-o", film, *options, "--chapters", chapters, "--default-duration", f"0:{RATE}fps", "--track-name",
        "0:Main picture", video, "--language", "0:en", sound, words)
    return film


def decoded(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough",
                          "-pix_fmt", "yuv420p10le", "-f", "rawvideo", "-"], check=True, capture_output=True).stdout
    planes = np.frombuffer(raw, "<u2").reshape(-1, WIDTH * HEIGHT * 3 // 2)
    size, half = WIDTH * HEIGHT, (HEIGHT // 2, WIDTH // 2)
    for frame in planes:
        yield (frame[:size].reshape(HEIGHT, WIDTH), frame[size:size * 5 // 4].reshape(half), frame[size * 5 // 4:].reshape(half))
