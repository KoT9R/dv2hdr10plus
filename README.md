# dv2hdr10plus

Adds HDR10+ to Dolby Vision films. The brightness of every scene is **measured from the picture itself**, not copied from
the Dolby Vision metadata.

It is made for TVs and players that read HDR10+ but not Dolby Vision, Samsung TVs for example. In most films the picture is
not encoded again: the tool writes a new MKV with the same video, sound and subtitles, plus HDR10+ on every frame. Dolby
Vision stays in the file, so one film works on both kinds of TV.

```console
$ dv2hdr10plus film.mkv
film.mkv
  Dolby Vision 8.1, 3840x2160, 0:21:39, 11.3 GB
  Measuring        0:02:43
  Writing          0:00:09
  Checking         0:00:16
+ film.HDR10plus.mkv: Dolby Vision 8.1 + HDR10+, picture untouched
  30,300 frames, 61 scenes, 13 checks passed, 0:03:09
```

**You need a Mac with Apple silicon.** Decoding and measuring run on its media engine and GPU. There is no Windows, Linux or
Intel version.

## Install

```bash
xcode-select --install
brew install ffmpeg mkvtoolnix dovi_tool hdr10plus_tool pkgconf rust pipx
pipx install git+https://github.com/KoT9R/dv2hdr10plus
dv2hdr10plus doctor
```

`doctor` checks every program the tool needs and prints the `brew install` line for whatever is missing. A small GPU program
is compiled during installation, which is why Rust is on the list.

## Use

```bash
dv2hdr10plus film.mkv                     # writes film.HDR10plus.mkv next to the film
dv2hdr10plus info film.mkv                # what is inside, and what convert would do
dv2hdr10plus convert season/ -o out/      # every Dolby Vision film in a folder; finished ones are skipped
dv2hdr10plus film.mkv --report film.json  # also save all measurements and checks
```

Your film is never changed or deleted. The new file appears under its final name only after it has passed all checks. If
something goes wrong, the unfinished file is removed, and the next film in the folder goes on.

### Options of `convert`

| Option | What it does |
|---|---|
| `-o PATH` | MKV file or folder for the result. Default: next to the film |
| `--mode studio` | Default. HDR10+ Profile B, counted the way studio files are, with a tone curve for scenes brighter than 500 nits |
| `--mode strict` | HDR10+ Profile A, counted exactly as the standard SMPTE ST 2094-40 says. No tone curve: the TV makes its own |
| `--mode experimental` | Profile A, plus the peak brightness of the scene in the distribution |
| `--profile7 auto` | Default for UHD Blu-ray. See [Profile 7](#profile-7) |
| `--profile7 keep` | Leave both layers of a profile 7 film exactly as they are |
| `--profile7 compose` | Merge a real second layer into the picture and encode again |
| `--encoder`, `--bitrate`, `--quality` | For films that have to be encoded again. Default: the Mac's encoder at the bitrate of the film |
| `--remote`, `--share` | Let another computer write the file. See [Films on a NAS](#films-on-a-nas-or-raspberry-pi) |
| `--keep-work`, `-v` | For investigating a problem |

## What is supported

| Dolby Vision | Where you meet it | What you get | Picture | Tested on |
|---|---|---|---|---|
| 8.1 | Streaming copies, most MKVs | Dolby Vision 8.1 + HDR10+ | untouched | full episodes and clips |
| 8.6 | Blu-ray based MKVs | Dolby Vision 8.6 + HDR10+ | untouched | 20 s excerpts |
| 7 MEL | UHD Blu-ray, empty second layer | Dolby Vision 8.1 + HDR10+ | untouched | 20 s excerpts |
| 7 FEL | UHD Blu-ray, real second layer | Dolby Vision 7 + HDR10+, or HDR10 + HDR10+ | untouched, or encoded again | 20 s excerpts |
| 10.1 | AV1 | Dolby Vision 10.1 + HDR10+ | untouched | one sample |
| 5 | Streaming | HDR10 + HDR10+, **no Dolby Vision** | encoded again | one sample |
| 8.4 | iPhone | HDR10 + HDR10+, **no Dolby Vision** | encoded again | one sample |
| 10.0, 10.4 | AV1 | HDR10 + HDR10+ in HEVC, **no Dolby Vision** | encoded again | one sample each |

Profiles 5, 8.4, 10.0 and 10.4 have no HDR10 picture inside, so there is nothing to attach HDR10+ to. The tool builds that
picture from the Dolby Vision data on the GPU and encodes it.

Input: MKV and MP4. Output: always MKV. Other profiles, films without Dolby Vision and films that already have HDR10+ are
refused with an explanation.

### Profile 7

A UHD Blu-ray film carries a second video layer.

- **MEL**: the second layer is empty. It is dropped and the film becomes profile 8.1, which far more players understand.
  Use `--profile7 keep` if you want it left alone.
- **FEL**: the second layer holds real detail, which an HDR10+ TV never sees. The tool takes 12 short cuts and compares both
  options with the full two-layer picture. It encodes again only if that brings the picture visibly closer (by more than
  1 ΔE ITP, the just noticeable difference). Of 11 films measured, 4 were worth it. A film that is encoded again loses
  Dolby Vision; use `--profile7 keep` to rule that out.

## How it works

1. **Measure.** The film is decoded on the media engine and each frame goes straight to a Metal shader. For every frame it
   counts the brightness of all pixels: the average, the peak of each colour and the distribution. Frames are grouped into
   scenes by the scene marks in the Dolby Vision data.
2. **Describe.** Each scene becomes an HDR10+ record. As in studio files, every frame is counted by itself and then the
   frames are combined, so that a short flash is not lost in a long dark scene. Scenes brighter than 500 nits also get a tone
   curve from a small model that was fitted to 273 scenes with studio HDR10+. `--mode strict` follows the text of the
   standard instead: one distribution for all pixels of the scene together, and no curve.
3. **Write.** The records are inserted into the video in one pass over the MKV. Everything else is copied byte for byte, and
   the index used for jumping is corrected. A film grows by 0.02–0.07 %.
4. **Check.** The new file is read back in full and compared with the original. Every slice of the picture, every Dolby
   Vision record, every sound and subtitle packet and every frame time has to match. Each frame has to carry the HDR10+ of
   its own scene.

Why not simply convert the Dolby Vision metadata? It holds only three brightness numbers per scene: darkest, average and
brightest. Very different pictures can share the same three numbers. In our tests, HDR10+ guessed from them was off by 150
to 310 steps on the 4095-step PQ scale.

## Results

### Accuracy

**The counting itself is exact.** On 40 frames of four 4K clips, a separate calculation with another decoder and double
precision gave the same average and peaks to within 0.01 %, and the same distribution to within 0.5 %, which is the step of
the scale.

**Studios count differently from the standard.** This is the comparison with the HDR10+ that studios shipped, on 125 whole
scenes from three films and three episodes of a series:

| Value | `studio`: typical difference | `studio`: close | `strict`: typical difference | `strict`: close |
|---|---|---|---|---|
| Average brightness | 0.5 % | 99 % | 0.5 % | 99 % |
| Brightness distribution | 0.7 % | 97 % | 0.9 % | 89 % |
| Scene peak (the 99.98 % value) | 0.7 % | 91 % | 3.8 % | 40 % |
| Peak of red, green and blue | 1.2 % | 63 % | 1.2 % | 63 % |

"Close" is the share of values within 10 steps of the 4095-step PQ scale, about 2 % of brightness, or within 0.1 nit.

- **Scene peak.** The standard takes it from all pixels of the scene together. The studio files follow the brightest frame
  instead: where the two ways differed clearly, 69 scenes of 70 matched the brightest frame. In `strict` mode the peak is
  therefore usually a little lower, and much lower where one moment is far brighter than the rest of the scene (61 % in the
  worst case). The highest value of each colour is stored as well and does not depend on the mode.
- **Peaks of single colours** agree least, because each of them depends on one brightest pixel. The studio probably measured
  the master before it was compressed, but that is a guess.
- **Black bars.** Two more titles, from one streaming service, are not in the table. Their average brightness includes black
  bars that are not in the file. With the bars added, the averages agree.

**Tone curve, `studio` mode only.** The tool and the studio agreed on whether a scene needs a curve in all 152 scenes
that could be compared. The shape could be compared only in a few bright scenes (10 units are about 2 % of brightness):

| Scenes | Error with the curve | Error without a curve |
|---|---|---|
| 11 bright scenes of the series the model was fitted to | 1–5 units | 8–19 units |
| Brightest scenes of a film the model had never seen | up to 14 units | up to 137 units |

### Speed

| Film | Where | Time |
|---|---|---|
| 8.1, 4K, 22 min, 11.3 GB, 30,300 frames | Mac with M4, internal disk | 3 min |
| 8.1, 4K, 61 min, 9.8 GB, 88,401 frames | disk of a Raspberry Pi over Wi-Fi, `--remote` | 11 min |
| 5 and 8.4, encoded again | M4 | about 47 frames per second |
| 10.0 and 10.4, encoded again | M4 | about 50 frames per second |

The first film was glued together from a short clip. The second row was measured shortly before the first release. Memory
stays around 600 MB, and reaches 2 GB while the layers of a FEL film are compared.

### Quality when the film is encoded again

VMAF against the picture before encoding, at the bitrate of the source. The model is made for SDR, so read the numbers as a
comparison between profiles and not as a grade:

| 5 | 8.4 | 10.4 | 10.0 |
|---|---|---|---|
| 99.7 | 97.8 | 96.0 | 94.8 |

AV1 sources lose more, because HEVC needs a higher bitrate for the same quality. With `--bitrate 45` the 10.4 sample
reaches 98.0.

## Films on a NAS or Raspberry Pi

If the film lies on a network disk, writing the result from the Mac would send every gigabyte back over the network. With
`--remote` the Mac only measures and checks, and the computer with the disk writes the file:

```bash
dv2hdr10plus /Volumes/media/film.mkv --remote user@nas --share /Volumes/media=/srv/media
```

`--share` names the same folder twice: as your Mac sees it, and as the other computer sees it. That computer needs `python3`
and ssh access with a key. For 7 MEL films it also needs `mkvtoolnix`. Nothing is installed there.

## Limits

- **HDR10+ may not look different.** It helps a TV that is darker than the film. On a very bright TV the picture can look
  the same as plain HDR10.
- **The tone curve is learned from one series**, from scenes with peaks of 504 to 827 nits. Brighter scenes are extrapolated,
  and only two such scenes were available for checking. `--mode strict` leaves the curve out.
- **The coverage of some profiles is thin.** The table above says what each one was tested on. Please report films that fail.
- **No certification.** The result is not certified by anyone, and a TV may treat it differently from a studio release.
- The tool does not remove copy protection.

## If something goes wrong

| Message | What to do |
|---|---|
| `dvgpu does not start` | FFmpeg was updated. Run `pipx reinstall dv2hdr10plus` |
| `... is cut short` | The film is still being copied or downloaded |
| `the film is damaged or was cut and joined` | Some frames cannot be decoded, so they cannot be matched with their scenes |
| `did not pass its checks` | This should not happen. Open an issue with the output of `-v` |

The command returns 0 if everything worked, 1 if a film failed and 130 if you stopped it.

## Development

```bash
git clone https://github.com/KoT9R/dv2hdr10plus && cd dv2hdr10plus
uv run --group dev pytest
```

The tests need no films: they draw a short clip, encode it and add Dolby Vision to it. The measurements are then compared
with a separate calculation in floating point, and finished files are damaged in a dozen ways to prove that the checks
notice.

| Path | What is in it |
|---|---|
| `src/dv2hdr10plus/cli.py` | The command |
| `src/dv2hdr10plus/stream.py` | Films whose picture is untouched: measure, write, check |
| `src/dv2hdr10plus/mkv_insert.py` | One-pass insertion into MKV |
| `src/dv2hdr10plus/transcode.py` | Films that are encoded again |
| `src/dv2hdr10plus/core.py` | Statistics, HDR10+ records, tone curve |
| `gpu/` | `dvgpu`: decoding, Metal shaders and encoding, in Rust and Objective-C |

## Thanks

This tool stands on [dovi_tool](https://github.com/quietvoid/dovi_tool) and
[hdr10plus_tool](https://github.com/quietvoid/hdr10plus_tool) by quietvoid, [FFmpeg](https://ffmpeg.org) and
[MKVToolNix](https://mkvtoolnix.download).

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for trademarks, patents and FFmpeg.
