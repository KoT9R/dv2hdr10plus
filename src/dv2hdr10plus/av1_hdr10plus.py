import json
from concurrent.futures import ThreadPoolExecutor

from dv2hdr10plus import av1obu, core, transcode
from dv2hdr10plus.core import ConversionError, log

KINDS = {(10, 1): "10.1"}
DAV1D = ("-c:v", "libdav1d")


def kind_of(dovi):
    return KINDS.get((dovi["dv_profile"], dovi["dv_bl_signal_compatibility_id"]))


def obu_digests(sample, skip_hdr10plus=False):
    return [core.nal_digest(sample[obu.start:obu.end]) for obu in av1obu.parse_obus(sample)
            if not (skip_hdr10plus and av1obu.is_hdr10plus(sample, obu))]


def scan_source(src):
    scan = {"obus": [], "rpus": [], "offsets": [], "sequences": set()}
    sequence = None
    for index, sample in enumerate(av1obu.iter_samples(src)):
        for obu in av1obu.parse_obus(sample):
            if obu.kind == av1obu.SEQUENCE_HEADER:
                header = sample[obu.payload_start:obu.payload_end]
                sequence = av1obu.parse_sequence_header(header)
                scan["sequences"].add(header)
            if av1obu.is_hdr10plus(sample, obu):
                raise ConversionError(f"temporal unit {index} already carries HDR10+")
        rpus = av1obu.rpus_of_temporal_unit(sample)
        if len(rpus) != 1:
            raise ConversionError(f"temporal unit {index} carries {len(rpus)} RPUs")
        scan["rpus"] += rpus
        scan["offsets"].append(av1obu.shown_frame_offset(sample, sequence))
        scan["obus"].append(obu_digests(sample))
    for header in scan["sequences"]:
        if errors := av1obu.color_errors(av1obu.parse_sequence_header(header)):
            raise ConversionError(f"the AV1 HDR10+ specification does not allow this stream: {errors}")
    return scan


def scan_output(path):
    scan = {"obus": [], "rpus": [], "hdr10plus": [], "units": 0}
    units = []
    for sample in av1obu.iter_samples(path):
        scan["obus"].append(obu_digests(sample, skip_hdr10plus=True))
        scan["rpus"] += av1obu.rpus_of_temporal_unit(sample)
        scan["hdr10plus"].append([av1obu.t35_payload(sample, obu) for obu in av1obu.parse_obus(sample)
                                  if av1obu.is_hdr10plus(sample, obu)])
        units.append(metadata_skeleton(sample))
    scan["placement"] = av1obu.placement_errors(units)
    scan["units"] = len(units)
    return scan


def metadata_skeleton(sample):
    out = []
    for obu in av1obu.parse_obus(sample):
        body = sample[obu.payload_start:obu.payload_end]
        if obu.kind not in (av1obu.SEQUENCE_HEADER, av1obu.METADATA):
            body = body[:1]
        out.append(bytes([obu.kind << 3 | 2]) + av1obu.write_leb128(len(body)) + body)
    return b"".join(out)


def write_insertions(path, offsets, payloads):
    with open(path, "wb") as out:
        for offset, payload in zip(offsets, payloads, strict=True):
            obu = av1obu.t35_metadata_obu(payload)
            out.write(offset.to_bytes(4, "little") + len(obu).to_bytes(4, "little") + obu)


def parsed_hdr10plus(payload):
    return core.parse_hdr10plus_sei(bytes([4, len(payload)]) + payload + b"\x80")


def luminance_parameters(payload):
    parsed = parsed_hdr10plus(payload)
    return {"AverageRGB": parsed["average_maxrgb"], "MaxScl": parsed["maxscl"],
            "LuminanceDistributions": {"DistributionIndex": parsed["percentages"], "DistributionValues": parsed["percentiles"]}}


def write_read_back(work, output, refresh):
    read_back = [{"LuminanceParameters": luminance_parameters(payloads[0]) if len(payloads) == 1 else None}
                 for payloads in output["hdr10plus"]]
    (work / "out_hdr10plus.json").write_text(json.dumps({"SceneInfo": read_back}))
    (work / "order.json").write_text(json.dumps({"slot_of_decoded": list(range(len(read_back))), "scene_refresh": refresh}))


def configuration_holds_hdr10plus(path):
    dump = json.loads(core.out(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=extradata",
                                "-show_data", "-of", "json", str(path)]))["streams"][0].get("extradata", "")
    digits = "".join(line.split(": ", 1)[1].split("  ")[0].replace(" ", "") for line in dump.strip().splitlines())
    configuration = bytes.fromhex(digits)[4:]
    return any(av1obu.is_hdr10plus(configuration, obu) for obu in av1obu.parse_obus(configuration))


def verify(src, work, dst, source, expected, refresh, dovi):
    checks, fails = {}, []

    def check(name, ok, detail):
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            fails.append(name)

    with ThreadPoolExecutor(1) as executor:
        decoding = executor.submit(core.decoded_frames, dst, False, DAV1D)
        output = scan_output(dst)
        frames = decoding.result()
    write_read_back(work, output, refresh)
    different = [k for k, (a, b) in enumerate(zip(source["obus"], output["obus"])) if a != b]
    check("every OBU except the inserted HDR10+ is byte-identical to the source",
          len(source["obus"]) == len(output["obus"]) and not different,
          {"temporal_units": [len(source["obus"]), len(output["obus"])], "obus": sum(map(len, source["obus"])),
           "different_units": different[:10]})
    check("one HDR10+ OBU per shown frame, right before its frame header", not output["placement"],
          {"errors": output["placement"][:5]})
    check("no HDR10+ in the AV1 codec configuration", not configuration_holds_hdr10plus(dst), {})
    check("RPU of every frame identical to the source", output["rpus"] == source["rpus"],
          {"rpus": [len(source["rpus"]), len(output["rpus"])]})
    errors = {}
    for k, (payloads, frame, luminance) in enumerate(zip(output["hdr10plus"], frames, expected)):
        mine = core.hdr10plus_errors(parsed_hdr10plus(payloads[0]) if len(payloads) == 1 else None, luminance)
        theirs = [f"ffmpeg:{error}" for error in core.showinfo_errors(frame["hdr"], luminance)]
        if mine + theirs:
            errors[k] = mine + theirs
    pts = [frame["pts"] for frame in frames]
    check("E_final = 0: HDR10+ on every shown frame == its own statistics (own parser and libdav1d)",
          len(frames) == len(expected) == output["units"] and not errors and pts == sorted(pts),
          {"decoded": len(frames), "expected": len(expected), "E_final": len(errors), "first_errors": dict(list(errors.items())[:5])})
    check("DV scene_refresh_flag per shown frame unchanged", [frame["refresh"] for frame in frames] == refresh, {})
    source_pts, output_pts = core.packet_pts(src), core.packet_pts(dst)
    drift = max((abs(a - b) for a, b in zip(source_pts, output_pts)), default=0.0)
    check("timeline: per-frame pts within MKV 1 ms rounding", len(source_pts) == len(output_pts) and drift <= 0.0005,
          {"packets": [len(source_pts), len(output_pts)], "max_abs_diff_ms": round(drift * 1000, 4)})
    _, kept = core.probe(dst)
    check("Dolby Vision configuration record kept", kept == dovi, kept)
    lost = core.header_differences(src, dst, core.TRACK_FIELDS | core.PICTURE_FIELDS)
    check(core.HEADER_CHECK, not lost, lost)
    listed = transcode.tracks(src), transcode.tracks(dst)
    check("audio / subtitle tracks and chapters copied",
          sorted(t for t in listed[0][0] if t != "video") == sorted(t for t in listed[1][0] if t != "video")
          and listed[0][1] == listed[1][1], {"source": listed[0], "output": listed[1]})
    check(transcode.TRACKS_CHECK, transcode.tracks_identical(src, work, dst), {})
    return checks, fails


def run(task, st, dovi, kind, work):
    vui_location, chroma_location = transcode.source_chroma_siting(task.input, st, kind)
    log(f"Dolby Vision {kind}, {st['width']}x{st['height']}, chroma {vui_location} -> {chroma_location}, mode {task.mode}")
    source = scan_source(task.input)
    stats = core.ShotStats(65535, None, task.mode != "strict")
    with task.stage("Measuring", len(source["obus"]), "frames") as progress:
        measured, _, meta = core.measure_gpu(["--input", str(task.input)], stats, chroma_location, progress)
    refresh = [flag for _, _, flag in meta]
    counts = {"temporal_units": len(source["obus"]), "rpu": len(source["rpus"]), "decoded": measured,
              "source_packets": core.count_packets(task.input)}
    if len(set(counts.values())) != 1 or -1 in refresh:
        raise ConversionError(f"The numbers of frames differ or Dolby Vision metadata is missing, nothing was written: {counts}")

    values = [stats.shot_values(k) for k in range(len(stats.shots))]
    entries = core.checked_entries(values, task.mode)
    expected = [entries[s] for s in stats.shot_of]
    injected, film = work / "injected.mkv", work / "film.mkv"
    with task.stage("Writing", None):
        write_insertions(work / "insertions.bin", source["offsets"], [av1obu.hdr10plus_t35(entry) for entry in expected])
        core.run([core.gpu_tool(), "insert", task.input, work / "insertions.bin", injected])
        core.mux(task.input, work, injected, film)
        injected.unlink()
    with task.stage("Checking", None):
        checks, _ = verify(task.input, work, film, source, expected, refresh, dovi)
    return film, {
        "profile": kind, "result": f"Dolby Vision {kind} + HDR10+, picture untouched", "frames": measured,
        "shots": len(stats.shots), "values": values,
        "checks": {name: check["ok"] for name, check in checks.items()},
        "details": {name: check["detail"] for name, check in checks.items()},
    }
