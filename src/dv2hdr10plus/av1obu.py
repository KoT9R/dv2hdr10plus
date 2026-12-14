import subprocess
from collections import namedtuple

SEQUENCE_HEADER, TEMPORAL_DELIMITER, FRAME_HEADER, TILE_GROUP = 1, 2, 3, 4
METADATA, FRAME, REDUNDANT_FRAME_HEADER, TILE_LIST, PADDING = 5, 6, 7, 8, 15
METADATA_TYPE_ITUT_T35 = 4
HDR10PLUS_T35_PREFIX = bytes.fromhex("b5003c00010401")
DOLBY_RPU_T35_PREFIX = bytes.fromhex("b5003b00000800")
EMDF_DOLBY_HEADER_BITS, EMDF_DOLBY_HEADER = 27, 0x01BE6841
EMDF_PROTECTION_BITS, EMDF_PROTECTION = 17, 0x400
HEVC_START_CODE = b"\x00\x00\x00\x01"

Obu = namedtuple("Obu", "kind start end payload_start payload_end")


class Bits:
    def __init__(self, data):
        self.value = int.from_bytes(data, "big")
        self.total = len(data) * 8
        self.position = 0

    def read(self, count):
        self.position += count
        if self.position > self.total:
            raise ValueError("bitstream too short")
        return (self.value >> (self.total - self.position)) & ((1 << count) - 1)

    def uvlc(self):
        zeros = 0
        while not self.read(1):
            zeros += 1
        return (1 << 32) - 1 if zeros >= 32 else self.read(zeros) + (1 << zeros) - 1

    def emdf_variable(self, count):
        value = self.read(count)
        while self.read(1):
            value = ((value + 1) << count) | self.read(count)
        return value


class BitWriter:
    def __init__(self):
        self.value = 0
        self.count = 0

    def write(self, value, count):
        if not 0 <= value < 1 << count:
            raise ValueError(f"{value} does not fit {count} bits")
        self.value = (self.value << count) | value
        self.count += count

    def emdf_variable(self, value, count):
        groups = [value & ((1 << count) - 1)]
        while value >> count:
            value = (value >> count) - 1
            groups.insert(0, value & ((1 << count) - 1))
        for index, group in enumerate(groups):
            self.write(group, count)
            self.write(int(index < len(groups) - 1), 1)

    def bytes_zero_padded(self):
        padding = -self.count % 8
        return (self.value << padding).to_bytes((self.count + padding) // 8, "big")


def read_leb128(data, position):
    value = 0
    for index in range(8):
        byte = data[position + index]
        value |= (byte & 0x7F) << (7 * index)
        if not byte & 0x80:
            return value, position + index + 1
    raise ValueError("leb128 longer than 8 bytes")


def write_leb128(value):
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def parse_obus(sample):
    obus, position = [], 0
    while position < len(sample):
        header = sample[position]
        if header & 0x80:
            raise ValueError(f"obu_forbidden_bit set at {position}")
        payload = position + (2 if header & 4 else 1)
        size = len(sample) - payload
        if header & 2:
            size, payload = read_leb128(sample, payload)
        end = payload + size
        if end > len(sample):
            raise ValueError(f"OBU at {position} runs past the temporal unit")
        obus.append(Obu((header >> 3) & 15, position, end, payload, end))
        position = end
    return obus


def parse_sequence_header(payload):
    bits = Bits(payload)
    header = {"profile": bits.read(3), "still_picture": bits.read(1), "reduced_still_picture_header": bits.read(1)}
    decoder_model, equal_picture_interval = 0, 0
    if header["reduced_still_picture_header"]:
        bits.read(5)
    else:
        if bits.read(1):
            bits.read(64)
            equal_picture_interval = bits.read(1)
            if equal_picture_interval:
                bits.uvlc()
            decoder_model = bits.read(1)
            if decoder_model:
                buffer_delay_length = bits.read(5) + 1
                bits.read(42)
        initial_display_delay = bits.read(1)
        for _ in range(bits.read(5) + 1):
            bits.read(12)
            if bits.read(5) > 7:
                bits.read(1)
            if decoder_model and bits.read(1):
                bits.read(2 * buffer_delay_length + 1)
            if initial_display_delay and bits.read(1):
                bits.read(4)
    width_bits, height_bits = bits.read(4) + 1, bits.read(4) + 1
    header["width"], header["height"] = bits.read(width_bits) + 1, bits.read(height_bits) + 1
    reduced = header["reduced_still_picture_header"]
    if not reduced and bits.read(1):
        bits.read(7)
    bits.read(3)
    if not reduced:
        bits.read(4)
        order_hint = bits.read(1)
        if order_hint:
            bits.read(2)
        screen_content = 2 if bits.read(1) else bits.read(1)
        if screen_content and not bits.read(1):
            bits.read(1)
        if order_hint:
            bits.read(3)
    bits.read(3)
    high_bitdepth = bits.read(1)
    twelve_bit = bits.read(1) if header["profile"] == 2 and high_bitdepth else 0
    header["bit_depth"] = 12 if twelve_bit else 10 if high_bitdepth else 8
    header["mono_chrome"] = 0 if header["profile"] == 1 else bits.read(1)
    described = bits.read(1)
    header["color_primaries"] = bits.read(8) if described else 2
    header["transfer_characteristics"] = bits.read(8) if described else 2
    header["matrix_coefficients"] = bits.read(8) if described else 2
    if header["mono_chrome"]:
        header["color_range"] = bits.read(1)
        header["chroma_sample_position"] = 0
    else:
        header["color_range"] = bits.read(1)
        if header["profile"] != 0:
            raise ValueError("only AV1 Main profile (4:2:0) is supported")
        header["chroma_sample_position"] = bits.read(2)
        bits.read(1)
    header["film_grain_params_present"] = bits.read(1)
    return header


def shows_picture(payload, sequence):
    if sequence["reduced_still_picture_header"] or payload[0] & 0x80:
        return True
    return bool(payload[0] & 0x10)


def t35_payload(sample, obu):
    if obu.kind != METADATA:
        return None
    metadata_type, position = read_leb128(sample, obu.payload_start)
    if metadata_type != METADATA_TYPE_ITUT_T35:
        return None
    body = sample[position:obu.payload_end].rstrip(b"\x00")
    if not body or body[-1] != 0x80:
        raise ValueError("metadata OBU without trailing bits")
    return body[:-1]


def t35_metadata_obu(payload):
    body = write_leb128(METADATA_TYPE_ITUT_T35) + payload + b"\x80"
    return bytes([METADATA << 3 | 2]) + write_leb128(len(body)) + body


def dolby_rpu(payload):
    if not payload.startswith(DOLBY_RPU_T35_PREFIX):
        return None
    bits = Bits(payload[len(DOLBY_RPU_T35_PREFIX):])
    if bits.read(EMDF_DOLBY_HEADER_BITS) != EMDF_DOLBY_HEADER:
        raise ValueError("unexpected EMDF header around the RPU")
    rpu = bytes(bits.read(8) for _ in range(bits.emdf_variable(8)))
    if bits.read(EMDF_PROTECTION_BITS) != EMDF_PROTECTION:
        raise ValueError("unexpected EMDF protection after the RPU")
    return rpu


def rpus_of_temporal_unit(sample):
    payloads = (t35_payload(sample, obu) for obu in parse_obus(sample))
    return [rpu for payload in payloads if payload for rpu in [dolby_rpu(payload)] if rpu is not None]


def with_emulation_prevention(data):
    out, zeros = bytearray(), 0
    for byte in data:
        if zeros >= 2 and byte <= 3:
            out.append(3)
            zeros = 0
        out.append(byte)
        zeros = zeros + 1 if byte == 0 else 0
    return bytes(out)


def dovi_tool_rpu_file(rpus):
    return b"".join(HEVC_START_CODE + with_emulation_prevention(rpu) for rpu in rpus)


def hdr10plus_t35(entry):
    luminance, curve = entry["LuminanceParameters"], entry.get("BezierCurveData")
    distribution = luminance["LuminanceDistributions"]
    percentiles = list(zip(distribution["DistributionIndex"], distribution["DistributionValues"]))
    bits = BitWriter()
    bits.write(int.from_bytes(HDR10PLUS_T35_PREFIX, "big"), 8 * len(HDR10PLUS_T35_PREFIX))
    bits.write(1, 2)
    bits.write(entry["TargetedSystemDisplayMaximumLuminance"], 27)
    bits.write(0, 1)
    for value in luminance["MaxScl"]:
        bits.write(value, 17)
    bits.write(luminance["AverageRGB"], 17)
    bits.write(len(percentiles), 4)
    for percentage, value in percentiles:
        bits.write(percentage, 7)
        bits.write(value, 17)
    bits.write(0, 10)
    bits.write(0, 1)
    bits.write(int(curve is not None), 1)
    if curve is not None:
        bits.write(curve["KneePointX"], 12)
        bits.write(curve["KneePointY"], 12)
        bits.write(len(curve["Anchors"]), 4)
        for anchor in curve["Anchors"]:
            bits.write(anchor, 10)
    bits.write(0, 1)
    return bits.bytes_zero_padded()


def is_hdr10plus(sample, obu):
    payload = t35_payload(sample, obu)
    return payload is not None and payload.startswith(HDR10PLUS_T35_PREFIX)


def placement_errors(units):
    errors, sequence = [], None
    for index, sample in enumerate(units):
        pending = 0
        for obu in parse_obus(sample):
            payload = sample[obu.payload_start:obu.payload_end]
            if obu.kind == SEQUENCE_HEADER:
                sequence = parse_sequence_header(payload)
                if pending:
                    errors.append((index, "HDR10+ before the sequence header"))
            elif obu.kind in (FRAME, FRAME_HEADER):
                expected = int(shows_picture(payload, sequence))
                if pending != expected:
                    errors.append((index, f"{pending} HDR10+ before a frame that needs {expected}"))
                pending = 0
            elif obu.kind == TILE_GROUP and pending:
                errors.append((index, "HDR10+ inside a frame"))
                pending = 0
            elif is_hdr10plus(sample, obu):
                pending += 1
        if pending:
            errors.append((index, "HDR10+ after the last frame of the temporal unit"))
    return errors


def color_errors(sequence):
    required = {"color_primaries": 9, "transfer_characteristics": 16, "matrix_coefficients": 9}
    return [f"{name} = {sequence[name]}, must be {value}" for name, value in required.items() if sequence[name] != value]


def shown_frame_offset(sample, sequence):
    shown = [obu.start for obu in parse_obus(sample) if obu.kind in (FRAME, FRAME_HEADER)
             and shows_picture(sample[obu.payload_start:obu.payload_end], sequence)]
    if len(shown) != 1:
        raise ValueError(f"temporal unit with {len(shown)} shown frames")
    return shown[0]


def packet_sizes(path):
    sizes = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=size", "-of",
                            "csv=p=0", str(path)], check=True, capture_output=True, text=True).stdout.split()
    return [int(size.split(",")[0]) for size in sizes]


def iter_samples(path):
    command = ["ffmpeg", "-v", "error", "-nostdin", "-c:v", "av1", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "data", "-"]
    sizes = packet_sizes(path)
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    try:
        for size in sizes:
            sample = process.stdout.read(size)
            if len(sample) != size:
                raise ValueError(f"{path}: the copied stream ends inside a packet")
            yield sample
        if process.stdout.read(1) or process.wait() != 0:
            raise ValueError(f"{path}: the copied stream does not match its packets")
    finally:
        process.kill()
        process.wait()
        process.stdout.close()


def first_sequence_header(path):
    sample = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-c:v", "av1", "-i", str(path), "-map", "0:v:0", "-c", "copy",
                             "-frames:v", "1", "-f", "data", "-"], check=True, capture_output=True).stdout
    for obu in parse_obus(sample):
        if obu.kind == SEQUENCE_HEADER:
            return parse_sequence_header(sample[obu.payload_start:obu.payload_end])
    raise ValueError(f"{path}: no sequence header in the first temporal unit")


def chroma_location(sequence):
    return {1: "left", 2: "topleft"}.get(sequence["chroma_sample_position"], "unspecified")
