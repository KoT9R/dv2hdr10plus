import os

SEGMENT, SEEK_HEAD, VOID, INFO, TRACKS, CLUSTER, CUES = (
    0x18538067, 0x114D9B74, 0xEC, 0x1549A966, 0x1654AE6B, 0x1F43B675, 0x1C53BB6B)
SEEK, SEEK_ID, SEEK_POSITION = 0x4DBB, 0x53AB, 0x53AC
CRC, POSITION, PREVIOUS_SIZE = 0xBF, 0xA7, 0xAB
SIMPLE_BLOCK, BLOCK_GROUP, BLOCK = 0xA3, 0xA0, 0xA1
TRACK_ENTRY, TRACK_NUMBER, TRACK_TYPE, CODEC, CODEC_PRIVATE, ENCODINGS = 0xAE, 0xD7, 0x83, 0x86, 0x63A2, 0x6D80
CUE_POINT, CUE_TIME, CUE_TRACK_POSITIONS, CUE_TRACK, CUE_CLUSTER, CUE_RELATIVE = 0xBB, 0xB3, 0xB7, 0xF7, 0xF1, 0xF0
CLUSTER_TIME = 0xE7
VIDEO, LACING = 1, 0x06
BURST = 64 << 20
INDEX_ROOM = 512


def element(data, at):
    id_length = 9 - data[at].bit_length()
    size_at = at + id_length
    size_length = 9 - data[size_at].bit_length()
    start = size_at + size_length
    size = int.from_bytes(data[size_at:start], "big") & (1 << 7 * size_length) - 1
    if size == (1 << 7 * size_length) - 1:
        raise ValueError("an element of unknown size")
    return int.from_bytes(data[at:size_at], "big"), start, start + size, size_length


def children(data, at, end):
    while at < end:
        kind, start, stop, size_length = element(data, at)
        yield kind, at, start, stop, size_length
        at = stop
    if at != end:
        raise ValueError("an element runs past its parent")


def number(data, start, stop):
    return int.from_bytes(data[start:stop], "big")


def header(kind, size, size_length=1):
    while size >= (1 << 7 * size_length) - 1:
        size_length += 1
    return kind.to_bytes((kind.bit_length() + 7) // 8, "big") + (size | 1 << 7 * size_length).to_bytes(size_length, "big")


def unsigned(kind, value, length=1):
    length = max(length, (value.bit_length() + 7) // 8)
    return header(kind, length) + value.to_bytes(length, "big")


class Source:
    def __init__(self, path, burst=BURST):
        self.file, self.size = open(path, "rb", buffering=burst), os.path.getsize(path)

    def element(self, at):
        self.file.seek(at)
        head = self.file.read(16)
        kind, start, stop, _ = element(head, 0)
        return kind, at + start, at + stop

    def read(self, start, stop):
        self.file.seek(start)
        data = self.file.read(stop - start)
        if len(data) != stop - start:
            raise ValueError("the film is cut short")
        return data


class Inserter:
    def __init__(self, sei, sei_of_unit):
        self.nals, self.sei_of_unit, self.unit = sei, sei_of_unit, 0

    def use_track(self, tracks, index):
        entry = [(start, stop) for kind, _, start, stop, _ in children(tracks, 0, len(tracks)) if kind == TRACK_ENTRY][index]
        fields = {kind: bytes(tracks[start:stop]) for kind, _, start, stop, _ in children(tracks, *entry)}
        if fields[TRACK_TYPE] != bytes([VIDEO]) or fields[CODEC].rstrip(b"\x00") != b"V_MPEGH/ISO/HEVC" or ENCODINGS in fields:
            raise ValueError("the track is not plain HEVC video")
        self.track = int.from_bytes(fields[TRACK_NUMBER], "big")
        self.length_size = (fields[CODEC_PRIVATE][21] & 3) + 1
        if self.track > 126:
            raise ValueError("the video track number does not fit one byte")

    def split(self, data, start, stop):
        if data[start] != 0x80 | self.track:
            return None
        if data[start + 3] & LACING:
            raise ValueError("a laced video block")
        at, width = start + 4, self.length_size
        while at < stop:
            nal = at + width
            if (data[nal] >> 1) & 63 < 32 and not data[nal] & 1 and data[nal + 1] < 8:
                if not data[nal + 2] & 0x80:
                    raise ValueError("a block that does not begin a frame")
                sei = self.nals[self.sei_of_unit[self.unit]]
                self.unit += 1
                return at, len(sei).to_bytes(width, "big") + sei
            at = nal + number(data, at, nal)
        raise ValueError("a video block without a picture")


class ClusterWriter:
    def __init__(self, data, inserter, wanted, position, previous_size):
        self.data, self.inserter, self.wanted = data, inserter, wanted
        self.position, self.previous_size = position, previous_size
        self.pieces, self.size, self.copied, self.moved = [], 0, 0, {}

    def put(self, piece):
        self.pieces.append(piece)
        self.size += len(piece)

    def copy_up_to(self, at):
        if at > self.copied:
            self.put(self.data[self.copied:at])
        self.copied = at

    def insert(self, split, start, stop):
        at, addition = split
        self.put(self.data[start:at])
        self.put(addition)
        self.put(self.data[at:stop])

    def group(self, start, stop, size_length):
        parts, size, split = [], 0, None
        for kind, at, inner, end, width in children(self.data, start, stop):
            if kind == BLOCK:
                split = self.inserter.split(self.data, inner, end)
                if split is not None:
                    head = header(BLOCK, end - inner + len(split[1]), width)
                    parts.append((head, split, inner, end))
                    size += len(head) + end - inner + len(split[1])
                    continue
            parts.append((self.data[at:end], None, 0, 0))
            size += end - at
        if split is None:
            return False
        self.put(header(BLOCK_GROUP, size, size_length))
        for piece, split, inner, end in parts:
            self.put(piece)
            if split is not None:
                self.insert(split, inner, end)
        return True

    def run(self):
        data = self.data
        for kind, at, start, stop, size_length in children(data, 0, len(data)):
            if kind in (SIMPLE_BLOCK, BLOCK_GROUP):
                if at in self.wanted:
                    self.copy_up_to(at)
                    self.moved[at] = self.size
                if kind == SIMPLE_BLOCK:
                    split = self.inserter.split(data, start, stop)
                    if split is None:
                        continue
                    self.copy_up_to(at)
                    self.put(header(kind, stop - start + len(split[1]), size_length))
                    self.insert(split, start, stop)
                else:
                    self.copy_up_to(at)
                    if not self.group(start, stop, size_length):
                        continue
            elif kind == CRC:
                self.copy_up_to(at)
            elif kind == POSITION:
                self.copy_up_to(at)
                self.put(unsigned(POSITION, self.position, stop - start))
            elif kind == PREVIOUS_SIZE:
                self.copy_up_to(at)
                self.put(unsigned(PREVIOUS_SIZE, self.previous_size, stop - start))
            else:
                continue
            self.copied = stop
        self.copy_up_to(len(data))
        if len(self.moved) != len(self.wanted):
            raise ValueError("the jump index points between blocks")
        return self.pieces, self.size, self.moved


def indexed_positions(source, origin, at):
    found, queue, seen = {}, [at], set()
    while queue:
        at = queue.pop()
        if at in seen:
            continue
        seen.add(at)
        kind, start, stop = source.element(at)
        if kind != SEEK_HEAD:
            continue
        data = source.read(start, stop)
        for seek, _, inner, end, _ in children(data, 0, len(data)):
            if seek == SEEK:
                fields = {k: number(data, a, b) for k, _, a, b, _ in children(data, inner, end)}
                found.setdefault(fields[SEEK_ID], origin + fields[SEEK_POSITION])
                if fields[SEEK_ID] == SEEK_HEAD:
                    queue.append(origin + fields[SEEK_POSITION])
    return found


def cue_fields(cues):
    for kind, _, start, stop, _ in children(cues, 0, len(cues)):
        if kind == CUE_POINT:
            point = [(inner, a, b) for inner, _, a, b, _ in children(cues, start, stop)]
            time = next(number(cues, a, b) for inner, a, b in point if inner == CUE_TIME)
            for inner, a, b in point:
                if inner == CUE_TRACK_POSITIONS:
                    yield {CUE_TIME: time} | {k: number(cues, x, y) for k, _, x, y, _ in children(cues, a, b)}


def wanted_blocks(cues):
    wanted = {}
    for fields in cue_fields(cues):
        blocks = wanted.setdefault(fields[CUE_CLUSTER], set())
        if CUE_RELATIVE in fields:
            blocks.add(fields[CUE_RELATIVE])
    return wanted


def rewritten_cues(cues, clusters, blocks):
    points = []
    for kind, at, start, stop, _ in children(cues, 0, len(cues)):
        if kind != CUE_POINT:
            continue
        point = b""
        for inner, inner_at, a, b, _ in children(cues, start, stop):
            if inner != CUE_TRACK_POSITIONS:
                point += cues[inner_at:b]
                continue
            fields, positions = {k: number(cues, x, y) for k, _, x, y, _ in children(cues, a, b)}, b""
            for k, k_at, x, y, _ in children(cues, a, b):
                if k == CUE_CLUSTER:
                    positions += unsigned(k, clusters[fields[k]], y - x)
                elif k == CUE_RELATIVE:
                    positions += unsigned(k, blocks[fields[CUE_CLUSTER]][fields[k]], y - x)
                else:
                    positions += cues[k_at:y]
            point += header(CUE_TRACK_POSITIONS, len(positions)) + positions
        points.append(header(CUE_POINT, len(point)) + point)
    return b"".join(points)


def jump_table(places):
    entries = b""
    for kind, position in places.items():
        entry = header(SEEK_ID, 4) + kind.to_bytes(4, "big") + unsigned(SEEK_POSITION, position, 8)
        entries += header(SEEK, len(entry)) + entry
    table = header(SEEK_HEAD, len(entries)) + entries
    rest = INDEX_ROOM - len(table) - 3
    return table + header(VOID, rest, 2) + bytes(rest)


def points_right(source, origin, cue):
    if origin + cue[CUE_CLUSTER] >= source.size:
        return False
    kind, start, _ = source.element(origin + cue[CUE_CLUSTER])
    if kind != CLUSTER:
        return False
    at, field = start, None
    while field != CLUSTER_TIME:
        field, inner, at = source.element(at)
    time = int.from_bytes(source.read(inner, at), "big")
    if CUE_RELATIVE not in cue:
        return time <= cue[CUE_TIME]
    kind, inner, _ = source.element(start + cue[CUE_RELATIVE])
    if kind == BLOCK_GROUP:
        kind, inner, _ = source.element(inner)
    track, offset = source.read(inner, inner + 1)[0], source.read(inner + 1, inner + 3)
    return (kind in (SIMPLE_BLOCK, BLOCK) and track == 0x80 | cue[CUE_TRACK]
            and time + int.from_bytes(offset, "big", signed=True) == cue[CUE_TIME])


def index_state(path, sample):
    source = Source(path, 4096)
    _, _, head_end = source.element(0)
    _, origin, _ = source.element(head_end)
    places = indexed_positions(source, origin, origin)
    if CUES not in places:
        return 0, 0
    _, start, stop = source.element(places[CUES])
    cues = list(cue_fields(source.read(start, stop)))
    chosen = cues[::max(len(cues) // sample, 1)] + cues[-1:]
    wrong = 0
    for cue in chosen:
        try:
            wrong += not points_right(source, origin, cue)
        except (ValueError, IndexError):
            wrong += 1
    return len(cues), wrong


def insert(path, video_index, sei, sei_of_unit, destination, written=lambda _position: None):
    source, inserter = Source(path), Inserter(sei, sei_of_unit)
    _, _, head_end = source.element(0)
    kind, origin, end = source.element(head_end)
    if kind != SEGMENT or end != source.size:
        raise ValueError("not a film of one segment that ends with the file")
    places = indexed_positions(source, origin, origin)
    cues = b""
    if CUES in places:
        _, start, stop = source.element(places[CUES])
        cues = source.read(start, stop)
    wanted, clusters, blocks, index = wanted_blocks(cues), {}, {}, {}
    with open(destination, "wb", buffering=BURST) as output:
        output.write(source.read(0, head_end))
        output.write(header(SEGMENT, 0, 8) + bytes(INDEX_ROOM))
        at, position, previous_size = origin, INDEX_ROOM, 0
        while at < end:
            kind, start, stop = source.element(at)
            if kind == CLUSTER:
                old = at - origin
                pieces, size, moved = ClusterWriter(
                    memoryview(source.read(start, stop)), inserter, wanted.get(old, ()), position, previous_size).run()
                if old in wanted:
                    clusters[old], blocks[old] = position, moved
                head = header(CLUSTER, size, 4)
                output.write(head)
                output.writelines(pieces)
                previous_size = len(head) + size
                position += previous_size
                written(position)
            elif kind == CUES:
                if at != places.get(CUES):
                    raise ValueError("a jump index that the film does not list")
            elif kind not in (SEEK_HEAD, VOID, CRC):
                data = source.read(at, stop)
                if kind == TRACKS:
                    inserter.use_track(data[start - at:], video_index)
                index.setdefault(kind, position)
                output.write(data)
                position += len(data)
            at = stop
        if cues:
            data = rewritten_cues(cues, clusters, blocks)
            index[CUES] = position
            head = header(CUES, len(data))
            output.write(head + data)
            position += len(head) + len(data)
        if output.tell() != head_end + len(header(SEGMENT, 0, 8)) + position:
            raise ValueError("positions do not add up")
        output.seek(head_end)
        output.write(header(SEGMENT, position, 8) + jump_table(index))
        output.flush()
        os.fsync(output.fileno())
    if inserter.unit != len(sei_of_unit):
        raise ValueError(f"{inserter.unit} frames in the film, {len(sei_of_unit)} in the plan")
    return {"units": inserter.unit, "clusters": len(clusters), "bytes": os.path.getsize(destination)}
