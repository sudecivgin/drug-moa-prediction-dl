import io
import random
import zipfile

from cellmoa.remotezip import RangeFile


PAYLOADS = {i: random.Random(i).randbytes(50_000) for i in range(20)}  # incompressible, like images


def _archive() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for i, payload in PAYLOADS.items():
            z.writestr(f"plate/file_{i}.tif", payload)
    return buf.getvalue()


def test_reads_members_through_ranges():
    data = _archive()
    calls = []

    def fetch(start, end):
        calls.append((start, end))
        return data[start:end + 1]

    f = RangeFile(fetch, len(data), readahead=64 << 10)
    with zipfile.ZipFile(f) as z:
        assert z.read("plate/file_7.tif") == PAYLOADS[7]
        assert z.read("plate/file_19.tif") == PAYLOADS[19]
    # far fewer requests than bytes read, and never a full download
    assert f.requests == len(calls) < 10
    assert sum(e - s + 1 for s, e in calls) < len(data) / 2


def test_seek_and_read_past_end():
    f = RangeFile(lambda s, e: bytes(range(256))[s:e + 1], 256, readahead=16)
    f.seek(-4, io.SEEK_END)
    assert f.read() == bytes([252, 253, 254, 255])
    assert f.read(10) == b""
