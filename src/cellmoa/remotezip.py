"""Read single files out of a remote ZIP archive with HTTP range requests.

BBBC021 ships one ~830 MB archive per plate (about 45 GB in total), but a study often
needs only some fields: the labelled treatments, a few sites per well, some controls.
``zipfile`` only needs a seekable file, so we give it one that fetches the bytes it asks
for, with read-ahead so a 1 MB TIFF costs one or two requests instead of hundreds.
"""
from __future__ import annotations

import io
import urllib.request
from typing import Callable

Fetch = Callable[[int, int], bytes]  # (start, end_inclusive) -> bytes


def http_fetcher(url: str, timeout: float = 60.0) -> tuple[Fetch, int]:
    """A range fetcher for ``url`` and the total size of the resource."""
    head = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(head, timeout=timeout) as r:
        size = int(r.headers["Content-Length"])

    def fetch(start: int, end: int) -> bytes:
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if r.status != 206:
                raise IOError(f"server ignored the range request for {url} (HTTP {r.status})")
            return r.read()

    return fetch, size


class RangeFile(io.RawIOBase):
    """A read-only, seekable file whose bytes come from ``fetch`` on demand."""

    def __init__(self, fetch: Fetch, size: int, readahead: int = 2 << 20):
        self._fetch, self._size, self._readahead = fetch, size, readahead
        self._pos = 0
        self._buf_start, self._buf = 0, b""
        self.requests = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def read(self, n: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if n is None or n < 0:
            n = self._size - self._pos
        end = min(self._pos + n, self._size)
        buf_end = self._buf_start + len(self._buf)
        if not (self._buf_start <= self._pos and end <= buf_end):
            fetch_end = min(max(end, self._pos + self._readahead), self._size)
            self._buf = self._fetch(self._pos, fetch_end - 1)
            self._buf_start = self._pos
            self.requests += 1
        lo = self._pos - self._buf_start
        out = self._buf[lo: lo + (end - self._pos)]
        self._pos += len(out)
        return out

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)
