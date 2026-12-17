"""Read single members out of a remote zip with HTTP range requests.

AIT-LDS v2 scenarios are 7-26 GB zips. We only need the labels and a few log
files, so we read the central directory and the members we want.
"""
from __future__ import annotations

import io
import urllib.request


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str, block: int = 1 << 20):
        self.url, self.pos, self.block = url, 0, block
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self._cache: dict[int, bytes] = {}

    def seekable(self) -> bool: return True
    def readable(self) -> bool: return True
    def tell(self) -> int: return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        import time
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    return r.read()
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError("unreachable")

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > 4 * self.block:   # big read: fetch directly
            data = self._fetch(self.pos, self.pos + n)
        else:
            out = bytearray()
            p, end = self.pos, self.pos + n
            while p < end:
                b = p // self.block
                if b not in self._cache:
                    if len(self._cache) > 64:
                        self._cache.clear()
                    self._cache[b] = self._fetch(b * self.block, min((b + 1) * self.block, self.size))
                chunk = self._cache[b]
                lo = p - b * self.block
                take = min(end - p, len(chunk) - lo)
                out += chunk[lo:lo + take]
                p += take
            data = bytes(out)
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)
