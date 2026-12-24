"""Check archived CAE split fingerprints across Windows and Linux checkouts."""

from hashlib import sha256
from pathlib import Path


def require_split(path: Path, expected: str) -> str:
    """Match the archived digest and return the digest of the current file bytes."""
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    if b"\r" in lf or raw not in (lf, crlf):
        raise ValueError(f"Mixed or invalid line endings in {path}")
    actual = sha256(raw).hexdigest()
    alternate = crlf if raw == lf else lf
    if expected != actual and expected != sha256(alternate).hexdigest():
        raise ValueError(f"Split differs from the frozen CAE run: {path}")
    return actual
