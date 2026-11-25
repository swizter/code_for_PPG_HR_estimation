"""Check the delivery manifest from any installation directory."""
from pathlib import Path
import hashlib

ROOT=Path(__file__).resolve().parents[1]


def verify():
    count=0
    for line in (ROOT/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        expected,relative=line.split("  ",1)
        path=(ROOT/relative).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(f"Path outside this study: {relative}")
        with path.open("rb") as stream:
            actual=hashlib.file_digest(stream,"sha256").hexdigest()
        if actual!=expected:
            raise ValueError(f"SHA-256 mismatch: {relative}")
        count+=1
    print(f"Verified {count} study files")


if __name__=="__main__":
    verify()
