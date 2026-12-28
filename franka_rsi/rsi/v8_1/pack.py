"""Build an offline verification bundle. No training or simulator calls."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
from .study import LOG, LIB, inventory, sha


def package(root):
    listing = root / "SHA256SUMS"
    bundle = root / "portable.zip"
    if bundle.exists() or listing.exists():
        raise FileExistsError("already packaged")
    hashes = inventory(root)
    with listing.open("x") as out:
        for name, checksum in hashes.items():
            out.write(f"{checksum}  {name}\n")
    with ZipFile(bundle, "x", allowZip64=True) as archive:
        for name in (*hashes, "SHA256SUMS"):
            f = root / name
            archive.write(
                f,
                compress_type=ZIP_STORED
                if f.suffix in (".png", ".mp4", ".npz")
                else ZIP_DEFLATED,
            )
        for path in (LIB / root.name, Path("franka_rsi/rsi/v8_1")):
            for name in inventory(path):
                archive.write(path / name, compress_type=ZIP_DEFLATED)
        for f in (
            LOG / "SEALED.lock",
            LIB / "SEALED.lock",
            *Path("tests").glob("test_v8_1_*.py"),
            *Path("docs").glob("RSI_V8_1_*.md"),
        ):
            archive.write(f, compress_type=ZIP_DEFLATED)
    with ZipFile(bundle) as archive:
        if archive.testzip():
            raise ValueError("CRC")
    (root / "portable.sha256").write_text(f"{sha(bundle)}  portable.zip\n")
