#!/usr/bin/env python3
"""Convert the plaintext split bundle (manifest format ``nagisa-v5-yaneuraou-raw-1``) into NNUE-format files.

    convert_threat32.py INPUT_DIR OUTPUT_DIR

``INPUT_DIR`` holds the YaneuraOu split files and their ``manifest.json``. ``OUTPUT_DIR``
must not exist yet; it is created with five files, staged in a sibling directory and
published by one atomic rename:

    nn.bin                372,333,796 bytes, no trailer
    progress.bin          king-piece-float32.bin, byte for byte
    aux-bases.bin         copied byte for byte
    aux-relations.bin     copied byte for byte
    piece-attack-map.bin  copied byte for byte

Layout of ``nn.bin`` (little-endian, no padding):

    u32  version        0x7af32f16
    u32  file hash      FT_HASH ^ NET_HASH
    u32  arch length    then the ASCII architecture string
    u32  FT_HASH        0x5f134ab8
    i16  bias[1024]
    i16  primary[73305][1024]
    i8   aux[216720][1024]
    8 x  u32 NET_HASH 0x3556474e, then one stack, output-major:
         i32 b0[32], i8 w0[32][1024], i32 b1[32], i8 w1[32][64], i32 b2, i8 w2[128]

The reference's dense layers store weights in groups of four inputs
(``w[(i // 4) * 128 + o * 4 + i % 4]`` for output ``o``, input ``i``); this script rewrites
them as canonical rows, ``w[o][i]``. ``w2`` and every bias are copied unchanged.
``original-primary-maps.bin`` is checked against the manifest but is not part of the output.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

VERSION = 0x7AF32F16
FT_HASH = 0x5F134AB8
NET_HASH = 0x3556474E
FILE_HASH = FT_HASH ^ NET_HASH
MANIFEST_FORMAT = "nagisa-v5-yaneuraou-raw-1"
MAX_MANIFEST = 16 << 20

WIDTH = 1024
NETWORKS = 8
NETWORK_BYTES = 35204
SQ_NB = 81
PIECE_DIMS = 1548
H1, H2 = 32, 64
# Offsets inside one source network (bytes).
B0, W0, B1, W1, B2, W2 = 0, 128, 128 + 32768, 128 + 32768 + 128, 35072, 35076


@dataclass(frozen=True)
class Dims:
    """Transformer row counts; the defaults are the real network (tests shrink them)."""

    primary_rows: int = 73305
    aux_rows: int = 216720

    @property
    def arch(self) -> bytes:
        return (
            f"ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[{self.primary_rows}->{WIDTH}x2],"
            f"Threat={self.aux_rows},Network=SFNN_HALFKA_HM2_THREAT_1024_32_32_PROGRESS8{{LayerStack=8}}"
        ).encode("ascii")

    def sizes(self) -> dict:
        """Name -> exact byte size of every source file the manifest lists."""
        return {
            "ft-halfka-hm2-int16.bin": self.primary_rows * WIDTH * 2,
            "networks-by-bucket.bin": NETWORKS * NETWORK_BYTES,
            "king-piece-float32.bin": SQ_NB * PIECE_DIMS * 4,
            "ft-bias-int16.bin": WIDTH * 2,
            "aux-ft-int8.bin": self.aux_rows * WIDTH,
            "aux-bases.bin": 32 * 32 * 2 * 4,
            "aux-relations.bin": 14 * SQ_NB * SQ_NB * 4,
            "piece-attack-map.bin": 32 * 4,
            "original-primary-maps.bin": 592,
        }


# Sidecar files beside nn.bin: output name -> source name.
SIDECARS = {
    "progress.bin": "king-piece-float32.bin",
    "aux-bases.bin": "aux-bases.bin",
    "aux-relations.bin": "aux-relations.bin",
    "piece-attack-map.bin": "piece-attack-map.bin",
}


class ConvertError(Exception):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ConvertError("manifest.json has duplicate keys")
    return dict(pairs)


class Bundle(dict):
    """Validated source files: name -> path, plus ``digests`` (name -> manifest SHA-256)."""

    digests: dict
    sizes: dict


def check_bundle(src: Path, dims: Dims) -> Bundle:
    """Validate the source directory against its manifest; returns name -> path.

    This is an early check only. Conversion hashes the bytes it actually consumes and
    compares them with ``digests`` again, so a file swapped after this point cannot be
    published."""
    sizes = dims.sizes()
    manifest = src / "manifest.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ConvertError("manifest.json missing or not a regular file")
    if manifest.stat().st_size > MAX_MANIFEST:
        raise ConvertError("manifest.json too large")
    try:
        meta = json.loads(manifest.read_bytes().decode("utf-8"), object_pairs_hook=_no_duplicates)
    except (UnicodeDecodeError, ValueError) as e:
        raise ConvertError(f"manifest.json is not valid JSON: {e}") from None
    if not isinstance(meta, dict) or meta.get("format") != MANIFEST_FORMAT:
        raise ConvertError("manifest format mismatch")
    files = meta.get("files")
    if not isinstance(files, dict) or set(files) != set(sizes):
        raise ConvertError("manifest file list does not match the expected components")
    paths = Bundle()
    paths.digests, paths.sizes = {}, sizes
    for name, size in sizes.items():
        entry = files[name]
        digest = entry.get("sha256") if isinstance(entry, dict) else None
        if not isinstance(entry, dict) or type(entry.get("size")) is not int or entry["size"] != size:
            raise ConvertError(f"manifest size for {name} is not {size}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ConvertError(f"manifest sha256 for {name} is malformed")
        path = src / name
        if path.is_symlink() or not path.is_file():
            raise ConvertError(f"{name} missing or not a regular file")
        if path.stat().st_size != size:
            raise ConvertError(f"{name} has the wrong size")
        if _sha256_file(path) != digest:
            raise ConvertError(f"sha256 mismatch for {name}")
        paths[name] = path
        paths.digests[name] = digest
    return paths


def _output_major(weights: bytes, inputs: int) -> bytes:
    """Reference 4-input groups (128 bytes each) -> rows ``[32][inputs]``."""
    groups = inputs // 4
    out = bytearray(H1 * inputs)
    for o in range(H1):
        row = o * inputs
        for k in range(4):
            out[row + k : row + inputs : 4] = weights[o * 4 + k :: 128][:groups]
    return bytes(out)


def canonical_stack(net: bytes) -> bytes:
    """One source network (35,204 bytes) -> canonical stack bytes (same length)."""
    if len(net) != NETWORK_BYTES:
        raise ConvertError("bad network size")
    out = (
        net[B0:W0]
        + _output_major(net[W0:B1], WIDTH)
        + net[B1:W1]
        + _output_major(net[W1:B2], H2)
        + net[B2:W2]
        + net[W2:]
    )
    assert len(out) == NETWORK_BYTES
    return out


def check_attack_class(data: bytes) -> None:
    classes = struct.unpack("<32i", data)
    for code in range(1, 31):
        if code & 15 not in (8, 15) and not 0 <= classes[code] < 14:
            raise ConvertError("piece-attack-map.bin has an out-of-range attack class")


def header(dims: Dims) -> bytes:
    arch = dims.arch
    return struct.pack("<III", VERSION, FILE_HASH, len(arch)) + arch + struct.pack("<I", FT_HASH)


def read_checked(src: Bundle, name: str, block: int = 1 << 22):
    """Yield the bytes of source file ``name``; after the last one, raise unless the SHA-256
    of exactly the bytes yielded (and their count) is what the manifest lists."""
    digest, total = hashlib.sha256(), 0
    with src[name].open("rb") as f:
        while data := f.read(block):
            digest.update(data)
            total += len(data)
            yield data
    if total != src.sizes[name] or digest.hexdigest() != src.digests[name]:
        raise ConvertError(f"sha256 mismatch for {name} (changed during conversion)")


def pieces(src: Bundle, dims: Dims):
    """Yield ``nn.bin`` as byte chunks, in order, hashing every source byte consumed."""
    yield header(dims)
    for name in ("ft-bias-int16.bin", "ft-halfka-hm2-int16.bin", "aux-ft-int8.bin"):
        yield from read_checked(src, name)
    networks = b"".join(read_checked(src, "networks-by-bucket.bin"))
    for b in range(NETWORKS):
        yield struct.pack("<I", NET_HASH)
        yield canonical_stack(networks[b * NETWORK_BYTES : (b + 1) * NETWORK_BYTES])


def expected_size(dims: Dims) -> int:
    s = dims.sizes()
    return (
        len(header(dims))
        + s["ft-bias-int16.bin"] + s["ft-halfka-hm2-int16.bin"] + s["aux-ft-int8.bin"]
        + NETWORKS * (4 + NETWORK_BYTES)
    )


def verify_output(path: Path, src: dict, dims: Dims) -> None:
    """Re-read ``path`` and compare it with a fresh conversion of ``src``, chunk by chunk."""
    if path.stat().st_size != expected_size(dims):
        raise ConvertError("nn.bin has the wrong size")
    with path.open("rb") as f:
        for chunk in pieces(src, dims):
            if f.read(len(chunk)) != chunk:
                raise ConvertError("nn.bin differs from the expected conversion")
        if f.read(1):
            raise ConvertError("nn.bin has trailing data")


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def copy_sidecar(src: Bundle, source: str, target: Path) -> bytes:
    """Copy source file ``source`` to ``target``, checking the manifest SHA-256 of the
    bytes read and then of the bytes written. Returns the content."""
    content = bytearray()
    with target.open("xb") as w:
        for data in read_checked(src, source):
            w.write(data)
            content += data
        w.flush()
        os.fsync(w.fileno())
    if target.stat().st_size != len(content) or _sha256_file(target) != src.digests[source]:
        raise ConvertError(f"copy of {source} differs")
    return bytes(content)


def convert(src_dir: Path, out_dir: Path, *, dims: Dims = Dims()) -> Path:
    """Write the five files into the new directory ``out_dir`` and return it."""
    paths = check_bundle(src_dir, dims)
    out_dir = Path(os.path.abspath(out_dir))
    if os.path.lexists(out_dir):
        raise ConvertError(f"{out_dir} already exists")
    if not out_dir.parent.is_dir():
        raise ConvertError(f"{out_dir.parent} is not a directory")
    stage = out_dir.parent / f".{out_dir.name}.tmp-{os.getpid()}"
    stage.mkdir(mode=0o755)  # fails if a stale directory of that name exists
    try:
        nn = stage / "nn.bin"
        with nn.open("xb") as f:
            for chunk in pieces(paths, dims):
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        verify_output(nn, paths, dims)
        for target, source in SIDECARS.items():
            content = copy_sidecar(paths, source, stage / target)
            if source == "piece-attack-map.bin":
                check_attack_class(content)
        if sorted(p.name for p in stage.iterdir()) != sorted(["nn.bin", *SIDECARS]):
            raise ConvertError("staging directory has unexpected contents")
        _fsync_dir(stage)
        if os.path.lexists(out_dir):  # lost a race; do not replace someone else's output
            raise ConvertError(f"{out_dir} already exists")
        os.rename(stage, out_dir)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    _fsync_dir(out_dir.parent)
    return out_dir


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("src", type=Path, help="directory with the split plaintext bundle and manifest.json")
    p.add_argument("out", type=Path, help="new output directory (must not exist)")
    args = p.parse_args(argv)
    try:
        final = convert(args.src, args.out)
    except (ConvertError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {final}: " + ", ".join(sorted(p.name for p in final.iterdir())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
