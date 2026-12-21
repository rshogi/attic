#!/usr/bin/env python3
"""Convert the plaintext split bundle (manifest format ``nagisa-v5-yaneuraou-raw-1``) into NNUE format.

    convert_threat32.py INPUT_DIR OUTPUT_FILE
    convert_threat32.py --split INPUT_DIR OUTPUT_DIR

``INPUT_DIR`` holds the YaneuraOu split files and their ``manifest.json``.

Default (single file): ``OUTPUT_FILE`` must not exist yet; it is staged in a sibling file
and published with a hard link that cannot overwrite an existing file. It is ``nn.bin`` with the four lookup tables appended,
373,211,125 bytes (little-endian, no padding):

    u32  version        0x7af32f16
    u32  file hash      FT_HASH ^ NET_HASH
    u32  arch length    then the ASCII architecture string, ending in ``;Tables=1``
    u32  FT_HASH        0x5f134ab8
    i16  bias[1024]
    i16  primary[73305][1024]
    i8   aux[216720][1024]
    8 x  u32 NET_HASH 0x3556474e, then one stack, output-major:
         i32 b0[32], i8 w0[32][1024], i32 b1[32], i8 w1[32][64], i32 b2, i8 w2[128]
    progress.bin          (= king-piece-float32.bin, byte for byte)
    aux-bases.bin         byte for byte
    aux-relations.bin     byte for byte
    piece-attack-map.bin  byte for byte
    32 bytes              raw SHA-256 of the four tables above, concatenated

``--split``: ``OUTPUT_DIR`` must not exist yet; it is created with five files, staged in a
sibling directory and published by one atomic rename. ``nn.bin`` is the same as above
without the ``;Tables=1`` marker, the tables and the digest (372,333,796 bytes); the
four tables are separate files:

    nn.bin, progress.bin, aux-bases.bin, aux-relations.bin, piece-attack-map.bin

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
        """The architecture string of the split ``nn.bin``."""
        return (
            f"ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[{self.primary_rows}->{WIDTH}x2],"
            f"Threat={self.aux_rows},Network=SFNN_HALFKA_HM2_THREAT_1024_32_32_PROGRESS8{{LayerStack=8}}"
        ).encode("ascii")

    @property
    def single_arch(self) -> bytes:
        """The architecture string of the single file: ``arch`` plus the tables marker."""
        return self.arch + TABLES_MARKER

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


TABLES_MARKER = b";Tables=1"
DIGEST_BYTES = 32

# The four lookup tables, in the order they follow the last stack in the single file.
TABLES = ("king-piece-float32.bin", "aux-bases.bin", "aux-relations.bin", "piece-attack-map.bin")

# Sidecar files beside nn.bin (--split): output name -> source name.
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


def header(dims: Dims, single: bool = True) -> bytes:
    arch = dims.single_arch if single else dims.arch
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


def table_pieces(src: Bundle):
    """Yield the four tables as byte chunks, then their 32-byte raw SHA-256 digest."""
    digest = hashlib.sha256()
    for name in TABLES:
        content = bytearray()
        for data in read_checked(src, name):
            digest.update(data)
            content += data
            yield data
        if name == "piece-attack-map.bin":
            check_attack_class(bytes(content))
    yield digest.digest()


def pieces(src: Bundle, dims: Dims, single: bool = True):
    """Yield the NNUE file as byte chunks, in order, hashing every source byte consumed."""
    yield header(dims, single)
    for name in ("ft-bias-int16.bin", "ft-halfka-hm2-int16.bin", "aux-ft-int8.bin"):
        yield from read_checked(src, name)
    networks = b"".join(read_checked(src, "networks-by-bucket.bin"))
    for b in range(NETWORKS):
        yield struct.pack("<I", NET_HASH)
        yield canonical_stack(networks[b * NETWORK_BYTES : (b + 1) * NETWORK_BYTES])
    if single:
        yield from table_pieces(src)


def expected_size(dims: Dims, single: bool = True) -> int:
    s = dims.sizes()
    size = (
        len(header(dims, single))
        + s["ft-bias-int16.bin"] + s["ft-halfka-hm2-int16.bin"] + s["aux-ft-int8.bin"]
        + NETWORKS * (4 + NETWORK_BYTES)
    )
    if single:
        size += sum(s[name] for name in TABLES) + DIGEST_BYTES
    return size


def verify_output(path: Path, src: dict, dims: Dims, single: bool = True) -> None:
    """Re-read ``path`` and compare it with a fresh conversion of ``src``, chunk by chunk."""
    if path.stat().st_size != expected_size(dims, single):
        raise ConvertError("nn.bin has the wrong size")
    with path.open("rb") as f:
        for chunk in pieces(src, dims, single):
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


def _check_destination(out: Path) -> Path:
    out = Path(os.path.abspath(out))
    if os.path.lexists(out):
        raise ConvertError(f"{out} already exists")
    if not out.parent.is_dir():
        raise ConvertError(f"{out.parent} is not a directory")
    return out


def _write_nn(f, paths: Bundle, dims: Dims, single: bool) -> None:
    for chunk in pieces(paths, dims, single):
        f.write(chunk)
    f.flush()
    os.fsync(f.fileno())


def convert(src_dir: Path, out: Path, *, dims: Dims = Dims(), split: bool = False) -> Path:
    """Convert the bundle in ``src_dir``; return the new path.

    By default ``out`` is the new single file; with ``split`` it is a new directory that
    receives ``nn.bin`` and the four table files."""
    paths = check_bundle(src_dir, dims)
    out = _check_destination(out)
    stage = out.parent / f".{out.name}.tmp-{os.getpid()}"
    created = False  # only ever remove a stage path this call itself created
    try:
        if split:
            stage.mkdir(mode=0o755)  # fails (without removing anything) if the name is taken
            created = True
            with (stage / "nn.bin").open("xb") as f:
                _write_nn(f, paths, dims, False)
            verify_output(stage / "nn.bin", paths, dims, False)
            for target, source in SIDECARS.items():
                content = copy_sidecar(paths, source, stage / target)
                if source == "piece-attack-map.bin":
                    check_attack_class(content)
            if sorted(p.name for p in stage.iterdir()) != sorted(["nn.bin", *SIDECARS]):
                raise ConvertError("staging directory has unexpected contents")
            _fsync_dir(stage)
            if os.path.lexists(out):  # lost a race; do not replace someone else's output
                raise ConvertError(f"{out} already exists")
            os.rename(stage, out)
        else:
            # "xb" raises FileExistsError if the stage name is taken; then ``created`` stays
            # False and that pre-existing file is left alone.
            with stage.open("xb") as f:
                created = True
                _write_nn(f, paths, dims, True)
            verify_output(stage, paths, dims, True)
            try:
                os.link(stage, out)  # fails if ``out`` exists: never clobbers a competing file
            except FileExistsError:
                raise ConvertError(f"{out} already exists") from None
            stage.unlink()
            created = False
    except BaseException:
        if created:
            if split:
                shutil.rmtree(stage, ignore_errors=True)
            else:
                stage.unlink(missing_ok=True)
        raise
    _fsync_dir(out.parent)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("src", type=Path, help="directory with the split plaintext bundle and manifest.json")
    p.add_argument("out", type=Path, help="new output file (with --split: new output directory); must not exist")
    p.add_argument("--split", action="store_true", help="write nn.bin plus four table files into a directory")
    args = p.parse_args(argv)
    try:
        final = convert(args.src, args.out, split=args.split)
    except (ConvertError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.split:
        print(f"wrote {final}: " + ", ".join(sorted(p.name for p in final.iterdir())))
    else:
        print(f"wrote {final}: {final.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
