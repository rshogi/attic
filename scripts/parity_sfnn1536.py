#!/usr/bin/env python3
"""Generate the non-trained SFNN-1536 parity fixture in a new nn.bin."""

import argparse
from pathlib import Path
from random import Random
from struct import pack

ARCH = (
    b"ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->1536x2],"
    b"Network=SFNN_HALFKAHM2_1536_15_32_K3K3{LayerStack=9}"
)


def generate(directory: Path) -> None:
    rng = Random(1000)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "nn.bin").open("xb") as output:
        output.write(pack("<III", 0x7AF32F16, 0x3C203B32, len(ARCH)) + ARCH)
        output.write(pack("<I", 0x5F134AB8))
        # All transformer values fit in a single signed LEB128 byte.
        for count, modulus, offset in [(1536, 28, 34), (1536 * 73305, 31, -15)]:
            table = bytes((i % modulus + offset) & 127 for i in range(256))
            output.write(b"COMPRESSED_LEB128" + pack("<I", count))
            block = 1 << 20
            for start in range(0, count, block):
                output.write(rng.randbytes(min(block, count - start)).translate(table))
        dense = bytes((i % 63 - 31) & 255 for i in range(256))
        for _ in range(9):
            output.write(pack("<I", 0x6333718A))
            for units, width in [(16, 1536), (32, 32), (1, 32)]:
                output.write(pack("<i", 1800) * units)
                output.write(rng.randbytes(units * width).translate(dense))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    generate(parser.parse_args().directory)
