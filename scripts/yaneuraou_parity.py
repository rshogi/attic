#!/usr/bin/env python3
"""Compare static scores and fixed-node searches on the ordered parity corpus."""

import argparse
import subprocess
from contextlib import ExitStack, closing
from pathlib import Path

from sirius_search_check import Engine, normalise

CORPUS = Path(__file__).resolve().parents[1] / "tests/fixtures/yaneuraou-parity"


def search(engine: Engine, position: str) -> list[str]:
    engine.send("usinewgame")
    engine.sync()
    engine.send(f"position {position}")
    engine.send("go nodes 10000")
    lines = engine.read_until("bestmove")
    if any("invalid position" in line for line in lines):
        raise RuntimeError(f"unexpected invalid position: {position}")
    return normalise(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--attic", required=True)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--scale", type=int, required=True)
    ap.add_argument("--static", type=Path, help="also check static scores using the parity_eval example")
    ap.add_argument("--limit", type=int, help="only read the first N corpus rows")
    args = ap.parse_args()
    excluded = set((CORPUS / "search-excluded-ids.txt").read_text().split())
    lines = (CORPUS / "positions-ordered.tsv").read_text().splitlines()[:args.limit]
    rows = [line.split("\t", 1) for line in lines]
    directory = args.eval_dir.resolve()
    options = (("BookFile", "no_book"), ("FV_SCALE", str(args.scale)))
    with ExitStack() as stack:
        engines = [
            stack.enter_context(closing(Engine(path, str(directory), 16, options=options)))
            for path in (args.reference, args.attic)
        ]
        ref = engines[0]
        if args.static:
            output = subprocess.check_output(
                [args.static, directory / "nn.bin", str(args.scale)],
                input="\n".join(lines) + "\n", text=True,
            )
            for (idx, position), score in zip(rows, output.splitlines(), strict=True):
                ref.send(f"position {position}")
                ref.send("e")
                value = ref.read_until("eval = ")[-1].split()[-1]
                if score != f"{idx}\t{value}":
                    raise SystemExit(f"static score at {idx}: reference {value}, Attic {score}")
            print(f"Static scores matched on {len(rows)} positions", flush=True)
        count = 0
        for idx, position in rows:
            if idx in excluded:
                continue
            expected, got = (search(engine, position) for engine in engines)
            if expected != got:
                raise SystemExit(f"search at {idx}: reference {expected}, Attic {got}")
            count += 1
        if not count:
            raise SystemExit("No searchable positions")
        print(f"Search matched on {count} positions")


if __name__ == "__main__":
    main()
