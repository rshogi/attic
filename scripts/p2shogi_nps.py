#!/usr/bin/env python3
"""Single-thread NPS of Attic's p2shogi build and the reference, `go movetime MS`.

    scripts/p2shogi_nps.py --attic BIN --ref BIN --eval-dir DIR --positions FILE \
        [--movetime 2000] [--cpu 2] [--rounds 2]

The two engines alternate position by position on the same CPU (`taskset`), one
thread, 256 MB hash, no book, and the last reported `nps` of each search is kept.
Prints each search and the geometric means.
"""

import argparse
import math
import re
import subprocess


def nps(binary, eval_dir, pos, movetime, cpu):
    cmd = ["taskset", "-c", str(cpu), binary]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    lines = ["usi", f"setoption name EvalDir value {eval_dir}", "setoption name BookFile value no_book",
             "setoption name Threads value 1", "setoption name USI_Hash value 256", "isready",
             "usinewgame", f"position {pos}", f"go movetime {movetime}"]
    p.stdin.write("\n".join(lines) + "\n")
    p.stdin.flush()
    last = None
    for line in p.stdout:
        m = re.search(r" nodes (\d+) nps (\d+)", line)
        if m:
            last = (int(m.group(1)), int(m.group(2)))
        if line.startswith("bestmove"):
            break
    p.stdin.write("quit\n")
    p.stdin.flush()
    p.wait()
    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attic", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--positions", required=True)
    ap.add_argument("--movetime", type=int, default=2000)
    ap.add_argument("--cpu", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=1)
    a = ap.parse_args()
    ps = [l.strip() for l in open(a.positions) if l.strip()]
    logs = {"attic": [], "ref": []}
    for r in range(a.rounds):
        for pos in ps:
            for name, b in (("attic", a.attic), ("ref", a.ref)) if r % 2 == 0 else (("ref", a.ref), ("attic", a.attic)):
                n, v = nps(b, a.eval_dir, pos, a.movetime, a.cpu)
                logs[name].append(v)
                print(f"{name:5s} nodes {n:>9} nps {v:>8}  {pos[:50]}", flush=True)
    g = {k: math.exp(sum(math.log(x) for x in v) / len(v)) for k, v in logs.items()}
    print(f"geomean nps: attic {g['attic']:.0f}, ref {g['ref']:.0f}, ratio {g['attic'] / g['ref']:.3f}")


if __name__ == "__main__":
    main()
