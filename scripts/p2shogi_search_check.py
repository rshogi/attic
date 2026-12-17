#!/usr/bin/env python3
"""Compare fixed-depth searches of Attic's p2shogi build with the reference engine.

    scripts/p2shogi_search_check.py --attic target/release/attic --ref p2shogi_v9 \
        --eval-dir DIR --positions FILE [--depth 8] [--limit N]

Each line of FILE is a USI position (`startpos ...` or `sfen ...`). Both engines
get `usinewgame`, the position and `go depth D` with one thread, no book and a
fresh 256 MB hash, and the final `info depth D` line and `bestmove` are
compared: node count, score, PV and best move.
"""

import argparse
import re
import subprocess
import sys


class Usi:
    def __init__(self, binary, eval_dir):
        self.p = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        self.send("usi")
        self.until("usiok")
        for n, v in [("EvalDir", eval_dir), ("BookFile", "no_book"), ("Threads", "1"),
                     ("USI_Hash", "256")]:
            self.send(f"setoption name {n} value {v}")
        self.send("isready")
        self.until("readyok")

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def until(self, prefix):
        out = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            line = line.rstrip("\n")
            out.append(line)
            if line.startswith(prefix):
                return out

    def search(self, position, depth):
        self.send("usinewgame")
        self.send("isready")
        self.until("readyok")
        self.send("position " + position)
        self.send(f"go depth {depth}")
        lines = self.until("bestmove")
        last = [l for l in lines if l.startswith("info depth") and " pv " in l]
        info = last[-1] if last else ""
        m = re.search(r"nodes (\d+)", info)
        sc = re.search(r"score (cp|mate) (-?\d+)", info)
        pv = info.split(" pv ", 1)[1] if " pv " in info else ""
        return {
            "nodes": int(m.group(1)) if m else -1,
            "score": " ".join(sc.groups()) if sc else "",
            "pv": pv,
            "best": lines[-1].split()[1],
        }

    def close(self):
        self.send("quit")
        self.p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attic", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--positions", required=True)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--limit", type=int, default=10**9)
    a = ap.parse_args()
    positions = [l.strip() for l in open(a.positions) if l.strip()][: a.limit]
    attic = Usi(a.attic, a.eval_dir)
    ref = Usi(a.ref, a.eval_dir)
    same_nodes = same_best = same_score = same_pv = 0
    for i, p in enumerate(positions):
        x = attic.search(p, a.depth)
        y = ref.search(p, a.depth)
        same_nodes += x["nodes"] == y["nodes"]
        same_best += x["best"] == y["best"]
        same_score += x["score"] == y["score"]
        same_pv += x["pv"] == y["pv"]
        flag = "same" if x == y else "DIFF"
        print(f"{i:3d} {flag} nodes {x['nodes']:>8} / {y['nodes']:>8}  score {x['score']:>9} / "
              f"{y['score']:>9}  best {x['best']} / {y['best']}  {p[:60]}")
        sys.stdout.flush()
    attic.close()
    ref.close()
    n = len(positions)
    print(f"positions {n}: nodes equal {same_nodes}, bestmove equal {same_best}, "
          f"score equal {same_score}, pv equal {same_pv}")


if __name__ == "__main__":
    main()
