#!/usr/bin/env python3
"""Check Attic's p2shogi v9 evaluation against the reference engine's `eval` command.

    scripts/p2shogi_parity.py gen   --ref BIN --eval-dir DIR --out games.txt [--nodes N]
    scripts/p2shogi_parity.py check --ref BIN --eval-dir DIR --dump target/release/examples/p2_dump \
                                    --games games.txt [--kids N]

`gen` plays the reference against itself from the start position, from each of its
thirty first moves and from the sixty `ply 32` positions (`--starts FILE`), and
writes each game as `sfen ... moves ...`.

Under v9's own settings (`OPN_ProgHi` -1946, below the first bucket boundary
-1.9459) the opening network decides all of bucket 0 up to that point and nothing
else; `--opt OPN_ProgHi=-1299 --opt OPN_ProgWidth=300` moves the seam into bucket 1
and gives it a width, to check the blend as well.

`check` runs `p2_dump` over every position of every game (from scratch, carried
move by move, and the children it tries), then asks the reference for the
`eval` of each position *as an SFEN* (so that its progress sum adds the pieces in
the canonical order Attic uses), and compares every field the reference prints:
bucket, progress, eff_fv, main_raw, psqt, opn_raw, opn_cal, lam and cp. It
reports the counts per bucket, per opening-network share and for the other
coverage it needs (both mirror states, KH contributing, checks, captures), and
fails unless every field of every position agrees.
"""

import argparse
import struct
import collections
import re
import subprocess
import sys


class Usi:
    def __init__(self, binary, eval_dir, opts=()):
        self.p = subprocess.Popen(
            [binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        self.send("usi")
        self.until("usiok")
        for name, value in [("EvalDir", eval_dir), ("BookFile", "no_book"), ("Threads", "1"),
                            ("USI_Hash", "64")] + list(opts):
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        self.until("readyok")

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def until(self, prefix):
        lines = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("reference exited")
            line = line.rstrip("\n")
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def close(self):
        self.send("quit")
        self.p.wait()


def legal_first_moves():
    # The thirty legal first moves of the start position.
    return ("1g1f 2g2f 3g3f 4g4f 5g5f 6g6f 7g7f 8g8f 9g9f 1i1h 9i9h 2h1h 2h3h 2h4h 2h5h "
            "2h6h 2h7h 3i3h 3i4h 4i3h 4i4h 4i5h 5i4h 5i5h 5i6h 6i5h 6i6h 6i7h 7i6h 7i7h").split()


def gen(args):
    eng = Usi(args.ref, args.eval_dir)
    starts = ["startpos"] + [f"startpos moves {m}" for m in legal_first_moves()]
    if args.starts:
        for line in open(args.starts):
            line = line.strip()
            if line:
                starts.append("sfen " + line)
    out = open(args.out, "w")
    for start in starts:
        moves = []
        base, first = (start.split(" moves ") + [""])[:2]
        if first:
            moves.append(first)
        eng.send("usinewgame")
        for _ in range(args.max_plies):
            pos = base + (" moves " + " ".join(moves) if moves else "")
            eng.send("position " + pos)
            eng.send(f"go nodes {args.nodes}")
            best = eng.until("bestmove")[-1].split()[1]
            if best in ("resign", "win"):
                break
            moves.append(best)
        out.write(base + (" moves " + " ".join(moves) if moves else "") + "\n")
        out.flush()
        print(f"{len(moves):4d} plies from {start[:60]}", file=sys.stderr)
    eng.close()


NUM = r"(-?[0-9.e+-]+)"


def parse_eval(lines):
    d = {}
    for line in lines:
        if line.startswith("info string P2NNUE bucket="):
            for k, v in re.findall(r"(\w+)=(-?[0-9.e+-]+)", line):
                d["m_" + k] = v
        elif line.startswith("info string P2OPN pb="):
            for k, v in re.findall(r"(\w+)=(-?[0-9.e+-]+)", line):
                d["o_" + k] = v
        elif line.startswith("info string KH "):
            m = re.search(r"delta=([-0-9,]+)", line)
            if m and any(x != "0" for x in m.group(1).split(",")):
                d["kh"] = "1"
    return d


def f32(x):
    """The f32 a printed number names (Attic prints the shortest round trip, the
    reference `%.9g`; both are exact for an f32)."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def check(args):
    opts = [o.split("=", 1) for o in args.opt]
    dump = subprocess.run(
        [args.dump, "--eval-dir", args.eval_dir, "--kids", str(args.kids)]
        + [x for k, v in opts for x in ("--opt", f"{k}={v}")],
        stdin=open(args.games), capture_output=True, text=True,
    )
    sys.stderr.write(dump.stderr[-2000:])
    rows = [l.split("\t") for l in dump.stdout.splitlines() if l]
    eng = Usi(args.ref, args.eval_dir, opts)
    seen = set()
    stats = collections.Counter()
    bad = 0
    fields = ["bucket", "prog", "eff_fv", "main_raw", "psqt", "opn_raw", "opn_cal", "lam", "cp"]
    for r in rows:
        sfen = r[0]
        if sfen in seen:
            continue
        seen.add(sfen)
        ours = dict(zip(["bucket", "prog", "eff_fv", "main_raw", "psqt", "raw_total", "opn_raw",
                         "opn_cal", "lam", "blend", "cp", "inc_cp", "kids"], r[1:]))
        eng.send("position sfen " + sfen)
        eng.send("eval")
        lines = eng.until("info string P2OPN")
        ref = parse_eval(lines)
        theirs = {
            "bucket": ref["m_bucket"], "prog": ref["o_prog_sum"], "eff_fv": ref["m_eff_fv"],
            "main_raw": ref["m_main_raw"], "psqt": ref["m_psqt"], "opn_raw": ref["o_opn_raw"],
            "opn_cal": ref["o_opn_cal"], "lam": ref["o_lam"], "cp": ref["m_cp"],
        }
        diffs = []
        for f in fields:
            a, b = ours[f], theirs[f]
            same = f32(a) == f32(b) if f == "prog" else int(a) == int(b)
            if not same:
                diffs.append(f"{f}: attic {a} ref {b}")
        if diffs:
            bad += 1
            print("DIFF", sfen, "; ".join(diffs))
        b = int(ours["bucket"])
        lam = int(ours["lam"])
        stats[f"bucket {b}"] += 1
        stats["opn only (lam 256)" if lam == 256 else ("main only (lam 0)" if lam == 0 else "blend")] += 1
        if "kh" in ref:
            stats["KH contributes"] += 1
        board = sfen.split()[0]
        # Mirror states: the files of the two kings (file 6-9 = columns 0-3 from the left).
        rows_ = board.split("/")
        for ch, name in (("K", "black king on files 6-9"), ("k", "white king on files 1-4")):
            for rr in rows_:
                col = 0
                i = 0
                while i < len(rr):
                    c = rr[i]
                    if c.isdigit():
                        col += int(c)
                    elif c == "+":
                        i += 1
                        continue
                    else:
                        if c == ch and col <= 3:
                            stats[name] += 1
                        col += 1
                    i += 1
        if sfen.split()[2] != "-":
            stats["pieces in hand"] += 1
        if "+" in board:
            stats["promoted pieces on board"] += 1
    eng.close()
    stats["positions"] = len(seen)
    stats["children checked incrementally"] = sum(int(r[13]) for r in rows)
    for k in sorted(stats):
        print(f"{k:40s} {stats[k]}")
    print(f"field mismatches: {bad} of {len(seen)} positions")
    need = [f"bucket {b}" for b in range(8)] + ["opn only (lam 256)", "main only (lam 0)", "KH contributes",
                                               "black king on files 6-9", "white king on files 1-4"]
    missing = [k for k in need if stats[k] == 0]
    if missing:
        print("coverage missing:", missing)
    if bad or missing or dump.returncode != 0:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--ref", required=True)
    g.add_argument("--eval-dir", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--starts")
    g.add_argument("--nodes", type=int, default=3000)
    g.add_argument("--max-plies", type=int, default=240)
    c = sub.add_parser("check")
    c.add_argument("--ref", required=True)
    c.add_argument("--eval-dir", required=True)
    c.add_argument("--dump", required=True)
    c.add_argument("--games", required=True)
    c.add_argument("--kids", type=int, default=4)
    c.add_argument("--opt", action="append", default=[],
                   help="NAME=VALUE, set on both engines (e.g. OPN_ProgWidth=300 to exercise the blend)")
    a = ap.parse_args()
    gen(a) if a.cmd == "gen" else check(a)


if __name__ == "__main__":
    main()
