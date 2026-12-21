#!/usr/bin/env python3
"""Offline USI comparison of an Attic binary against recorded native (YaneuraOu) search output.

    scripts/attic_native_compare.py --reference-dir DIR --eval-dir DIR [--binary attic] [--out DIR]
        [--jobs 12] [--limit N | --labels 0-9,16391] [--stride K] [--nodes 10000] [--resume]

It runs Attic from the command line only (no app, no Frida, no native engine) and compares each
position with the `native` field of DIR/search-*-decoded.jsonl. Works from any directory.

Inputs (DIR = --reference-dir, default files inside it unless overridden):
  --jsonl  search-20233-decoded.jsonl  rows {index,label,sfen,native{bestmove,ponder,info_lines,elapsed_ms}}
  --tsv    DIR/../search-20233.tsv     `label<TAB>sfen ...` -- the positions that are sent to the engine

Validation (always over the whole reference, before anything runs; failure exits 2): TSV and JSONL
labels are unique and equal as sets, the JSONL `index` is sequential, JSONL `sfen` equals the TSV
sfen for every label, the native fields are present, and, when `positions-ordered.tsv` and
`search-excluded-ids.txt` sit next to the TSV, TSV == ordered corpus minus excluded (labels + sfen).

Engine protocol per position, one process per worker (`--jobs`, independent processes, Threads 1):
  setoption EvalDir / Threads 1 / USI_Hash 16 / BookFile no_book / MultiPV 1 / MaxMovesToDraw 512 /
  PvInterval (engine default 300; `--pv-interval 0` prints every iteration) once, then per position
  `usinewgame`, `isready`, `position <tsv sfen>`, `go nodes 10000`. Nothing is suppressed or filtered
  on our side; the info lines the engine prints are what is compared.

Normalisation (both sides): only `info depth` lines; `time`, `nps`, `hashfull` fields removed
(display timing is reported separately); a line with no `seldepth` gets `seldepth 0` (native prints
`seldepth 0` for resign/zero-depth, the core omits it); a missing ponder becomes `none` (the core
omits it, native prints `none`). Compared: the whole normalised info-line list, bestmove, ponder.

Output (--out, default target/attic-native-compare/<UTC stamp> in the repo):
  summary.json  validation.json  results.jsonl  mismatches.jsonl  mismatches.tsv  errors.tsv
  logs/engine-wNN.log (raw engine output for every position, labelled)  results-wNN.jsonl  progress.log
Exit status: 0 all matched and complete, 1 mismatches/errors/missing/extra, 2 invalid reference/usage.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from attic_native_report import report
from sirius_search_check import Engine  # reuse the offline parity scripts' USI driver

REPO = Path(__file__).resolve().parents[1]
TIMING_FIELDS = {"time", "nps", "hashfull"}


# ---------------------------------------------------------------- normalisation
def norm_info(line: str) -> str:
    out: list[str] = []
    toks = line.split()
    i = 0
    while i < len(toks):
        if toks[i] in TIMING_FIELDS:
            i += 2
        elif toks[i] == "pv":
            out += toks[i:]
            break
        else:
            out.append(toks[i])
            i += 1
    if "seldepth" not in out and len(out) > 3 and out[:2] == ["info", "depth"]:
        out[3:3] = ["seldepth", "0"]
    return " ".join(out)


def info_lines(lines: list[str]) -> list[str]:
    return [norm_info(l) for l in lines if l.startswith("info depth ")]


def norm_ponder(p: str | None) -> str:
    return p if p else "none"


def parse_bestmove(lines: list[str]) -> tuple[str | None, str]:
    for l in reversed(lines):
        if l.startswith("bestmove"):
            t = l.split()
            return (t[1] if len(t) > 1 else None), norm_ponder(t[3] if len(t) > 3 and t[2] == "ponder" else None)
    return None, "none"


def last_time_ms(lines: list[str]) -> int | None:
    t = None
    for l in lines:
        if l.startswith("info depth "):
            p = l.split()
            if "time" in p and p.index("time") + 1 < len(p):
                t = int(p[p.index("time") + 1])
    return t


# ---------------------------------------------------------------- reference + validation
def load_tsv(path: Path) -> list[tuple[int, str]]:
    rows = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line:
            continue
        label, _, rest = line.partition("\t")
        rows.append((int(label), rest))
    return rows


def validate(tsv_path: Path, jsonl_path: Path) -> tuple[list[tuple[int, str]], dict[int, dict], list[str]]:
    problems: list[str] = []
    try:
        tsv = load_tsv(tsv_path)
    except (OSError, ValueError) as e:
        return [], {}, [f"cannot read TSV {tsv_path}: {e}"]
    tsv_labels = [l for l, _ in tsv]
    if len(set(tsv_labels)) != len(tsv_labels):
        problems.append("TSV has duplicate labels")
    if tsv_labels != sorted(tsv_labels):
        problems.append("TSV labels are not ascending")
    for l, s in tsv:
        if not s.startswith("sfen "):
            problems.append(f"TSV label {l}: field does not start with `sfen `")
    ref: dict[int, dict] = {}
    try:
        fh = jsonl_path.open()
    except OSError as e:
        return tsv, {}, problems + [f"cannot read JSONL {jsonl_path}: {e}"]
    with fh:
        for n, line in enumerate(fh):
            row = json.loads(line)
            label = row.get("label")
            if label in ref:
                problems.append(f"JSONL duplicate label {label}")
            if row.get("index") != n:
                problems.append(f"JSONL label {label}: index {row.get('index')} != line {n}")
            nat = row.get("native") or {}
            if not isinstance(nat.get("bestmove"), str) or not isinstance(nat.get("ponder"), str):
                problems.append(f"JSONL label {label}: native bestmove/ponder missing")
            il = nat.get("info_lines")
            if not isinstance(il, list) or not all(isinstance(x, str) and x.startswith("info depth ") for x in il):
                problems.append(f"JSONL label {label}: native info_lines missing or malformed")
            ref[label] = row
    tsv_map = dict(tsv)
    for l in sorted(set(tsv_map) - set(ref)):
        problems.append(f"label {l} in TSV, missing from JSONL")
    for l in sorted(set(ref) - set(tsv_map)):
        problems.append(f"label {l} in JSONL, missing from TSV")
    for l in sorted(set(tsv_map) & set(ref)):
        if ref[l].get("sfen") != tsv_map[l].removeprefix("sfen "):
            problems.append(f"label {l}: JSONL sfen != TSV sfen")
    ordered, excluded = tsv_path.parent / "positions-ordered.tsv", tsv_path.parent / "search-excluded-ids.txt"
    if ordered.exists() and excluded.exists():
        skip = set(excluded.read_text().split())
        want = [(int(a), b) for a, b in (x.split("\t", 1) for x in ordered.read_text().splitlines() if x) if a not in skip]
        if want != tsv:
            problems.append("TSV != positions-ordered.tsv minus search-excluded-ids.txt")
    return tsv, ref, problems


def parse_labels(spec: str) -> set[int]:
    out: set[int] = set()
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


# ---------------------------------------------------------------- engine workers
class Worker(threading.Thread):
    def __init__(self, wid: int, ctx: argparse.Namespace, todo: queue.Queue, sink: "Sink") -> None:
        super().__init__(name=f"w{wid:02d}", daemon=True)
        self.wid, self.ctx, self.todo, self.sink = wid, ctx, todo, sink
        self.engine: Engine | None = None
        self.log = (ctx.out / "logs" / f"engine-w{wid:02d}.log").open("a")
        self.res = (ctx.out / f"results-w{wid:02d}.jsonl").open("a")

    def start_engine(self) -> None:
        c = self.ctx
        opts = [("BookFile", "no_book"), ("MultiPV", "1"), ("MaxMovesToDraw", "512"), ("PvInterval", str(c.pv_interval)), *c.option]
        self.engine = Engine(str(c.binary), str(c.eval_dir), c.hash, options=tuple(opts))
        self.log.write(f"# engine started; load notices: {self.engine.notices}\n")

    def stop_engine(self) -> None:
        if self.engine:
            self.engine.proc.kill()
            self.engine.proc.wait()
            self.engine = None

    def search(self, position: str) -> tuple[list[str], float]:
        assert self.engine
        timer = threading.Timer(self.ctx.timeout, self.engine.proc.kill)
        timer.start()
        try:
            self.engine.send("usinewgame")
            self.engine.sync()
            self.engine.send(f"position {position}")
            self.engine.send(f"go nodes {self.ctx.nodes}")
            t0 = time.perf_counter()
            lines = self.engine.read_until("bestmove")
            return lines, (time.perf_counter() - t0) * 1000
        finally:
            timer.cancel()

    def run(self) -> None:
        fails = 0
        while not self.ctx.stop.is_set():
            try:
                label, position = self.todo.get_nowait()
            except queue.Empty:
                break
            err, lines, wall = None, [], 0.0
            try:
                if self.engine is None:
                    self.start_engine()
                lines, wall = self.search(position)
                if any("invalid position" in l for l in lines):
                    err = "invalid position"
                fails = 0
            except Exception as e:  # engine died / timed out / failed to start
                err = f"{type(e).__name__}: {e}"[:300]
                self.stop_engine()
                fails += 1
            self.log.write(f"## label {label} wall_ms {wall:.1f} error {err}\n## {position}\n" + "\n".join(lines) + "\n")
            self.log.flush()
            ref = self.ctx.ref[label]["native"]
            self.sink.add(self.compare(label, position, ref, lines, wall, err), self.res)
            if fails >= 3:
                self.log.write("# worker giving up after 3 consecutive engine failures\n")
                break
        self.stop_engine()
        self.log.close()
        self.res.close()

    @staticmethod
    def compare(label: int, position: str, nat: dict, lines: list[str], wall: float, err: str | None) -> dict:
        best, ponder = parse_bestmove(lines)
        got = info_lines(lines)
        want = [norm_info(l) for l in nat["info_lines"]]
        diffs: list[str] = []
        if err is None:
            if best != nat["bestmove"]:
                diffs.append("bestmove")
            if ponder != norm_ponder(nat["ponder"]):
                diffs.append("ponder")
            if got != want:
                diffs.append("info_lines")
                if len(got) != len(want):
                    diffs.append("info_count")
                if got and want:
                    for key, tok in (("depth", "depth"), ("score", "score"), ("nodes", "nodes"), ("pv", "pv")):
                        if field(got[-1], tok) != field(want[-1], tok):
                            diffs.append(f"last_{key}")
        return {
            "label": label, "position": position, "error": err, "diffs": diffs,
            "native": {"bestmove": nat["bestmove"], "ponder": norm_ponder(nat["ponder"]), "info_lines": want, "elapsed_ms": nat.get("elapsed_ms")},
            "attic": {"bestmove": best, "ponder": ponder, "info_lines": got, "raw_lines": lines, "wall_ms": round(wall, 1), "last_info_time_ms": last_time_ms(lines)},
        }


def field(line: str, tok: str) -> str:
    t = line.split()
    if tok == "pv":
        return " ".join(t[t.index("pv"):]) if "pv" in t else ""
    if tok == "score":
        i = t.index("score") if "score" in t else -1
        return " ".join(t[i:i + 3]) if i >= 0 else ""
    return t[t.index(tok) + 1] if tok in t else ""


class Sink:
    def __init__(self, total: int, progress: Path) -> None:
        self.lock, self.rows, self.total = threading.Lock(), [], total
        self.progress, self.t0 = progress.open("a"), time.time()

    def add(self, row: dict, fh) -> None:
        with self.lock:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            self.rows.append(row)
            n = len(self.rows)
            if n % 250 == 0 or n == self.total:
                bad = sum(1 for r in self.rows if r["diffs"] or r["error"])
                msg = f"[{n}/{self.total}] mismatched_or_error={bad} elapsed={time.time() - self.t0:.0f}s"
                print(msg, file=sys.stderr, flush=True)
                self.progress.write(msg + "\n")
                self.progress.flush()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference-dir", type=Path, required=True)
    ap.add_argument("--jsonl", type=Path, help="default: REFERENCE_DIR/search-20233-decoded.jsonl")
    ap.add_argument("--tsv", type=Path, help="default: REFERENCE_DIR/../search-20233.tsv")
    ap.add_argument("--binary", type=Path, default=REPO / "target/release/attic")
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--jobs", type=int, default=12, help="independent engine processes (default 12)")
    ap.add_argument("--nodes", type=int, default=10000)
    ap.add_argument("--hash", type=int, default=16, help="USI_Hash MiB")
    ap.add_argument("--pv-interval", type=int, default=300, help="engine default 300; 0 prints every iteration")
    ap.add_argument("--timeout", type=float, default=120, help="per-position seconds before the engine is killed")
    ap.add_argument("--option", action="append", default=[], type=lambda s: tuple(s.split("=", 1)), metavar="NAME=VALUE", help="extra setoption (e.g. FV_SCALE=28)")
    ap.add_argument("--labels", help="only these labels, e.g. 0-9,16391")
    ap.add_argument("--limit", type=int, help="only the first N selected positions")
    ap.add_argument("--stride", type=int, default=1, help="every K-th selected position")
    ap.add_argument("--resume", action="store_true", help="reuse results-wNN.jsonl already in --out")
    ctx = ap.parse_args()
    ctx.reference_dir = ctx.reference_dir.resolve()
    ctx.jsonl = (ctx.jsonl or ctx.reference_dir / "search-20233-decoded.jsonl").resolve()
    ctx.tsv = (ctx.tsv or ctx.reference_dir.parent / "search-20233.tsv").resolve()
    ctx.binary, ctx.eval_dir = ctx.binary.resolve(), ctx.eval_dir.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ctx.out = (ctx.out or REPO / "target/attic-native-compare" / stamp).resolve()
    (ctx.out / "logs").mkdir(parents=True, exist_ok=True)

    tsv, ctx.ref, problems = validate(ctx.tsv, ctx.jsonl)
    validation = {"positions": len(tsv), "reference_rows": len(ctx.ref), "problems": problems[:500], "problem_count": len(problems)}
    (ctx.out / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    if problems:
        print(f"reference validation failed ({len(problems)} problems); see {ctx.out / 'validation.json'}", file=sys.stderr)
        return 2
    if not ctx.binary.exists() or not ctx.eval_dir.is_dir():
        print("binary or eval dir not found", file=sys.stderr)
        return 2
    selected = tsv
    if ctx.labels:
        keep = parse_labels(ctx.labels)
        unknown = keep - {l for l, _ in tsv}
        if unknown:
            print(f"labels not in the corpus: {sorted(unknown)[:20]}", file=sys.stderr)
            return 2
        selected = [r for r in selected if r[0] in keep]
    selected = selected[:: max(1, ctx.stride)][: ctx.limit]
    expected = {l for l, _ in selected}

    done: list[dict] = []
    if ctx.resume:
        for p in sorted(ctx.out.glob("results-w*.jsonl")):
            done += [json.loads(l) for l in p.read_text().splitlines() if l]
        skip = {r["label"] for r in done if not r["error"]}
        done = [r for r in done if r["label"] in skip]
    else:
        for p in list(ctx.out.glob("results-w*.jsonl")) + list(ctx.out.glob("logs/engine-w*.log")):
            p.unlink()
    todo: queue.Queue = queue.Queue()
    skip = {r["label"] for r in done}
    for label, position in selected:
        if label not in skip:
            todo.put((label, position))
    ctx.stop = threading.Event()
    sink = Sink(len(selected), ctx.out / "progress.log")
    sink.rows = list(done)
    print(f"{len(selected)} positions ({len(done)} resumed), {ctx.jobs} jobs, out {ctx.out}", file=sys.stderr)
    t0 = time.time()
    workers = [Worker(i, ctx, todo, sink) for i in range(max(1, min(ctx.jobs, todo.qsize() or 1)))]
    for w in workers:
        w.start()
    try:
        while any(w.is_alive() for w in workers):
            for w in workers:
                w.join(0.5)
    except KeyboardInterrupt:
        ctx.stop.set()
        for w in workers:
            w.join()
    return report(ctx, sink.rows, expected, time.time() - t0, validation)


if __name__ == "__main__":
    sys.exit(main())
