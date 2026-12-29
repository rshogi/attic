"""Result files and summary for attic_native_compare.py (split out to keep both under 400 lines)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter


# ---------------------------------------------------------------- report
def stats(xs: list[float]) -> dict:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {}
    return {"n": len(xs), "mean": round(statistics.fmean(xs), 1), "median": round(statistics.median(xs), 1),
            "p95": round(xs[int(0.95 * (len(xs) - 1))], 1), "max": round(xs[-1], 1)}


def report(ctx: argparse.Namespace, rows: list[dict], expected: set[int], elapsed: float, validation: dict) -> int:
    by: dict[int, dict] = {}
    dup = Counter(r["label"] for r in rows)
    for r in rows:
        by[r["label"]] = r
    missing, extra = sorted(expected - set(by)), sorted(set(by) - expected)
    errors = [by[l] for l in sorted(by) if by[l]["error"]]
    mism = [by[l] for l in sorted(by) if by[l]["diffs"]]
    cats = Counter(d for r in mism for d in r["diffs"])
    ok = len(by) - len(errors) - len(mism)
    ordered = [by[l] for l in sorted(by)]
    out = ctx.out
    (out / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered))
    (out / "mismatches.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mism))
    with (out / "mismatches.tsv").open("w") as f:
        f.write("label\tdiffs\tnative_best\tattic_best\tnative_ponder\tattic_ponder\tnative_last_info\tattic_last_info\tposition\n")
        for r in mism:
            n, a = r["native"], r["attic"]
            f.write("\t".join([str(r["label"]), ",".join(r["diffs"]), str(n["bestmove"]), str(a["bestmove"]), n["ponder"], a["ponder"],
                               (n["info_lines"] or [""])[-1], (a["info_lines"] or [""])[-1], r["position"]]) + "\n")
    (out / "errors.tsv").write_text("".join(f"{r['label']}\t{r['error']}\n" for r in errors))
    summary = {
        "invocation": sys.argv, "binary": str(ctx.binary),
        "conditions": {"threads": 1, "hash_mb": ctx.hash, "multipv": 1, "max_moves_to_draw": 512, "book": "no_book",
                       "fresh_newgame_isready_per_position": True, "nodes": ctx.nodes, "pv_interval": ctx.pv_interval,
                       "eval_dir": str(ctx.eval_dir), "jobs": ctx.jobs, "extra_options": ctx.option},
        "reference": {"jsonl": str(ctx.jsonl), "tsv": str(ctx.tsv), "validated_positions": validation["positions"]},
        "expected": len(expected), "completed": len(by), "ok": ok, "mismatched": len(mism), "errors": len(errors),
        "missing": len(missing), "extra": len(extra), "duplicate_results": sum(1 for c in dup.values() if c > 1),
        "missing_labels": missing[:200], "extra_labels": extra[:200],
        "mismatch_categories": dict(cats), "elapsed_s": round(elapsed, 1),
        "timing_ms_display_only": {
            "native_elapsed": stats([r["native"]["elapsed_ms"] for r in ordered]),
            "attic_wall": stats([r["attic"]["wall_ms"] for r in ordered if not r["error"]]),
            "attic_last_info_time": stats([r["attic"]["last_info_time_ms"] for r in ordered if r["attic"]["last_info_time_ms"] is not None]),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("expected", "completed", "ok", "mismatched", "errors", "missing", "extra", "mismatch_categories", "elapsed_s")}, indent=2))
    print(f"output: {out}")
    return 0 if not (mism or errors or missing or extra) else 1
