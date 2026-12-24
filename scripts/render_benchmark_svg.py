#!/usr/bin/env python3
"""Generate benchmark SVGs (and optional results.csv) from CSV/TSV/Markdown or JSON."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
from typing import Any


CSV_FIELDS = [
    "network",
    "engine",
    "platform",
    "logical_cpu",
    "runs",
    "mean_seconds",
    "nps",
    "yaneuraou_avx2_ratio",
]

# SVG layout and series colors shared by both figures
WIDTH, BAR_X, MAX_BAR_W, ROW_GAP, TOP_Y = 1060, 415, 510.0, 6, 82
REF_COLOR, AVX2_COLOR, WASM_COLOR = "#40688d", "#087b70", "#4caf9d"

# Non-10.00beta reference C++ baselines (same CPU 7, 1 thread, 10 runs x 1M nodes)
CANONICAL_ORDER = [
    "nnue_kp_256x2_32_32",
    "nnue_halfkp_128x2_32_32",
    "nnue_halfkp_256x2_32_32",
    "nnue_halfkp_768x2_16_64",
    "sfnn_halfkahm2_1024_15_64_progress8kpabs",
    "sfnn_halfkahm2_1024_15_64_progress8ek",
    "sfnn_halfkahm2_1536_15_32_k3k3",
    "sfnn_halfkahm2_2304_15_64_progress8ek",
    "sfnn_ka2_2048_8_64_progress8x",
    "sfnn_ka2_4096_8_64_progress8x",
    "sfnn_halfkahm2_threat_1024_15_64_8gp",
    "sfnn_halfkahm2_threat_1024_32_32_progress8",
    "sfnn_halfkahm2txd_768_15_32_k3k3",
    "p2nnue_halfkahm_1024_15_32_opn_kh",
    "synn_kp_256x2_32_32",
    "synn_token_128x2_32_32",
    "synn_token_128x2_32_32_pair16",
    "synn_token_128x2_32_32_pair16_o1",
    "hce_material_17",
    "hce_mobility_107_57",
]

DEFAULT_EXTRA_REFS: dict[str, dict[str, Any]] = {
    "sfnn_halfkahm2_threat_1024_15_64_8gp": {
        "engine": "YaneuraOu (9.96)",
        "mean_seconds": 2.083042,
        "nps": 499537.0,
        "runs": 10,
    },
    "sfnn_halfkahm2txd_768_15_32_k3k3": {
        "engine": "YaneuraOu (BulletOu)",
        "mean_seconds": 0.690625,
        "nps": 1449215.9,
        "runs": 10,
    },
    "p2nnue_halfkahm_1024_15_32_opn_kh": {
        "engine": "YaneuraOu (C++ PGO)",
        "mean_seconds": 0.856759,
        "nps": 1168282.5,
        "runs": 10,
    },
}


def parse_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip().replace(",", "").rstrip("s×x%")
    if not s or s in ("-", "—", "N/A", "null", "None"):
        return None
    return float(s)


def parse_int(val: Any, default: int = 10) -> int:
    if val is None:
        return default
    s = str(val).strip().replace(",", "")
    if not s:
        return default
    return int(float(s))


def make_row(*values: Any) -> dict[str, Any]:
    """Build a benchmark row from values given in CSV_FIELDS order."""
    return dict(zip(CSV_FIELDS, values, strict=True))


def load_csv_or_text(path: Path, version: str, logical_cpu: int) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty input file: {path}")

    # Support Markdown table input (e.g. copied from docs/performance.md)
    if lines[0].lstrip().startswith("|"):
        rows: list[dict[str, Any]] = []
        headers: list[str] = []
        for ln in lines:
            if not ln.lstrip().startswith("|"):
                continue
            cells = [c.strip().strip("`") for c in ln.strip().strip("|").split("|")]
            if not headers:
                headers = [c.lower() for c in cells]
                continue
            if all(re.fullmatch(r"[:\-\s]+", c) for c in cells):
                continue
            if len(cells) < 5:
                continue
            net = cells[0]
            avx_nps = parse_float(cells[2])
            avx_sec = parse_float(cells[3])
            wasm_nps = parse_float(cells[4])
            wasm_sec = parse_float(cells[5]) if len(cells) > 5 else None
            ref_nps = parse_float(cells[7]) if len(cells) > 7 else None
            ref_avx_ratio = parse_float(cells[8]) if len(cells) > 8 else None
            ref_wasm_ratio = parse_float(cells[9]) if len(cells) > 9 else None
            if ref_nps is not None:
                ref_sec = (avx_sec * ref_avx_ratio) if (avx_sec and ref_avx_ratio) else (1_000_000.0 / ref_nps)
                rows.append(make_row(net, "Reference C++", "AVX2", logical_cpu, 10, ref_sec, ref_nps, 1.0))
            if avx_nps is not None:
                rows.append(make_row(
                    net, f"Attic {version}", "AVX2", logical_cpu, 10, avx_sec or (1_000_000.0 / avx_nps), avx_nps, ref_avx_ratio
                ))
            if wasm_nps is not None:
                rows.append(make_row(
                    net, f"Attic {version}", "WASM", logical_cpu, 10, wasm_sec or (1_000_000.0 / wasm_nps), wasm_nps, ref_wasm_ratio
                ))
        return rows

    delimiter = "\t" if "\t" in lines[0] else ","
    reader = csv.DictReader(lines, delimiter=delimiter)
    rows = []
    for r in reader:
        net = (r.get("network") or r.get("feature") or "").strip()
        if not net:
            continue
        rows.append({
            "network": net,
            "engine": (r.get("engine") or f"Attic {version}").strip(),
            "platform": (r.get("platform") or "AVX2").strip(),
            "logical_cpu": parse_int(r.get("logical_cpu"), logical_cpu),
            "runs": parse_int(r.get("runs"), 10),
            "mean_seconds": parse_float(r.get("mean_seconds") or r.get("mean_sec")),
            "nps": parse_float(r.get("nps") or r.get("mean_nps")),
            "yaneuraou_avx2_ratio": parse_float(r.get("yaneuraou_avx2_ratio") or r.get("ratio")),
        })
    return rows


def load_json(
    path: Path,
    ref_json: Path | None,
    version: str,
    logical_cpu: int,
    ref_engine_name: str,
) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        rows: list[dict[str, Any]] = []
        for r in data:
            rows.append({
                "network": str(r["network"]),
                "engine": str(r.get("engine", f"Attic {version}")),
                "platform": str(r.get("platform", "AVX2")),
                "logical_cpu": parse_int(r.get("logical_cpu"), logical_cpu),
                "runs": parse_int(r.get("runs"), 10),
                "mean_seconds": parse_float(r.get("mean_seconds") or r.get("mean_sec")),
                "nps": parse_float(r.get("nps") or r.get("mean_nps")),
                "yaneuraou_avx2_ratio": parse_float(r.get("yaneuraou_avx2_ratio") or r.get("ratio")),
            })
        return rows

    if not isinstance(data, dict):
        raise ValueError(f"Unsupported JSON root type: {type(data).__name__}")

    refs: dict[str, dict[str, Any]] = {}
    if ref_json and ref_json.exists():
        raw_refs = json.loads(ref_json.read_text(encoding="utf-8"))
        for net, entry in raw_refs.items():
            refs[net] = {
                "engine": ref_engine_name,
                "mean_seconds": parse_float(entry.get("mean_sec") or entry.get("mean_seconds")),
                "nps": parse_float(entry.get("mean_nps") or entry.get("nps")),
                "runs": parse_int(entry.get("runs"), 10),
            }
        # progress8ek shares non-entering-king 8-stack reference with progress8kpabs
        if (
            "sfnn_halfkahm2_1024_15_64_progress8kpabs" in refs
            and "sfnn_halfkahm2_1024_15_64_progress8ek" not in refs
        ):
            refs["sfnn_halfkahm2_1024_15_64_progress8ek"] = dict(
                refs["sfnn_halfkahm2_1024_15_64_progress8kpabs"]
            )
    for net, entry in DEFAULT_EXTRA_REFS.items():
        refs.setdefault(net, dict(entry))

    ordered_keys = [k for k in CANONICAL_ORDER if k in data] + [k for k in data if k not in CANONICAL_ORDER]
    rows = []
    for net in ordered_keys:
        entry = data[net]
        ref = refs.get(net)
        ref_sec = ref["mean_seconds"] if ref else None
        if ref and ref_sec and ref.get("nps"):
            rows.append(make_row(net, ref["engine"], "AVX2", logical_cpu, ref["runs"], ref_sec, ref["nps"], 1.0))

        for key, platform in (("native", "AVX2"), ("wasm", "WASM")):
            sub = entry.get(key)
            if not isinstance(sub, dict):
                continue
            sec = parse_float(sub.get("mean_sec") or sub.get("mean_seconds"))
            nps = parse_float(sub.get("mean_nps") or sub.get("nps"))
            if sec is None or nps is None:
                continue
            ratio = (ref_sec / sec) if (ref_sec and sec > 0) else None
            rows.append(make_row(
                net, f"Attic {version}", platform, logical_cpu, parse_int(sub.get("runs"), 10), sec, nps, ratio
            ))
    return rows


def group_by_network(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    order: list[str] = []
    by_net: dict[str, dict[str, Any]] = {}
    for r in rows:
        net = r["network"]
        if net not in by_net:
            order.append(net)
            by_net[net] = {"network": net, "ref": None, "avx2": None, "wasm": None}
        engine = r["engine"]
        platform = r["platform"].upper()
        if engine.startswith("Attic"):
            if platform == "WASM":
                by_net[net]["wasm"] = r
            else:
                by_net[net]["avx2"] = r
        else:
            by_net[net]["ref"] = r

    # Fill missing ratios from mean_seconds when ref is present
    result: list[dict[str, Any]] = []
    for net in order:
        item = by_net[net]
        ref = item["ref"]
        ref_sec = ref["mean_seconds"] if ref else None
        for slot in ("avx2", "wasm"):
            row = item[slot]
            if row and row.get("yaneuraou_avx2_ratio") is None and ref_sec and row.get("mean_seconds"):
                row["yaneuraou_avx2_ratio"] = ref_sec / row["mean_seconds"]
        result.append(item)
    return result


def load_extra_groups(path: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    """Group a KIOU CSV on its own, so a network shared with --input keeps both measurements."""
    groups = group_by_network(load_csv_or_text(path, args.version, args.logical_cpu))
    for g in groups:
        version = (g["avx2"] or g["wasm"] or g["ref"])["engine"].removeprefix("Attic ")
        net = g["network"]
        kind = "A-only" if net.startswith("aonly") else "HalfKP" if "halfkp_" in net else net
        g["extra_version"] = version
        g["label"] = f"KIOU {version} · {kind}"
    return groups


def version_labels(groups: list[dict[str, Any]], version: str) -> tuple[str, str, str]:
    """Return (heading version, legend prefix, legend note); the note is empty for a single version."""
    extra = list(dict.fromkeys(g["extra_version"] for g in groups if "extra_version" in g))
    if not extra:
        return f"Attic {version}", f"Attic {version}", ""
    versions = " / ".join(extra)
    return f"Attic {version} / {versions}", "Attic", f"Attic {version}; KIOU rows: Attic {versions}"


def svg_header(
    height: int, title: str, heading: str, legend: list[tuple[int, str, str]], note: str
) -> list[str]:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title">',
        f'<title id="title">{html.escape(title)}</title>',
        f'<rect width="{WIDTH}" height="{height}" rx="12" fill="#f8fafc"/>',
        '<g font-family="system-ui,sans-serif" fill="#163047">',
        f'<text x="22" y="33" font-size="20" font-weight="600">{html.escape(heading)}</text>',
    ]
    for x, color, text in legend:
        lines.append(f'<rect x="{x}" y="51" width="13" height="13" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{x + 21}" y="63" font-size="14">{html.escape(text)}</text>')
    if note:
        lines.append(f'<text x="{WIDTH - 24}" y="63" font-size="14" text-anchor="end">{html.escape(note)}</text>')
    return lines


def svg_row(idx: int, y: int, row_h: int, g: dict[str, Any]) -> list[str]:
    bg = "#edf3f8" if idx % 2 == 0 else "#f8fafc"
    net_y = y + 50
    lines = [f'<rect x="13" y="{y}" width="{WIDTH - 26}" height="{row_h}" rx="5" fill="{bg}"/>']
    if "label" in g:
        lines.append(f'<text x="24" y="{y + 38}" font-size="15" font-weight="600">{html.escape(g["label"])}</text>')
        net_y = y + 60
    lines.append(
        f'<text x="24" y="{net_y}" font-family="monospace" font-size="14.5">{html.escape(g["network"])}</text>'
    )
    return lines


def svg_bar(y: int, width: float, color: str, text: str) -> list[str]:
    return [
        f'<rect x="{BAR_X}" y="{y}" width="{width:.2f}" height="16" rx="3" fill="{color}"/>',
        f'<text class="value" x="{BAR_X + width + 10:.2f}" y="{y + 13}" font-size="14">{text}</text>',
    ]


def finish_svg(lines: list[str]) -> str:
    svg = "\n".join([*lines, "</g>", "</svg>"]) + "\n"
    ET.fromstring(svg)
    return svg


def render_ratio_svg(groups: list[dict[str, Any]], version: str) -> str:
    compared = [g for g in groups if g["ref"] is not None]
    if not compared:
        raise ValueError("No reference C++ rows available for attic-vs-yaneuraou-ratio.svg")
    # Extra rows stay visible without a reference; they state that the ratio is unavailable.
    shown = [g for g in groups if g["ref"] is not None or "label" in g]

    row_h = 88
    ratios = [(g[s]["yaneuraou_avx2_ratio"] or 0.0) for g in compared for s in ("avx2", "wasm") if g[s]]
    scale = MAX_BAR_W / max([1.0, *ratios])
    height = TOP_Y + len(shown) * (row_h + ROW_GAP) + 6

    heading_version, prefix, note = version_labels(shown, version)
    title = f"Search speed · {heading_version} vs YaneuraOu AVX2 = 1.00×"
    legend = [
        (24, REF_COLOR, "YaneuraOu AVX2 (1.00×)"),
        (290, AVX2_COLOR, f"{prefix} AVX2"),
        (520, WASM_COLOR, f"{prefix} WASM (SIMD128)"),
    ]
    lines = svg_header(height, title, title, legend, note)
    for idx, g in enumerate(shown):
        y = TOP_Y + idx * (row_h + ROW_GAP)
        lines += svg_row(idx, y, row_h, g)
        if g["ref"] is None:
            lines.append(
                f'<text x="{BAR_X}" y="{y + 50}" font-size="14" font-style="italic">'
                "Ratio unavailable (YaneuraOu not measured with this KIOU model)</text>"
            )
            continue
        bars = [
            (1.0, REF_COLOR, y + 12),
            ((g["avx2"]["yaneuraou_avx2_ratio"] or 0.0) if g["avx2"] else None, AVX2_COLOR, y + 35),
            ((g["wasm"]["yaneuraou_avx2_ratio"] or 0.0) if g["wasm"] else None, WASM_COLOR, y + 58),
        ]
        for val, color, by in bars:
            if val is not None:
                lines += svg_bar(by, val * scale, color, f"{val:.2f}×")
    return finish_svg(lines)


def format_nps(nps: float, half_up: bool) -> str:
    # --input rows keep round()'s half-to-even so published labels do not shift; extra rows round half up.
    return f"{math.floor(nps + 0.5) if half_up else round(nps):,}"


def render_nps_svg(groups: list[dict[str, Any]], version: str, cpu_label: str) -> str:
    row_h = 93
    slots = (("ref", REF_COLOR), ("avx2", AVX2_COLOR), ("wasm", WASM_COLOR))
    scale = MAX_BAR_W / max((g[s]["nps"] or 0.0) for g in groups for s, _ in slots if g[s])
    height = TOP_Y + len(groups) * (row_h + ROW_GAP) + 6

    heading_version, prefix, note = version_labels(groups, version)
    networks = len({g["network"] for g in groups})
    title = f"{heading_version} · Measured NPS across {networks} network configurations"
    legend = [
        (24, REF_COLOR, "YaneuraOu AVX2"),
        (240, AVX2_COLOR, f"{prefix} AVX2"),
        (450, WASM_COLOR, f"{prefix} WASM (SIMD128)"),
    ]
    lines = svg_header(height, title, f"{heading_version} · Measured NPS ({cpu_label})", legend, note)
    for idx, g in enumerate(groups):
        y = TOP_Y + idx * (row_h + ROW_GAP)
        lines += svg_row(idx, y, row_h, g)
        entries = [(g[s]["nps"], color) for s, color in slots if g[s] and g[s].get("nps") is not None]
        start_offset = 12 if len(entries) == 3 else 24
        for j, (nps, color) in enumerate(entries):
            lines += svg_bar(y + start_offset + j * 23, nps * scale, color, format_nps(nps, "label" in g))
    return finish_svg(lines)


def write_results_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            ratio = r.get("yaneuraou_avx2_ratio")
            writer.writerow({
                "network": r["network"],
                "engine": r["engine"],
                "platform": r["platform"],
                "logical_cpu": r["logical_cpu"],
                "runs": r["runs"],
                "mean_seconds": f"{r['mean_seconds']:.6f}" if r.get("mean_seconds") is not None else "",
                "nps": f"{r['nps']:.1f}" if r.get("nps") is not None else "",
                "yaneuraou_avx2_ratio": f"{ratio:.6f}" if ratio is not None else "",
            })


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Render docs/benchmark/*.svg (and optionally results.csv) from benchmark JSON, CSV, TSV, or Markdown."
    )
    ap.add_argument(
        "--input",
        type=Path,
        default=Path("docs/benchmark/results.csv"),
        help="Input benchmark file (.json, .csv, .tsv, or Markdown table .txt/.md)",
    )
    ap.add_argument(
        "--extra-input",
        type=Path,
        default=None,
        help="Optional KIOU benchmark CSV appended to both figures as separately labeled rows (not to results.csv)",
    )
    ap.add_argument(
        "--ref-json",
        type=Path,
        default=None,
        help="Optional C++ reference benchmark JSON (e.g. /tmp/attic-opt/perf_yo10_avx2.json)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/benchmark"),
        help="Output directory for attic-vs-yaneuraou-ratio.svg, attic-vs-yaneuraou-nps.svg (and optional results.csv)",
    )
    ap.add_argument("--write-csv", action="store_true", help="Also write normalized results.csv to --out-dir")
    ap.add_argument("--version", default="10.0.1", help="Attic version label")
    ap.add_argument("--ref-engine", default="YaneuraOu 10.00beta", help="Reference engine label for --ref-json")
    ap.add_argument("--cpu-label", default="1 thread", help="CPU subtitle in attic-vs-yaneuraou-nps.svg")
    ap.add_argument("--logical-cpu", type=int, default=7, help="Logical CPU number for CSV output")
    args = ap.parse_args()

    if args.input.suffix.lower() == ".json":
        rows = load_json(args.input, args.ref_json, args.version, args.logical_cpu, args.ref_engine)
    else:
        rows = load_csv_or_text(args.input, args.version, args.logical_cpu)

    groups = group_by_network(rows)
    if not groups:
        print("Error: no benchmark rows parsed", file=sys.stderr)
        return 1

    if args.extra_input:
        groups.extend(load_extra_groups(args.extra_input, args))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.write_csv:
        csv_path = args.out_dir / "results.csv"
        write_results_csv(rows, csv_path)
        print(f"wrote {csv_path} ({len(rows)} rows)")

    if any(g["ref"] is not None for g in groups):
        ratio_path = args.out_dir / "attic-vs-yaneuraou-ratio.svg"
        ratio_path.write_text(render_ratio_svg(groups, args.version), encoding="utf-8")
        print(f"wrote {ratio_path} ({sum(1 for g in groups if g['ref'])} compared configs)")

    nps_path = args.out_dir / "attic-vs-yaneuraou-nps.svg"
    nps_path.write_text(render_nps_svg(groups, args.version, args.cpu_label), encoding="utf-8")
    print(f"wrote {nps_path} ({len(groups)} configs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
