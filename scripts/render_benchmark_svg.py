#!/usr/bin/env python3
"""Generate benchmark SVGs (and optional results.csv) from CSV/TSV/Markdown or JSON."""

from __future__ import annotations

import argparse
import csv
import html
import json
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
                rows.append({
                    "network": net,
                    "engine": "Reference C++",
                    "platform": "AVX2",
                    "logical_cpu": logical_cpu,
                    "runs": 10,
                    "mean_seconds": ref_sec,
                    "nps": ref_nps,
                    "yaneuraou_avx2_ratio": 1.0,
                })
            if avx_nps is not None:
                rows.append({
                    "network": net,
                    "engine": f"Attic {version}",
                    "platform": "AVX2",
                    "logical_cpu": logical_cpu,
                    "runs": 10,
                    "mean_seconds": avx_sec or (1_000_000.0 / avx_nps),
                    "nps": avx_nps,
                    "yaneuraou_avx2_ratio": ref_avx_ratio,
                })
            if wasm_nps is not None:
                rows.append({
                    "network": net,
                    "engine": f"Attic {version}",
                    "platform": "WASM",
                    "logical_cpu": logical_cpu,
                    "runs": 10,
                    "mean_seconds": wasm_sec or (1_000_000.0 / wasm_nps),
                    "nps": wasm_nps,
                    "yaneuraou_avx2_ratio": ref_wasm_ratio,
                })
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
            rows.append({
                "network": net,
                "engine": ref["engine"],
                "platform": "AVX2",
                "logical_cpu": logical_cpu,
                "runs": ref["runs"],
                "mean_seconds": ref_sec,
                "nps": ref["nps"],
                "yaneuraou_avx2_ratio": 1.0,
            })

        for key, platform in (("native", "AVX2"), ("wasm", "WASM")):
            sub = entry.get(key)
            if not isinstance(sub, dict):
                continue
            sec = parse_float(sub.get("mean_sec") or sub.get("mean_seconds"))
            nps = parse_float(sub.get("mean_nps") or sub.get("nps"))
            if sec is None or nps is None:
                continue
            ratio = (ref_sec / sec) if (ref_sec and sec > 0) else None
            rows.append({
                "network": net,
                "engine": f"Attic {version}",
                "platform": platform,
                "logical_cpu": logical_cpu,
                "runs": parse_int(sub.get("runs"), 10),
                "mean_seconds": sec,
                "nps": nps,
                "yaneuraou_avx2_ratio": ratio,
            })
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


def render_ratio_svg(groups: list[dict[str, Any]], version: str) -> str:
    compared = [g for g in groups if g["ref"] is not None]
    if not compared:
        raise ValueError("No reference C++ rows available for attic-vs-yaneuraou-ratio.svg")

    width = 1060
    bar_x = 415
    max_bar_w = 510.0
    row_h = 88
    row_gap = 6
    top_y = 82
    max_ratio = max(
        max(
            1.0,
            (g["avx2"]["yaneuraou_avx2_ratio"] or 0.0) if g["avx2"] else 0.0,
            (g["wasm"]["yaneuraou_avx2_ratio"] or 0.0) if g["wasm"] else 0.0,
        )
        for g in compared
    )
    scale = max_bar_w / max_ratio
    height = top_y + len(compared) * (row_h + row_gap) + 6

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">',
        f'<title id="title">Search speed · Attic {html.escape(version)} vs YaneuraOu AVX2 = 1.00×</title>',
        f'<rect width="{width}" height="{height}" rx="12" fill="#f8fafc"/>',
        '<g font-family="system-ui,sans-serif" fill="#163047">',
        f'<text x="22" y="33" font-size="20" font-weight="600">Search speed · Attic {html.escape(version)} vs YaneuraOu AVX2 = 1.00×</text>',
        '<rect x="24" y="51" width="13" height="13" rx="2" fill="#40688d"/>',
        '<text x="45" y="63" font-size="14">YaneuraOu AVX2 (1.00×)</text>',
        '<rect x="290" y="51" width="13" height="13" rx="2" fill="#087b70"/>',
        f'<text x="311" y="63" font-size="14">Attic {html.escape(version)} AVX2</text>',
        '<rect x="520" y="51" width="13" height="13" rx="2" fill="#4caf9d"/>',
        f'<text x="541" y="63" font-size="14">Attic {html.escape(version)} WASM (SIMD128)</text>',
    ]

    for idx, g in enumerate(compared):
        y = top_y + idx * (row_h + row_gap)
        bg = "#edf3f8" if idx % 2 == 0 else "#f8fafc"
        lines.append(f'<rect x="13" y="{y}" width="{width - 26}" height="{row_h}" rx="5" fill="{bg}"/>')
        lines.append(
            f'<text x="24" y="{y + 24}" font-family="monospace" font-size="14.5">{html.escape(g["network"])}</text>'
            f'<text x="24" y="{y + 47}" font-size="13" fill="#516577">{(g["avx2"] or g["wasm"] or g["ref"])["runs"]} runs</text>'
        )
        bars = [
            (1.0, "#40688d", y + 12),
            ((g["avx2"]["yaneuraou_avx2_ratio"] or 0.0) if g["avx2"] else None, "#087b70", y + 35),
            ((g["wasm"]["yaneuraou_avx2_ratio"] or 0.0) if g["wasm"] else None, "#4caf9d", y + 58),
        ]
        for val, color, by in bars:
            if val is None:
                continue
            bw = val * scale
            lines.append(f'<rect x="{bar_x}" y="{by}" width="{bw:.2f}" height="16" rx="3" fill="{color}"/>')
            lines.append(
                f'<text class="value" x="{bar_x + bw + 10:.2f}" y="{by + 13}" font-size="14">{val:.2f}×</text>'
            )

    lines.append("</g>")
    lines.append("</svg>")
    svg = "\n".join(lines) + "\n"
    ET.fromstring(svg)
    return svg


def render_nps_svg(groups: list[dict[str, Any]], version: str, cpu_label: str) -> str:
    width = 1060
    bar_x = 415
    max_bar_w = 510.0
    row_h = 93
    row_gap = 6
    top_y = 82
    max_nps = max(
        max(
            (g["ref"]["nps"] or 0.0) if g["ref"] else 0.0,
            (g["avx2"]["nps"] or 0.0) if g["avx2"] else 0.0,
            (g["wasm"]["nps"] or 0.0) if g["wasm"] else 0.0,
        )
        for g in groups
    )
    scale = max_bar_w / max_nps
    height = top_y + len(groups) * (row_h + row_gap) + 6

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">',
        f'<title id="title">Attic {html.escape(version)} · Measured NPS across {len(groups)} network configurations</title>',
        f'<rect width="{width}" height="{height}" rx="12" fill="#f8fafc"/>',
        '<g font-family="system-ui,sans-serif" fill="#163047">',
        f'<text x="22" y="33" font-size="20" font-weight="600">Attic {html.escape(version)} · Measured NPS ({html.escape(cpu_label)})</text>',
        '<rect x="24" y="51" width="13" height="13" rx="2" fill="#40688d"/>',
        '<text x="45" y="63" font-size="14">YaneuraOu AVX2</text>',
        '<rect x="240" y="51" width="13" height="13" rx="2" fill="#087b70"/>',
        f'<text x="261" y="63" font-size="14">Attic {html.escape(version)} AVX2</text>',
        '<rect x="450" y="51" width="13" height="13" rx="2" fill="#4caf9d"/>',
        f'<text x="471" y="63" font-size="14">Attic {html.escape(version)} WASM (SIMD128)</text>',
    ]

    for idx, g in enumerate(groups):
        y = top_y + idx * (row_h + row_gap)
        bg = "#edf3f8" if idx % 2 == 0 else "#f8fafc"
        lines.append(f'<rect x="13" y="{y}" width="{width - 26}" height="{row_h}" rx="5" fill="{bg}"/>')
        lines.append(
            f'<text x="24" y="{y + 24}" font-family="monospace" font-size="14.5">{html.escape(g["network"])}</text>'
            f'<text x="24" y="{y + 47}" font-size="13" fill="#516577">{(g["avx2"] or g["wasm"] or g["ref"])["runs"]} runs</text>'
        )
        entries: list[tuple[float, str]] = []
        if g["ref"] and g["ref"].get("nps") is not None:
            entries.append((g["ref"]["nps"], "#40688d"))
        if g["avx2"] and g["avx2"].get("nps") is not None:
            entries.append((g["avx2"]["nps"], "#087b70"))
        if g["wasm"] and g["wasm"].get("nps") is not None:
            entries.append((g["wasm"]["nps"], "#4caf9d"))

        start_offset = 12 if len(entries) == 3 else 24
        for j, (nps, color) in enumerate(entries):
            by = y + start_offset + j * 23
            bw = nps * scale
            lines.append(f'<rect x="{bar_x}" y="{by}" width="{bw:.2f}" height="16" rx="3" fill="{color}"/>')
            lines.append(
                f'<text class="value" x="{bar_x + bw + 10:.2f}" y="{by + 13}" font-size="14">{round(nps):,}</text>'
            )

    lines.append("</g>")
    lines.append("</svg>")
    svg = "\n".join(lines) + "\n"
    ET.fromstring(svg)
    return svg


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
