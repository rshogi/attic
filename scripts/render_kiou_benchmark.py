#!/usr/bin/env python3
"""Generate the KIOU NPS and WASM/AVX2 ratio SVGs from docs/benchmark/kiou-10.0.3.csv."""

from __future__ import annotations

import csv
from decimal import ROUND_HALF_UP, Decimal
from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET

BENCH_DIR = Path(__file__).resolve().parents[1] / "docs" / "benchmark"
SOURCE = BENCH_DIR / "kiou-10.0.3.csv"
ENGINE = "Attic 10.0.3"
CONDITIONS = "Intel Core Ultra 7 265KF · 1 thread"
ASSETS = {
    "aonly_1024_i8_progress8": "KIOU asset-10.0 / 11.0",
    "nnue_halfkp_128x2_32_32": "KIOU asset-3.0–9.0",
}
SERIES = (("AVX2", "AVX2", "#087b70"), ("WASM", "WASM (SIMD128)", "#4caf9d"))

WIDTH = 1060
BAR_X = 415
MAX_BAR_W = 510
ROW_H = 93
ROW_GAP = 6
TOP_Y = 104


def half_up(value: Decimal, step: str) -> Decimal:
    """Round like the tables in docs/performance.md; round() would send .5 to even."""
    return value.quantize(Decimal(step), rounding=ROUND_HALF_UP)


def load_nps() -> dict[str, dict[str, Decimal]]:
    nps: dict[str, dict[str, Decimal]] = {}
    with SOURCE.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["engine"] != ENGINE:
                raise ValueError(f"unexpected engine: {row['engine']}")
            platforms = nps.setdefault(row["network"], {})
            if row["platform"] in platforms:
                raise ValueError(f"duplicate row: {row['network']} {row['platform']}")
            platforms[row["platform"]] = Decimal(row["nps"])
    if set(nps) != set(ASSETS):
        raise ValueError(f"expected networks {sorted(ASSETS)}, got {sorted(nps)}")
    for network, platforms in nps.items():
        if set(platforms) != {key for key, _, _ in SERIES} or min(platforms.values()) <= 0:
            raise ValueError(f"{network}: need one positive AVX2 and WASM row each")
    return nps


def render(title: str, subtitle: str, rows: dict[str, list[tuple[Decimal, str]]]) -> str:
    """Render one card; rows maps network -> (value, label) in SERIES order."""
    height = TOP_Y + len(rows) * (ROW_H + ROW_GAP) + 6
    scale = MAX_BAR_W / max(value for bars in rows.values() for value, _ in bars)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(subtitle)}</desc>',
        f'<rect width="{WIDTH}" height="{height}" rx="12" fill="#f8fafc"/>',
        '<g font-family="system-ui,sans-serif" fill="#163047">',
        f'<text x="22" y="33" font-size="20" font-weight="600">{escape(title)}</text>',
        f'<text x="22" y="56" font-size="14">{escape(subtitle)}</text>',
    ]
    for x, (_, name, color) in zip((24, 230), SERIES):
        lines.append(f'<rect x="{x}" y="73" width="13" height="13" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{x + 21}" y="85" font-size="14">{ENGINE} {name}</text>')

    for idx, (network, bars) in enumerate(rows.items()):
        y = TOP_Y + idx * (ROW_H + ROW_GAP)
        bg = "#edf3f8" if idx % 2 == 0 else "#f8fafc"
        lines += [
            f'<rect x="13" y="{y}" width="{WIDTH - 26}" height="{ROW_H}" rx="5" fill="{bg}"/>',
            f'<text x="24" y="{y + 41}" font-size="15" font-weight="600">{escape(ASSETS[network])}</text>',
            f'<text x="24" y="{y + 64}" font-family="monospace" font-size="14.5">{escape(network)}</text>',
        ]
        for j, ((value, label), (_, _, color)) in enumerate(zip(bars, SERIES)):
            by = y + 27 + j * 23
            bw = value * scale
            lines += [
                f'<rect x="{BAR_X}" y="{by}" width="{bw:.2f}" height="16" rx="3" fill="{color}"/>',
                f'<text class="value" x="{BAR_X + bw + 10:.2f}" y="{by + 13}" font-size="14">{label}</text>',
            ]
    svg = "\n".join([*lines, "</g>", "</svg>"]) + "\n"
    ET.fromstring(svg)
    return svg


def main() -> None:
    nps = load_nps()
    nps_rows = {
        net: [(p[key], f"{half_up(p[key], '1'):,}") for key, _, _ in SERIES]
        for net, p in nps.items()
    }
    ratio_rows = {
        net: [(p[key] / p["AVX2"], f"{half_up(p[key] / p['AVX2'], '0.01')}×") for key, _, _ in SERIES]
        for net, p in nps.items()
    }
    charts = {
        "kiou-10.0.3-nps.svg": render(
            f"KIOU networks · {ENGINE} measured NPS",
            f"{CONDITIONS} · nodes per second, higher is better",
            nps_rows,
        ),
        "kiou-10.0.3-wasm-ratio.svg": render(
            f"KIOU networks · {ENGINE} WASM speed vs AVX2 = 1.00×",
            f"{CONDITIONS} · ratio = WASM NPS / AVX2 NPS for the same network",
            ratio_rows,
        ),
    }
    for name, svg in charts.items():
        (BENCH_DIR / name).write_text(svg, encoding="utf-8")
        print(f"wrote {BENCH_DIR / name}")


if __name__ == "__main__":
    main()
