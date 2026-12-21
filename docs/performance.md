# パフォーマンス

## NPS（Attic 10.0.1）

2026-12-21 計測。各ネットワークの、エンジンが出力した `nps` の平均（10回）です。`p2nnue_halfkahm_1024_15_32_opn_kh` は 10.0.1 に [PR #94](https://github.com/rshogi/attic/pull/94)（`2bd013b`）を適用した計測で、この変更は 10.0.1 には含まれていません。

![ネットワーク別の平均 NPS（Attic 10.0.1）](benchmark/nps.svg)

- スレッド数 1、置換表 16 MiB、定跡無効（`no_book`）
- 各回 `usinewgame`・`isready` の後に `go nodes 1000000` を実行
- 各ネットワーク10回、各回でネットワーク順を正順と逆順で交互に入れ替え
- USI 名: `sfnn_halfkahm2txd_768_15_32_k3k3` と `p2nnue_halfkahm_1024_15_32_opn_kh` は `9.96.1`、その他は `10.00beta`

計測局面

```text
sfen +B4g1nl/2g2k3/ppnppsbpp/4r1p2/5p2P/3S2P2/PPPPPP1P1/2GS2S2/LN2KG1NL w Lrp 32
```

<details>
<summary>集計表と生データ（9構成 × 10回 = 90行）</summary>

平均はいずれも各回の最後にエンジンが出力した値、範囲は最小–最大です。

| ネットワーク | USI | 平均 nps | nps 範囲 | 平均時間 (ms) | 時間範囲 (ms) |
| --- | --- | ---: | --- | ---: | --- |
| `nnue_halfkp_768x2_16_64` | 10.00beta | 486,063 | 325,555–578,095 | 2,124 | 1,730–3,072 |
| `sfnn_halfkahm2txd_768_15_32_k3k3` | 9.96.1 | 449,045 | 393,875–476,668 | 2,233 | 2,098–2,539 |
| `sfnn_halfkahm2_1024_15_64_progress8kpabs` | 10.00beta | 429,216 | 284,752–497,538 | 2,387 | 2,010–3,512 |
| `sfnn_ka2_2048_8_64_progress8x` | 10.00beta | 398,830 | 263,733–471,289 | 2,573 | 2,122–3,792 |
| `p2nnue_halfkahm_1024_15_32_opn_kh` | 9.96.1 | 308,999 | 212,509–346,165 | 3,302 | 2,889–4,706 |
| `sfnn_halfkahm2_2304_15_64_progress8ek` | 10.00beta | 307,193 | 207,688–368,603 | 3,358 | 2,713–4,815 |
| `sfnn_ka2_4096_8_64_progress8x` | 10.00beta | 294,705 | 185,755–331,503 | 3,481 | 3,018–5,386 |
| `sfnn_halfkahm2_threat_1024_15_64_8gp` | 10.00beta | 233,807 | 215,397–264,982 | 4,296 | 3,775–4,644 |
| `sfnn_halfkahm2_threat_1024_32_32_progress8` | 10.00beta | 228,385 | 187,217–255,114 | 4,423 | 3,921–5,343 |

生データ: [nps-10.csv](benchmark/nps-10.csv)（列: `round`, `network`, `nps`, `nodes`, `time_ms`, `bestmove`, `ponder`）

</details>

<details>
<summary>過去の計測（Attic 9.96.1 / 9.96.0）</summary>

> **注**: このブロックの計測値と図はすべて Attic 9.96.1 / 9.96.0 のものです。v10.0.x（10.00beta 互換の探索）の値ではなく、当時のまま残しています。9.96.1 のバイナリは [v9.96.1 のリリース](https://github.com/rshogi/attic/releases/tag/v9.96.1) にあります。

- スレッド数 1、置換表 16 MiB、定跡無効
- 同一局面（上記の計測局面）を各ビルドで10回計測
- 評価ファイル読み込み後、`go nodes 1000000` から `bestmove` までを計測

### 探索速度比（Attic 9.96.1 vs YaneuraOu）

AVX2（`cargo xtask build-pgo` による LLVM PGO ビルド）とブラウザ向けスレッド対応 WASM SIMD128（Node.js 実行）の測定結果です。各ネットワークで **YaneuraOu AVX2 を 1.00×** とし、その平均探索時間を各ビルドの平均探索時間で割っています。

- `sfnn_halfkahm2txd_768_15_32_k3k3` の基準は同環境 GCC 15 LTO `make normal`（1,449,216 nps）。配布版 C++ バイナリ（1,401,236 nps）比では **+4.0%** です。
- `p2nnue_halfkahm_1024_15_32_opn_kh` の基準は配布版 C++ PGO バイナリ（1,168,283 nps）です。

![YaneuraOu AVX2 を基準にした探索速度比](benchmark/attic-vs-yaneuraou.svg)

### NPS（9.96.1）

各回の最後にエンジンが出力した `nps` の平均です。

![AVX2 と WASM の実測 NPS（9.96.1）](benchmark/nps-9961.svg)

### Attic 9.96.0 からの高速化（Attic 同士の比較）

Attic 9.96.0 公開時の実測値（AVX2 は `7cac203`、WASM は公開版 `wasm-v9.96.0-1`）と、9.96.1（疎入力 SIMD `fc_0`・遅延アキュムレータ・プリフェッチ・LLVM PGO・WASM SIMD128 最適化）の比較です。

![Attic 9.96.0 vs Attic 9.96.1 の NPS 比較](benchmark/attic-996-vs-9961.svg)

</details>

## LLVM PGO ビルド

`cargo xtask build-pgo` で LLVM IR ベースの PGO ビルドを作成できます（別ホスト向けには `--instrument-only` / `--profile-use` の段階ビルドにも対応）。

```sh
cargo xtask build-pgo --features <shape> --eval-dir <eval-dir>
```

9.96.1 時点の計測（12 局面 × `go nodes 1000000`・1 スレッド）では、`sfnn_halfkahm2txd_768_15_32_k3k3` は non-PGO（534,626 nps）から LLVM PGO で **604,994 nps（+13.2%）** に達し、配布版 C++ バイナリ（578,214 nps）を +4.6% 上回ります。

## 互換性

[21,884局面の照合結果（9.96.1 時点）](compatibility.md#avx2)、[10.00beta 互換の照合結果](yaneuraou-10.md#照合結果)
