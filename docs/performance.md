# パフォーマンス（Attic 10.0.1）

Intel Core Ultra 7 265KF（論理 CPU 7・P コア 1 スレッド固定）における Attic 10.0.1（YaneuraOu 10.00beta 互換探索および構成別専用プロファイル）のネイティブ AVX2（`cargo build --release`、`-C target-cpu=native`）および WebAssembly SIMD128（`scripts/build-wasm.sh <feature>`、Emscripten 7.0.1 / Node.js 24.19.0）の実測結果です。

## 計測条件

- CPU: Intel Core Ultra 7 265KF 論理 CPU 7（`taskset -c 7`）
- 設定: `Threads=1`、`USI_Hash=16`（16 MiB）、`BookFile=no_book`、各構成の標準 `FV_SCALE`
- 手順: ウォームアップ 1 回の後、毎回 `usinewgame` と `isready` を送ってから同一局面を `go nodes 1000000` で 10 回計測
- パリティ検証: 全 19 構成でネイティブ AVX2 と WASM SIMD128 の `nodes`・`score`・`bestmove`・`ponder` が完全一致（`cargo parity all` 10 構成 × 128 局面 = 1,280 / 1,280 一致）

計測局面

```text
sfen +B4g1nl/2g2k3/ppnppsbpp/4r1p2/5p2P/3S2P2/PPPPPP1P1/2GS2S2/LN2KG1NL w Lrp 32
```

## 特徴量・ネットワーク構成別パフォーマンス一覧（全 19 実測構成）

各行の構成名は `crates/attic-eval/Cargo.toml` の Cargo feature 名（ネイティブ成果物および `@rshogi/attic-wasm-<feature>` と共通の特徴量＋ネットワーク構成名）です。C++ 参照 AVX2 比は平均探索時間の逆数比（`参照平均秒 / Attic平均秒`）です。

| feature（特徴量・ネットワーク構成） | FV_SCALE | Attic 10.0.1 AVX2 NPS | AVX2 平均秒 | Attic 10.0.1 WASM NPS | WASM 平均秒 | WASM / AVX2 | C++ 参照 AVX2 NPS | Attic AVX2 / 参照 | Attic WASM / 参照 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nnue_kp_256x2_32_32` | 16 | 2,152,870 | 0.4653s | 1,148,079 | 0.8722s | 0.53× | 1,593,474 | 1.35× | 0.72× |
| `nnue_halfkp_128x2_32_32` | 16 | 2,191,081 | 0.4572s | 1,259,397 | 0.7949s | 0.58× | 1,800,505 | 1.22× | 0.70× |
| `nnue_halfkp_256x2_32_32` | 20 | 2,010,064 | 0.4982s | 1,106,787 | 0.9043s | 0.55× | 1,562,473 | 1.28× | 0.71× |
| `nnue_halfkp_768x2_16_64` | 40 | 1,753,938 | 0.5713s | 969,976 | 1.0322s | 0.55× | 1,169,260 | 1.50× | 0.83× |
| `sfnn_halfkahm2_1024_15_64_progress8kpabs` | 28 | 1,507,444 | 0.6643s | 837,029 | 1.1958s | 0.56× | 983,812 | 1.53× | 0.85× |
| `sfnn_halfkahm2_1024_15_64_progress8ek` | 28 | 1,514,740 | 0.6611s | 834,373 | 1.1997s | 0.55× | 983,812 | 1.54× | 0.85× |
| `sfnn_halfkahm2_1536_15_32_k3k3` | 16 | 1,043,586 | 0.9595s | 531,943 | 1.8817s | 0.51× | 642,094 | 1.63× | 0.83× |
| `sfnn_halfkahm2_2304_15_64_progress8ek` | 28 | 1,119,959 | 0.8938s | 595,018 | 1.6820s | 0.53× | 602,595 | 1.86× | 0.99× |
| `sfnn_ka2_2048_8_64_progress8x` | 24 | 1,366,396 | 0.7327s | 720,145 | 1.3898s | 0.53× | 672,827 | 2.03× | 1.07× |
| `sfnn_ka2_4096_8_64_progress8x` | 24 | 977,710 | 1.0240s | 502,633 | 1.9908s | 0.51× | 398,699 | 2.45× | 1.26× |
| `sfnn_halfkahm2_threat_1024_15_64_8gp` | 26 | 800,180 | 1.2509s | 477,799 | 2.0942s | 0.60× | 499,537 | 1.67× | 0.99× |
| `sfnn_halfkahm2txd_768_15_32_k3k3` | 24 | 1,479,612 | 0.6766s | 857,464 | 1.1671s | 0.58× | 1,449,216 | 1.02× | 0.59× |
| `p2nnue_halfkahm_1024_15_32_opn_kh` | 28 | 1,014,584 | 0.9865s | 647,257 | 1.5459s | 0.64× | 1,168,282 | 0.87× | 0.55× |
| `synn_kp_256x2_32_32` | 16 | 1,020,979 | 0.9804s | 537,096 | 1.8633s | 0.53× | — | — | — |
| `synn_token_128x2_32_32` | 16 | 1,250,881 | 0.8005s | 645,894 | 1.5496s | 0.52× | — | — | — |
| `synn_token_128x2_32_32_pair16` | 16 | 1,208,307 | 0.8286s | 570,886 | 1.7533s | 0.47× | — | — | — |
| `synn_token_128x2_32_32_pair16_o1` | 16 | 1,451,978 | 0.6897s | 576,205 | 1.7369s | 0.40× | — | — | — |
| `hce_material_17` | 16 | 3,516,000 | 0.2852s | 2,121,151 | 0.4724s | 0.60× | — | — | — |
| `hce_mobility_107_57` | 16 | 2,897,373 | 0.3459s | 1,796,198 | 0.5576s | 0.62× | — | — | — |

- 10.00beta 共通 10 構成の C++ 参照値は同環境で `TARGET_CPU=AVX2` ビルドした YaneuraOu 10.00beta（`78b7d6e7`）であり、全構成で Attic 10.0.1 と `score`・`bestmove`・`ponder` が一致しています（`sfnn_halfkahm2_1024_15_64_progress8ek` は非相入玉局面のため `sfnn_halfkahm2_1024_15_64_progress8kpabs` と同一の 8 スタック参照値）。
- `sfnn_halfkahm2_threat_1024_15_64_8gp`（499,537 NPS）、`sfnn_halfkahm2txd_768_15_32_k3k3`（GCC 15 LTO `make normal` 1,449,216 NPS）、`p2nnue_halfkahm_1024_15_32_opn_kh`（C++ PGO 配布バイナリ 1,168,283 NPS）はそれぞれの対応 C++ エンジン実測値です。
- `nnue_kp_128x2_32_32`、`sfnn_halfkahm2_threat_1024_32_32_progress8`、および残りの `synn_*` パラメータ構成（`synn_token_256x2_32_32`、`synn_kp_128x2_32_32`、`synn_halfkp_128x2_32_32`、`synn_token_128x2_32_32_pair16_o1_hm`、`synn_token_128x2_32_32_pair16_m8_f2`）は計測ホスト上に学習済み `nn.bin` を常設していないため実モデル NPS 表から除外していますが、`cargo parity` および各構成専用パリティ・SIMD 単体テスト（Native / Node.js WASM SIMD128）で完全一致を検証済みです。

## 探索速度比（Attic 10.0.1 vs C++ 参照 AVX2）

![C++ 参照 AVX2 を基準にした探索速度比](benchmark/attic-vs-yaneuraou.svg)

## 実測 NPS（全 19 構成）

![AVX2 と WASM の実測 NPS](benchmark/nps.svg)

## 高速化前後の比較（同一探索木条件での改善幅および Attic 9.96.1 WASM 比）

FT 出力変換と `find_nnz` の融合、AVX2 / WASM SIMD128 Feature Transformer・疎行列 `fc_0`・`p2nnue`・`sfnn_threat`・`sfnn_txd`・`synn_*`・`hce_*` 専用カーネル、玉移動時の視点別遅延アキュムレータ、および `MovePicker` 指し手オーダリング最適化による改善幅です（10.0.1 内の比較は同一 `FV_SCALE`・同一探索ノード数条件、9.96.1 WASM 比は上表の標準 `FV_SCALE` 実測値と `v9.96.1` 公開計測値との比です）。

| feature（特徴量・ネットワーク構成） | 最適化前 AVX2 | 最適化後 AVX2 | AVX2 改善率 | 最適化前 WASM | 最適化後 WASM | WASM 改善率 | 9.96.1 WASM 比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nnue_kp_256x2_32_32` | 1,976,774 | 2,152,870 | +8.9% | 979,375 | 1,148,079 | +17.2% | +9.3% |
| `nnue_halfkp_128x2_32_32` | — | 2,191,081 | — | 1,242,337 | 1,259,397 | +1.4% | +5.9% |
| `nnue_halfkp_256x2_32_32` | 1,769,498 | 2,050,583 | +15.9% | 972,837 | 1,125,661 | +15.7% | +9.1% |
| `nnue_halfkp_768x2_16_64` | 1,794,624 | 1,827,736 | +1.8% | 991,492 | 1,022,624 | +3.1% | +28.1% |
| `sfnn_halfkahm2_1024_15_64_progress8kpabs` | 1,416,964 | 1,510,932 | +6.6% | 722,702 | 838,921 | +16.1% | +17.7% |
| `sfnn_halfkahm2_2304_15_64_progress8ek` | 1,020,378 | 1,111,052 | +8.9% | 472,489 | 594,734 | +25.9% | +29.1% |
| `sfnn_ka2_2048_8_64_progress8x` | 1,360,158 | 1,379,093 | +1.4% | 726,405 | 735,420 | +1.2% | +21.0% |
| `sfnn_ka2_4096_8_64_progress8x` | 1,001,063 | 1,003,976 | +0.3% | 513,216 | 517,494 | +0.8% | +36.6% |
| `sfnn_halfkahm2_threat_1024_15_64_8gp` | 787,403 | 800,180 | +1.6% | 435,713 | 477,799 | +9.7% | +18.4% |
| `sfnn_halfkahm2txd_768_15_32_k3k3` | 1,447,683 | 1,479,612 | +2.2% | 807,411 | 857,464 | +6.2% | +20.4% |
| `p2nnue_halfkahm_1024_15_32_opn_kh` | 968,136 | 1,014,584 | +4.8% | 391,020 | 647,257 | +65.5% | +110.6% |
| `synn_kp_256x2_32_32` | 1,020,661 | 1,020,979 | +0.0% | 209,766 | 537,096 | +156.0% | — |
| `synn_token_128x2_32_32_pair16` | 1,149,295 | 1,208,307 | +5.1% | 74,995 | 570,886 | +661.2% | — |
| `hce_material_17` | 2,946,046 | 3,516,000 | +19.3% | 1,857,929 | 2,121,151 | +14.2% | — |
| `hce_mobility_107_57` | 873,441 | 2,897,373 | +231.7% | 615,095 | 1,796,198 | +192.0% | — |

## ベンチマーク SVG の自動生成

`scripts/render_benchmark_svg.py` で CSV / TSV / Markdown 表またはベンチマーク JSON から `docs/benchmark/attic-vs-yaneuraou.svg`・`docs/benchmark/nps.svg`（および任意で `docs/benchmark/results.csv`）を再生成できます。

```sh
# docs/benchmark/results.csv（または TSV / Markdown 表テキスト）から SVG を再生成
python3 scripts/render_benchmark_svg.py --input docs/benchmark/results.csv --out-dir docs/benchmark

# ベンチマーク JSON から CSV と SVG を一括生成
python3 scripts/render_benchmark_svg.py \
  --input /tmp/attic-opt/perf_table_v1001.json \
  --ref-json /tmp/attic-opt/perf_yo10_avx2.json \
  --out-dir docs/benchmark \
  --write-csv
```

## LLVM PGO ビルド

`cargo xtask build-pgo` で LLVM IR ベースの PGO ビルドを作成できます（別ホスト向けには `--instrument-only` / `--profile-use` の段階ビルドにも対応）。

```sh
cargo xtask build-pgo --no-default-features --features <feature> --eval-dir <eval-dir>
```

## 互換性

[YaneuraOu 10.00beta 互換の照合結果](yaneuraou-10.md#照合結果)、[21,884 局面の照合結果（9.96.1 時点）](compatibility.md#avx2)
