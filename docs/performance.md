# パフォーマンス（Attic 10.0.3 / KIOU 評価関数）

Intel Core Ultra 7 265KF（論理 CPU 7・1 スレッド固定）で Attic 10.0.3 を実行し、KIOU の新旧 2 種類の評価関数で探索速度を測定しました。

| KIOU アセット | feature | FV_SCALE | AVX2 NPS | AVX2 平均秒 | WASM NPS | WASM 平均秒 | WASM / AVX2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `asset-10.0` / `11.0` | `aonly_1024_i8_progress8` | 16 | 1,659,668 | 0.6034s | 827,007 | 1.2102s | 0.50× |
| `asset-3.0`〜`9.0` | `nnue_halfkp_128x2_32_32` | 16 | 2,227,156 | 0.4496s | 1,424,246 | 0.7031s | 0.64× |

- 条件: 下記 10.0.1 の[計測条件](#計測条件)と同じハーネス・設定・局面（ウォームアップ 1 回、`go nodes 1000000` × 10 回）。NPS と秒は 10 回の平均です。
- ビルド: ネイティブは `--release --no-default-features`（`target-cpu=native`、non-PGO）、WASM は `scripts/build-wasm.sh`（Emscripten 7.0.1 / Node.js 24.19.0）。
- パリティ: 各モデルで AVX2 と WASM の `nodes`・`score`・`bestmove` が一致しました。
  - `aonly_1024_i8_progress8`: 1,000,236 nodes / `cp 90` / `1c1d`
  - `nnue_halfkp_128x2_32_32`: 1,000,188 nodes / `cp -2` / `7b6b`
- A-only の WASM 版は SIMD128 専用カーネルの導入により、同条件の `9f03cd1`（293,601 NPS、平均 3.4075 秒）から約 2.82 倍に高速化しました。
- 新形式は C++ 版との比較を行っていません。
- 生データ: [kiou-10.0.3.csv](benchmark/kiou-10.0.3.csv)

## ネットワーク別の実測 NPS（AVX2 / WASM）

![KIOU の A-only と HalfKP の平均 NPS。A-only は AVX2 が 1,659,668、WASM が 827,007、HalfKP は AVX2 が 2,227,156、WASM が 1,424,246](benchmark/kiou-10.0.3-nps.svg)

## AVX2 に対する WASM の速度比

同じネットワークの WASM 平均 NPS を AVX2 平均 NPS で割った値です。下の YaneuraOu との過去の比較とは基準が異なります。

![同じネットワークの AVX2 を 1.00 倍とした WASM の速度比。A-only は 0.50 倍、HalfKP は 0.64 倍](benchmark/kiou-10.0.3-wasm-ratio.svg)

グラフは、リポジトリルートで次のコマンドを実行すると再生成できます。

```sh
python3 scripts/render_kiou_benchmark.py
```

## A-only 推論単体の速度（AVX2）

探索 NPS ではなく、[`aonly_bench`](aonly.md#ベンチマーク) で測った評価 1 回あたりの時間の中央値です（199 局面、48 手、15 ラウンド、seed 1）。倍率は各行のスカラー全計算が基準です。静的局面以外の時間には、指し手の適用・取り消しを含みます。モデルの SHA-256 は `787739972eabb5a1c42c471d178ac0c97b688dce35c72b4291e7e1eeefa9786f` です。

| 負荷 | スカラー全計算 | AVX2 全計算 | 高速化 | AVX2 + 遅延差分更新 | 高速化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 静的局面 | 3,416.9 ns | 1,288.1 ns | 2.65× | — | — |
| 毎手評価 | 3,468.0 ns | 1,311.8 ns | 2.64× | 426.0 ns | 8.14× |
| 4 手ごとに評価 | 3,649.5 ns | 1,494.8 ns | 2.44× | 964.7 ns | 3.78× |
| 探索模擬（各手で子 8 局面） | 3,458.4 ns | 1,295.8 ns | 2.67× | 507.5 ns | 6.81× |

「AVX2 + 遅延差分更新」の倍率は SIMD 化と差分更新を合わせた効果です。これらの倍率は探索 NPS の向上率ではありません。

---

# パフォーマンス（Attic 10.0.1 / 9.96.1 vs YaneuraOu 10.00beta / 9.96）

Intel Core Ultra 7 265KF（論理 CPU 7・P コア 1 スレッド固定）における Attic 10.0.1・Attic 9.96.1・YaneuraOu 10.00beta・YaneuraOu 9.96 の統一条件実測結果です。

## 計測条件

- CPU: Intel Core Ultra 7 265KF 論理 CPU 7（`taskset -c 7`）
- ネイティブビルド: Attic は `cargo build --release`（`-C target-cpu=native`、non-PGO）、WASM は `scripts/build-wasm.sh <feature>`（Emscripten 7.0.1 / Node.js 24.19.0、SIMD128）
- 探索条件: ウォームアップ 1 回の後、毎回 `usinewgame` と `isready` を送ってから同一局面を `Threads=1`、`USI_Hash=16`（16 MiB）、`BookFile=no_book`、`go nodes 1000000` で 10 回計測
- 計測局面: `sfen +B4g1nl/2g2k3/ppnppsbpp/4r1p2/5p2P/3S2P2/PPPPPP1P1/2GS2S2/LN2KG1NL w Lrp 32`
- パリティ確認: Attic 10.0.1 の全 14 構成でネイティブ AVX2 と WASM SIMD128 の `nodes`・`score`・`bestmove` が完全一致。YaneuraOu 10.00beta 共通 9 構成（`ref_check_time` 付き）では `positions-ordered.tsv` 検索対象全 **20,233 局面 × 9 構成 = 182,097 / 182,097 局面**（`go nodes 10000`）および `cargo parity all`（10 構成 × 128 局面 = 1,280 / 1,280）で完全一致しています。YaneuraOu 側の 20,233 局面ゴールデンは [tests/fixtures/yaneuraou-parity-golden/](../tests/fixtures/yaneuraou-parity-golden/) に保存しています。

## 特徴量・ネットワーク構成別パフォーマンス一覧（全 14 実測構成・Attic 10.0.1）

各行の構成名は `crates/attic-eval/Cargo.toml` の Cargo feature 名（ネイティブ成果物および `@rshogi/attic-wasm-<feature>` と共通の特徴量＋ネットワーク構成名）です。C++ 参照 AVX2 比は平均探索時間の逆数比（`参照平均秒 / Attic平均秒`）です。

| feature（特徴量・ネットワーク構成） | FV_SCALE | Attic 10.0.1 AVX2 NPS | AVX2 平均秒 | Attic 10.0.1 WASM NPS | WASM 平均秒 | WASM / AVX2 | C++ 参照 AVX2 NPS | Attic AVX2 / 参照 | Attic WASM / 参照 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nnue_kp_256x2_32_32` | 16 | 2,161,286 | 0.4638s | 1,309,658 | 0.7645s | 0.61× | 1,592,990 | 1.36× | 0.82× |
| `nnue_halfkp_128x2_32_32` | 16 | 2,229,121 | 0.4496s | 1,430,915 | 0.6996s | 0.64× | 1,808,979 | 1.23× | 0.79× |
| `nnue_halfkp_256x2_32_32` | 16 | 2,057,740 | 0.4870s | 1,263,548 | 0.7926s | 0.61× | 1,582,108 | 1.30× | 0.80× |
| `nnue_halfkp_768x2_16_64` | 16 | 1,799,778 | 0.5565s | 1,096,389 | 0.9130s | 0.61× | 1,226,576 | 1.47× | 0.89× |
| `sfnn_halfkahm2_1024_15_64_progress8kpabs` | 16 | 1,574,686 | 0.6358s | 919,021 | 1.0889s | 0.58× | 984,210 | 1.60× | 0.93× |
| `sfnn_halfkahm2_1024_15_64_progress8ek` | 16 | 1,564,597 | 0.6399s | 919,012 | 1.0890s | 0.59× | 984,210 | 1.59× | 0.93× |
| `sfnn_halfkahm2_1536_15_32_k3k3` | 16 | 1,046,869 | 0.9565s | 542,499 | 1.8450s | 0.52× | 639,522 | 1.64× | 0.85× |
| `sfnn_halfkahm2_2304_15_64_progress8ek` | 16 | 1,141,093 | 0.8772s | 639,862 | 1.5640s | 0.56× | 594,648 | 1.92× | 1.08× |
| `sfnn_ka2_2048_8_64_progress8x` | 16 | 1,403,870 | 0.7132s | 791,649 | 1.2642s | 0.56× | 679,454 | 2.06× | 1.16× |
| `sfnn_ka2_4096_8_64_progress8x` | 16 | 1,038,916 | 0.9634s | 552,303 | 1.8113s | 0.53× | 414,927 | 2.50× | 1.33× |
| `sfnn_halfkahm2_threat_1024_15_64_8gp` | 26 | 899,296 | 1.1131s | 541,431 | 1.8483s | 0.60× | 621,811 | 1.45× | 0.87× |
| `sfnn_halfkahm2_threat_1024_32_32_progress8` | 28 | 943,153 | 1.0613s | 558,986 | 1.7905s | 0.59× | — | — | — |
| `sfnn_halfkahm2txd_768_15_32_k3k3` | 24 | 1,465,103 | 0.6835s | 891,412 | 1.1226s | 0.61× | 1,412,596 | 1.04× | 0.63× |
| `p2nnue_halfkahm_1024_15_32_opn_kh` | 28 | 1,006,416 | 0.9945s | 645,052 | 1.5512s | 0.64× | 1,166,785 | 0.86× | 0.55× |

- C++ 参照 AVX2 は、YaneuraOu 10.00beta 共通 10 構成（`sfnn_halfkahm2_1024_15_64_progress8ek` は非相入玉局面のため `progress8kpabs` と同一参照）、`sfnn_halfkahm2_threat_1024_15_64_8gp`（YaneuraOu 9.96 Sirius）、`sfnn_halfkahm2txd_768_15_32_k3k3`（YaneuraOu 9.96 BulletOu / Rijin）、`p2nnue_halfkahm_1024_15_32_opn_kh`（p2shogi v9 C++ PGO）を同一 265KF CPU 7・同一 `FV_SCALE` で計測した値です。

## 4 系統比較（Attic 10.0.1 / YaneuraOu 10.00beta / Attic 9.96.1 / YaneuraOu 9.96）

同一環境（Intel Core Ultra 7 265KF 論理 CPU 7・`go nodes 1000000` × 10 回・non-PGO）での AVX2 NPS 比較です。生データは [results.csv](benchmark/results.csv) および [results-996.csv](benchmark/results-996.csv) にあります。

| feature（特徴量・ネットワーク構成） | Attic 10.0.1 AVX2 | YaneuraOu 10.00beta AVX2 | 10.0.1 / YO10 | Attic 9.96.1 AVX2 | YaneuraOu 9.96 AVX2 | 9.96.1 / YO9.96 | 10.0.1 / 9.96.1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nnue_kp_256x2_32_32` | 2,161,286 | 1,592,990 | 1.36× | 2,318,921 | 1,944,389* | 1.19× | 0.93× |
| `nnue_halfkp_128x2_32_32` | 2,229,121 | 1,808,979 | 1.23× | 2,318,269 | 2,196,773* | 1.05× | 0.96× |
| `nnue_halfkp_256x2_32_32` | 2,057,740 | 1,582,108 | 1.30× | 2,068,421 | 1,891,111* | 1.09× | 0.99× |
| `nnue_halfkp_768x2_16_64` | 1,799,778 | 1,226,576 | 1.47× | 1,760,634 | 1,294,996* | 1.36× | 1.02× |
| `sfnn_halfkahm2_1024_15_64_progress8kpabs` | 1,574,686 | 984,210 | 1.60× | 1,440,182 | 1,047,244 | 1.37× | 1.09× |
| `sfnn_halfkahm2_1024_15_64_progress8ek` | 1,564,597 | 984,210 | 1.59× | 1,121,922 | 1,047,244 | 1.03× | 1.45× |
| `sfnn_halfkahm2_1536_15_32_k3k3` | 1,046,869 | 639,522 | 1.64× | 1,046,079 | — | — | 1.00× |
| `sfnn_halfkahm2_2304_15_64_progress8ek` | 1,141,093 | 594,648 | 1.92× | 550,808 | 622,907 | 0.84× | 2.17× |
| `sfnn_ka2_2048_8_64_progress8x` | 1,403,870 | 679,454 | 2.06× | 1,115,977 | 713,607 | 1.47× | 1.34× |
| `sfnn_ka2_4096_8_64_progress8x` | 1,038,916 | 414,927 | 2.50× | 453,238 | 384,305 | 1.24× | 2.29× |
| `sfnn_halfkahm2_threat_1024_15_64_8gp` | 899,296 | — | — | 696,992 | 618,581 | 1.04× | 1.40× |
| `sfnn_halfkahm2_threat_1024_32_32_progress8` | 943,153 | — | — | — | — | — | — |
| `sfnn_halfkahm2txd_768_15_32_k3k3` | 1,465,103 | — | — | 1,334,318 | 1,313,821 | 1.01× | 1.10× |
| `p2nnue_halfkahm_1024_15_32_opn_kh` | 1,006,416 | — | — | 763,312 | 1,130,027 | 0.68× | 1.32× |

`*` は同一環境（265KF 論理 CPU 7・同一局面・`go nodes 1000000` × 10 回）で記録済みの YaneuraOu 9.96 参照値（`v9.96.1` タグ時点の `results.csv`）です。

## 探索速度比（YaneuraOu AVX2 を 1.00 倍とした場合）

![YaneuraOu AVX2 を基準にした探索速度比](benchmark/attic-vs-yaneuraou-ratio.svg)

## 実測 NPS

![ネットワーク別の YaneuraOu AVX2、Attic AVX2、Attic WASM の NPS](benchmark/attic-vs-yaneuraou-nps.svg)

## LLVM PGO ビルド

`cargo xtask build-pgo` で LLVM IR ベースの PGO ビルドを作成できます（別ホスト向けには `--instrument-only` / `--profile-use` の段階ビルドにも対応）。

```sh
cargo xtask build-pgo --no-default-features --features <feature> --eval-dir <eval-dir>
```

## 互換性

[YaneuraOu 10.00beta 互換の照合結果](yaneuraou-10.md#照合結果)、[21,884 局面の照合結果（9.96.1 時点）](compatibility.md#avx2)
