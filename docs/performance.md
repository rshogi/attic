# パフォーマンス（Attic 10.0.1）

Attic 10.0.1 のネイティブ AVX2（PGO ビルド）と WebAssembly SIMD128 の実測結果です。

## 計測条件

ウォームアップ後、[局面集](../tests/fixtures/yaneuraou-parity/positions-ordered.tsv)の先頭96局面を各1回、`Threads=1`、`USI_Hash=64`（64 MiB）、`BookFile=no_book`、`go nodes 100000` で探索しました。NPS は実際に探索した総ノード数を合計探索時間で割った値です。平均秒は1局面あたりの探索時間です。

8構成で Attic AVX2（PGO あり）と YaneuraOu 10.00beta（`78b7d6e7`、AVX2、g++ 11.4、PGO なし）を同じコアで交互に実行しました。表は1回目の測定値です。再測定でも各エンジンの探索結果は再現しましたが、両者の最善手は768件中23件で異なりました。WASM SIMD128 は別に測定しました。`—` は測定値がない箇所です。

## 特徴量・ネットワーク構成別パフォーマンス一覧（全 20 実測構成）

各行の構成名は `crates/attic-eval/Cargo.toml` の Cargo feature 名（ネイティブ成果物および `@rshogi/attic-wasm-<feature>` と共通の特徴量＋ネットワーク構成名）です。C++ 参照 AVX2 比は平均探索時間の逆数比（`参照平均秒 / Attic平均秒`）です。

| feature（特徴量・ネットワーク構成） | FV_SCALE | Attic 10.0.1 AVX2 NPS | AVX2 平均秒 | Attic 10.0.1 WASM NPS | WASM 平均秒 | WASM / AVX2 | C++ 参照 AVX2 NPS | Attic AVX2 / 参照 | Attic WASM / 参照 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nnue_kp_256x2_32_32` | 16 | 542,372 | 0.1844s | 460,567 | 0.2172s | 0.85× | 433,401 | 1.25× | 1.06× |
| `nnue_halfkp_128x2_32_32` | 16 | 885,036 | 0.1130s | 488,878 | 0.2046s | 0.55× | 732,331 | 1.21× | 0.67× |
| `nnue_halfkp_256x2_32_32` | 16 | 792,999 | 0.1262s | 395,397 | 0.2530s | 0.50× | 630,681 | 1.26× | 0.63× |
| `nnue_halfkp_768x2_16_64` | 16 | 553,017 | 0.1809s | 376,333 | 0.2658s | 0.68× | 395,262 | 1.40× | 0.95× |
| `sfnn_halfkahm2_1024_15_64_progress8kpabs` | 16 | 595,832 | 0.1679s | 338,650 | 0.2954s | 0.57× | 391,016 | 1.52× | 0.87× |
| `sfnn_halfkahm2_1024_15_64_progress8ek` † | 28 | 1,514,740 | 0.6611s | 834,373 | 1.1997s | 0.55× | 983,812 | 1.54× | 0.85× |
| `sfnn_halfkahm2_1536_15_32_k3k3` † | 16 | 1,043,586 | 0.9595s | 531,943 | 1.8817s | 0.51× | 642,094 | 1.63× | 0.83× |
| `sfnn_halfkahm2_2304_15_64_progress8ek` | 16 | 473,476 | 0.2113s | 251,579 | 0.3977s | 0.53× | 255,111 | 1.86× | 0.99× |
| `sfnn_ka2_2048_8_64_progress8x` | 24 | 528,051 | 0.1895s | 299,992 | 0.3335s | 0.57× | 283,394 | 1.86× | 1.06× |
| `sfnn_ka2_4096_8_64_progress8x` | 24 | 405,559 | 0.2467s | 219,650 | 0.4555s | 0.54× | 174,875 | 2.32× | 1.26× |
| `sfnn_halfkahm2_threat_1024_15_64_8gp` | 26 | 273,718 | 0.3655s | 161,664 | 0.6188s | 0.59× | — | — | — |
| `sfnn_halfkahm2_threat_1024_32_32_progress8` | 28 | 376,700 | 0.2656s | 198,868 | 0.5032s | 0.53× | — | — | — |
| `sfnn_halfkahm2txd_768_15_32_k3k3` | 24 | 475,631 | 0.2103s | — | — | — | — | — | — |
| `p2nnue_halfkahm_1024_15_32_opn_kh` | 28 | 443,686 | 0.2255s | 223,388 | 0.4479s | 0.50× | — | — | — |
| `synn_kp_256x2_32_32` † | 16 | 1,020,979 | 0.9804s | 537,096 | 1.8633s | 0.53× | — | — | — |
| `synn_token_128x2_32_32` † | 16 | 1,250,881 | 0.8005s | 645,894 | 1.5496s | 0.52× | — | — | — |
| `synn_token_128x2_32_32_pair16` † | 16 | 1,208,307 | 0.8286s | 570,886 | 1.7533s | 0.47× | — | — | — |
| `synn_token_128x2_32_32_pair16_o1` † | 16 | 1,451,978 | 0.6897s | 576,205 | 1.7369s | 0.40× | — | — | — |
| `hce_material_17` | 16 | 1,212,262 | 0.0825s | 748,916 | 0.1336s | 0.62× | — | — | — |
| `hce_mobility_107_57` | 16 | 877,981 | 0.1140s | 671,786 | 0.1489s | 0.77× | — | — | — |

† は過去の計測値です（単一局面を `go nodes 1000000` で 10 回、`USI_Hash=16`）。† の行の参照欄も当時の YaneuraOu 10.00beta の値です。条件が異なるため、† のない行とは比較できません。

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
