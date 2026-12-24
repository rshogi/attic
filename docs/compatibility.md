# YaneuraOu 9.96 との互換性（9.96.1 の照合結果）

> **再発行版の v9.96.1**: 標準の評価構成は、この 9.96 互換の探索を使います。
> `halfkahm2_threat_1024_32_32_progress8` は [10.00beta の探索](yaneuraou-10.md) 固定です。
> 以下の表は当初の v9.96.1 の照合結果を当時の構成名のまま残したもので、再発行版では測り直していません。表にない構成は 9.96 との照合をしていません。
> Rijin 1.0 と p2shogi v9 の節は、`halfkahm2txd_768_15_32_k3k3` と `halfkahm_1024_15_32_opn_kh` の独立プロファイルの照合結果です。

## 進行度構成の層スタック数

標準の 9.96 探索では、`nn.bin` の層スタック数を次のように扱います。

| 構成 | 読み込める層スタック数 |
|---|---|
| `progress8kpabs` | 9 層ちょうど。8 層に切ったファイルは拒否します |
| `progress8ek` | 9 層（9 層目は相入玉用）、または `LayerStack=9` を宣言していない 8 層 |

比較対象は [YaneuraOu V9.96](https://github.com/yaneurao/YaneuraOu/commit/b707119bbeeeb1972806c3371545d6056b30e061)（`b707119b`）です。派生エンジン向けのネットワーク（Rijin 1.0・p2shogi v9）は、それぞれの配布バイナリ／ソースを基準に照合しています。

- YaneuraOuは `make normal`
- Attic の `ref_check_time` は有効、`quick-draw` は無効
- 千日手は同一局面の4回目で判定

```sh
cargo build --release -p attic --no-default-features --features <shape>,ref_check_time
```

- 1スレッド、置換表16 MiB、`go nodes 10000`
- [21,884局面](../tests/fixtures/yaneuraou-parity/)（探索照合は相手玉に王手がかかっている不正局面 1,651 局面を除いた 20,233 局面）。評価設定は両エンジンで統一
- 探索結果は `time`、`nps`、`hashfull` を除く全 `info depth` 行と `bestmove` を比較

## AVX2

| ネットワーク | 静的評価 | 探索結果 |
|---|---:|---:|
| `nnue_kp_256x2_32_32` | 21,884/21,884 (100%) | 20,233/20,233 (100%) |
| `nnue_halfkp_128x2_32_32` | 21,884/21,884 (100%) | 20,233/20,233 (100%) |
| `nnue_halfkp_256x2_32_32` | 21,884/21,884 (100%) | 20,233/20,233 (100%) |
| `nnue_halfkp_768x2_16_64` | 21,884/21,884 (100%) | 20,233/20,233 (100%) |
| `sfnn_halfkahm2_1024_15_64_progress8kpabs` | 21,884/21,884 (100%) | 20,233/20,233 (100%) |
| `sfnn_halfkahm2_2304_15_64_progress8` | 21,884/21,884 (100%) | 20,233/20,233 (100%) |
| `sfnn_halfkahm2_threat_1024_15_64_8gp` | 21,884/21,884 (100%) | 20,233/20,233 (100%) |
| `sfnn_ka2_2048_8_64_progress8x` | 21,884/21,884 (100%) | 20,233/20,233 (100%) |
| `sfnn_ka2_4096_8_64_progress8x` | 21,884/21,884 (100%) | 20,233/20,233 (100%) |
| `sfnn_halfkahm2txd_768_15_32_k3k3` ¹ | 21,884/21,884 (100%) | 16,384/16,384 (100%) |
| `p2nnue_halfkahm_1024_15_32_opn_kh` ² | 9,872/9,872 (100%) | 60/60 (100%) |

- ¹ Rijin 1.0（配布版 `rijin_1_0`）との照合結果です。通常対局局面 16,384 局面（`sfens-16384.tsv`）で全一致（C++ 側の `#elif defined(ENG_QDECAY)` による `extract_ponder_from_tt` 欠落を除く）。合成プローブを含む全 20,233 局面でも 20,144/20,233 (99.56%) 一致（残り 89 局面は行き所のない歩を含む合成局面）。
- ² p2shogi v9（YaneuraOu 9.40 ベース）との照合結果です。静的評価は全 8 バケット（序盤ネット 2,354 局面・メインネット 7,518 局面・差分更新 71,670 局面・ブレンド 519 局面）で 0 cp 差、探索は `go depth 8` / `go depth 14` 各 60/60 局面および連続 `go` 47/47 局面で一致、時間制御も 45/45 予算条件で一致を確認しています。

## WASM

| ネットワーク | 静的評価 | 探索結果 |
|---|---:|---:|
| `nnue_kp_256x2_32_32` | - | - |
| `nnue_halfkp_128x2_32_32` | - | - |
| `nnue_halfkp_256x2_32_32` | - | - |
| `nnue_halfkp_768x2_16_64` | - | - |
| `sfnn_halfkahm2_1024_15_64_progress8kpabs` | - | - |
| `sfnn_halfkahm2_2304_15_64_progress8` | - | - |
| `sfnn_halfkahm2_threat_1024_15_64_8gp` | - | - |
| `sfnn_ka2_2048_8_64_progress8x` | - | - |
| `sfnn_ka2_4096_8_64_progress8x` | - | - |
| `sfnn_halfkahm2txd_768_15_32_k3k3` | - | - |
| `p2nnue_halfkahm_1024_15_32_opn_kh` | - | - |

## 評価関数別のチューニング

### `sfnn_halfkahm2_2304_15_64_progress8`

このネットワークでは、専用互換ブランチで NAGISA V4 が採用しているパフォーマンスチューニングを行っています。

- 探索係数と指し手の採点
- 千日手判定
- 置換表の構成

[NAGISA V4](https://github.com/keinoda/YaneuraOu/releases/tag/nagisa-v4) · [調整内容（PR #66）](https://github.com/rshogi/attic/pull/66)

### `sfnn_halfkahm2_threat_1024_15_64_8gp`

このネットワークでは、Sirius が採用している評価パラメータに合わせています。

- 進行度による層スタックの選択
- 層スタックの境界での補間

[Sirius](https://yfamate.booth.pm/items/9158204) · [調整内容（PR #51）](https://github.com/rshogi/attic/pull/51)

### `sfnn_halfkahm2txd_768_15_32_k3k3`

このネットワークでは、Rijin 1.0（YaneuraOu 10 ベース）の評価関数・探索パラメータに合わせています。

- ThreatProfile 10（`--threat-defended`・幅 256）の threat 特徴と 3×3 王位置バケット
- SPSA 調整された探索係数・履歴初期値・LMR・QuietDecay・YaneuraOu 10 の探索変更点

[Rijin 1.0](https://github.com/yaneurao/YaneuraOu) · [調整内容（PR #76）](https://github.com/rshogi/attic/pull/76)

### `p2nnue_halfkahm_1024_15_32_opn_kh`

このネットワークでは、p2shogi v9（YaneuraOu 9.40 ベース）の評価関数・探索・時間制御に合わせています。

- メインネット（HalfKA_hm + PSQT + Threat + KH）と序盤ネット（`opn.bin`）および進行度ブレンド
- バケット別 `FV_SCALE`・オフセットテーブル切替・SPSA 探索係数・YaneuraOu 9.40 互換の置換表・千日手・時間制御

[p2shogi v9](https://github.com/pekoshi/p2shogi/releases/tag/v9) · [調整内容（PR #80）](https://github.com/rshogi/attic/pull/80)
