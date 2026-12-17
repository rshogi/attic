# パフォーマンス

- CPU は Intel Core Ultra 7 265KF の P コア1つ（論理 CPU 7）
- スレッド数 1、置換表 16 MiB、定跡無効
- 同一局面を各ビルドで10回計測
- 評価ファイル読み込み後、`go nodes 1000000` から `bestmove` までを計測

計測局面

```text
sfen +B4g1nl/2g2k3/ppnppsbpp/4r1p2/5p2P/3S2P2/PPPPPP1P1/2GS2S2/LN2KG1NL w Lrp 32
```

## 探索速度比

Linux AVX2 と WASM SIMD128 の測定結果です。各ネットワークで **YaneuraOu AVX2 を 1.00×** とし、その平均探索時間を各ビルドの平均探索時間で割っています（`p2nnue_halfkahm_1024_15_32_opn_kh` の基準は配布版 `p2shogi v9` C++ PGO バイナリです）。

![YaneuraOu AVX2 を基準にした探索速度比](benchmark/attic-vs-yaneuraou.svg)

## NPS

各回の最後にエンジンが出力した `nps` の平均です。

![AVX2 と WASM の実測 NPS](benchmark/nps.svg)

## Attic 9.96.0 からの高速化（Attic 同士の比較）

Attic 9.96.0 公開時の AVX2 実測値（`7cac203`）と、9.96.1（疎入力 SIMD `fc_0`・遅延アキュムレータ・プリフェッチ・LLVM PGO）の比較です。

| ネットワーク | Attic 9.96.0 | Attic 9.96.1 (non-PGO) | 9.96.0 比 | Attic 9.96.1 (LLVM PGO) | 9.96.0 比 (PGO) |
|---|---:|---:|---:|---:|---:|
| `nnue_kp_256x2_32_32` | 2,194,193 | 2,318,008 | +5.6% | 2,412,220 | +9.9% |
| `nnue_halfkp_128x2_32_32` | 2,206,727 | 2,310,299 | +4.7% | 2,442,208 | +10.7% |
| `nnue_halfkp_256x2_32_32` | 1,969,655 | 2,075,431 | +5.4% | 2,178,385 | +10.6% |
| `nnue_halfkp_768x2_16_64` | 1,547,879 | 1,719,411 | +11.1% | 1,822,055 | +17.7% |
| `sfnn_halfkahm2_1024_15_64_progress8kpabs` | 1,455,391 | 1,448,611 | -0.5% | 1,527,795 | +5.0% |
| `sfnn_halfkahm2_2304_15_64_progress8ek` | 1,006,362 | 1,020,707 | +1.4% | 1,054,026 | +4.7% |
| `sfnn_ka2_2048_8_64_progress8x` | 1,290,691 | 1,200,892 | -7.0% | 1,228,540 | -4.8% |
| `sfnn_ka2_4096_8_64_progress8x` | 844,961 | 853,185 | +1.0% | 870,304 | +3.0% |
| `sfnn_halfkahm2_threat_1024_15_64_8gp` | 669,169 | 772,600 | +15.5% | 798,252 | +19.3% |

## LLVM PGO

`cargo xtask build-pgo` で LLVM IR ベースの PGO ビルドを作成できます（別ホスト向けには `--instrument-only` / `--profile-use` の段階ビルドにも対応）。

```sh
cargo xtask build-pgo --features <shape> --eval-dir <eval-dir>
```

同一局面・同一条件（Intel Core Ultra 7 265KF・論理 CPU 7、`go nodes 1000000` × 10 回）での non-PGO と LLVM PGO の比較です。全 11 ネットワークで `+2.0%〜+5.9%` 高速化し、YaneuraOu 系 10 ネットワークすべてで `YaneuraOu AVX2 (make normal)` 以上に達します。

| ネットワーク | 基準エンジン AVX2 | Attic AVX2 (non-PGO) | Attic AVX2 (LLVM PGO) | PGO 向上率 | 基準比 (PGO) |
|---|---:|---:|---:|---:|---:|
| `nnue_kp_256x2_32_32` | 1,944,389 | 2,318,008 | 2,412,220 | +4.00% | 1.24× |
| `nnue_halfkp_128x2_32_32` | 2,196,773 | 2,310,299 | 2,442,208 | +5.68% | 1.11× |
| `nnue_halfkp_256x2_32_32` | 1,891,111 | 2,075,431 | 2,178,385 | +4.97% | 1.15× |
| `nnue_halfkp_768x2_16_64` | 1,294,996 | 1,719,411 | 1,822,055 | +5.93% | 1.41× |
| `sfnn_halfkahm2_1024_15_64_progress8kpabs` | 1,486,422 | 1,448,611 | 1,527,795 | +5.46% | 1.03× |
| `sfnn_halfkahm2_2304_15_64_progress8ek` | 1,058,185 | 1,020,707 | 1,054,026 | +3.28% | 1.00× |
| `sfnn_ka2_2048_8_64_progress8x` | 866,474 | 1,200,892 | 1,228,540 | +2.26% | 1.42× |
| `sfnn_ka2_4096_8_64_progress8x` | 513,872 | 853,185 | 870,304 | +2.00% | 1.69× |
| `sfnn_halfkahm2_threat_1024_15_64_8gp` | 499,537 | 772,600 | 798,252 | +3.30% | 1.66× |
| `sfnn_halfkahm2txd_768_15_32_k3k3` ¹ | 1,449,216 | 1,387,768 | 1,457,541 | +5.03% | 1.01× |
| `p2nnue_halfkahm_1024_15_32_opn_kh` ² | 1,168,283 | 790,010 | 806,970 | +2.15% | 0.69× |

- ¹ `sfnn_halfkahm2txd_768_15_32_k3k3`（Rijin 1.0）の基準は同環境 GCC 15 LTO `make normal`（1,449,216 nps）。配布版 `rijin_1_0`（1,401,236 nps）比では LLVM PGO で **+4.0%** です。
- ² `p2nnue_halfkahm_1024_15_32_opn_kh`（p2shogi v9）の基準は配布版 `p2shogi v9` C++ PGO バイナリ（1,168,283 nps）です。

AMD EPYC 7742（Zen2、`target-cpu=znver2`、12 局面 × `go nodes 1000000`・1 スレッド）では命令キャッシュと分岐予測の恩恵がさらに大きく、`sfnn_halfkahm2txd_768_15_32_k3k3` は non-PGO（534,626 nps）から LLVM PGO で **604,994 nps（+13.2%）** に達し、配布版 `rijin_1_0`（578,214 nps）を +4.6% 上回ります。

## 互換性

[21,884局面の照合結果](compatibility.md#avx2)
