# パフォーマンス

> **注**: 以下の計測値と図は Attic 9.96.1 / 9.96.0 のものです。v10.0.0（10.00beta 互換の探索）の値ではなく、当時のまま残しています。9.96.1 のバイナリは [v9.96.1 のリリース](https://github.com/rshogi/attic/releases/tag/v9.96.1) にあります。

- CPU は Intel Core Ultra 7 265KF の P コア1つ（論理 CPU 7）
- スレッド数 1、置換表 16 MiB、定跡無効
- 同一局面を各ビルドで10回計測
- 評価ファイル読み込み後、`go nodes 1000000` から `bestmove` までを計測

計測局面

```text
sfen +B4g1nl/2g2k3/ppnppsbpp/4r1p2/5p2P/3S2P2/PPPPPP1P1/2GS2S2/LN2KG1NL w Lrp 32
```

## 探索速度比（Attic 9.96.1 vs YaneuraOu）

Linux AVX2（`cargo xtask build-pgo` による LLVM PGO ビルド）とブラウザ向けスレッド対応 WASM SIMD128（Node.js 実行）の測定結果です。各ネットワークで **YaneuraOu AVX2 を 1.00×** とし、その平均探索時間を各ビルドの平均探索時間で割っています。

- `sfnn_halfkahm2txd_768_15_32_k3k3`（Rijin 1.0）の基準は同環境 GCC 15 LTO `make normal`（1,449,216 nps）。配布版 `rijin_1_0`（1,401,236 nps）比では **+4.0%** です。
- `p2nnue_halfkahm_1024_15_32_opn_kh`（p2shogi v9）の基準は配布版 `p2shogi v9` C++ PGO バイナリ（1,168,283 nps）です。

![YaneuraOu AVX2 を基準にした探索速度比](benchmark/attic-vs-yaneuraou.svg)

## NPS

各回の最後にエンジンが出力した `nps` の平均です。

![AVX2 と WASM の実測 NPS](benchmark/nps.svg)

## Attic 9.96.0 からの高速化（Attic 同士の比較）

Attic 9.96.0 公開時の実測値（AVX2 は `7cac203`、WASM は公開版 `wasm-v9.96.0-1`）と、9.96.1（疎入力 SIMD `fc_0`・遅延アキュムレータ・プリフェッチ・LLVM PGO・WASM SIMD128 最適化）の比較です。

![Attic 9.96.0 vs Attic 9.96.1 の NPS 比較](benchmark/attic-996-vs-9961.svg)

## LLVM PGO ビルド

`cargo xtask build-pgo` で LLVM IR ベースの PGO ビルドを作成できます（別ホスト向けには `--instrument-only` / `--profile-use` の段階ビルドにも対応）。

```sh
cargo xtask build-pgo --features <shape> --eval-dir <eval-dir>
```

AMD EPYC 7742（Zen2、`target-cpu=znver2`、12 局面 × `go nodes 1000000`・1 スレッド）では命令キャッシュと分岐予測の恩恵がさらに大きく、`sfnn_halfkahm2txd_768_15_32_k3k3` は non-PGO（534,626 nps）から LLVM PGO で **604,994 nps（+13.2%）** に達し、配布版 `rijin_1_0`（578,214 nps）を +4.6% 上回ります。

## 互換性

[21,884局面の照合結果（9.96.1 時点）](compatibility.md#avx2)、[10.00beta 互換の照合結果](yaneuraou-10.md#照合結果)
