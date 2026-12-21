# YaneuraOu 10.00beta 互換

対象は [78b7d6e7](https://github.com/yaneurao/YaneuraOu/commit/78b7d6e75052648aae72de78826a313a47092ce2) です。
v10.0.0 から、通常の評価構成はすべてこの 10.00beta 互換の探索が既定です。別途 `yo10` を指定する必要はありません。
探索定数、枝刈り、手の順序、履歴、局面キー、進行度による評価層の選択が 10.00beta のものになり、USI の名前は `Attic 10.00beta` です。

- 対象の評価構成: SFNN、NNUE、SYNN、HCE の通常の構成（下の「検証対象」の 10 構成を含む）。
- 対象外: Rijin 1.0（`sfnn_halfkahm2txd_768_15_32_k3k3`）と p2shogi v9（`p2nnue_halfkahm_1024_15_32_opn_kh`）は、これまでどおり専用の探索設定を持つ独立したプロファイルです。
- 旧 9.96.1 は [v9.96.1 のリリース](https://github.com/rshogi/attic/releases/tag/v9.96.1) のビルド済みバイナリで利用できます。9.96 との照合結果は [compatibility.md](compatibility.md) に、当時のまま残しています。

## KP256 での再現手順

上流の `source` で以下を実行します。

```sh
make normal YANEURAOU_EDITION=YANEURAOU_ENGINE_NNUE_KP256 COMPILER=g++ TARGET_CPU=AVX2 PYTHON=python3
```

Attic のルートで、`YO` に上流の実行ファイル、`EVAL` に同じ `nn.bin` を置いたディレクトリを指定します。

```sh
features=nnue_kp_256x2_32_32,ref_check_time
cargo build --release -p attic --no-default-features --features "$features"
cargo build --release -p attic-search --example parity_eval --no-default-features --features "$features"
python3 scripts/yaneuraou_parity.py --reference "$YO" --attic target/release/attic \
  --static target/release/examples/parity_eval --eval-dir "$EVAL" --scale 16
```

[局面集](../tests/fixtures/yaneuraou-parity/) の全 21,884 件で静的評価を照合します。
手番側が相手玉に王手をかけている 1,651 件を除く 20,233 件で、毎回 `usinewgame` と `isready` を送ってから `go nodes 10000` を実行します。
1 スレッド、置換表 16 MiB、定跡なし、`PvInterval=0` です。
`time`、`nps`、`hashfull` を除く各深さの全出力と、ponder を含む bestmove を比較します。

短い回帰テストには [上流の出力](../tests/fixtures/search-yaneuraou-10-kp256-nodes10000/) と同じ SHA-256 の KP256 を使います。

```sh
ATTIC_REQUIRE_PARITY=1 ATTIC_KP256_NN="$EVAL/nn.bin" \
  cargo test --release -p attic-protocol --test yaneuraou_parity --no-default-features --features "$features"
```

## 検証対象

| Attic の feature | 上流の YANEURAOU_ENGINE_ 以降 | FV_SCALE |
| --- | --- | ---: |
| nnue_kp_128x2_32_32 | NNUE_KP_128X2_32_32 | 16 |
| nnue_kp_256x2_32_32 | NNUE_KP256 | 16 |
| nnue_halfkp_128x2_32_32 | NNUE_HALFKP_128X2_32_32 | 16 |
| nnue_halfkp_256x2_32_32 | NNUE | 20 |
| nnue_halfkp_768x2_16_64 | NNUE_HALFKP_768X2_16_64 | 40 |
| sfnn_halfkahm2_1024_15_64_progress8kpabs | SFNN_halfkahm2_1024_15_64_progress8 | 28 |
| sfnn_halfkahm2_2304_15_64_progress8ek | SFNN_halfkahm2_2304_15_64_progress8 | 28 |
| sfnn_halfkahm2_1536_15_32_k3k3 | SFNN_halfkahm2_1536_15_32_k3k3 | 16 |
| sfnn_ka2_2048_8_64_progress8x | SFNN_ka2_2048_8_64_progress8 | 24 |
| sfnn_ka2_4096_8_64_progress8x | SFNN_ka2_4096_8_64_progress8 | 24 |

- NAGISA 1024 と 2304 では、10.00beta の探索が上流の 8 層構成を選択します。9 層の既存ファイルを使う場合は、別ディレクトリにコピーし、ヘッダーの `LayerStack=9` を `LayerStack=8` に変更して末尾の 1 層（1024 は 18,824 バイト、2304 は 39,304 バイト）を除きます。`progress.bin` も同じディレクトリに置きます。
- SFNN 1536 は検証用の疑似乱数で生成した重みです。学習済みモデルでの検証は未実施です。同じ重みは `python3 scripts/parity_sfnn1536.py eval-test` で生成できます。
- この表は Attic と上流に共通する構成です。派生版専用の Sirius、Rijin、p2shogi、Manaka や、Attic にない上流専用の評価形式は含みません。

## 照合結果

上表の各構成で、静的評価は 21,884 / 21,884、探索は 20,233 / 20,233 が一致しました。
10 構成の合計は静的評価 218,840 件、探索 202,330 件です。

- KP128 以外の 9 構成では、初回の照合で各 185 件に深さ 0 の投了行の出力差がありました。探索を省略する場合の USI 出力を修正し、該当する全件を再照合した結果を反映しています。
- KP128 の初回の重みでは ID 19539 と 19790 の深さ 1 の出力を待って打ち切りました。集計値は別の学習済み重み（SHA-256 `9491d53dbc40c393cff10e62446d68fbe6bc2f354afcb2150a9d5ce230cd642a`）で全件再実行した結果です。
- 不正局面は各構成で 1,651 件すべて Attic が拒否しました。上流は不正局面で異常終了する場合があり、これらの探索結果を比較対象にしていません。

## 9.96.1 からの移行

- **ビルド**: feature から `yo10` を外します。評価の feature（と必要なら `ref_check_time`）だけを指定します。
- **USI の名前**: `Attic 9.96.1` から `Attic 10.00beta` に変わります。名前でエンジンを判別しているランチャーや GUI の設定を更新してください。
- **9.96.1 のまま使う場合**: [v9.96.1 のリリース](https://github.com/rshogi/attic/releases/tag/v9.96.1) のビルド済みバイナリを使います。
- **Rijin 1.0 / p2shogi v9**: 専用プロファイルのままで、挙動は変わりません。
- **8 層構成（8 stacks）**: 10.00beta の NAGISA 1024 / 2304 は進行度のバケットを 8 個（レイヤースタック 8 個）に分けます。9.96.1 向けの 9 層の既存ファイルは、10.00beta の 8 層構成には次の手順で変換して使います。
  上の「検証対象」の注記のとおり、別ディレクトリにコピーしてヘッダーの `LayerStack=9` を `LayerStack=8` に直し、末尾の 1 層を除いて、`progress.bin` を添えてください。
  元のファイルは書き換えず、9.96.1 で引き続き使えます。
