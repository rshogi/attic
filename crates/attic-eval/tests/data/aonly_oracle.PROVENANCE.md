# `aonly_oracle.tsv` の来歴

`aonly_1024_i8_progress8` の実モデル照合テスト (`tests/aonly_parity.rs`) と
ベンチマーク (`examples/aonly_bench.rs`) が使う局面と期待値です。

| 項目 | 値 |
| --- | --- |
| 形式 | ヘッダなし、`SFEN<TAB>score<TAB>bucket`、199 局面 |
| score | 手番側から見た評価値 (出力スケール 16、±31,753 に丸め) |
| bucket | 進行度バケット `0..=7` |
| 参照実装 | [nyoki-mtl/rsshogi-nnue-mini](https://github.com/nyoki-mtl/rsshogi-nnue-mini) v0.4.0 (公開スナップショット `4849e64`、MIT) |
| 生成方法 | 参照実装の `src/eval/nnue/network.rs` に一時追加した `#[ignore]` テスト `generate_aonly_oracle_tsv` (未コミット) |
| モデル SHA-256 | `787739972eabb5a1c42c471d178ac0c97b688dce35c72b4291e7e1eeefa9786f` (3,262,102 bytes) |
| このファイルの SHA-256 | `31cc990bf175060e0f3e57cca65df7b27d3866d60223f9d15118da8333d90cf7` |

局面は、平手初期局面、本リポジトリの `tests/fixtures/eval/` とその手順、固定の指し手順、
決定的な合法手ランダムウォーク、`tests/fixtures/yaneuraou-parity/positions-ordered.tsv`
からの進行度しきい値の前後とバケット・手番別の抽出で構成されています。

評価値は上記モデルに固有です。モデル本体 (重み) はリポジトリに含めません。
