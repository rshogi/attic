# A-only 評価関数 (`aonly_1024_i8_progress8`)

[rsshogi-nnue-mini](https://github.com/nyoki-mtl/rsshogi-nnue-mini) の `aonly1024_i8_progress8_v1`
評価関数を、Attic の YaneuraOu 10.00beta 互換探索で使うビルドです。

- 入力は玉の位置に依らない 2,344 次元です。玉が動いても全計算し直しません。
- 1 視点 1,024 次元、第 1 層の重みは `i8` です。進行度 8 バケットと PSQT を持ちます。
- 重みはリポジトリにもバイナリにも含まれません。評価ファイルを別途用意してください。

## ビルドと実行

```sh
cargo build --release -p attic --no-default-features --features aonly_1024_i8_progress8
```

評価ファイルは `<EvalDir>/nn.bin` に置きます。中身は `RSNNPKG` v1 パッケージです。
`.rsnn` という名前で配布されたものは `nn.bin` にコピーしてください。

```text
setoption name EvalDir value /path/to/eval
isready
position startpos
go depth 8
```

- 読み込み時に、ダイジェスト、マニフェストの形式、値の範囲 (整数があふれないこと) を検査し、
  合わないファイルは拒否します。
- 出力スケールは **16 固定**です。`FV_SCALE` は設定しても評価値に影響しません。
- 評価値は ±31,753 に丸めます。
- 演算はスカラー、AArch64 NEON (`dotprod` 対応)、x86-64 AVX2、WebAssembly SIMD128 の実装があり、評価値は一致します。
  それ以外の環境はスカラーです。
- 差分更新は遅延します。探索が実際に評価した局面の分だけアキュムレータを計算します。

## テスト

実モデルを使うテストは `ATTIC_AONLY_MODEL` (`nn.bin` か、それを含むディレクトリ) が
未設定なら何もせず成功します。

```sh
export ATTIC_AONLY_MODEL=/path/to/nn.bin
cargo test --release -p attic-eval --features aonly_1024_i8_progress8 -- --nocapture
```

| テスト | 内容 |
| --- | --- |
| `aonly_parity` | 199 局面の評価値とバケットが参照実装と一致すること |
| `aonly_incremental` | 遅延差分更新したアキュムレータが全計算と一致すること |

同梱の期待値は、SHA-256 が
`787739972eabb5a1c42c471d178ac0c97b688dce35c72b4291e7e1eeefa9786f` のモデル専用です。
別のモデルでは照合を省略します。自分で用意した期待値 (`SFEN<TAB>score<TAB>bucket`) は
`ATTIC_AONLY_ORACLE` で指定できます。期待値の来歴は
[aonly_oracle.PROVENANCE.md](../crates/attic-eval/tests/data/aonly_oracle.PROVENANCE.md)
を参照してください。

## ベンチマーク

同じ局面・同じ手順を 1 つのバイナリで比較します。

```sh
cargo run --release -p attic-eval --features aonly_1024_i8_progress8 \
  --example aonly_bench -- --model /path/to/nn.bin --rounds 15 --plies 48 --seed 1
```

| モード | 内容 |
| --- | --- |
| `moves only` | 指し手の適用と取り消しのみ (下の各モードに含まれる時間) |
| `scalar, full refresh` | スカラー演算で毎回全計算 (速度比の基準) |
| `optimized, full refresh` | SIMD で毎回全計算 |
| `optimized, lazy incremental` | SIMD と遅延差分更新 |

局面は、同梱の 199 局面そのもの、そこから `--seed` で決まる手順を進めたもの
(毎手評価、4 手ごとに評価、各手で子 8 局面を評価) です。全モードの評価値が一致しなければ
失敗します。表示するのは評価 1 回あたりの時間の中央値・最小・最大です。
スカラー演算の差分更新は公開 API がないため計測しません。

同じ CPU で、ほかの負荷を止めて比較してください。探索全体の NPS は、`Threads` を 1 にして
`go nodes 200000` を実行すると測れます。

## 参照実装とライセンス

この評価関数の形式と計算は
[nyoki-mtl/rsshogi-nnue-mini](https://github.com/nyoki-mtl/rsshogi-nnue-mini) v0.4.0
(MIT License) を参照して実装しました。テストの期待値も同実装で生成しています。
Attic 本体のライセンスは [LICENSE](../LICENSE) のとおりです。
参照実装の著作権表示と許諾表示は次のとおりです。

```text
MIT License

Copyright (c) 2026 rsshogi contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
