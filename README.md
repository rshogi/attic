# attic-shogi

Rust 製の [YaneuraOu](https://github.com/yaneurao/YaneuraOu) 互換探索エンジンです。v9.96.1 の標準の探索は [YaneuraOu V9.96](https://github.com/yaneurao/YaneuraOu/commit/b707119bbeeeb1972806c3371545d6056b30e061) 互換で、`usi` の `id name` は `Attic 9.96.1` です。

- `halfkahm2_threat_1024_32_32_progress8` は常に `yo10` が有効で、[10.00beta](https://github.com/yaneurao/YaneuraOu/commit/78b7d6e75052648aae72de78826a313a47092ce2) の探索を使います（`Attic 10.00beta`）。
- `halfkahm2txd_768_15_32_k3k3` と `halfkahm_1024_15_32_opn_kh` は、それぞれ独立した探索プロファイルを使います。
- ほかの構成は、Cargo feature の `yo10` を追加すると 10.00beta の探索になります。

- [パフォーマンス](https://github.com/rshogi/attic/blob/master/docs/performance.md)
- [YaneuraOu 10.00beta との互換性](docs/yaneuraou-10.md)
- [YaneuraOu 9.96 との互換性](docs/compatibility.md)
- [A-only 評価関数 (`aonly_1024_i8_progress8`) の使い方](docs/aonly.md)
- [Apple プラットフォーム向けパッケージ（AtticEngines）](docs/apple.md)

## 探索の回帰テスト

Attic のルートで `cargo test` を実行すると、評価構成に依存しないクレートのテストに加え、
KP256 のテスト用重みを生成し、`yo10` を有効にして YaneuraOu 10.00beta の記録と照合します。
外部の評価ファイルは不要です。128 局面を各 `go nodes 10000` で探索し、
各深さの評価値・ノード数・PV と、ponder を含む最善手を比較します。
時間・NPS・置換表使用率は比較しません。
[比較用局面集](tests/fixtures/yaneuraou-parity/)から探索対象外の局面を除き、
通常局面96件、特殊局面12件、利き一覧が上限に達する局面8件、指し手を進めた局面12件を使用します。

他の評価構成も同じ128局面で確認できます（`cargo parity` は `yo10` を付けてビルドします）。各構成のテスト用重みと進行度ファイルは
実行時に一時ディレクトリで生成します。学習済みモデルは不要です。

```sh
cargo parity list        # 短縮名と Cargo feature の一覧
cargo parity halfkp256   # 1 構成だけ照合
cargo parity sfnn2304    # SFNN の例
cargo parity all         # 全 10 構成を順に照合
```

短縮名の代わりに Cargo feature の正式名も指定できます。照合対象は
[やねうら王10と共通の10構成](docs/yaneuraou-10.md#検証対象)です。
プロファイル固有の探索を使うエンジンや Manaka MoE は含みません。

評価構成を選んで全クレートをテストする場合は、例えば
`cargo test --workspace --features sfnn_halfkahm2_2304_15_64_progress8ek` を使います。
配布版 KP256 の重みや全 20,233 局面での照合は[互換性検証の手順](docs/yaneuraou-10.md)を参照してください。

## ビルドと実行

評価関数に合う feature を 1 つ選びます。KP256 の場合は次のとおりです。

```sh
cargo build --release -p attic --no-default-features --features nnue_kp_256x2_32_32
```

評価ファイルを `EvalDir` に配置し、USI 対応 GUI に `target/release/attic` を登録します。引数なしで起動すると、標準入出力で USI コマンドを受け付けます。

- `usi` はオプション一覧を返します。`setoption` で設定し、`isready` で評価関数や定跡を読み込みます。
- `position` で局面を設定し、`go` で探索します。`bench` で NPS を計測できます。

## ブラウザ / Node.js 向け WebAssembly

`v*` タグの [GitHub Release](https://github.com/rshogi/attic/releases) に、
ネイティブ版とあわせて評価構成ごとの npm tarball を公開します。評価ファイルは別途必要です。
ブラウザでは SharedArrayBuffer を利用するため、COOP `same-origin` と
COEP `require-corp` を付けた環境で JS と WASM を配信してください。

```sh
rustup component add rust-src
rustup target add wasm32-unknown-emscripten
# Emscripten 7.0.1 を PATH に追加してから実行
scripts/build-wasm.sh threat15
scripts/build-wasm.sh hce
node tests/wasm/smoke.mjs "$PWD/dist/wasm/hce/engine.mjs"
```

`dist/wasm/<variant>/engine.mjs` の default export でインスタンスを生成し、
`addMessageListener` と `postMessage` で USI をやり取りします。
評価ファイルは `FS.writeFile` で仮想ファイルシステムに配置してから
`isready` を送ります。使用後は `terminate()` で pthread を破棄します。
バンドラーで配信する場合、WASM は `/wasm` エクスポートから取得して
`wasmBinary` として渡せます。Vite では使用する
`@rshogi/attic-wasm-<variant>/engine` を `optimizeDeps.exclude` に追加し、
開発時も pthread の JS をパッケージから解決できるようにしてください。

## Apple プラットフォーム向け SwiftPM パッケージ

再発行した `v9.96.1` の [GitHub Release](https://github.com/rshogi/attic/releases/tag/v9.96.1) には、
ネイティブ版・WebAssembly 版とあわせて 15 個の `.xcframework.zip` と `checksums.txt` を公開します。
対象は iOS 18 以降の arm64 実機と arm64 シミュレータです。
KIOU の評価関数は、旧来の HalfKP128（`halfkp128x2_32_32`）と A-only（`aonly_1024_i8_progress8`）の
両方を含みます。評価ファイルは別途必要です。

```swift
.package(url: "https://github.com/rshogi/attic.git", exact: "9.96.1")
// .product(name: "AtticEngines", package: "attic")
```

プロダクト名、組み込み方、リリース手順は [docs/apple.md](docs/apple.md) を参照してください。

## 対応している評価関数

Cargo feature は、表の種類を小文字にして名前の前に付けます。区切りは `_` です。

| type | feature                               |
| ---- | ------------------------------------- |
| SFNN | `halfkahm2_1536_15_32_k3k3`           |
| SFNN | `halfkahm2_1024_15_64_progress8kpabs` |
| SFNN | `halfkahm2_1024_15_64_progress8ek`    |
| SFNN | `halfkahm2_2304_15_64_progress8ek`    |
| SFNN | `halfkahm2_threat_1024_15_64_8gp`     |
| SFNN | `halfkahm2_threat_1024_32_32_progress8` |
| SFNN | `halfkahm2txd_768_15_32_k3k3`         |
| SFNN | `ka2_2048_8_64_progress8x`             |
| SFNN | `ka2_4096_8_64_progress8x`             |
| P2NNUE | `halfkahm_1024_15_32_opn_kh`        |
| NNUE | `kp_256x2_32_32`                      |
| NNUE | `kp_128x2_32_32`                      |
| NNUE | `halfkp_256x2_32_32`                  |
| NNUE | `halfkp_128x2_32_32`                  |
| NNUE | `halfkp_768x2_16_64`                  |
| SYNN | `token_128x2_32_32`                   |
| SYNN | `token_256x2_32_32`                   |
| SYNN | `kp_128x2_32_32`                      |
| SYNN | `kp_256x2_32_32`                      |
| SYNN | `halfkp_128x2_32_32`                  |
| SYNN | `token_128x2_32_32_pair16`            |
| SYNN | `token_128x2_32_32_pair16_o1`         |
| SYNN | `token_128x2_32_32_pair16_o1_hm`      |
| SYNN | `token_128x2_32_32_pair16_m8_f2`      |
| HCE  | `material_17`                         |
| HCE  | `mobility_107_57`                     |
| AONLY | `1024_i8_progress8`                  |
