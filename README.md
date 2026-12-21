# attic-shogi

Rust 製の [YaneuraOu](https://github.com/yaneurao/YaneuraOu) 互換探索エンジンです。ベースは [10.00beta](https://github.com/yaneurao/YaneuraOu/commit/78b7d6e75052648aae72de78826a313a47092ce2) で、`usi` の `id name` は `Attic 10.00beta` です。

- [パフォーマンス](https://github.com/rshogi/attic/blob/master/docs/performance.md)
- [YaneuraOu 10.00beta との互換性](docs/yaneuraou-10.md)
- [YaneuraOu 9.96 との互換性](docs/compatibility.md)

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
scripts/build-wasm.sh sirius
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
