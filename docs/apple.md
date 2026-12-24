# Apple プラットフォーム向けパッケージ（AtticEngines）

ニューラルネットワークの構成ごとに 1 つ、計 12 個の動的 `.xcframework` を SwiftPM で配布します。
HCE は手元でのビルドだけに対応し、リリースにも SwiftPM プロダクトにも含めません。
C ABI は `apple/attic-bridge/include/artemis_attic.h` です。
対象は iOS 18 以降の arm64 実機と arm64 シミュレータです。

| ファイル                             | 役割                                               |
| ------------------------------------ | -------------------------------------------------- |
| `scripts/build-attic-xcframeworks.sh` | `Frameworks/` にビルド                             |
| `apple/AtticEngines/Package.swift`   | 開発用。常に手元の `Frameworks/` を参照            |
| `Package.swift`                      | 配布用。リリース時に URL 参照の生成版へ置き換える  |
| `scripts/package-attic-release.sh`   | zip、チェックサム、配布用マニフェストを生成        |

最初のリリースを作るまでは、ルートの `Package.swift` も手元の `Frameworks/` を参照します。
生成版に置き換えたあとも、開発用マニフェストで再ビルドした結果を利用できます。

## 構成と名前

framework、モジュール、SwiftPM プロダクトは同じ名前で、すべて小文字です。
ビルドスクリプトの `--variant` には左の短い名前を指定します。

| `--variant` | 名前                                    |
| ----------- | --------------------------------------- |
| `HCE`       | `hce_mobility107_57`（配布対象外）      |
| `HalfKP256` | `halfkp256x2_32_32`                     |
| `SFNN1536`  | `halfkahm2_1536_15_32_k3k3`             |
| `KP256`     | `kp256x2_32_32`                         |
| `HalfKP768` | `halfkp768x2_16_64`                     |
| `Sirius`    | `halfkahm2_threat_1024_15_64_8gp`       |
| `Nagisa3`   | `halfkahm2_1024_15_64_progress8kpabs`   |
| `KA2048`    | `ka2_2048_8_64_progress8x`              |
| `KA4096`    | `ka2_4096_8_64_progress8x`              |
| `Nagisa4`   | `halfkahm2_2304_15_64_progress8ek`      |
| `P2Shogi`   | `halfkahm_1024_15_32_opn_kh`            |
| `Threat32`  | `halfkahm2_threat_1024_32_32_progress8` |
| `AOnly1024` | `aonly_1024_i8_progress8`               |

`CFBundleIdentifier` は `org.rshogi.attic.` に名前を続け、`_` を `-` に置き換えたものです。
`aonly_1024_i8_progress8` は `10.0.3-apple` で追加しました。
C ABI のシンボル（`artemis_attic_*`）とヘッダー名は変わりません。

## ビルド

Xcode と rustup が必要です。ターゲットはリポジトリ内で追加してください
（`rust-toolchain.toml` で固定したツールチェーンに入ります）。

```sh
rustup target add aarch64-apple-ios aarch64-apple-ios-sim
scripts/build-attic-xcframeworks.sh              # 13 構成 + HCE の macOS host dylib
scripts/build-attic-xcframeworks.sh --variant HCE --skip-host
scripts/build-attic-xcframeworks.sh --all-host   # 全構成の host dylib も作る
```

iOS 向けスライスは rustflags を空にしてビルドします。`RUSTFLAGS` と `.cargo/config.toml` の
`target-cpu=native` はどちらも適用されません。`Frameworks/macos-host/` の dylib は
macOS のテスト専用で、arm64 では既定で `target-cpu=apple-m1` を使用します。

HCE は `Frameworks/hce_mobility107_57.xcframework` に出力されます。使う場合は、この
`.xcframework` を利用側へ直接コピーしてください。

手元のビルドを使う場合は次のように追加します（HCE は含まれません）。

```swift
.package(path: "../attic/apple/AtticEngines")
// .product(name: "AtticEngines", package: "atticengines")
```

## リリース

タグには `v` を付けません（`v*` はエンジン本体のリリースワークフローを起動します）。

```sh
tag=10.0.3-apple
scripts/build-attic-xcframeworks.sh --skip-host
scripts/package-attic-release.sh \
  --base-url "https://github.com/rshogi/attic/releases/download/$tag" \
  --write-root-manifest
git add Package.swift
git commit -m "build: publish AtticEngines $tag manifest"
git tag "$tag"
git push origin HEAD "$tag"
# checksums.txt に載っている zip だけを上げる（以前の名前の zip が残っていても混ざらない）
gh release create "$tag" --verify-tag --latest=false \
  $(awk '{print "dist/apple/" $2}' dist/apple/checksums.txt) dist/apple/checksums.txt
```

zip は再生成するとチェックサムが変わります。アップロードするのは、コミットした
`Package.swift` を生成したときの `dist/apple/` のファイルそのものにしてください。

利用側はバージョンを完全一致で指定します。`10.0.3-apple` はプレリリース扱いのため、
`from: "10.0.3"` では選ばれません。

```swift
.package(url: "https://github.com/rshogi/attic.git", exact: "10.0.3-apple")
// .product(name: "AtticEngines", package: "attic")
```

構成を絞る場合は `AtticEngines` の代わりに `halfkp256x2_32_32` などの個別プロダクトを指定します。

## アプリへの組み込み

- **評価ファイルは別に用意する**: `.xcframework` に評価ファイルは含まれません。HCE 以外は、
  `isready` の前に `setoption name EvalDir value <ディレクトリの絶対パス>` を送ってください。
  エンジンは `<EvalDir>/nn.bin` を読み込みます。`aonly_1024_i8_progress8` の `nn.bin` は
  `RSNNPKG` v1 パッケージです（`.rsnn` という名前なら `nn.bin` に変更します）。進行度の表も
  この 1 ファイルに含まれます。詳細と参照実装のライセンス表示は [aonly.md](aonly.md) にあります。
- **dlopen で使う**: すべての framework が同じ `artemis_attic_*` シンボルを公開します。複数の構成を
  直接呼び出すと 1 つの framework に解決されるため、実行時に
  `Frameworks/<名前>.framework/<名前>` を `dlopen` し、`dlsym` してください。
- **起動時ロードを避ける**: SwiftPM はプロダクト内の framework をリンクします。アプリの
  Other Linker Flags に `-Wl,-dead_strip_dylibs` を追加し、シンボルを直接参照しなければ、
  ロードコマンドは残りません。
- **シミュレータは arm64 のみ**: x86_64 もビルドする設定では、直接リンクするターゲットが
  リンクエラーになります。`EXCLUDED_ARCHS[sdk=iphonesimulator*] = x86_64` を指定してください。
- **macOS のスライスはありません**: macOS もビルドするパッケージから依存する場合は
  `condition: .when(platforms: [.iOS])` を付けてください。
- **手動の参照は削除する**: プロジェクトに `.xcframework` を直接追加していた場合は、
  SwiftPM 版と二重に埋め込まないように外してください。
