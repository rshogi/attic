# Apple プラットフォーム向けパッケージ（AtticEngines）

ニューラルネットワークの構成ごとに 1 つ、計 15 個の動的 `.xcframework` を SwiftPM で配布します。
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

| `--variant`  | 名前                                    |
| ------------ | --------------------------------------- |
| `HCE`        | `hce_mobility107_57`（配布対象外）      |
| `HalfKP128`  | `halfkp128x2_32_32`                     |
| `HalfKP256`  | `halfkp256x2_32_32`                     |
| `SFNN1536`   | `halfkahm2_1536_15_32_k3k3`             |
| `KP256`      | `kp256x2_32_32`                         |
| `HalfKP768`  | `halfkp768x2_16_64`                     |
| `Threat15`   | `halfkahm2_threat_1024_15_64_8gp`       |
| `TXD768`     | `halfkahm2txd_768_15_32_k3k3`           |
| `SFNN1024`   | `halfkahm2_1024_15_64_progress8kpabs`   |
| `SFNN1024EK` | `halfkahm2_1024_15_64_progress8ek`      |
| `KA2048`     | `ka2_2048_8_64_progress8x`              |
| `KA4096`     | `ka2_4096_8_64_progress8x`              |
| `SFNN2304`   | `halfkahm2_2304_15_64_progress8ek`      |
| `OpnKH1024`  | `halfkahm_1024_15_32_opn_kh`            |
| `Threat32`   | `halfkahm2_threat_1024_32_32_progress8` |
| `AOnly1024`  | `aonly_1024_i8_progress8`               |

`CFBundleIdentifier` は `org.rshogi.attic.` に名前を続け、`_` を `-` に置き換えたものです。
再発行版の `v9.96.1` は上の 15 構成をすべて含みます。KIOU の評価関数は、旧来の HalfKP128
（`halfkp128x2_32_32`）と A-only（`aonly_1024_i8_progress8`）の両方に対応します。
C ABI のシンボル（`artemis_attic_*`）とヘッダー名は変わりません。

## 探索

| 構成 | 探索 |
| --- | --- |
| 下記以外 | YaneuraOu 9.96 互換（`Attic 9.96.1`） |
| `halfkahm2_threat_1024_32_32_progress8` | `yo10` 固定の 10.00beta（`Attic 10.00beta`） |
| `halfkahm2txd_768_15_32_k3k3`・`halfkahm_1024_15_32_opn_kh` | それぞれの独立プロファイル |

`progress8kpabs` は 9 層の `nn.bin` だけを読みます。`progress8ek` は 8 層または 9 層を読みます。
条件は [compatibility.md](compatibility.md#進行度構成の層スタック数) にあります。

## ビルド

Xcode と rustup が必要です。ターゲットはリポジトリ内で追加してください
（`rust-toolchain.toml` で固定したツールチェーンに入ります）。

```sh
rustup target add aarch64-apple-ios aarch64-apple-ios-sim
scripts/build-attic-xcframeworks.sh              # 16 構成（HCE を含む）+ HCE の macOS host dylib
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

エンジン本体と同じ `v9.96.1` タグと 1 つの GitHub Release にまとめます。
Apple 向けの別タグやプレリリースは作りません。ネイティブ版、WebAssembly 版、
15 個の `.xcframework.zip`、`checksums.txt` は、次の順で同時に公開します。

1. **タグを作る前に**、zip・`checksums.txt`・配布用の `Package.swift` を生成します。
2. `Package.swift` をコミットし、`v9.96.1` タグを push します。デプロイワークフローが
   ネイティブ版と WebAssembly 版を添付した**ドラフト**の Release を作ります。
3. 保守者が、手順 1 で生成した 15 個の zip と `checksums.txt` をドラフトに追加します。
4. 添付ファイルを検証してから、Release を手動で公開します。`--latest=false` を指定し、
   この再発行版を Latest にしないでください。

`v9.96.1` は再発行するバージョンです。手元に以前の `v9.96.1` タグが残っていると `git tag` が失敗します。
`git ls-remote --tags origin refs/tags/v9.96.1` が何も返さないことを確認してから、
`git tag -d v9.96.1` で手元のタグを削除してください。

ワークフローを手動で実行して `release_tag` を指定すると、実行元のブランチに関係なく、
そのタグのコミットをビルドします（ワークフロー定義は実行元のブランチのものです）。

手順 1・2:

```sh
tag=v9.96.1  # Cargo.toml の version と一致させる
scripts/build-attic-xcframeworks.sh --skip-host
scripts/package-attic-release.sh \
  --base-url "https://github.com/rshogi/attic/releases/download/$tag" \
  --write-root-manifest
git add Package.swift
git commit -m "build: publish AtticEngines ${tag#v} manifest"
git tag "$tag"
git push origin HEAD "$tag"
```

手順 3 は、ワークフローが成功してから実行します。`checksums.txt` に載っている zip
だけを上げるため、以前の名前の zip が残っていても混ざりません。

```sh
gh release upload "$tag" \
  $(awk '{print "dist/apple/" $2}' dist/apple/checksums.txt) dist/apple/checksums.txt
```

手順 4 では、公開する前に、ドラフトの添付が次の 226 個ちょうどであることを確認します。

- ネイティブ版の `.tar.gz` 90 個と、それぞれの `.sha256`（計 180 個）
- WebAssembly 版の `.tgz` 15 個と、それぞれの `.sha256`（計 30 個）
- `.xcframework.zip` 15 個
- `checksums.txt`

次のコマンドは、すべての添付をダウンロードしてチェックサムを照合します。zip は手元の
`checksums.txt` とタグの `Package.swift` の両方と照合します。ドラフトでない場合や、
どれかの確認が失敗した場合は、公開する前に止まります（`jq` が必要です）。

```sh
bash -euo pipefail -s "$tag" <<'VERIFY'
tag=$1
test "$(gh release view "$tag" --json isDraft --jq .isDraft)" = true
dir=$(mktemp -d)
work=$(mktemp -d)

# ネイティブ版と WebAssembly 版の名前は、タグの matrix から作る
git show "$tag:.github/matrix.json" |
  jq -c -f <(git show "$tag:.github/matrix.jq") > "$work/matrix.json"
jq -r --arg v "${tag#v}" '
  (.native.include[].platform as $p | .native_nets[].name | "attic-\($v)-\($p)-\(.).tar.gz"),
  (.wasm.variant[] | select(. != "hce") | "rshogi-attic-wasm-\(.)-\($v).tgz")
' "$work/matrix.json" > "$work/builds"
test "$(wc -l < "$work/builds")" -eq 105
{
  cat "$work/builds"
  sed 's/$/.sha256/' "$work/builds"
  awk '{print $2}' dist/apple/checksums.txt
  echo checksums.txt
} | LC_ALL=C sort > "$work/expected"
test "$(wc -l < "$work/expected")" -eq 226

gh release download "$tag" --dir "$dir"
ls "$dir" | LC_ALL=C sort | diff "$work/expected" -

# 各 .sha256 は、対応するファイル名とそのハッシュを指していること
while read -r file; do
  sum=$(cd "$dir" && shasum -a 256 "$file")
  test "$(sed 's/ \*/  /' "$dir/$file.sha256")" = "$sum" ||
    { echo "checksum mismatch: $file" >&2; exit 1; }
done < "$work/builds"

cmp "$dir/checksums.txt" dist/apple/checksums.txt
test "$(ls "$dir"/*.xcframework.zip | wc -l)" -eq 15
test "$(wc -l < "$dir/checksums.txt")" -eq 15
(cd "$dir" && shasum -a 256 -c checksums.txt)
manifest=$(git show "$tag:Package.swift")
while read -r sum zip; do
  grep -qF "(\"${zip%.xcframework.zip}\", \"$sum\")" <<<"$manifest"
done < "$dir/checksums.txt"

gh release edit "$tag" --draft=false --latest=false
VERIFY
```

公開するまでは zip をダウンロードできないため、SwiftPM はこのバージョンを解決できません。
タグを push したら、間を空けずに公開してください。公開済みの Release は、
ワークフローを再実行しても変更されません（リリースジョブが失敗します）。

zip は再生成するとチェックサムが変わります。アップロードするのは、コミットした
`Package.swift` を生成したときの `dist/apple/` のファイルそのものにしてください。
公開が終わるまで `dist/apple/` は削除しないでください。

利用側はバージョンを完全一致で指定します（SwiftPM はタグの先頭の `v` を除いて解釈します）。

```swift
.package(url: "https://github.com/rshogi/attic.git", exact: "9.96.1")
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
