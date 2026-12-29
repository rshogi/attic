# YaneuraOu 20,233-position Parity Goldens

`tests/fixtures/yaneuraou-parity/positions-ordered.tsv` から `search-excluded-ids.txt`（1,651 局面）を除いた全 **20,233 局面**に対する YaneuraOu 側の正規化探索出力（`go nodes 10000`、`Threads=1`、`USI_Hash=16`、`PvInterval=0`、`BookFile=no_book`、`time`/`nps`/`hashfull` 除去済み）です。

## ディレクトリ構成

- `yo10/*.jsonl.gz`: YaneuraOu 10.00beta（12 構成 × 20,233 局面、`FV_SCALE=16`）。
  - 既存 9 構成: Attic 10.0.1（`f0839d0`、`ref_check_time` 付き）と全 **182,097 / 182,097 局面で 1 行残らず完全一致**。
  - 追加 3 構成（下記）: Attic `a6c5788`（`ref_check_time` 付き、ARM64）と全 **60,699 / 60,699 局面で 1 行残らず完全一致**。
- `yo996/*.jsonl.gz`: YaneuraOu 9.96 系（10 構成 × 20,233 局面、Sirius `FV_SCALE=26`・Rijin `FV_SCALE=24`・p2shogi v9 `FV_SCALE=28`・その他 `FV_SCALE=16`）。

各ファイルは 1 行 1 局面の JSONL（gzip 圧縮）で、`{"id": <corpus_id>, "lines": ["info depth ...", "bestmove ..."]}` 形式です。

## 追加 3 構成（HalfKP 1024 / 512、HalfKPE9）

`yo10` は `78b7d6e7`、`yo996` は `b707119b` の無改変ソースを `TARGET_CPU=APPLEM1`（`make normal`）でビルドして生成しました。どちらも `FV_SCALE=16` です。

| ファイル名 | `YANEURAOU_EDITION`（`YANEURAOU_ENGINE_` 以降） | `nn.bin` の SHA-256 |
| --- | --- | --- |
| `nnue_halfkp_1024x2_8_32` | `NNUE_HALFKP_1024X2_8_32` | `05aadfe144a3f4b0a5b4d1c35cbb869514258a55a34021916cea50be58db2829` |
| `nnue_halfkp_512x2_8_64` | `NNUE_HALFKP_512X2_8_64` | `f6e808025b9ba54eaf73dafc69ce40f0ec442cb476e5b6d3ca6601e53fad4361` |
| `nnue_halfkpe9_256x2_32_32` | `NNUE_HALFKPE9` | `dd3c0150fc904e75b5a575fd553e0d923ef1a818779d44b137edf205ab20017c` |

- `yo996` の 3 ファイルは、局面の分割方法を変えて 2 回生成し、各 20,233 / 20,233 局面の一致を確認しています。静的評価は 3 構成とも 21,884 / 21,884 局面で `yo10` と一致します。
- Attic のこの 3 構成は常に `yo10` を有効にするため、`yo996` は Attic の回帰テストの期待値ではなく参照データです。
- 9.96 の HalfKPE9 には、10.00beta にある `board_effect_prev_valid` の判定がありません。`undo_move` や null move の後に古い利きで差分計算することがあり、探索中の評価値が全計算の値と異なる場合があります。`yo996/nnue_halfkpe9_256x2_32_32` はこの挙動を含む 9.96 の出力そのままです。
