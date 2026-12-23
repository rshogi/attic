# YaneuraOu 20,233-position Parity Goldens

`tests/fixtures/yaneuraou-parity/positions-ordered.tsv` から `search-excluded-ids.txt`（1,651 局面）を除いた全 **20,233 局面**に対する YaneuraOu 側の正規化探索出力（`go nodes 10000`、`Threads=1`、`USI_Hash=16`、`PvInterval=0`、`BookFile=no_book`、`time`/`nps`/`hashfull` 除去済み）です。

## ディレクトリ構成

- `yo10/*.jsonl.gz`: YaneuraOu 10.00beta（9 構成 × 20,233 局面、`FV_SCALE=16`）。Attic 10.0.1（`f0839d0`、`ref_check_time` 付き）と全 **182,097 / 182,097 局面で 1 行残らず完全一致**。
- `yo996/*.jsonl.gz`: YaneuraOu 9.96 系（7 構成 × 20,233 局面、Sirius `FV_SCALE=26`・Rijin `FV_SCALE=24`・p2shogi v9 `FV_SCALE=28`・その他 `FV_SCALE=16`）。

各ファイルは 1 行 1 局面の JSONL（gzip 圧縮）で、`{"id": <corpus_id>, "lines": ["info depth ...", "bestmove ..."]}` 形式です。
