# Attic と YaneuraOu の比較用局面集

[互換性の検証](../../../docs/compatibility.md)に使った 21,884 局面です。
[positions-ordered.tsv](positions-ordered.tsv) はヘッダーなしで、各行に 0 始まりの ID、タブ、`sfen` で始まる局面を記録しています。
第 2 列の先頭に `position ` を付けると USI コマンドになります。

| ID（両端を含む） | 局面数 | 内容 |
| --- | ---: | --- |
| 0–16383 | 16,384 | 通常局面（`start_sfens_ply32_cp100.txt` からシード 20261101 で抽出） |
| 16384–19383 | 3,000 | 特殊局面 |
| 19384–19883 | 500 | 利き一覧が上限に達する局面 |
| 19884–21883 | 2,000 | 指し手を進めた後の局面 |

静的評価には全件を使います。探索では、手番側がすでに相手玉に王手をかけている局面（玉が隣接する場合を含む）を除きます。
[search-excluded-ids.txt](search-excluded-ids.txt) に除外対象の 1,651 件の ID を 1 行ずつ収録しています。

このディレクトリで次のコマンドを実行すると、探索用の 20,233 局面を元の順序で取り出せます。

```sh
awk -F '\t' 'NR == FNR { skip[$1] = 1; next } !($1 in skip) { print "position " $2 }' \
  search-excluded-ids.txt positions-ordered.tsv > positions.usi
```

この局面集は入力のみです。探索結果を含む [KP256 の 160 局面版](../search-yaneuraou-kp256-nodes100000/) の `idx` は抽出元の番号で、この TSV の連番とは異なります。
