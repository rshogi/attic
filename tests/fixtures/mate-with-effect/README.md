# 利き数を使う 1 手詰め判定の照合データ

`Position::mate_1ply_with_effect` を、YaneuraOu 10.00beta（`78b7d6e7`、`YANEURAOU_ENGINE_NNUE_HALFKPE9`）の `Mate::mate_1ply` と比べるための 543 局面です。
[yaneuraou-10.tsv](yaneuraou-10.tsv) の各行は、上流が返した指し手（詰みなしは `none`）、タブ、SFEN です。

[比較用局面集](../yaneuraou-parity/) から合法手をランダムに進めた約 193 万局面を上流の実装と照合し、全件一致を確認した中から選んでいます。
手番、詰ます駒、`Position::mate_1ply` の答えとの異同（同じ・別の手・片方だけ）の組ごとに、最大 4 局面を収録しました。
