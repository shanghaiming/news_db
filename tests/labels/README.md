# Evaluation labels

`labels.csv` is produced by `uv run news_db sample` and filled in by hand (or by Claude, then reviewed).

Procedure:
1. `uv run news_db sample --n-articles 300 --n-docs 100` after the panel has been normalised and scored.
2. Fill `label_sector`, `label_sub_topic`, `label_event_type` (announcement|decision|data_release|disruption|rumor|analysis, blank when the article reports no event),
   `label_direction` (bullish|bearish|tightening|easing|restrictive|expansive|neutral) and, for official docs, `label_policy_stance`
   (hawkish|dovish|easing|tightening|restrictive|expansive|neutral). Use the codes in `src/news_db/extract/taxonomy.yaml`.
   Claude drafts the labels; the user reviews a random 20% and corrects them before scoring.
3. `uv run news_db evaluate --labels tests/labels/labels.csv` — exit code 0 when all thresholds in `evaluate.THRESHOLDS` are met.

The five languages (en, zh, ja, de, es) must each have at least 60 labelled articles; if `sample` returns fewer for a language,
top up by hand-picking articles from that language before scoring.
