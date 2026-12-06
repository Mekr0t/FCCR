# S2-6c pre-registration: fix for the TOPIC error category (issue #33)

Written and committed **before any reranker score of this study was computed**. Ids and aggregates only; no dataset text.

## 1. Category choice

Adjudicated frequencies of the 171 analysis-half failures (`results/error_analysis/agreement.md`, adjudicated labels):
NEARDUP 70, WEAK 32, TOPIC 29, IMG 21, TRANS 10, MULTI 6, NUMDATE 2, OTHER 1, TRUNC 0.

- NEARDUP is not a system error (the gold set is incomplete: a near-duplicate fact-check is retrieved but not listed as gold), so no retrieval change should address it.
- WEAK (too little content in the post) and IMG (images unavailable) are limits of the input, not of the ranking.
- TOPIC ("same topic, different claim": the system ranks fact-checks about the right subject above the gold one) is the most frequent category a retrieval change can address. Human decision: target TOPIC.
- Caveat: the 171 cases were drawn from older runs (`temporal_mono_dev_rrfB_llr_l0.1`, `temporal_cross_dev_rrfB_llr_l0.3`), not from the frozen final runs below.

## 2. The fix

Zero-shot cross-encoder reranking (`BAAI/bge-reranker-v2-m3`, max_length 512, batch 16, fp16) of the top-N candidates of the frozen final system, interpolated with the original ranking (`interp` method of `src/rerank/cross_encoder.py`): score = alpha * minmax(CE logit) + (1 - alpha) * linear rank score of the base order, inside the top-N; ranks N+1..100 stay unchanged. alpha is the weight of the cross-encoder.
Hypothesis: a cross-encoder reads post and fact-check together and can tell a same-topic fact-check from the one that makes the claim of the post. New relative to S2-3 (`results/rerank_dev_ablation.md`): (a) original-language or both texts, (b) the final candidate lists.

## 3. Base (unchanged reference)

Frozen final dev runs: mono `temporal_mono_dev_rrfD_llr_l0.1`, cross `temporal_cross_dev_rrfC_llr_l0.1` (top-100 lists in `results/<run>/predictions.json`, local). Halves: `configs/splits/dev_error_analysis_split.json` (`analysis` / `heldout` post ids of dev).

## 4. Tuning grid (analysis half only)

- text_variant in {eng, orig, both} (texts fed to the cross-encoder);
- rerank_n in {20, 50} (N=20 reuses the N=50 pair scores);
- method `interp`, alpha in {0.1, 0.2, 0.3, 0.5};
- 24 configurations per track, plus the base for reference.

## 5. Selection rule (per track, analysis half only)

Highest official S@10 (mono = mean over languages of per-language S@10, cross = micro over posts, `src/evaluate.py`); tie -> higher MRR@10 (mono: macro MRR); tie -> smaller N; then smaller alpha; then text variant in the order eng, orig, both.
Only posts of the analysis half are scored in `tune`; held-out posts are not scored before `heldout`.

## 6. Held-out evaluation

- The selected configuration of each track is evaluated on the held-out half **even if it does not beat the base on the analysis half**.
- Exactly once: `heldout` refuses to run without `selected.json` and refuses to overwrite `heldout.json`; no `--force` is used.
- Base vs fix on the same held-out posts, both tracks; S@10 and MRR@10 (mono also per language), number of posts, paired changes (posts newly in the top 10 / dropped out of the top 10).
- Results are reported regardless of outcome; no second configuration is tried after seeing held-out numbers.
- Nothing runs on the test split.

## 7. Diagnostic (analysis half, descriptive)

For the adjudicated cases (`adjudicated.csv`), count per category how many have a gold fact-check in the top 10 of the base vs the selected fix. Cases come from the older rrfB runs, so a case may already be a hit in the final base run.
