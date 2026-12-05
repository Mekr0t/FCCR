# Final configuration (S2-11, issue #26)

Frozen on dev on 2026-12-04, **before any test run**. Nothing in this file was chosen on the test split.
Selection rule (same as S2-1 and S2-5): the best dev run by S@10, tie-break MRR@10. Monolingual
numbers are macro means over languages, crosslingual numbers are micro over posts.

## Final system per track

The system is unchanged from S2-1 + S2-5 except for the dense member of the fusion, which now uses
the S2-4 score combination. The temporal LLR re-scoring (S2-5) is applied on top with the LLR prior
fitted on train (`results/temporal/llr_prior.json`).

| track | stage | config (dev) | key settings |
|---|---|---|---|
| mono | BM25 | `bm25_mono_dev_both_stem_stop_thai` | orig+eng text, stemming, stopwords, Thai tokenizer |
| mono | BM25 | `bm25_mono_dev_eng_stem_stop` | eng text, stemming, stopwords |
| mono | dense | `dense_mono_dev_origeng_both_mean` | mE5-large, mean of the orig, eng and both scores (S2-4) |
| mono | fusion | `rrf_mono_dev_D_k10_wb0.3` | weighted RRF, k = 10, BM25 weight 0.3, dense weight 1.0 |
| mono | **final** | `temporal_mono_dev_rrfD_llr_l0.1` | LLR re-scoring, lambda = 0.1 |
| cross | BM25 | `bm25_cross_dev_eng_stem_stop` | eng text, stemming, stopwords |
| cross | BM25 | `bm25_cross_dev_both_stem_stop_thai` | orig+eng text, stemming, stopwords, Thai tokenizer |
| cross | dense | `dense_cross_dev_origeng_mean` | mE5-large, mean of the orig and eng scores (S2-4) |
| cross | fusion | `rrf_cross_dev_C_k60_wb0.3` | weighted RRF, k = 60, BM25 weight 0.3, dense weight 1.0 |
| cross | **final** | `temporal_cross_dev_rrfC_llr_l0.1` | LLR re-scoring, lambda = 0.1 |

## Dev numbers (S@10 / MRR@10)

| track | S2-1 fusion | new fusion (S2-11) | S2-5 best (old fusion + LLR) | **final (new fusion + LLR)** |
|---|---|---|---|---|
| mono | 0.8833 / 0.6687 (`rrf_mono_dev_B_k10_wb0.3`) | 0.8875 / 0.6620 | 0.9169 / 0.7205 (`temporal_mono_dev_rrfB_llr_l0.1`) | **0.9177 / 0.7190** |
| cross | 0.6504 / 0.4050 (`rrf_cross_dev_B_k30_wb0.5`) | 0.6884 / 0.4424 | 0.7283 / 0.4637 (`temporal_cross_dev_rrfB_llr_l0.3`) | **0.7373 / 0.5115** |

Full grids: `results/results.md` (rows `rrf_*_dev_{C,D,E}_*` and `temporal_*_dev_rrf{C,D}_*`),
sweeps `configs/sweeps/s2_11_rrf_{mono,cross}_dev.yaml` and `configs/sweeps/s2_11_temporal_dev.yaml`.

Notes for the report:
- **Cross:** the improved dense member gives +3.8 points S@10 before and +0.9 points S@10 / +4.8 points
  MRR after the temporal re-scoring, compared with S2-5.
- **Mono:** the new fusion is within dev noise of the S2-1 fusion (+0.4 points S@10, -0.7 points MRR);
  after the temporal re-scoring the two are practically equal (0.9177 / 0.7190 vs 0.9169 / 0.7205).
  The selection rule picks the new fusion. The old one (`rrf_mono_dev_B_k10_wb0.3`) would be an
  equally defensible choice with one fewer dense variant to compute.
- Both tracks select lambda = 0.1; larger lambda (1, 3) hurts strongly.
- All variants were selected on the same dev set, so the dev numbers are optimistic.

## Not included (limitations)

- **S2-3 cross-encoder reranking** (bge-reranker-v2-m3, zero-shot, eng text): no clear gain over the
  S2-1 fusion on dev (best +0.26 points S@10 mono and +1.26 points cross, both with lower MRR; the
  reranker alone was 7-9 points worse; the mono gain is 7 posts net: eng +4, fra +2, spa +1). It was
  evaluated only on the S2-1 fusion candidates, not on the final candidate lists (new fusion +
  temporal), so the measured effect does not necessarily carry over, and only with English text
  (`text_variant: eng`; `orig` for mono is the obvious untested variant). Its latency (0.06-0.29 s
  per post for N = 20-100) was measured on an RTX 3080 12 GB, not on the demo laptop.
  See `results/rerank_dev_ablation.md`.
- **S2-2 fine-tuned mE5:** not done before the freeze.
- **Temporal signal:** valid for retrospective matching (fact-checks published after the post are
  allowed); the strict "only older fact-checks" setting and the task-rule check are S2-12.

## Test runs decided in advance (for S2-10)

Run once each, in this order, with `--allow-test`, after the team has agreed on this file:

1. Inputs on test (new configs, same settings as the dev ones above):
   `bm25_mono_test_both_stem_stop_thai` (exists), `bm25_mono_test_eng_stem_stop`,
   `dense_mono_test_origeng_both_mean`, `bm25_cross_test_eng_stem_stop` (exists),
   `bm25_cross_test_both_stem_stop_thai`, `dense_cross_test_origeng_mean`.
2. **Ablation without the temporal signal:** `rrf_mono_test_D_k10_wb0.3`, `rrf_cross_test_C_k60_wb0.3`.
3. **Final system:** `temporal_mono_test_rrfD_llr_l0.1`, `temporal_cross_test_rrfC_llr_l0.1`.
4. Stage-1 baselines already on test (not re-run): `bm25_mono_test_both_stem_stop_thai`
   (0.8682 / 0.7130), `bm25_cross_test_eng_stem_stop` (0.6225 / 0.3825), `dense_mono_test_both`
   (0.8862 / 0.7250), `dense_cross_test_eng` (0.6813 / 0.4166).

No other configuration is run on test. Any change to this list needs a dated note here first.

**2026-12-04 decision:** The S2-12 deployment-style filter stays dev-only and is used in the report to qualify the retrospective results. The test split is reserved for the retrospective runs listed above.

**2026-12-05 correction:** The initial test runner ignored the offset-aware timestamp strings in the post
instances. After correcting the parser, repeat only the two frozen LLR runs in step 3. Reuse the saved
RRF rankings and scores, the same train-fitted prior, and the same weight. The original date window and
the list of test configurations stay fixed.
