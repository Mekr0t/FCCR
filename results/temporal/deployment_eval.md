# Deployment-style evaluation of the temporal signal (S2-12, dev only)

Script: `scripts/temporal_deployment.py`; all numbers in `results/temporal/deployment_eval.json`. Dev split only.

**Filter.** From each post's saved top-100 list every candidate whose fact-check timestamp is strictly after the post timestamp (dt < 0) is removed; survivors keep their order. A candidate or post without a valid timestamp is kept (we cannot tell): 9-12% of the top-100 candidates are kept for that reason. Gold is unchanged, so a post whose dated gold fact-checks all come after it cannot be solved. "Unfiltered" rows reproduce the saved `metrics.json` of each run exactly (asserted in the script). Headline S@10 / MRR@10: monolingual = mean over languages, crosslingual = micro over posts. "Answerable" = posts with at least one gold fact-check that survives the filter (dated before the post or undated); "S@10 answerable" is micro S@10 over those posts.

**Approximation.** The filter is applied to the existing top-100 lists, not to a retrieval over a pool that was filtered first; nothing beyond rank 100 is backfilled. About 42% (mono) / 39-40% (cross) of the top-100 candidates are removed, so 128-146 of 1891 mono posts and 14-15 of 552 cross posts are left with fewer than 10 candidates; for the single dense run (dense base rows) the filtered S@10 is therefore a lower bound on a true filtered retrieval. For the RRF and temporal rows the scores depend on the ranks in the unfiltered inputs, so filtering before fusion or re-scoring could reorder the survivors in either direction; those rows are approximations whose direction is not guaranteed. The answerable share (0.235 mono, 0.214 cross) is exact and bounds what any filtered system could reach. The LLR prior was fitted on unfiltered train data and was not refitted, so its "fact-check after post" bins never fire under the filter; numbers are as measured.

| Track | System | Setting | S@10 | MRR@10 | Answerable posts | S@10 answerable |
|---|---|---|---|---|---|---|
| mono | RRF B | unfiltered | 0.8833 | 0.6687 | - | - |
| mono | RRF B | deployment filter | 0.2099 | 0.1613 | 445/1891 (23.5%) | 0.8899 |
| mono | RRF B + temporal LLR | unfiltered | 0.9169 | 0.7205 | - | - |
| mono | RRF B + temporal LLR | deployment filter | 0.2105 | 0.1604 | 445/1891 (23.5%) | 0.8921 |
| mono | dense | unfiltered | 0.8617 | 0.6564 | - | - |
| mono | dense | deployment filter | 0.2048 | 0.1567 | 445/1891 (23.5%) | 0.8697 |
| mono | dense + temporal LLR | unfiltered | 0.8955 | 0.6412 | - | - |
| mono | dense + temporal LLR | deployment filter | 0.2020 | 0.1363 | 445/1891 (23.5%) | 0.8697 |
| cross | RRF B | unfiltered | 0.6504 | 0.4050 | - | - |
| cross | RRF B | deployment filter | 0.1558 | 0.1084 | 118/552 (21.4%) | 0.7288 |
| cross | RRF B + temporal LLR | unfiltered | 0.7283 | 0.4637 | - | - |
| cross | RRF B + temporal LLR | deployment filter | 0.1522 | 0.1075 | 118/552 (21.4%) | 0.7119 |
| cross | dense | unfiltered | 0.5906 | 0.3441 | - | - |
| cross | dense | deployment filter | 0.1359 | 0.0906 | 118/552 (21.4%) | 0.6356 |
| cross | dense + temporal LLR | unfiltered | 0.6449 | 0.3963 | - | - |
| cross | dense + temporal LLR | deployment filter | 0.1250 | 0.0650 | 118/552 (21.4%) | 0.5847 |

Runs used: mono `rrf_mono_dev_B_k10_wb0.3`, `temporal_mono_dev_rrfB_llr_l0.1`, `dense_mono_dev_both`, `temporal_mono_dev_dense_llr_l0.1`; cross `rrf_cross_dev_B_k30_wb0.5`, `temporal_cross_dev_rrfB_llr_l0.3`, `dense_cross_dev_eng`, `temporal_cross_dev_dense_llr_l0.3`. Share of dated dev gold pairs whose fact-check is after the post: 83.1% mono (1749 of 2104), 84.3% cross (511 of 606).

## Report paragraph: which scenario the signal fits

The temporal signal fits retrospective matching, where posts that are already circulating are matched against fact-checks as they are published, for example a moderation queue that re-checks open posts whenever a new fact-check arrives. It does not carry over to a strict "only previously published fact-checks" setting. In dev, 83.1% (mono) and 84.3% (cross) of gold pairs with both dates have a fact-check dated after the post, so removing candidates dated after the post leaves only 23.5% of mono posts and 21.4% of cross posts with any reachable gold fact-check, and S@10 falls from 0.917 to 0.211 (mono) and from 0.728 to 0.152 (cross) for the temporal RRF system, and from 0.883 to 0.210 and from 0.650 to 0.156 for the base. These figures describe one setting: the filter operates on the saved top-100 lists of each run without backfilling beyond rank 100, and candidates (and posts) with a missing timestamp are kept, not removed (9-12% of the top-100 candidates). The filtered numbers are therefore approximate: 128-146 mono and 14-15 cross posts are left with fewer than 10 candidates, the dense base rows are a lower bound on a true filtered retrieval, and the direction is not guaranteed for the fused and temporal rows. The answerable share is exact and caps any system under this setting. On the answerable posts the temporal system has no clear advantage: S@10 is 0.892 vs 0.890 (mono) and 0.712 vs 0.729 (cross) for RRF B, and 0.870 vs 0.870 and 0.585 vs 0.636 for the dense base, i.e. within 0.002 or worse, and MRR@10 is not better in any of the four filtered comparisons that we looked at (0.160 vs 0.161 and 0.108 vs 0.108 for RRF B; lower for dense). A plausible reason (hypothesis, not tested) is that the prior, fitted on unfiltered train data, rewards fact-checks dated shortly after the post, and once those are filtered out it can only promote the remaining candidates in a way that was learned for a different situation; a prior refitted on pre-post pairs only might behave differently, which we did not test. The dev gain of the temporal system (+3.4 / +7.8 points S@10 on the fused base) must therefore be reported as a retrospective-matching result and not as a general retrieval improvement.
