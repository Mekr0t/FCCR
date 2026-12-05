# S2-5 Temporal signal: train analysis and dev ablation

Issue #11. Dev only; the test split was not touched. Aggregates only: no post or fact-check text, no URLs. Reproduce with `scripts/temporal_analysis.py` (train analysis, hard-negative mining, prior fit), `scripts/run_temporal.py --sweep configs/sweeps/temporal_dev.yaml` and `..._single.yaml` (dev runs), `scripts/make_temporal_tables.py` (tables below).

## Definitions

- Timestamps: `instances` is a list of `(unix_seconds | None, platform_or_url)` pairs. Time of an item = earliest valid instance timestamp. Valid = a number in [1990-01-01, 2023-01-01]; anything else counts as missing (the data has one fact-check dated 2108).
- dt = post time - fact-check time, in days. **dt > 0: the fact-check is older than the post; dt < 0: the fact-check was published after the post.**
- Analysis uses `posts_train` of `tasks.json` only (mono: 17,016 posts over 8 languages; cross: 4,972 posts; the two sets are disjoint and share no post with dev). Gold = `pairs.csv` rows of those posts. Random pairs: 10 random non-gold fact-checks per post from the post's task pool (seed 42). Hard negatives: top non-gold neighbours of the post under zero-shot mE5-large (`both` variant), within the post's pool. Top-10 is reported; top-50 is what the LLR prior is fitted on (closer to the candidate depth that is re-scored later). The mined ids are saved (gitignored) in `cache/intfloat--multilingual-e5-large/train_dev_sets/train_hardneg/{monolingual,crosslingual}.json` (post id -> top-50 fact-check ids, gold excluded); the S2-2 fine-tuning issue can reuse them (train posts only). Train-post embeddings are in the new directory `.../both_posts_train/`; existing caches were not written to.

## Train analysis

#### monolingual

| group | n pairs | missing | q5 | q25 | q50 | q75 | q95 | dt<0 | within 7d | within 30d | within 365d |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gold | 19956 | 6.5% | -503.7 | -16.9 | -6.3 | -1.7 | 590.6 | 83.2% | 38.5% | 69.2% | 85.5% |
| random (10/post) | 170160 | 8.0% | -870.6 | -276.8 | 114.2 | 542.1 | 1406.8 | 41.8% | 1.1% | 4.3% | 45.3% |
| hard neg top-10 | 170160 | 8.3% | -827.1 | -187.8 | 0.6 | 327.5 | 1007.8 | 49.4% | 8.4% | 17.5% | 60.5% |
| hard neg top-50 (LLR fit) | 850800 | 8.5% | -848.3 | -226.1 | 21.4 | 380.6 | 1075.0 | 46.4% | 4.2% | 11.2% | 56.4% |

Gold pairs per language:

| group | n pairs | missing | q5 | q25 | q50 | q75 | q95 | dt<0 | within 7d | within 30d | within 365d |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ara | 680 | 7.5% | -1388.4 | -20.6 | -3.1 | 29.3 | 810.8 | 73.6% | 39.1% | 51.7% | 68.8% |
| deu | 830 | 5.3% | -146.5 | -16.9 | -6.6 | -1.9 | 383.5 | 85.0% | 38.4% | 73.7% | 91.9% |
| eng | 5446 | 7.1% | -315.0 | -13.1 | -5.8 | -1.2 | 494.7 | 81.0% | 42.7% | 74.7% | 88.7% |
| fra | 1667 | 8.8% | -454.2 | -13.0 | -5.2 | -1.1 | 625.6 | 80.0% | 39.6% | 67.7% | 82.2% |
| msa | 1169 | 8.4% | -1060.8 | -49.5 | -15.1 | -7.5 | 227.7 | 92.5% | 16.1% | 61.4% | 84.6% |
| por | 3386 | 4.6% | -613.3 | -17.1 | -5.6 | -1.8 | 316.2 | 89.0% | 47.1% | 73.4% | 88.3% |
| spa | 6313 | 5.8% | -469.6 | -17.9 | -6.4 | -1.6 | 717.7 | 81.4% | 34.9% | 65.3% | 83.0% |
| tha | 465 | 8.6% | -543.5 | -28.1 | -9.9 | -5.2 | 390.1 | 91.8% | 28.0% | 68.0% | 86.6% |

Timestamp quality (train posts and the fact-checks of their gold / hard-negative pairs):

| table | n | no raw timestamp | no valid timestamp | out-of-range only | multi-instance | min vs max differ > 30d |
|---|---|---|---|---|---|---|
| posts | 17016 | 1227 | 1227 | 0 | 567 | 230 |
| fact_checks | 88566 | 1670 | 1671 | 1 | 1566 | 37 |

#### crosslingual

| group | n pairs | missing | q5 | q25 | q50 | q75 | q95 | dt<0 | within 7d | within 30d | within 365d |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gold | 5787 | 8.1% | -362.0 | -15.8 | -7.2 | -2.3 | 546.5 | 85.1% | 36.1% | 72.9% | 87.4% |
| random (10/post) | 49720 | 10.5% | -830.3 | -246.1 | 168.6 | 657.1 | 1931.1 | 39.3% | 1.0% | 4.0% | 42.0% |
| hard neg top-10 | 49720 | 15.8% | -784.4 | -165.9 | -0.3 | 298.1 | 925.4 | 50.6% | 11.1% | 20.9% | 62.9% |
| hard neg top-50 (LLR fit) | 248600 | 16.5% | -812.4 | -209.8 | 12.3 | 354.5 | 1005.6 | 47.1% | 5.7% | 13.2% | 58.6% |

Timestamp quality (train posts and the fact-checks of their gold / hard-negative pairs):

| table | n | no raw timestamp | no valid timestamp | out-of-range only | multi-instance | min vs max differ > 30d |
|---|---|---|---|---|---|---|
| posts | 4972 | 441 | 441 | 0 | 169 | 68 |
| fact_checks | 53127 | 1744 | 1745 | 1 | 1188 | 25 |


### Distributions

Quantiles are in days (negative = fact-check after the post); "missing" is the share of pairs where either side has no valid timestamp (such pairs are excluded from the quantiles and fractions). Multi-instance policy: min. The min-vs-max table shows how often the choice matters.

Gold pairs are tightly concentrated: median dt is about -6 to -7 days, 69-73% of gold pairs are within 30 days and 85-87% within a year, and in 83-85% of them the fact-check was published **after** the post (so the positive-dt convention above is mostly empty for gold). Random pairs are spread over years (median +114 / +169 days, 4% within 30 days). Hard negatives sit in between: they are semantically close but not particularly close in time (top-10: 17-21% within 30 days; top-50: 11-13%; about half of them are older than the post), and the gap between gold and hard negatives is what makes the signal usable on top of a retriever. The coarse histogram below shows the shape: gold mass is almost entirely in "fact-check 1-30 days after the post" (about 64-69% in mono/cross), with a small secondary lump of old fact-checks (more than a year before the post, about 8%) which is the typical case of a recycled claim; hard negatives and random pairs have a much heavier tail beyond 90 days on both sides.

#### Coarse histogram of delta t (share of pairs with a timestamp on both sides; dt = post time - fact-check time)

Built from the 0.5-wide signed-log bins of `delta_hist.json`; a bin is assigned by its centre. 'FC after post' = dt < 0.

**monolingual**

| side / |dt| | gold | random | hard neg top-10 | hard neg top-50 |
|---|---|---|---|---|
| FC after post, 0-1d | 2.3% # | 0.1% | 0.8% | 0.3% |
| FC after post, 1-7d | 31.2% ############ | 0.4% | 4.5% | 2.0% |
| FC after post, 7-30d | 33.1% ############# | 1.8% | 6.7% | 4.5% |
| FC after post, 30-90d | 5.2% ## | 3.7% | 6.0% | 5.5% |
| FC after post, 90-365d | 5.7% ## | 17.1% | 16.6% | 17.9% |
| FC after post, >365d | 5.7% ## | 18.7% | 14.8% | 16.1% |
| FC before post, 0-1d | 0.8%  | 0.1% | 0.6% | 0.3% |
| FC before post, 1-7d | 1.8% # | 0.4% | 2.0% | 1.3% |
| FC before post, 7-30d | 0.7%  | 1.8% | 3.4% | 3.2% |
| FC before post, 30-90d | 1.0%  | 4.1% | 5.0% | 5.2% |
| FC before post, 90-365d | 4.8% ## | 19.7% | 18.1% | 19.7% |
| FC before post, >365d | 7.7% ### | 32.0% | 21.4% | 23.9% |

**crosslingual**

| side / |dt| | gold | random | hard neg top-10 | hard neg top-50 |
|---|---|---|---|---|
| FC after post, 0-1d | 1.6% # | 0.0% | 1.1% | 0.5% |
| FC after post, 1-7d | 28.8% ############ | 0.4% | 6.3% | 2.9% |
| FC after post, 7-30d | 40.4% ################ | 1.7% | 7.5% | 5.1% |
| FC after post, 30-90d | 5.1% ## | 3.6% | 5.7% | 5.6% |
| FC after post, 90-365d | 4.7% ## | 15.9% | 16.1% | 17.6% |
| FC after post, >365d | 4.5% ## | 17.6% | 13.9% | 15.4% |
| FC before post, 0-1d | 1.0%  | 0.0% | 0.8% | 0.4% |
| FC before post, 1-7d | 1.1%  | 0.4% | 2.3% | 1.5% |
| FC before post, 7-30d | 0.4%  | 1.7% | 3.3% | 3.3% |
| FC before post, 30-90d | 0.9%  | 3.7% | 4.8% | 5.1% |
| FC before post, 90-365d | 4.2% ## | 18.2% | 18.1% | 20.1% |
| FC before post, >365d | 7.2% ### | 36.7% | 20.1% | 22.5% |


## Feature and dev ablation

Re-scoring of each post's existing top-100 candidate list (the candidate set, and hence S@100, does not change):

`s(d) = base(d) / base(top-1 of the post) + lam * f(dt(post, d))`

- Base: for the fusion runs the weighted RRF score recomputed with the same arithmetic as `src/retrieval/fusion.py` from the run's inputs (checked against the fused order in a unit test); for a single run 1/(60 + rank). Dividing by the post's top-1 base score puts the base term in (0, 1], so lam means the same for every base. With RRF k = 10 the base gap between ranks 1 and 10 is about 0.5, so lam of 0.1-0.3 lets a feature value of +-2 reorder neighbours without overriding strong semantic evidence. The grid is log-spaced: 0, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3.
- Primary feature f = LLR prior: `log p_gold(x) - log p_hardneg(x)` with x = sign(dt) ln(1 + |dt|), 40 bins of width 0.5 on [-10, 10], Laplace smoothing alpha = 1, clipped to [-4, 4], out-of-range x goes to the end bins, missing timestamp (post or fact-check) gives 0. One prior per track, fitted on train only (mono: 18,664 gold and 778,753 hard-negative pairs with valid timestamps; cross: 5,318 and 207,528); stored in `results/temporal/llr_prior.json` with its provenance, histogram data in `results/temporal/delta_hist.json`.
- Comparison feature f = decay: `-min(|dt| / tau, 10)` (the log of exp(-|dt|/tau), capped), tau in {7, 30, 90, 365} days; a missing timestamp gives -1 (the value at |dt| = tau). It is symmetric in the sign of dt, so it cannot express "fact-checks come after the post".
- lam = 0 reproduces the base run exactly (S@10 and MRR identical for both bases in both tracks; the lam = 0 runs are `temporal_*_l0`).

### Dev ablation (S@10; mono = mean over languages, cross = micro)

Base runs: mono `rrf_mono_dev_B_k10_wb0.3` (0.8833), cross `rrf_cross_dev_B_k30_wb0.5` (0.6504); the best LLR lam of each track is also applied to the single dense runs `dense_mono_dev_both` and `dense_cross_dev_eng`. Selection is by dev S@10 (tie-break MRR).

#### monolingual: S@10 on dev over the grid (base rrf_mono_dev_B_k10_wb0.3, fused top-100 re-scored)

| feature | lam=0 | lam=0.003 | lam=0.01 | lam=0.03 | lam=0.1 | lam=0.3 | lam=1 | lam=3 |
|---|---|---|---|---|---|---|---|---|
| none (base) | 0.8833 | 0.8833 | 0.8833 | 0.8833 | 0.8833 | 0.8833 | 0.8833 | 0.8833 |
| LLR prior | - | 0.8833 | 0.8861 | 0.8934 | 0.9169 | 0.9143 | 0.8147 | 0.7436 |
| decay tau=7d | - | 0.8829 | 0.8891 | 0.9026 | 0.8523 | 0.8010 | 0.7558 | 0.7363 |
| decay tau=30d | - | 0.8846 | 0.8868 | 0.8956 | 0.8432 | 0.7600 | 0.7300 | 0.6893 |
| decay tau=90d | - | 0.8836 | 0.8846 | 0.8850 | 0.8662 | 0.7825 | 0.7354 | 0.7134 |
| decay tau=365d | - | 0.8833 | 0.8836 | 0.8846 | 0.8870 | 0.8759 | 0.7802 | 0.7390 |

#### crosslingual: S@10 on dev over the grid (base rrf_cross_dev_B_k30_wb0.5, fused top-100 re-scored)

| feature | lam=0 | lam=0.003 | lam=0.01 | lam=0.03 | lam=0.1 | lam=0.3 | lam=1 | lam=3 |
|---|---|---|---|---|---|---|---|---|
| none (base) | 0.6504 | 0.6504 | 0.6504 | 0.6504 | 0.6504 | 0.6504 | 0.6504 | 0.6504 |
| LLR prior | - | 0.6522 | 0.6612 | 0.6739 | 0.7156 | 0.7283 | 0.6413 | 0.6141 |
| decay tau=7d | - | 0.6540 | 0.6685 | 0.6902 | 0.6449 | 0.5960 | 0.5326 | 0.5217 |
| decay tau=30d | - | 0.6540 | 0.6685 | 0.6902 | 0.6286 | 0.5906 | 0.5562 | 0.5236 |
| decay tau=90d | - | 0.6522 | 0.6594 | 0.6757 | 0.6558 | 0.6123 | 0.5888 | 0.5580 |
| decay tau=365d | - | 0.6504 | 0.6540 | 0.6594 | 0.6757 | 0.6667 | 0.6159 | 0.5851 |

#### Best configuration per track and feature (chosen on dev S@10, tie-break MRR)

| track | base | feature | lam | tau | S@10 | MRR@10 | S@20 | S@50 | S@100 | delta S@10 | delta MRR | delta S@20 | delta S@50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mono | dense (dense_mono_dev_both) | none | 0 | - | 0.8617 | 0.6564 | 0.8853 | 0.9197 | 0.9412 | - | - | - | - |
| mono | dense | llr | 0.1 | - | 0.8955 | 0.6412 | 0.9159 | 0.9347 | 0.9412 | +0.0337 | -0.0152 | +0.0306 | +0.0150 |
| mono | RRF B (rrf_mono_dev_B_k10_wb0.3) | none | 0 | - | 0.8833 | 0.6687 | 0.9094 | 0.9345 | 0.9507 | - | - | - | - |
| mono | RRF B | llr | 0.1 | - | 0.9169 | 0.7205 | 0.9340 | 0.9465 | 0.9507 | +0.0336 | +0.0518 | +0.0246 | +0.0121 |
| mono | RRF B | decay | 0.03 | 7.0 | 0.9026 | 0.6926 | 0.9272 | 0.9447 | 0.9507 | +0.0193 | +0.0240 | +0.0179 | +0.0102 |
| cross | dense (dense_cross_dev_eng) | none | 0 | - | 0.5906 | 0.3441 | 0.6576 | 0.7138 | 0.7554 | - | - | - | - |
| cross | dense | llr | 0.3 | - | 0.6449 | 0.3963 | 0.7101 | 0.7446 | 0.7554 | +0.0543 | +0.0521 | +0.0525 | +0.0308 |
| cross | RRF B (rrf_cross_dev_B_k30_wb0.5) | none | 0 | - | 0.6504 | 0.4050 | 0.6957 | 0.7591 | 0.7899 | - | - | - | - |
| cross | RRF B | llr | 0.3 | - | 0.7283 | 0.4637 | 0.7554 | 0.7772 | 0.7899 | +0.0779 | +0.0587 | +0.0598 | +0.0181 |
| cross | RRF B | decay | 0.03 | 7.0 | 0.6902 | 0.4418 | 0.7319 | 0.7790 | 0.7899 | +0.0399 | +0.0368 | +0.0362 | +0.0199 |

#### Per-language S@10, best monolingual config (temporal_mono_dev_rrfB_llr_l0.1) vs base (rrf_mono_dev_B_k10_wb0.3)

| lang | n posts | base | + temporal (LLR) | delta |
|---|---|---|---|---|
| ara | 78 | 0.8974 | 0.9487 | +0.0513 |
| deu | 83 | 0.8554 | 0.9157 | +0.0602 |
| eng | 478 | 0.8159 | 0.8494 | +0.0335 |
| fra | 188 | 0.8883 | 0.9309 | +0.0426 |
| msa | 105 | 0.8952 | 0.9143 | +0.0190 |
| por | 302 | 0.8609 | 0.8907 | +0.0298 |
| spa | 615 | 0.9008 | 0.9333 | +0.0325 |
| tha | 42 | 0.9524 | 0.9524 | +0.0000 |


**Chosen configuration:** LLR prior, lam = 0.1 for monolingual and lam = 0.3 for crosslingual (S@10 0.9169 and 0.7283 on the fused base, +3.4 and +7.8 points); no tau, since the decay feature is the weaker comparison. Both optima are interior to the grid and neighbouring lam values (0.1 / 0.3) are within about 0.3 points in mono and 1.3 in cross, but the cross MRR is higher at lam = 0.1 (0.4755 vs 0.4637), so lam in 0.1-0.3 is a plateau rather than a sharp optimum. `scripts/score_official.py` on both best prediction files agrees with `src/evaluate.py` (0.9169 mono with identical per-language scores, 0.728261 cross).

## Interpretation

The temporal signal helps a lot in both tracks and for every base: +3.4 / +7.8 points S@10 over the best fused run, +3.4 / +5.4 over the single dense run, and it also lifts MRR (+0.052 / +0.059 on the fused base) and S@20/S@50, i.e. the candidates a later reranker would see first. The LLR prior beats the symmetric decay at every tau (best decay +1.9 / +4.0 points), and it degrades more gracefully when lam is too large; a plausible reason (hypothesis, not tested separately) is that the data are strongly asymmetric (fact-check mostly 1-30 days after the post) and that the LLR also learns that very old fact-checks are unlikely while still allowing the small group of recycled-claim gold pairs. Crosslingual gains more than monolingual, plausibly because the cross pool (153,743 fact-checks) holds many more semantically similar distractors that the date can rule out; again a hypothesis. In mono the gain is positive for seven of eight languages and zero for tha (42 posts), and the language ordering of the gains (largest for deu/ara/fra, smallest for msa) should not be over-read given 42-615 posts per language. The one negative effect is MRR for the single dense mono run (-0.015, S@10 +3.4): with a flat 1/(60 + rank) base the same lam is relatively stronger than on the sharper RRF base, so the best lam of the fusion base is not optimal for a single run (it was deliberately not re-tuned). Limits: the signal reorders only the top-100, so S@100 is unchanged; 7-9% of posts and 2-3% of fact-checks have no valid timestamp and get no help; the fusion lam and feature were chosen on the same dev set they are reported on (one scalar and one choice of feature out of 35 grid points per track, so the optimism is probably small compared with the gain, but it is not zero); and the gold-vs-negative gap depends on how this dataset was built (fact-checks linked to posts that were collected around the same time), which may differ from a deployment where a post arrives before any fact-check exists.

## Justification for the report

Both posts and fact-checks carry publication timestamps in their `instances` metadata, which the organizers document as supplied fields, and the task is evaluated over a provided candidate pool. We found no explicit ruling on timestamp-based reranking in the public task description (https://disai.eu/semeval-2025/) or in the task paper (https://aclanthology.org/2025.semeval-1.323.pdf, Sections 3.1-3.2); we make no claim that the organizers allow or forbid it. The dev result therefore measures retrospective matching with the supplied pool: 83-85% of dated gold pairs in the train analysis have a fact-check published after the post, so the signal would not be available in a real-time deployment, where the matching fact-check does not exist yet when the post arrives. Within that setting, using the date difference is not label leakage: no gold information, no future text and no test-set statistic enters the feature. The prior p(dt | gold) / p(dt | hard negative) is estimated on the training split only (train posts, their gold pairs and hard negatives mined with the zero-shot retriever; dev and test posts were never used), the weight lam and the choice between the LLR prior and the exponential decay were tuned on dev, and the test split is not used for any decision. We treat the temporal signal as a re-scoring term added to the fused retrieval score, with a neutral value when a timestamp is missing, so it can only act when both dates are known. The assumption it relies on is that fact-checks are usually written shortly after the claim spreads; this holds in this dataset (median gold dt about 6 days) but is a property of the data collection and should be stated as a limitation.

## Caveats to state prominently in the report (added after the judge review)

- **Which deployment this assumes.** 83-85% of gold fact-checks are dated *after* the post: the post spread first and was fact-checked days later. The signal therefore fits **retrospective matching**, where posts that are already circulating are re-checked as new fact-checks arrive, for example platform moderation queues. It does not fit a strictly "previously fact-checked" setting where only fact-checks older than the post exist; there most of the gain cannot be expected. The report must name the scenario and must not present the dev gain as a general retrieval improvement. A deployment-style evaluation on dev that drops candidates dated after the post leaves only 23.5% (mono) / 21.4% (cross) of posts with a reachable gold fact-check and S@10 falls to about 0.21 / 0.15 for both the base and the temporal system, with no temporal gain on the answerable posts (approximation: the filter is applied to the saved top-100 lists); see `results/temporal/deployment_eval.md`.
- **Task rules checked, no explicit ruling found** (details and quotes: `results/temporal/rules_check.md`, S2-12). The task page (https://disai.eu/semeval-2025/), the official repo README and the task overview paper were checked; the overview paper was read in its arXiv HTML version (https://arxiv.org/html/2505.10740v1, same paper as https://aclanthology.org/2025.semeval-1.323.pdf, whose PDF text could not be extracted in S2-12). The organizers document the `instances` timestamps as supplied fields and evaluate over a provided candidate pool. The only explicit rule found bans external datasets beyond the shared-task dataset; the timestamps are part of that dataset, so the ban does not appear to cover them, but this is our reading, not a statement by the organizers. The Codabench competition pages could not be read automatically, so the Codabench terms are still unchecked. At least one participating team (NCL-AR, https://aclanthology.org/2025.semeval-1.44/) used post upload times as a filter, which shows the idea was used in the task but does not settle whether it was allowed. The report therefore states the dev result as retrospective matching with the supplied pool and does not claim the organizers allow or forbid the signal.
- **Missing timestamps.** 7.2% of mono and 8.9% of cross train posts, and 1.9% (mono) / 3.3% (cross) of fact-checks in the train pairs, have no valid timestamp. The interpretation paragraph rounds the fact-check figure to "2-3%".

## Notes

- Plot: matplotlib is not installed in `.venv`, so the "plot" is the coarse text histogram above plus the machine-readable `results/temporal/delta_hist.json` (0.5-wide signed-log bin edges and counts for gold / random / hard negatives, per track). A plotting script can be added once matplotlib is approved and pinned.
- Optional URL-slug tokens: skipped.
- Test split: not run (`scripts/run_temporal.py` refuses `eval_split: test` without `--allow-test`).
