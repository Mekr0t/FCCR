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

