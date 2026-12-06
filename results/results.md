| run | model | variant | pool | split | track | S@10 | MRR@10 | macro S@10 |
|---|---|---|---|---|---|---|---|---|
| bm25_sample_eng | bm25 | eng | all | sample | - | 0.9574 | 0.7794 | 0.9649 |
| bm25_sample_orig | bm25 | orig | all | sample | - | 0.7021 | 0.5497 | 0.7495 |
| bm25_mono_dev_eng | bm25 | eng | per-language | dev | monolingual | 0.6847 | 0.4942 | 0.6847 |
| bm25_cross_dev_eng | bm25 | eng | all | dev | crosslingual | 0.4130 | 0.2469 | - |
| bm25_mono_dev_orig | bm25 | orig | per-language | dev | monolingual | 0.7003 | 0.5090 | 0.7003 |
| bm25_mono_test_eng | bm25 | eng | per-language | test | monolingual | 0.7714 | 0.6224 | 0.7714 |
| bm25_cross_test_eng | bm25 | eng | all | test | crosslingual | 0.5373 | 0.3391 | - |
| dense_sample_eng | mE5-large | eng | all | sample | - | 0.9574 | 0.9220 | 0.9649 |
| dense_mono_dev_eng | mE5-large | eng | per-language | dev | monolingual | 0.8272 | 0.6114 | 0.8272 |
| dense_mono_dev_orig | mE5-large | orig | per-language | dev | monolingual | 0.8205 | 0.5988 | 0.8205 |
| dense_mono_dev_both | mE5-large | both | per-language | dev | monolingual | 0.8617 | 0.6564 | 0.8617 |
| dense_cross_dev_eng | mE5-large | eng | all | dev | crosslingual | 0.5906 | 0.3441 | - |
| dense_cross_dev_orig | mE5-large | orig | all | dev | crosslingual | 0.5344 | 0.3302 | - |
| dense_mono_test_both | mE5-large | both | per-language | test | monolingual | 0.8862 | 0.7250 | 0.8862 |
| dense_cross_test_eng | mE5-large | eng | all | test | crosslingual | 0.6813 | 0.4166 | - |
| dense_cross_dev_both | mE5-large | both | all | dev | crosslingual | 0.5326 | 0.3382 | - |
| bm25_mono_dev_eng_stem | bm25 | eng | per-language | dev | monolingual | 0.7228 | 0.5230 | 0.7228 |
| bm25_mono_dev_eng_stem_stop | bm25 | eng | per-language | dev | monolingual | 0.7729 | 0.5697 | 0.7729 |
| bm25_mono_dev_orig_thai | bm25 | orig | per-language | dev | monolingual | 0.7152 | 0.5395 | 0.7152 |
| bm25_mono_dev_orig_stem_stop_thai | bm25 | orig | per-language | dev | monolingual | 0.7767 | 0.5794 | 0.7767 |
| bm25_mono_dev_both_stem_stop_thai | bm25 | both | per-language | dev | monolingual | 0.7930 | 0.5943 | 0.7930 |
| bm25_cross_dev_eng_stem_stop | bm25 | eng | all | dev | crosslingual | 0.5199 | 0.2931 | - |
| bm25_cross_dev_both_stem_stop_thai | bm25 | both | all | dev | crosslingual | 0.4891 | 0.3108 | - |
| bm25_mono_test_both_stem_stop_thai | bm25 | both | per-language | test | monolingual | 0.8682 | 0.7130 | 0.8682 |
| bm25_cross_test_eng_stem_stop | bm25 | eng | all | test | crosslingual | 0.6225 | 0.3825 | - |
| bm25_mono_test_both_stem_stop_thai_repro_20261022 | bm25 | both | per-language | test | monolingual | 0.8682 | 0.7130 | 0.8682 |
| bm25_cross_test_eng_stem_stop_repro_20261022 | bm25 | eng | all | test | crosslingual | 0.6225 | 0.3825 | - |
| dense_mono_test_both_repro_20261022 | mE5-large | both | per-language | test | monolingual | 0.8862 | 0.7250 | 0.8862 |
| dense_cross_test_eng_repro_20261022 | mE5-large | eng | all | test | crosslingual | 0.6810 | 0.4163 | - |
| rrf_sample_eng | RRF(bm25+mE5) | bm25eng+e5eng | all | sample | - | 0.9574 | 0.9362 | 0.9649 |
| rrf_mono_dev_A_k10_wb0.3 | RRF(bm25+mE5) | bm25both+e5both | per-language | dev | monolingual | 0.8730 | 0.6697 | 0.8730 |
| rrf_mono_dev_A_k10_wb0.5 | RRF(bm25+mE5) | bm25both+e5both | per-language | dev | monolingual | 0.8824 | 0.6696 | 0.8824 |
| rrf_mono_dev_A_k10_wb1.0 | RRF(bm25+mE5) | bm25both+e5both | per-language | dev | monolingual | 0.8781 | 0.6680 | 0.8781 |
| rrf_mono_dev_A_k30_wb0.3 | RRF(bm25+mE5) | bm25both+e5both | per-language | dev | monolingual | 0.8753 | 0.6702 | 0.8753 |
| rrf_mono_dev_A_k30_wb0.5 | RRF(bm25+mE5) | bm25both+e5both | per-language | dev | monolingual | 0.8788 | 0.6693 | 0.8788 |
| rrf_mono_dev_A_k30_wb1.0 | RRF(bm25+mE5) | bm25both+e5both | per-language | dev | monolingual | 0.8817 | 0.6665 | 0.8817 |
| rrf_mono_dev_A_k60_wb0.3 | RRF(bm25+mE5) | bm25both+e5both | per-language | dev | monolingual | 0.8758 | 0.6694 | 0.8758 |
| rrf_mono_dev_A_k60_wb0.5 | RRF(bm25+mE5) | bm25both+e5both | per-language | dev | monolingual | 0.8807 | 0.6670 | 0.8807 |
| rrf_mono_dev_A_k60_wb1.0 | RRF(bm25+mE5) | bm25both+e5both | per-language | dev | monolingual | 0.8778 | 0.6653 | 0.8778 |
| rrf_mono_dev_A_k100_wb0.3 | RRF(bm25+mE5) | bm25both+e5both | per-language | dev | monolingual | 0.8807 | 0.6676 | 0.8807 |
| rrf_mono_dev_A_k100_wb0.5 | RRF(bm25+mE5) | bm25both+e5both | per-language | dev | monolingual | 0.8791 | 0.6655 | 0.8791 |
| rrf_mono_dev_A_k100_wb1.0 | RRF(bm25+mE5) | bm25both+e5both | per-language | dev | monolingual | 0.8731 | 0.6641 | 0.8731 |
| rrf_mono_dev_B_k10_wb0.3 | RRF(bm25+bm25eng+mE5) | bm25both+bm25eng+e5both | per-language | dev | monolingual | 0.8833 | 0.6687 | 0.8833 |
| rrf_mono_dev_B_k10_wb0.5 | RRF(bm25+bm25eng+mE5) | bm25both+bm25eng+e5both | per-language | dev | monolingual | 0.8745 | 0.6627 | 0.8745 |
| rrf_mono_dev_B_k10_wb1.0 | RRF(bm25+bm25eng+mE5) | bm25both+bm25eng+e5both | per-language | dev | monolingual | 0.8511 | 0.6364 | 0.8511 |
| rrf_mono_dev_B_k30_wb0.3 | RRF(bm25+bm25eng+mE5) | bm25both+bm25eng+e5both | per-language | dev | monolingual | 0.8800 | 0.6640 | 0.8800 |
| rrf_mono_dev_B_k30_wb0.5 | RRF(bm25+bm25eng+mE5) | bm25both+bm25eng+e5both | per-language | dev | monolingual | 0.8747 | 0.6562 | 0.8747 |
| rrf_mono_dev_B_k30_wb1.0 | RRF(bm25+bm25eng+mE5) | bm25both+bm25eng+e5both | per-language | dev | monolingual | 0.8463 | 0.6417 | 0.8463 |
| rrf_mono_dev_B_k60_wb0.3 | RRF(bm25+bm25eng+mE5) | bm25both+bm25eng+e5both | per-language | dev | monolingual | 0.8788 | 0.6619 | 0.8788 |
| rrf_mono_dev_B_k60_wb0.5 | RRF(bm25+bm25eng+mE5) | bm25both+bm25eng+e5both | per-language | dev | monolingual | 0.8731 | 0.6543 | 0.8731 |
| rrf_mono_dev_B_k60_wb1.0 | RRF(bm25+bm25eng+mE5) | bm25both+bm25eng+e5both | per-language | dev | monolingual | 0.8481 | 0.6424 | 0.8481 |
| rrf_mono_dev_B_k100_wb0.3 | RRF(bm25+bm25eng+mE5) | bm25both+bm25eng+e5both | per-language | dev | monolingual | 0.8696 | 0.6589 | 0.8696 |
| rrf_mono_dev_B_k100_wb0.5 | RRF(bm25+bm25eng+mE5) | bm25both+bm25eng+e5both | per-language | dev | monolingual | 0.8662 | 0.6520 | 0.8662 |
| rrf_mono_dev_B_k100_wb1.0 | RRF(bm25+bm25eng+mE5) | bm25both+bm25eng+e5both | per-language | dev | monolingual | 0.8504 | 0.6435 | 0.8504 |
| rrf_cross_dev_A_k10_wb0.3 | RRF(bm25+mE5) | bm25eng+e5eng | all | dev | crosslingual | 0.6141 | 0.3681 | - |
| rrf_cross_dev_A_k10_wb0.5 | RRF(bm25+mE5) | bm25eng+e5eng | all | dev | crosslingual | 0.6304 | 0.3807 | - |
| rrf_cross_dev_A_k10_wb1.0 | RRF(bm25+mE5) | bm25eng+e5eng | all | dev | crosslingual | 0.6304 | 0.3847 | - |
| rrf_cross_dev_A_k30_wb0.3 | RRF(bm25+mE5) | bm25eng+e5eng | all | dev | crosslingual | 0.6232 | 0.3853 | - |
| rrf_cross_dev_A_k30_wb0.5 | RRF(bm25+mE5) | bm25eng+e5eng | all | dev | crosslingual | 0.6322 | 0.3932 | - |
| rrf_cross_dev_A_k30_wb1.0 | RRF(bm25+mE5) | bm25eng+e5eng | all | dev | crosslingual | 0.6413 | 0.3874 | - |
| rrf_cross_dev_A_k60_wb0.3 | RRF(bm25+mE5) | bm25eng+e5eng | all | dev | crosslingual | 0.6286 | 0.3904 | - |
| rrf_cross_dev_A_k60_wb0.5 | RRF(bm25+mE5) | bm25eng+e5eng | all | dev | crosslingual | 0.6322 | 0.3915 | - |
| rrf_cross_dev_A_k60_wb1.0 | RRF(bm25+mE5) | bm25eng+e5eng | all | dev | crosslingual | 0.6359 | 0.3878 | - |
| rrf_cross_dev_A_k100_wb0.3 | RRF(bm25+mE5) | bm25eng+e5eng | all | dev | crosslingual | 0.6359 | 0.3921 | - |
| rrf_cross_dev_A_k100_wb0.5 | RRF(bm25+mE5) | bm25eng+e5eng | all | dev | crosslingual | 0.6359 | 0.3917 | - |
| rrf_cross_dev_A_k100_wb1.0 | RRF(bm25+mE5) | bm25eng+e5eng | all | dev | crosslingual | 0.6322 | 0.3887 | - |
| rrf_cross_dev_B_k10_wb0.3 | RRF(bm25+bm25both+mE5) | bm25eng+bm25both+e5eng | all | dev | crosslingual | 0.6377 | 0.3909 | - |
| rrf_cross_dev_B_k10_wb0.5 | RRF(bm25+bm25both+mE5) | bm25eng+bm25both+e5eng | all | dev | crosslingual | 0.6413 | 0.4049 | - |
| rrf_cross_dev_B_k10_wb1.0 | RRF(bm25+bm25both+mE5) | bm25eng+bm25both+e5eng | all | dev | crosslingual | 0.6286 | 0.3829 | - |
| rrf_cross_dev_B_k30_wb0.3 | RRF(bm25+bm25both+mE5) | bm25eng+bm25both+e5eng | all | dev | crosslingual | 0.6395 | 0.4036 | - |
| rrf_cross_dev_B_k30_wb0.5 | RRF(bm25+bm25both+mE5) | bm25eng+bm25both+e5eng | all | dev | crosslingual | 0.6504 | 0.4050 | - |
| rrf_cross_dev_B_k30_wb1.0 | RRF(bm25+bm25both+mE5) | bm25eng+bm25both+e5eng | all | dev | crosslingual | 0.6178 | 0.3922 | - |
| rrf_cross_dev_B_k60_wb0.3 | RRF(bm25+bm25both+mE5) | bm25eng+bm25both+e5eng | all | dev | crosslingual | 0.6377 | 0.4009 | - |
| rrf_cross_dev_B_k60_wb0.5 | RRF(bm25+bm25both+mE5) | bm25eng+bm25both+e5eng | all | dev | crosslingual | 0.6467 | 0.4041 | - |
| rrf_cross_dev_B_k60_wb1.0 | RRF(bm25+bm25both+mE5) | bm25eng+bm25both+e5eng | all | dev | crosslingual | 0.6232 | 0.3966 | - |
| rrf_cross_dev_B_k100_wb0.3 | RRF(bm25+bm25both+mE5) | bm25eng+bm25both+e5eng | all | dev | crosslingual | 0.6413 | 0.4019 | - |
| rrf_cross_dev_B_k100_wb0.5 | RRF(bm25+bm25both+mE5) | bm25eng+bm25both+e5eng | all | dev | crosslingual | 0.6467 | 0.4032 | - |
| rrf_cross_dev_B_k100_wb1.0 | RRF(bm25+bm25both+mE5) | bm25eng+bm25both+e5eng | all | dev | crosslingual | 0.6232 | 0.3995 | - |
| dense_sample_origeng_max | mE5-large | orig+eng | all | sample | - | 0.9787 | 0.9379 | 0.9825 |
| dense_mono_dev_origeng_max | mE5-large | orig+eng | per-language | dev | monolingual | 0.8227 | 0.6124 | 0.8227 |
| dense_mono_dev_origeng_mean | mE5-large | orig+eng | per-language | dev | monolingual | 0.8542 | 0.6368 | 0.8542 |
| dense_mono_dev_origeng_rrf | mE5-large | orig+eng | per-language | dev | monolingual | 0.8462 | 0.6255 | 0.8462 |
| dense_mono_dev_origeng_both_mean | mE5-large | orig+eng+both | per-language | dev | monolingual | 0.8625 | 0.6491 | 0.8625 |
| dense_mono_dev_both_chunkmax | mE5-large | both+chunkmax | per-language | dev | monolingual | 0.8629 | 0.6553 | 0.8629 |
| dense_mono_dev_both_chunkmean | mE5-large | both+chunkmean | per-language | dev | monolingual | 0.8561 | 0.6476 | 0.8561 |
| dense_cross_dev_origeng_mean | mE5-large | orig+eng | all | dev | crosslingual | 0.6467 | 0.3887 | - |
| dense_cross_dev_origeng_rrf | mE5-large | orig+eng | all | dev | crosslingual | 0.6214 | 0.3774 | - |
| dense_cross_dev_origeng_both_mean | mE5-large | orig+eng+both | all | dev | crosslingual | 0.6341 | 0.3899 | - |
| dense_cross_dev_both_chunkmax | mE5-large | both+chunkmax | all | dev | crosslingual | 0.5362 | 0.3402 | - |
| dense_cross_dev_both_chunkmean | mE5-large | both+chunkmean | all | dev | crosslingual | 0.5308 | 0.3363 | - |
| dense_cross_dev_origeng_max | mE5-large | orig+eng | all | dev | crosslingual | 0.5725 | 0.3387 | - |
| temporal_mono_dev_rrfB_l0 | RRF B + temporal | rrfB+none | per-language | dev | monolingual | 0.8833 | 0.6687 | 0.8833 |
| temporal_mono_dev_rrfB_llr_l0.003 | RRF B + temporal | rrfB+llr | per-language | dev | monolingual | 0.8833 | 0.6723 | 0.8833 |
| temporal_mono_dev_rrfB_decay_t7_l0.003 | RRF B + temporal | rrfB+decay7 | per-language | dev | monolingual | 0.8829 | 0.6733 | 0.8829 |
| temporal_mono_dev_rrfB_decay_t30_l0.003 | RRF B + temporal | rrfB+decay30 | per-language | dev | monolingual | 0.8846 | 0.6729 | 0.8846 |
| temporal_mono_dev_rrfB_decay_t90_l0.003 | RRF B + temporal | rrfB+decay90 | per-language | dev | monolingual | 0.8836 | 0.6722 | 0.8836 |
| temporal_mono_dev_rrfB_decay_t365_l0.003 | RRF B + temporal | rrfB+decay365 | per-language | dev | monolingual | 0.8833 | 0.6692 | 0.8833 |
| temporal_mono_dev_rrfB_llr_l0.01 | RRF B + temporal | rrfB+llr | per-language | dev | monolingual | 0.8861 | 0.6769 | 0.8861 |
| temporal_mono_dev_rrfB_decay_t7_l0.01 | RRF B + temporal | rrfB+decay7 | per-language | dev | monolingual | 0.8891 | 0.6831 | 0.8891 |
| temporal_mono_dev_rrfB_decay_t30_l0.01 | RRF B + temporal | rrfB+decay30 | per-language | dev | monolingual | 0.8868 | 0.6808 | 0.8868 |
| temporal_mono_dev_rrfB_decay_t90_l0.01 | RRF B + temporal | rrfB+decay90 | per-language | dev | monolingual | 0.8846 | 0.6760 | 0.8846 |
| temporal_mono_dev_rrfB_decay_t365_l0.01 | RRF B + temporal | rrfB+decay365 | per-language | dev | monolingual | 0.8836 | 0.6716 | 0.8836 |
| temporal_mono_dev_rrfB_llr_l0.03 | RRF B + temporal | rrfB+llr | per-language | dev | monolingual | 0.8934 | 0.6914 | 0.8934 |
| temporal_mono_dev_rrfB_decay_t7_l0.03 | RRF B + temporal | rrfB+decay7 | per-language | dev | monolingual | 0.9026 | 0.6926 | 0.9026 |
| temporal_mono_dev_rrfB_decay_t30_l0.03 | RRF B + temporal | rrfB+decay30 | per-language | dev | monolingual | 0.8956 | 0.6923 | 0.8956 |
| temporal_mono_dev_rrfB_decay_t90_l0.03 | RRF B + temporal | rrfB+decay90 | per-language | dev | monolingual | 0.8850 | 0.6817 | 0.8850 |
| temporal_mono_dev_rrfB_decay_t365_l0.03 | RRF B + temporal | rrfB+decay365 | per-language | dev | monolingual | 0.8846 | 0.6744 | 0.8846 |
| temporal_mono_dev_rrfB_llr_l0.1 | RRF B + temporal | rrfB+llr | per-language | dev | monolingual | 0.9169 | 0.7205 | 0.9169 |
| temporal_mono_dev_rrfB_decay_t7_l0.1 | RRF B + temporal | rrfB+decay7 | per-language | dev | monolingual | 0.8523 | 0.6054 | 0.8523 |
| temporal_mono_dev_rrfB_decay_t30_l0.1 | RRF B + temporal | rrfB+decay30 | per-language | dev | monolingual | 0.8432 | 0.6136 | 0.8432 |
| temporal_mono_dev_rrfB_decay_t90_l0.1 | RRF B + temporal | rrfB+decay90 | per-language | dev | monolingual | 0.8662 | 0.6424 | 0.8662 |
| temporal_mono_dev_rrfB_decay_t365_l0.1 | RRF B + temporal | rrfB+decay365 | per-language | dev | monolingual | 0.8870 | 0.6794 | 0.8870 |
| temporal_mono_dev_rrfB_llr_l0.3 | RRF B + temporal | rrfB+llr | per-language | dev | monolingual | 0.9143 | 0.6701 | 0.9143 |
| temporal_mono_dev_rrfB_decay_t7_l0.3 | RRF B + temporal | rrfB+decay7 | per-language | dev | monolingual | 0.8010 | 0.5226 | 0.8010 |
| temporal_mono_dev_rrfB_decay_t30_l0.3 | RRF B + temporal | rrfB+decay30 | per-language | dev | monolingual | 0.7600 | 0.5772 | 0.7600 |
| temporal_mono_dev_rrfB_decay_t90_l0.3 | RRF B + temporal | rrfB+decay90 | per-language | dev | monolingual | 0.7825 | 0.5939 | 0.7825 |
| temporal_mono_dev_rrfB_decay_t365_l0.3 | RRF B + temporal | rrfB+decay365 | per-language | dev | monolingual | 0.8759 | 0.6592 | 0.8759 |
| temporal_mono_dev_rrfB_llr_l1 | RRF B + temporal | rrfB+llr | per-language | dev | monolingual | 0.8147 | 0.5631 | 0.8147 |
| temporal_mono_dev_rrfB_decay_t7_l1 | RRF B + temporal | rrfB+decay7 | per-language | dev | monolingual | 0.7558 | 0.4370 | 0.7558 |
| temporal_mono_dev_rrfB_decay_t30_l1 | RRF B + temporal | rrfB+decay30 | per-language | dev | monolingual | 0.7300 | 0.5205 | 0.7300 |
| temporal_mono_dev_rrfB_decay_t90_l1 | RRF B + temporal | rrfB+decay90 | per-language | dev | monolingual | 0.7354 | 0.5644 | 0.7354 |
| temporal_mono_dev_rrfB_decay_t365_l1 | RRF B + temporal | rrfB+decay365 | per-language | dev | monolingual | 0.7802 | 0.5961 | 0.7802 |
| temporal_mono_dev_rrfB_llr_l3 | RRF B + temporal | rrfB+llr | per-language | dev | monolingual | 0.7436 | 0.5156 | 0.7436 |
| temporal_mono_dev_rrfB_decay_t7_l3 | RRF B + temporal | rrfB+decay7 | per-language | dev | monolingual | 0.7363 | 0.3907 | 0.7363 |
| temporal_mono_dev_rrfB_decay_t30_l3 | RRF B + temporal | rrfB+decay30 | per-language | dev | monolingual | 0.6893 | 0.4474 | 0.6893 |
| temporal_mono_dev_rrfB_decay_t90_l3 | RRF B + temporal | rrfB+decay90 | per-language | dev | monolingual | 0.7134 | 0.5103 | 0.7134 |
| temporal_mono_dev_rrfB_decay_t365_l3 | RRF B + temporal | rrfB+decay365 | per-language | dev | monolingual | 0.7390 | 0.5661 | 0.7390 |
| temporal_cross_dev_rrfB_l0 | RRF B + temporal | rrfB+none | all | dev | crosslingual | 0.6504 | 0.4050 | - |
| temporal_cross_dev_rrfB_llr_l0.003 | RRF B + temporal | rrfB+llr | all | dev | crosslingual | 0.6522 | 0.4083 | - |
| temporal_cross_dev_rrfB_decay_t7_l0.003 | RRF B + temporal | rrfB+decay7 | all | dev | crosslingual | 0.6540 | 0.4120 | - |
| temporal_cross_dev_rrfB_decay_t30_l0.003 | RRF B + temporal | rrfB+decay30 | all | dev | crosslingual | 0.6540 | 0.4108 | - |
| temporal_cross_dev_rrfB_decay_t90_l0.003 | RRF B + temporal | rrfB+decay90 | all | dev | crosslingual | 0.6522 | 0.4065 | - |
| temporal_cross_dev_rrfB_decay_t365_l0.003 | RRF B + temporal | rrfB+decay365 | all | dev | crosslingual | 0.6504 | 0.4039 | - |
| temporal_cross_dev_rrfB_llr_l0.01 | RRF B + temporal | rrfB+llr | all | dev | crosslingual | 0.6612 | 0.4194 | - |
| temporal_cross_dev_rrfB_decay_t7_l0.01 | RRF B + temporal | rrfB+decay7 | all | dev | crosslingual | 0.6685 | 0.4204 | - |
| temporal_cross_dev_rrfB_decay_t30_l0.01 | RRF B + temporal | rrfB+decay30 | all | dev | crosslingual | 0.6685 | 0.4246 | - |
| temporal_cross_dev_rrfB_decay_t90_l0.01 | RRF B + temporal | rrfB+decay90 | all | dev | crosslingual | 0.6594 | 0.4160 | - |
| temporal_cross_dev_rrfB_decay_t365_l0.01 | RRF B + temporal | rrfB+decay365 | all | dev | crosslingual | 0.6540 | 0.4059 | - |
| temporal_cross_dev_rrfB_llr_l0.03 | RRF B + temporal | rrfB+llr | all | dev | crosslingual | 0.6739 | 0.4363 | - |
| temporal_cross_dev_rrfB_decay_t7_l0.03 | RRF B + temporal | rrfB+decay7 | all | dev | crosslingual | 0.6902 | 0.4418 | - |
| temporal_cross_dev_rrfB_decay_t30_l0.03 | RRF B + temporal | rrfB+decay30 | all | dev | crosslingual | 0.6902 | 0.4383 | - |
| temporal_cross_dev_rrfB_decay_t90_l0.03 | RRF B + temporal | rrfB+decay90 | all | dev | crosslingual | 0.6757 | 0.4287 | - |
| temporal_cross_dev_rrfB_decay_t365_l0.03 | RRF B + temporal | rrfB+decay365 | all | dev | crosslingual | 0.6594 | 0.4128 | - |
| temporal_cross_dev_rrfB_llr_l0.1 | RRF B + temporal | rrfB+llr | all | dev | crosslingual | 0.7156 | 0.4755 | - |
| temporal_cross_dev_rrfB_decay_t7_l0.1 | RRF B + temporal | rrfB+decay7 | all | dev | crosslingual | 0.6449 | 0.3699 | - |
| temporal_cross_dev_rrfB_decay_t30_l0.1 | RRF B + temporal | rrfB+decay30 | all | dev | crosslingual | 0.6286 | 0.3756 | - |
| temporal_cross_dev_rrfB_decay_t90_l0.1 | RRF B + temporal | rrfB+decay90 | all | dev | crosslingual | 0.6558 | 0.3982 | - |
| temporal_cross_dev_rrfB_decay_t365_l0.1 | RRF B + temporal | rrfB+decay365 | all | dev | crosslingual | 0.6757 | 0.4226 | - |
| temporal_cross_dev_rrfB_llr_l0.3 | RRF B + temporal | rrfB+llr | all | dev | crosslingual | 0.7283 | 0.4637 | - |
| temporal_cross_dev_rrfB_decay_t7_l0.3 | RRF B + temporal | rrfB+decay7 | all | dev | crosslingual | 0.5960 | 0.3235 | - |
| temporal_cross_dev_rrfB_decay_t30_l0.3 | RRF B + temporal | rrfB+decay30 | all | dev | crosslingual | 0.5906 | 0.3646 | - |
| temporal_cross_dev_rrfB_decay_t90_l0.3 | RRF B + temporal | rrfB+decay90 | all | dev | crosslingual | 0.6123 | 0.3745 | - |
| temporal_cross_dev_rrfB_decay_t365_l0.3 | RRF B + temporal | rrfB+decay365 | all | dev | crosslingual | 0.6667 | 0.4068 | - |
| temporal_cross_dev_rrfB_llr_l1 | RRF B + temporal | rrfB+llr | all | dev | crosslingual | 0.6413 | 0.4044 | - |
| temporal_cross_dev_rrfB_decay_t7_l1 | RRF B + temporal | rrfB+decay7 | all | dev | crosslingual | 0.5326 | 0.2615 | - |
| temporal_cross_dev_rrfB_decay_t30_l1 | RRF B + temporal | rrfB+decay30 | all | dev | crosslingual | 0.5562 | 0.3399 | - |
| temporal_cross_dev_rrfB_decay_t90_l1 | RRF B + temporal | rrfB+decay90 | all | dev | crosslingual | 0.5888 | 0.3669 | - |
| temporal_cross_dev_rrfB_decay_t365_l1 | RRF B + temporal | rrfB+decay365 | all | dev | crosslingual | 0.6159 | 0.3779 | - |
| temporal_cross_dev_rrfB_llr_l3 | RRF B + temporal | rrfB+llr | all | dev | crosslingual | 0.6141 | 0.3705 | - |
| temporal_cross_dev_rrfB_decay_t7_l3 | RRF B + temporal | rrfB+decay7 | all | dev | crosslingual | 0.5217 | 0.2268 | - |
| temporal_cross_dev_rrfB_decay_t30_l3 | RRF B + temporal | rrfB+decay30 | all | dev | crosslingual | 0.5236 | 0.2920 | - |
| temporal_cross_dev_rrfB_decay_t90_l3 | RRF B + temporal | rrfB+decay90 | all | dev | crosslingual | 0.5580 | 0.3410 | - |
| temporal_cross_dev_rrfB_decay_t365_l3 | RRF B + temporal | rrfB+decay365 | all | dev | crosslingual | 0.5851 | 0.3675 | - |
| temporal_mono_dev_dense_l0 | mE5 + temporal | e5both+none | per-language | dev | monolingual | 0.8617 | 0.6564 | 0.8617 |
| temporal_mono_dev_dense_llr_l0.1 | mE5 + temporal | e5both+llr | per-language | dev | monolingual | 0.8955 | 0.6412 | 0.8955 |
| temporal_cross_dev_dense_l0 | mE5 + temporal | e5eng+none | all | dev | crosslingual | 0.5906 | 0.3441 | - |
| temporal_cross_dev_dense_llr_l0.3 | mE5 + temporal | e5eng+llr | all | dev | crosslingual | 0.6449 | 0.3963 | - |
| rerank_cross_dev_eng_n100_ce | bge-reranker-v2-m3 | eng | all | dev | crosslingual | 0.5743 | 0.3102 | - |
| rerank_cross_dev_eng_n100_rrf_k60_wce1.0 | bge-reranker-v2-m3 | eng | all | dev | crosslingual | 0.6395 | 0.3796 | - |
| rerank_cross_dev_eng_n100_interp_a0.3 | bge-reranker-v2-m3 | eng | all | dev | crosslingual | 0.6594 | 0.3784 | - |
| rerank_cross_dev_eng_n100_interp_a0.5 | bge-reranker-v2-m3 | eng | all | dev | crosslingual | 0.6431 | 0.3570 | - |
| rerank_cross_dev_eng_n100_interp_a0.7 | bge-reranker-v2-m3 | eng | all | dev | crosslingual | 0.6304 | 0.3490 | - |
| rerank_cross_dev_eng_n50_ce | bge-reranker-v2-m3 | eng | all | dev | crosslingual | 0.5978 | 0.3245 | - |
| rerank_cross_dev_eng_n50_rrf_k60_wce1.0 | bge-reranker-v2-m3 | eng | all | dev | crosslingual | 0.6486 | 0.3882 | - |
| rerank_cross_dev_eng_n50_interp_a0.3 | bge-reranker-v2-m3 | eng | all | dev | crosslingual | 0.6630 | 0.3910 | - |
| rerank_cross_dev_eng_n50_interp_a0.5 | bge-reranker-v2-m3 | eng | all | dev | crosslingual | 0.6558 | 0.3745 | - |
| rerank_cross_dev_eng_n50_interp_a0.7 | bge-reranker-v2-m3 | eng | all | dev | crosslingual | 0.6341 | 0.3532 | - |
| rerank_cross_dev_eng_n20_ce | bge-reranker-v2-m3 | eng | all | dev | crosslingual | 0.6250 | 0.3435 | - |
| rerank_cross_dev_eng_n20_rrf_k60_wce1.0 | bge-reranker-v2-m3 | eng | all | dev | crosslingual | 0.6594 | 0.3969 | - |
| rerank_cross_dev_eng_n20_interp_a0.3 | bge-reranker-v2-m3 | eng | all | dev | crosslingual | 0.6576 | 0.4043 | - |
| rerank_cross_dev_eng_n20_interp_a0.5 | bge-reranker-v2-m3 | eng | all | dev | crosslingual | 0.6576 | 0.3885 | - |
| rerank_cross_dev_eng_n20_interp_a0.7 | bge-reranker-v2-m3 | eng | all | dev | crosslingual | 0.6540 | 0.3724 | - |
| rerank_mono_dev_eng_n100_ce | bge-reranker-v2-m3 | eng | per-language | dev | monolingual | 0.7972 | 0.5539 | 0.7972 |
| rerank_mono_dev_eng_n100_rrf_k60_wce1.0 | bge-reranker-v2-m3 | eng | per-language | dev | monolingual | 0.8679 | 0.6373 | 0.8679 |
| rerank_mono_dev_eng_n100_interp_a0.3 | bge-reranker-v2-m3 | eng | per-language | dev | monolingual | 0.8822 | 0.6309 | 0.8822 |
| rerank_mono_dev_eng_n100_interp_a0.5 | bge-reranker-v2-m3 | eng | per-language | dev | monolingual | 0.8679 | 0.6088 | 0.8679 |
| rerank_mono_dev_eng_n100_interp_a0.7 | bge-reranker-v2-m3 | eng | per-language | dev | monolingual | 0.8463 | 0.5906 | 0.8463 |
| rerank_mono_dev_eng_n50_ce | bge-reranker-v2-m3 | eng | per-language | dev | monolingual | 0.8112 | 0.5650 | 0.8112 |
| rerank_mono_dev_eng_n50_rrf_k60_wce1.0 | bge-reranker-v2-m3 | eng | per-language | dev | monolingual | 0.8753 | 0.6448 | 0.8753 |
| rerank_mono_dev_eng_n50_interp_a0.3 | bge-reranker-v2-m3 | eng | per-language | dev | monolingual | 0.8850 | 0.6438 | 0.8850 |
| rerank_mono_dev_eng_n50_interp_a0.5 | bge-reranker-v2-m3 | eng | per-language | dev | monolingual | 0.8799 | 0.6257 | 0.8799 |
| rerank_mono_dev_eng_n50_interp_a0.7 | bge-reranker-v2-m3 | eng | per-language | dev | monolingual | 0.8604 | 0.6031 | 0.8604 |
| rerank_mono_dev_eng_n20_ce | bge-reranker-v2-m3 | eng | per-language | dev | monolingual | 0.8590 | 0.5862 | 0.8590 |
| rerank_mono_dev_eng_n20_rrf_k60_wce1.0 | bge-reranker-v2-m3 | eng | per-language | dev | monolingual | 0.8846 | 0.6488 | 0.8846 |
| rerank_mono_dev_eng_n20_interp_a0.3 | bge-reranker-v2-m3 | eng | per-language | dev | monolingual | 0.8859 | 0.6663 | 0.8859 |
| rerank_mono_dev_eng_n20_interp_a0.5 | bge-reranker-v2-m3 | eng | per-language | dev | monolingual | 0.8821 | 0.6426 | 0.8821 |
| rerank_mono_dev_eng_n20_interp_a0.7 | bge-reranker-v2-m3 | eng | per-language | dev | monolingual | 0.8818 | 0.6272 | 0.8818 |
| rrf_mono_dev_C_k10_wb0.3 | RRF(bm25+bm25eng+mE5 chunkmax) | bm25both+bm25eng+e5chunkmax | per-language | dev | monolingual | 0.8846 | 0.6692 | 0.8846 |
| rrf_mono_dev_C_k10_wb0.5 | RRF(bm25+bm25eng+mE5 chunkmax) | bm25both+bm25eng+e5chunkmax | per-language | dev | monolingual | 0.8745 | 0.6626 | 0.8745 |
| rrf_mono_dev_C_k10_wb1.0 | RRF(bm25+bm25eng+mE5 chunkmax) | bm25both+bm25eng+e5chunkmax | per-language | dev | monolingual | 0.8499 | 0.6381 | 0.8499 |
| rrf_mono_dev_C_k30_wb0.3 | RRF(bm25+bm25eng+mE5 chunkmax) | bm25both+bm25eng+e5chunkmax | per-language | dev | monolingual | 0.8816 | 0.6655 | 0.8816 |
| rrf_mono_dev_C_k30_wb0.5 | RRF(bm25+bm25eng+mE5 chunkmax) | bm25both+bm25eng+e5chunkmax | per-language | dev | monolingual | 0.8743 | 0.6569 | 0.8743 |
| rrf_mono_dev_C_k30_wb1.0 | RRF(bm25+bm25eng+mE5 chunkmax) | bm25both+bm25eng+e5chunkmax | per-language | dev | monolingual | 0.8446 | 0.6414 | 0.8446 |
| rrf_mono_dev_C_k60_wb0.3 | RRF(bm25+bm25eng+mE5 chunkmax) | bm25both+bm25eng+e5chunkmax | per-language | dev | monolingual | 0.8790 | 0.6633 | 0.8790 |
| rrf_mono_dev_C_k60_wb0.5 | RRF(bm25+bm25eng+mE5 chunkmax) | bm25both+bm25eng+e5chunkmax | per-language | dev | monolingual | 0.8720 | 0.6552 | 0.8720 |
| rrf_mono_dev_C_k60_wb1.0 | RRF(bm25+bm25eng+mE5 chunkmax) | bm25both+bm25eng+e5chunkmax | per-language | dev | monolingual | 0.8466 | 0.6420 | 0.8466 |
| rrf_mono_dev_D_k10_wb0.3 | RRF(bm25+bm25eng+mE5 orig+eng+both) | bm25both+bm25eng+e5origengboth | per-language | dev | monolingual | 0.8875 | 0.6620 | 0.8875 |
| rrf_mono_dev_D_k10_wb0.5 | RRF(bm25+bm25eng+mE5 orig+eng+both) | bm25both+bm25eng+e5origengboth | per-language | dev | monolingual | 0.8796 | 0.6588 | 0.8796 |
| rrf_mono_dev_D_k10_wb1.0 | RRF(bm25+bm25eng+mE5 orig+eng+both) | bm25both+bm25eng+e5origengboth | per-language | dev | monolingual | 0.8503 | 0.6354 | 0.8503 |
| rrf_mono_dev_D_k30_wb0.3 | RRF(bm25+bm25eng+mE5 orig+eng+both) | bm25both+bm25eng+e5origengboth | per-language | dev | monolingual | 0.8846 | 0.6618 | 0.8846 |
| rrf_mono_dev_D_k30_wb0.5 | RRF(bm25+bm25eng+mE5 orig+eng+both) | bm25both+bm25eng+e5origengboth | per-language | dev | monolingual | 0.8807 | 0.6561 | 0.8807 |
| rrf_mono_dev_D_k30_wb1.0 | RRF(bm25+bm25eng+mE5 orig+eng+both) | bm25both+bm25eng+e5origengboth | per-language | dev | monolingual | 0.8444 | 0.6407 | 0.8444 |
| rrf_mono_dev_D_k60_wb0.3 | RRF(bm25+bm25eng+mE5 orig+eng+both) | bm25both+bm25eng+e5origengboth | per-language | dev | monolingual | 0.8826 | 0.6591 | 0.8826 |
| rrf_mono_dev_D_k60_wb0.5 | RRF(bm25+bm25eng+mE5 orig+eng+both) | bm25both+bm25eng+e5origengboth | per-language | dev | monolingual | 0.8741 | 0.6541 | 0.8741 |
| rrf_mono_dev_D_k60_wb1.0 | RRF(bm25+bm25eng+mE5 orig+eng+both) | bm25both+bm25eng+e5origengboth | per-language | dev | monolingual | 0.8484 | 0.6444 | 0.8484 |
| rrf_mono_dev_E_k10_wb0.3 | RRF(bm25+bm25eng+2x mE5) | bm25both+bm25eng+e5chunkmax+e5origengboth | per-language | dev | monolingual | 0.8821 | 0.6690 | 0.8821 |
| rrf_mono_dev_E_k10_wb0.5 | RRF(bm25+bm25eng+2x mE5) | bm25both+bm25eng+e5chunkmax+e5origengboth | per-language | dev | monolingual | 0.8864 | 0.6716 | 0.8864 |
| rrf_mono_dev_E_k10_wb1.0 | RRF(bm25+bm25eng+2x mE5) | bm25both+bm25eng+e5chunkmax+e5origengboth | per-language | dev | monolingual | 0.8797 | 0.6622 | 0.8797 |
| rrf_mono_dev_E_k30_wb0.3 | RRF(bm25+bm25eng+2x mE5) | bm25both+bm25eng+e5chunkmax+e5origengboth | per-language | dev | monolingual | 0.8802 | 0.6678 | 0.8802 |
| rrf_mono_dev_E_k30_wb0.5 | RRF(bm25+bm25eng+2x mE5) | bm25both+bm25eng+e5chunkmax+e5origengboth | per-language | dev | monolingual | 0.8839 | 0.6692 | 0.8839 |
| rrf_mono_dev_E_k30_wb1.0 | RRF(bm25+bm25eng+2x mE5) | bm25both+bm25eng+e5chunkmax+e5origengboth | per-language | dev | monolingual | 0.8807 | 0.6596 | 0.8807 |
| rrf_mono_dev_E_k60_wb0.3 | RRF(bm25+bm25eng+2x mE5) | bm25both+bm25eng+e5chunkmax+e5origengboth | per-language | dev | monolingual | 0.8819 | 0.6660 | 0.8819 |
| rrf_mono_dev_E_k60_wb0.5 | RRF(bm25+bm25eng+2x mE5) | bm25both+bm25eng+e5chunkmax+e5origengboth | per-language | dev | monolingual | 0.8860 | 0.6651 | 0.8860 |
| rrf_mono_dev_E_k60_wb1.0 | RRF(bm25+bm25eng+2x mE5) | bm25both+bm25eng+e5chunkmax+e5origengboth | per-language | dev | monolingual | 0.8731 | 0.6570 | 0.8731 |
| rrf_cross_dev_C_k10_wb0.3 | RRF(bm25+bm25both+mE5 orig+eng) | bm25eng+bm25both+e5origengmean | all | dev | crosslingual | 0.6757 | 0.4278 | - |
| rrf_cross_dev_C_k10_wb0.5 | RRF(bm25+bm25both+mE5 orig+eng) | bm25eng+bm25both+e5origengmean | all | dev | crosslingual | 0.6793 | 0.4305 | - |
| rrf_cross_dev_C_k10_wb1.0 | RRF(bm25+bm25both+mE5 orig+eng) | bm25eng+bm25both+e5origengmean | all | dev | crosslingual | 0.6449 | 0.3921 | - |
| rrf_cross_dev_C_k30_wb0.3 | RRF(bm25+bm25both+mE5 orig+eng) | bm25eng+bm25both+e5origengmean | all | dev | crosslingual | 0.6830 | 0.4427 | - |
| rrf_cross_dev_C_k30_wb0.5 | RRF(bm25+bm25both+mE5 orig+eng) | bm25eng+bm25both+e5origengmean | all | dev | crosslingual | 0.6866 | 0.4355 | - |
| rrf_cross_dev_C_k30_wb1.0 | RRF(bm25+bm25both+mE5 orig+eng) | bm25eng+bm25both+e5origengmean | all | dev | crosslingual | 0.6268 | 0.4017 | - |
| rrf_cross_dev_C_k60_wb0.3 | RRF(bm25+bm25both+mE5 orig+eng) | bm25eng+bm25both+e5origengmean | all | dev | crosslingual | 0.6884 | 0.4424 | - |
| rrf_cross_dev_C_k60_wb0.5 | RRF(bm25+bm25both+mE5 orig+eng) | bm25eng+bm25both+e5origengmean | all | dev | crosslingual | 0.6830 | 0.4349 | - |
| rrf_cross_dev_C_k60_wb1.0 | RRF(bm25+bm25both+mE5 orig+eng) | bm25eng+bm25both+e5origengmean | all | dev | crosslingual | 0.6322 | 0.4092 | - |
| temporal_mono_dev_rrfD_l0 | RRF D + temporal | rrfD+none | per-language | dev | monolingual | 0.8875 | 0.6620 | 0.8875 |
| temporal_mono_dev_rrfD_llr_l0.003 | RRF D + temporal | rrfD+llr | per-language | dev | monolingual | 0.8875 | 0.6656 | 0.8875 |
| temporal_mono_dev_rrfD_llr_l0.01 | RRF D + temporal | rrfD+llr | per-language | dev | monolingual | 0.8894 | 0.6730 | 0.8894 |
| temporal_mono_dev_rrfD_llr_l0.03 | RRF D + temporal | rrfD+llr | per-language | dev | monolingual | 0.8948 | 0.6880 | 0.8948 |
| temporal_mono_dev_rrfD_llr_l0.1 | RRF D + temporal | rrfD+llr | per-language | dev | monolingual | 0.9177 | 0.7190 | 0.9177 |
| temporal_mono_dev_rrfD_llr_l0.3 | RRF D + temporal | rrfD+llr | per-language | dev | monolingual | 0.9169 | 0.6647 | 0.9169 |
| temporal_mono_dev_rrfD_llr_l1 | RRF D + temporal | rrfD+llr | per-language | dev | monolingual | 0.8166 | 0.5648 | 0.8166 |
| temporal_mono_dev_rrfD_llr_l3 | RRF D + temporal | rrfD+llr | per-language | dev | monolingual | 0.7444 | 0.5209 | 0.7444 |
| temporal_cross_dev_rrfC_l0 | RRF C + temporal | rrfC+none | all | dev | crosslingual | 0.6884 | 0.4424 | - |
| temporal_cross_dev_rrfC_llr_l0.003 | RRF C + temporal | rrfC+llr | all | dev | crosslingual | 0.6884 | 0.4488 | - |
| temporal_cross_dev_rrfC_llr_l0.01 | RRF C + temporal | rrfC+llr | all | dev | crosslingual | 0.6902 | 0.4566 | - |
| temporal_cross_dev_rrfC_llr_l0.03 | RRF C + temporal | rrfC+llr | all | dev | crosslingual | 0.7101 | 0.4878 | - |
| temporal_cross_dev_rrfC_llr_l0.1 | RRF C + temporal | rrfC+llr | all | dev | crosslingual | 0.7373 | 0.5115 | - |
| temporal_cross_dev_rrfC_llr_l0.3 | RRF C + temporal | rrfC+llr | all | dev | crosslingual | 0.7355 | 0.4711 | - |
| temporal_cross_dev_rrfC_llr_l1 | RRF C + temporal | rrfC+llr | all | dev | crosslingual | 0.6486 | 0.4158 | - |
| temporal_cross_dev_rrfC_llr_l3 | RRF C + temporal | rrfC+llr | all | dev | crosslingual | 0.6286 | 0.3821 | - |
| bm25_mono_test_eng_stem_stop | bm25 | eng | per-language | test | monolingual | 0.8402 | 0.6770 | 0.8402 |
| dense_mono_test_origeng_both_mean | mE5-large | orig+eng+both | per-language | test | monolingual | 0.8969 | 0.7384 | 0.8969 |
| bm25_cross_test_both_stem_stop_thai | bm25 | both | all | test | crosslingual | 0.3887 | 0.2772 | - |
| dense_cross_test_origeng_mean | mE5-large | orig+eng | all | test | crosslingual | 0.6817 | 0.4143 | - |
| rrf_mono_test_D_k10_wb0.3 | RRF(bm25+bm25eng+mE5 orig+eng+both) | bm25both+bm25eng+e5origengboth | per-language | test | monolingual | 0.9177 | 0.7604 | 0.9177 |
| rrf_cross_test_C_k60_wb0.3 | RRF(bm25+bm25both+mE5 orig+eng) | bm25eng+bm25both+e5origengmean | all | test | crosslingual | 0.7123 | 0.4062 | - |
| temporal_mono_test_rrfD_llr_l0.1 | RRF D + temporal | rrfD+llr | per-language | test | monolingual | 0.9325 | 0.7924 | 0.9325 |
| temporal_cross_test_rrfC_llr_l0.1 | RRF C + temporal | rrfC+llr | all | test | crosslingual | 0.7608 | 0.4660 | - |
| s2-6c_mono_dev_heldout_base | temporal_mono_dev_rrfD_llr_l0.1 | rrf+llr | per-language | dev held-out half | monolingual | 0.9255 | 0.7174 | 0.9255 |
| s2-6c_mono_dev_heldout_fix | bge-reranker-v2-m3 interp a=0.2 N=20 | eng | per-language | dev held-out half | monolingual | 0.9287 | 0.7055 | 0.9287 |
| s2-6c_cross_dev_heldout_base | temporal_cross_dev_rrfC_llr_l0.1 | rrf+llr | all | dev held-out half | crosslingual | 0.7355 | 0.5033 | - |
| s2-6c_cross_dev_heldout_fix | bge-reranker-v2-m3 interp a=0.3 N=20 | orig | all | dev held-out half | crosslingual | 0.7428 | 0.4811 | - |
