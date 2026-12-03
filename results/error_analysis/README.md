# S2-6 error-analysis sample (issue #31)

Ids only. This directory never contains dataset text.

## What was sampled

- Protocol: `docs/error_taxonomy.md` v1.2, section 6. A case is a `(track, post_id)` pair with no gold fact-check in the top 10; `case_id = <track>:<post_id>` with track `mono` or `cross`.
- Posts: the **analysis** half of dev only (`configs/splits/dev_error_analysis_split.json`). The held-out half is never read for sampling or export.
- Runs (best dev systems at sampling time): monolingual `temporal_mono_dev_rrfB_llr_l0.1`, crosslingual `temporal_cross_dev_rrfB_llr_l0.3`.
- Strata: the 8 monolingual dev languages plus `cross`. Per-stratum failures `F_s` and quotas `q_s` are in `sample_ids.json`. Total analysis-half failures (171) are below the target of 180, so all failures are taken.
- `truncated` = token count of `"query: " + both-text` (with `<s>`/`</s>`) from the S2-4 cache `cache/intfloat--multilingual-e5-large/train_dev_sets/both_posts/ntok.npy` is above 512.

## Files

- `sample_ids.json`: run names, split file, protocol version, `F_s`, `q_s`, the truncation definition and the case ids (committed).

## Regenerate

```
.venv\Scripts\python.exe scripts\sample_failures.py
```

Options: `--mono-run`, `--cross-run` (defaults above). Needs (all gitignored, local only):

- `data/raw/` (official release);
- the predictions of both runs: `results/<run>/predictions.json`;
- the S2-4 token-count cache `cache/intfloat--multilingual-e5-large/train_dev_sets/both_posts/ids.npy` and `ntok.npy` (post ids and their token counts, same order). Every sampled post must be in it, otherwise the script stops. The cache is filled by the mE5 `both` dev runs:
  ```
  .venv\Scripts\python.exe scripts\run_dense.py --config configs\dense_mono_dev_both.yaml
  .venv\Scripts\python.exe scripts\run_dense.py --config configs\dense_cross_dev_both.yaml
  ```
  (these also write `results/<run>/` and a `results/results.md` row; skip them if the cache already exists).

Seeds: `20261127:sample:<stratum>` for sampling, `20261127:order` for the annotator order. The output is deterministic.

## Local-only annotator files (contain dataset text)

Written to `data/error_analysis/` (gitignored): `export.jsonl`, `export.md` (readable), `annotator_A.csv`, `annotator_B.csv` (columns `case_id, primary, secondary, note`; same shuffled order as the export, so cases are not grouped by stratum).

**Never commit these files or share them outside the team.** They hold post and fact-check text, which the dataset licence does not allow to leave the team's machines.
