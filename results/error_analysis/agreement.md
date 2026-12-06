# S2-6b inter-annotator agreement (PRIMARY labels)

- Date: 2026-12-05
- Annotator A (Roman) file: `annotations_roman.csv`
- Annotator B (Viktor) file: `annotations_viktor.csv`
- Sample: `results/error_analysis/sample_ids.json`, protocol docs/error_taxonomy.md v1.2 section 6, split half `analysis`
- Run (mono): `temporal_mono_dev_rrfB_llr_l0.1`
- Run (cross): `temporal_cross_dev_rrfB_llr_l0.3`
- Cases: 171 (mono 98, cross 73)

Labels are the PRIMARY label only; SECONDARY labels are not used for kappa (taxonomy section 3).

## Overall agreement

| Metric | Value |
|---|---|
| Observed agreement | 86.5% (148/171) |
| Cohen's kappa | 0.821 |

## Agreement by track

| Track | n | Observed agreement | Cohen's kappa |
|---|---|---|---|
| mono | 98 | 88.8% | 0.849 |
| cross | 73 | 83.6% | 0.782 |

## Per-category kappa (one-vs-rest)

| Category | Roman positives | Viktor positives | Cohen's kappa |
|---|---|---|---|
| NEARDUP | 72 | 68 | 0.952 |
| WEAK | 33 | 31 | 0.885 |
| IMG | 22 | 22 | 0.844 |
| TRUNC | 0 | 1 | 0.000 |
| TRANS | 6 | 12 | 0.417 |
| MULTI | 5 | 7 | 0.827 |
| NUMDATE | 1 | 6 | 0.278 |
| TOPIC | 31 | 23 | 0.737 |
| OTHER | 1 | 1 | 1.000 |

## Category frequencies

| Category | Roman n | Roman % | Viktor n | Viktor % |
|---|---|---|---|---|
| NEARDUP | 72 | 42.1% | 68 | 39.8% |
| WEAK | 33 | 19.3% | 31 | 18.1% |
| IMG | 22 | 12.9% | 22 | 12.9% |
| TRUNC | 0 | 0.0% | 1 | 0.6% |
| TRANS | 6 | 3.5% | 12 | 7.0% |
| MULTI | 5 | 2.9% | 7 | 4.1% |
| NUMDATE | 1 | 0.6% | 6 | 3.5% |
| TOPIC | 31 | 18.1% | 23 | 13.5% |
| OTHER | 1 | 0.6% | 1 | 0.6% |

## Confusion matrix (rows: Roman, columns: Viktor)

| A \ B | NEARDUP | WEAK | IMG | TRUNC | TRANS | MULTI | NUMDATE | TOPIC | OTHER |
|---|---|---|---|---|---|---|---|---|---|
| NEARDUP | 68 | 0 | 1 | 1 | 0 | 2 | 0 | 0 | 0 |
| WEAK | 0 | 29 | 0 | 0 | 3 | 0 | 0 | 1 | 0 |
| IMG | 0 | 2 | 19 | 0 | 1 | 0 | 0 | 0 | 0 |
| TRUNC | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| TRANS | 0 | 0 | 1 | 0 | 4 | 0 | 0 | 1 | 0 |
| MULTI | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 0 |
| NUMDATE | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| TOPIC | 0 | 0 | 1 | 0 | 4 | 0 | 5 | 21 | 0 |
| OTHER | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |

## Disagreements by label pair

- **NEARDUP -> IMG** (1): `mono:25703`
- **NEARDUP -> TRUNC** (1): `cross:4169`
- **NEARDUP -> MULTI** (2): `mono:13095`, `mono:4932`
- **WEAK -> TRANS** (3): `cross:23131`, `cross:23925`, `cross:24890`
- **WEAK -> TOPIC** (1): `cross:24753`
- **IMG -> WEAK** (2): `cross:22822`, `cross:486`
- **IMG -> TRANS** (1): `mono:14918`
- **TRANS -> IMG** (1): `cross:18481`
- **TRANS -> TOPIC** (1): `cross:24839`
- **TOPIC -> IMG** (1): `cross:751`
- **TOPIC -> TRANS** (4): `cross:26449`, `mono:18238`, `mono:18754`, `mono:25295`
- **TOPIC -> NUMDATE** (5): `cross:24374`, `mono:12139`, `mono:2176`, `mono:4369`, `mono:7473`

## Main disagreement patterns

Roman assigned TOPIC and Viktor assigned NUMDATE in five cases. The distinction was whether a candidate covered the same event with a conflicting detail, such as a vote count, or covered a separate event on the same subject. Roman assigned TOPIC and Viktor assigned TRANS in four cases, with one more case in the reverse direction. Here the question was whether translation or OCR had lost a detail needed to identify the claim. A wording error alone was insufficient when the identifying information survived elsewhere in the post.

These counts describe the two human annotators’ (Roman and Viktor) independent decisions before adjudication.

## Adjudication

Final labels are in `adjudicated.csv` (171 cases, one final PRIMARY label and a short paraphrased rationale each). They were agreed by both annotators on an online call. All 148 agreed cases kept their label; of the 23 disagreements, 10 were resolved to Roman's label and 13 to Viktor's.

| Final PRIMARY label | Cases |
|---|---|
| NEARDUP | 70 |
| WEAK | 32 |
| TOPIC | 29 |
| IMG | 21 |
| TRANS | 10 |
| MULTI | 6 |
| NUMDATE | 2 |
| OTHER | 1 |
| TRUNC | 0 |
