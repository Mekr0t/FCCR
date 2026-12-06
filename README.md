# SemEval-2025 Task 7 — Multilingual & Crosslingual Fact-Checked Claim Retrieval

NLP course project. Given a social media post, rank previously fact-checked claims so that a matching one lands in the top 10 (Success@10), within the same language (monolingual track) or across languages (crosslingual track).
Task: [SemEval-2025 Task 7](https://disai.eu/semeval-2025/) · overview paper: [Peng et al., 2025](https://aclanthology.org/2025.semeval-1.323/).

> **The dataset is NOT in this repo and must never be committed.** It is licensed for research use only and distributed on request via [Zenodo (10.5281/zenodo.14989176)](https://doi.org/10.5281/zenodo.14989176). `data/` is gitignored — keep it that way.

## Documents

| | |
|---|---|
| **Stage 1 report (PDF, Slovak)** | [`report/stage1/main.pdf`](report/stage1/main.pdf) — source: [`report/stage1/main.tex`](report/stage1/main.tex) |
| **Stage 2 report (PDF, Slovak)** | [`report/stage2/main.pdf`](report/stage2/main.pdf) — source: [`report/stage2/main.tex`](report/stage2/main.tex) |
| Use of LLMs / AI agents (appendix) | [`docs/llm_usage.md`](docs/llm_usage.md) |
| Literature notes + BibTeX | [`docs/literature.md`](docs/literature.md), [`docs/references.bib`](docs/references.bib) |
| Dataset statistics | [`results/data_stats.md`](results/data_stats.md) |
| All results (every run) | [`results/results.md`](results/results.md), report tables: [`results/report_tables.md`](results/report_tables.md) |

## Status (test S@10)

| System | Monolingual avg | Crosslingual |
|---|---|---|
| Organizers' BM25 | 0.8123 | 0.6028 |
| Organizers' multilingual-E5-large | 0.8589 | 0.6373 |
| Ours — BM25 baseline (English translations, `\w+` tokens) | 0.7714 | 0.5373 |
| Ours — BM25 + stemming/stopwords/Thai segmentation (mono: orig+eng, cross: eng) | 0.8682 | 0.6225 |
| Ours — mE5-large zero-shot (mono: orig+eng, cross: eng) | 0.8862 | 0.6813 |
| Ours — frozen weighted RRF | 0.9177 | 0.7123 |
| **Ours — Stage 2 frozen weighted RRF + temporal LLR** | **0.9325** | **0.7608** |

The initial test pass ignored the test posts' text timestamps, so LLR was inactive. After fixing the parser, the two frozen LLR runs were repeated using the saved RRF inputs, the same prior and the same weight. In the existing date window, usable timestamps were available for 2,698 of 4,276 mono posts and 2,672 of 4,000 cross posts. The dev ablations and the test protocol are documented in [`docs/final_config.md`](docs/final_config.md).

## Demo

A public-demo-ready web app (FastAPI backend + React/TypeScript frontend, one Docker container) that returns the top-10 matching fact-checks for a pasted claim as links with score, date and language; it shows no dataset text. See [`demo/README.md`](demo/README.md) for the local run, Docker and the deployment on Azure Container Apps (the Hugging Face Space route needs PRO since 2026-12; issue #13).

## Team rules (short version)

Full rules: **[CONTRIBUTING.md](CONTRIBUTING.md)**. Read them before your first PR.

1. **Never commit or upload the dataset** or anything containing its text (predictions, exports, screenshots). Results in git are aggregates only.
2. **Tune on dev, run test once** per frozen configuration. Training uses `posts_train` only.
3. **Every experiment runs from a config** and logs to `results/`; every number in the report comes from there.
4. **Branch per issue, PR with one review**, `pytest` green. No direct pushes or force pushes to `main`.
5. **Log every use of LLMs/AI tools** in [`docs/llm_usage.md`](docs/llm_usage.md) the same day (tool, purpose, prompt, what was used and how it was verified). This is mandatory for grading.

## Setup

Install Python 3.13 first; on Windows, `py -3.13 --version` must find that runtime before creating the environment. If it fails with `No suitable Python runtime found`, install Python 3.13 from python.org or with `winget install Python.Python.3.13`, open a new terminal, and re-check with `py -3.13 --version` (`py -0` lists the runtimes the launcher sees).

If `py` is not recognised at all (for example, Python was installed with winget or from the Microsoft Store and the launcher is not on the PATH of your terminal), skip the launcher and use one of these:

- `python --version` shows 3.13: run `python -m venv .venv`.
- Otherwise, call the 3.13 interpreter by its full path, for example in PowerShell (the call operator `&` is required there; the exact folder depends on how Python was installed):
  `& "C:\Users\<you>\AppData\Local\Programs\Python\Python313\python.exe" -m venv .venv`

```bash
py -3.13 -m venv .venv            # Windows (python3.13 -m venv .venv elsewhere; see the fallbacks above)
.venv\Scripts\activate            # source .venv/bin/activate on Linux/macOS
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # CUDA 12.8 wheels (RTX 50-series / Blackwell needs cu128)
pip install -r requirements.txt   # torch line is already satisfied; the rest comes from PyPI
```

On first activation in PowerShell, Windows may ask "Do you want to run software from this untrusted publisher?" for the venv's scripts. Answering **A** (Always run) once is expected; you should not need to repeat it.

Dense retrieval needs a CUDA GPU (developed on an RTX 5070 laptop, 8 GB). Check the install with
`python -c "import torch; a=torch.randn(512,512,device='cuda'); print((a@a).sum())"` (an error mentioning
"no kernel image" means a wheel without sm_120 support). The first dense run downloads
`intfloat/multilingual-e5-large` (~2.2 GB) from the Hugging Face hub; embeddings are cached in `cache/` (gitignored).

Some warnings are expected and harmless. Their presence does not mean the run failed:

- The Hugging Face cache warns that symlinks are not supported on Windows. No action is needed.
- Hugging Face warns about unauthenticated requests to the Hub. No action is needed for the public models used here.
- `Token indices sequence length is longer than the specified maximum sequence length`: long posts and fact-checks are truncated to 512 tokens, as in the reported runs.

BM25 runs need only a CPU.

### Data layout

Request the dataset on Zenodo (link above), then unpack it together with the public sample so that you have:

```
data/raw/
  semeval2025_task7_data/   # official release from Zenodo (train_dev_sets/, test_set/, scripts/, baselines/)
  sample/                   # public sample: trial_posts.csv, trial_fact_checks.csv, trial_data_mapping.csv
```

The sample (needed by the tests) is public. In PowerShell:

```powershell
New-Item -ItemType Directory -Force data/raw/sample | Out-Null
foreach ($f in 'trial_posts.csv', 'trial_fact_checks.csv', 'trial_data_mapping.csv', 'load.py') {
  Invoke-WebRequest "https://raw.githubusercontent.com/kinit-sk/semeval_2025/main/sample_data/$f" -OutFile "data/raw/sample/$f"
}
```

In Bash (Linux/macOS or Git Bash):

```bash
mkdir -p data/raw/sample
for f in trial_posts.csv trial_fact_checks.csv trial_data_mapping.csv load.py; do
  curl -sL -o data/raw/sample/$f https://raw.githubusercontent.com/kinit-sk/semeval_2025/main/sample_data/$f
done
```

Parsed CSVs are cached to `data/processed/` on first load. This can take several minutes on a cold Windows setup; later runs reuse the parsed cache. The experiment times below depend on hardware and whether this cache already exists.

## Reproducing the stage-1 results

```bash
python -m pytest -q -rs

# the four test-set runs reported in the stage-1 report (Table "main results")
python scripts/run_bm25.py  --config configs/bm25_mono_test_both_stem_stop_thai.yaml   # CPU, ~20 s
python scripts/run_bm25.py  --config configs/bm25_cross_test_eng_stem_stop.yaml        # CPU, ~25 s
python scripts/run_dense.py --config configs/dense_mono_test_both.yaml                 # GPU, ~7 min (embeds 261k fact-checks once)
python scripts/run_dense.py --config configs/dense_cross_test_eng.yaml                 # GPU, ~5 min

# cross-check any prediction file against the official scoring logic
python scripts/score_official.py --track monolingual \
    --split-dir data/raw/semeval2025_task7_data/test_set \
    --pred results/dense_mono_test_both/predictions.json

# regenerate statistics and report tables
python scripts/data_stats.py
python scripts/make_report_tables.py
```

Expected test S@10 (MRR@10):

| Config | S@10 | MRR@10 | Tolerance |
|---|---|---|---|
| `bm25_mono_test_both_stem_stop_thai` | 0.8682 | 0.7130 | exact (deterministic) |
| `bm25_cross_test_eng_stem_stop` | 0.6225 | 0.3825 | exact (deterministic) |
| `dense_mono_test_both` | 0.8862 | 0.7250 | ±0.005 (GPU/driver numerics) |
| `dense_cross_test_eng` | 0.6813 | 0.4166 | ±0.005 (GPU/driver numerics) |

Dev ablations (all `configs/*_dev_*.yaml`) are listed with their results in [`results/results.md`](results/results.md).
Each run writes `results/<run_name>/metrics.json` and `predictions.json` (gitignored, regenerable) and upserts a row in `results/results.md`.
For an independent reproduction, copy each frozen YAML and change only `run_name` (also rename the YAML to match), so the original metrics and predictions are preserved.
The test count depends on the YAML files and locally saved predictions. Some parameterized config checks deliberately skip when they do not apply; the model test needs CUDA and a loadable E5 model, and saved-prediction checks need the official data and prediction files. `-rs` shows each skip reason.

## Reproducing the stage-2 results

Use the frozen YAMLs below. Start with the two BM25 variants per track and the dense score combination, then run fusion and temporal re-scoring. A new checkout needs to generate the local prediction files for the reused Stage-1 BM25 inputs if they are absent. Dense runs reuse matching embedding caches and can take considerably longer on a cold cache.

| Track | Runner | Config names (under `configs/`, with `.yaml`) |
|---|---|---|
| Mono | `run_bm25.py` | `bm25_mono_test_both_stem_stop_thai`, `bm25_mono_test_eng_stem_stop` |
| Mono | `run_dense_combo.py` | `dense_mono_test_origeng_both_mean` |
| Cross | `run_bm25.py` | `bm25_cross_test_eng_stem_stop`, `bm25_cross_test_both_stem_stop_thai` |
| Cross | `run_dense_combo.py` | `dense_cross_test_origeng_mean` |
| Both | `run_fusion.py` | `rrf_mono_test_D_k10_wb0.3`, `rrf_cross_test_C_k60_wb0.3` |
| Both | `run_temporal.py` | `temporal_mono_test_rrfD_llr_l0.1`, `temporal_cross_test_rrfC_llr_l0.1` |

Invoke each as `python scripts/<runner> --config configs/<name>.yaml` and add `--allow-test` for the dense combination, fusion and temporal runners. In a separate reproduction run with renamed YAMLs, also point the copied fusion `inputs` and temporal `base_run` to the renamed upstream outputs. The train-fitted prior is already in `results/temporal/llr_prior.json`.

| Frozen test configuration | S@10 | MRR@10 |
|---|---:|---:|
| `rrf_mono_test_D_k10_wb0.3` | 0.9177 | 0.7604 |
| `temporal_mono_test_rrfD_llr_l0.1` | 0.9325 | 0.7924 |
| `rrf_cross_test_C_k60_wb0.3` | 0.7123 | 0.4062 |
| `temporal_cross_test_rrfC_llr_l0.1` | 0.7608 | 0.4660 |

**Tolerance.** BM25 runs are deterministic and should match exactly. Dense, fusion and temporal runs should match within ±0.005 S@10 because of GPU/driver numerics.

**Indicative timings.** Measured on an RTX 3070 Ti Laptop (8 GB) in an independent reproduction: dense mono ≈ 31 min (cold embedding cache), dense cross ≈ 1.6 min, each BM25 run 11–63 s, fusion and temporal under a second. Your times will differ with hardware and cache state.

An independent reproduction (outside the team, 5 Dec 2026, RTX 3070 Ti Laptop) matched all four final configurations within tolerance; see [`docs/reproducibility/stage2_2026-12-05.md`](docs/reproducibility/stage2_2026-12-05.md) for the results, environment and snags.

Verify each saved ranking with `python scripts/score_official.py --track <monolingual|crosslingual> --split-dir data/raw/semeval2025_task7_data/test_set --pred results/<name>/predictions.json`. Run `python scripts/make_report_tables.py --stage2` from the repository root to regenerate the Stage-2 tables and aggregate diagnostics from the original-name results, local saved rankings and the official data.

## Evaluation protocol

- **Tune on dev** (`train_dev_sets`, `posts_dev`). Each test configuration is chosen on dev and run once on test.
- Retrieval pools come from `tasks.json`: per language for monolingual, one shared pool for crosslingual.
- Scoring matches the official scripts: monolingual = mean of per-language S@10, crosslingual = micro S@10. We also report MRR@10. Our scorer reproduces the organizers' published baseline numbers exactly.

## Building the report

The report compiles with [Tectonic](https://tectonic-typesetting.github.io/) (single binary, fetches packages on demand) or any TeX distribution / Overleaf (pdfLaTeX or XeLaTeX):

```bash
cd report/stage2            # use report/stage1 for the first report
tectonic main.tex          # → main.pdf (runs BibTeX automatically; bibliography: docs/references.bib)
```

On Overleaf, upload the report's `.tex` sources, `tables/` folder and `docs/references.bib`, and change `\bibliography{../../docs/references}` to `\bibliography{references}`.

## Layout

```
src/data.py                  loading + parsing, tasks.json splits/pools, text construction
src/evaluate.py              S@10, MRR@10, per-language breakdown, official-format predictions
src/retrieval/bm25.py        sparse BM25 (matches rank_bm25 BM25Okapi) + analyzer (stemming, stopwords, Thai)
src/retrieval/dense.py       fp16 bi-encoder embeddings (mE5), on-disk embedding cache, matmul search
scripts/run_bm25.py          config-driven BM25 runs
scripts/run_dense.py         config-driven dense (mE5-large) runs
scripts/score_official.py    score any prediction file, cross-checked against the official logic
scripts/data_stats.py        aggregate dataset statistics → results/data_stats.{json,md}
scripts/make_report_tables.py  report tables from results/*/metrics.json → results/report_tables.md
configs/                     one YAML per experiment
results/                     metrics per run, results.md summary, statistics, report tables
report/stage1/               stage-1 report (LaTeX source, tables, PDF)
report/stage2/               stage-2 report (LaTeX source, tables, PDF)
docs/                        literature notes, BibTeX, LLM/AI usage appendix
tests/                       pytest suite
```
