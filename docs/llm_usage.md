# Appendix — Use of LLMs and AI agents

Required by the project assignment: every use of an LLM or AI agent is listed here with the tool/model, purpose, prompts, and relevant outputs.

**Tool:** Claude Code (Anthropic CLI agent). Main model: Claude Opus 5.5 (`claude-opus-5-5`), which planned the work and delegated subtasks to sub-agents:
- *worker* sub-agents (Claude Haiku 5.5 / Claude Sonnet 5.5) that wrote and ran code;
- *judge* sub-agents (Claude Sonnet) that independently checked the worker's output against explicit acceptance criteria.

Full raw transcripts (every prompt, tool call, and output) are kept by Claude Code as JSONL files in `~/.claude/projects/D--skola-nlp-SemEval-2025/` and can be attached if required.

All numbers reported in the project come from running the code in this repository, not from model output. Team members reviewed the generated code.

---

## Session 1 — 2026-10-12 / 2026-10-13: project setup, data pipeline, BM25 baseline

### 1. Task research and project bootstrap
- **User prompt:** "https://disai.eu/semeval-2025/ SemEval 2025 Shared Task 7: Multilingual and Crosslingual Fact-Checked Claim Retrieval — i need to replicate this, can you help me get started"
- **What the agent did:**
  - Read the task page, the official GitHub repo (`kinit-sk/semeval_2025`), the overview paper (arXiv 2505.10740), and the Zenodo record.
  - Summarised the tracks, metric (Success@10), the organizers' baselines, and the top systems.
  - Found where the dataset is distributed and that access is granted on request.
- **Delegated (worker, Haiku):** set up the project skeleton:
  - venv and pinned dependencies;
  - data loader for the stringified-tuple CSVs (reusing the official `parse_col` logic);
  - evaluator (S@10, MRR, per-language, macro average);
  - BM25 baseline script;
  - pytest suite;
  - smoke test on the public sample data.
- **Verified by:** judge sub-agent (PASS 5/5): tests pass, metrics hand-checked on a constructed example, no gold-label leakage.
- **Output:** sample-data BM25 S@10 = 0.957 (English text) / 0.702 (original text). This is only a smoke test, since the pool has just 50 fact-checks.

### 2. Dataset access problem
- **User prompt:** "there may be a little problem, i cant create account to send request for dataset (error while creating account)"
- **Output:** advice to log in to Zenodo with GitHub/ORCID, or to email the organizers or the course instructor. No code involved.

### 3. Integrating the official dataset
- **User prompt:** "got dataset its in root folder"
- **What the agent did:**
  - Read the release README and the official loading/scoring scripts.
  - Found 4 mismatches with our code:
    - the scorer requires integer fact-check ids;
    - it requires ≥10 predictions per post;
    - the pairs files have no `pair_lang` column;
    - `rank_bm25` is too slow for pools of 85k–270k fact-checks.
  - Moved the data to `data/raw/` (gitignored) and recorded the verified facts in `CLAUDE.md`.
- **Delegated (worker, Sonnet):**
  - loader for `tasks.json` splits and pools;
  - sparse-matrix BM25, unit-tested to give identical rankings to `rank_bm25`;
  - official prediction format and MRR@10;
  - `scripts/score_official.py`, which cross-checks our scorer against a copy of the official scoring logic;
  - BM25 runs on dev and test.
- **Verified by:** judge sub-agent (PASS 5/5). Our scorer reproduces the paper's numbers for all 4 organizer baselines exactly (e.g. BM25 0.8123 / 0.60275). Predictions stay inside the pool, and there is no leakage.
- **Output (S@10):**

  | Run | Monolingual | Crosslingual |
  |---|---|---|
  | Dev, English text | 0.685 | 0.413 |
  | Dev, original text | 0.700 | — |
  | Test | 0.771 | 0.537 |

  Our BM25 is lower than the organizers' BM25 (0.812 / 0.603 on test). The judge found no bug; the likely causes are tokenization (no stemming, Thai has no word spaces) and text construction.
- **Note:** during diagnosis the judge ran a small text-variant comparison on 3 test languages. It was not used for any design decision; all tuning is done on dev.

### 4. Repository preparation for GitHub
- **User prompt:** "can you prepare repo for pushing on github like gitignore and stuff, add dataset to gitignore (its forbiden), my teamates already have access"
- **What the agent did:**
  - Wrote `.gitignore`: the dataset and all derived files are excluded, with extra safety-net patterns.
  - Added `.gitattributes` and `README.md`.
  - Ran `git add` as a dry run and confirmed that no data file would be committed.

### 5. Scope decisions
- **User prompts:** "can i start with Monolingual and if there will be no complications move to Crosslingual or its just better to start Crosslingual right away"; "own system, uploaded assigment in root folder"
- **Output:**
  - Recommended monolingual as the main development loop, with crosslingual run alongside, since both share the same pipeline and cached embeddings.
  - Summarised the assignment requirements and created this appendix.

### 6. Deadlines and plan
- **User prompt:** "1. stage Oct 25th, 2. stage Dec 6th"
- **Output:**
  - Recorded both deadlines in `CLAUDE.md`.
  - Proposed a stage-1 timeline, a list of literature sources, and a split of roles in the team.

### 7. Zero-shot dense retrieval baseline (multilingual-E5-large)
- **Delegated (worker, Sonnet):**
  - install PyTorch built for CUDA 12.8;
  - `src/retrieval/dense.py`: fp16 encoder with e5 `query:`/`passage:` prefixes and 512 max tokens, an on-disk embedding cache, matmul search;
  - `scripts/run_dense.py`, configs, and tests;
  - dev runs for the text variants: original, English, original + English;
  - choose the best variant per track on dev, then run test once with that variant.
- **Verified by:** judge sub-agent (PASS 5/5). It checked:
  - no leakage, and predictions stay inside the `tasks.json` pools;
  - cached embedding rows match freshly computed ones (cosine ≥ 0.9995);
  - the variant was chosen on dev only, since all dev runs come before the test runs;
  - results reproduce, and the official scorer agrees.
- **Output (S@10):**

  | Run | Monolingual | Crosslingual |
  |---|---|---|
  | Dev, original + English | 0.862 | — |
  | Dev, English | — | 0.591 |
  | Test | 0.886 | 0.681 |
  | Organizers' mE5, test | 0.859 | 0.637 |

  - The monolingual gain over the organizers' mE5 comes mainly from ms/th/fr/pl/ar, where the model sees the original and English text together. English and Portuguese are flat.
  - With original + English text, 11% of posts are truncated at 512 tokens.

### 8. Stronger BM25 analyzer and crosslingual dense variant
- **User prompt:** "yes run them and then commit"
- **Delegated (worker, Sonnet):**
  - (A) Crosslingual dense retrieval with original + English text, on dev only.
  - (B) Configurable BM25 analyzer:
    - Snowball stemming (PyStemmer);
    - stopword removal (stopwordsiso);
    - Thai word segmentation (pythainlp newmm).
  - Dev ablation of (B), then one test run per track with the config that scored best on dev.
- **Verified by:** judge sub-agent (PASS 5/5). It checked:
  - backward compatibility (old results reproduce exactly);
  - the language-field format fix (only the test fact-checks use the flat format, so dev runs were unaffected);
  - one test run per track, with no extra test results;
  - test predictions are byte-identical on re-run, and the official scorer agrees;
  - no leakage;
  - the analyzer works offline.
- **Output:**
  - Crosslingual dense on dev: original + English text scores 0.533, below English-only at 0.591, so it was not run on test.
  - BM25 dev, monolingual (S@10):

    | Config | S@10 |
    |---|---|
    | English text (old) | 0.685 |
    | + stemming | 0.723 |
    | + stemming + stopwords | 0.773 |
    | Original + English, stemming + stopwords + Thai segmentation | **0.793** |

  - BM25 dev, crosslingual (S@10): 0.413 → 0.520 (English, stemming + stopwords).
  - BM25 test (S@10): monolingual 0.868, crosslingual 0.623. The organizers' BM25 scores 0.812 / 0.603.
  - Finding: the default `\w+` tokenizer splits Thai text into meaningless fragments, because Thai vowel and tone marks are not word characters.

### 9. Commit of stage-1 baselines
- The agent ran `git add` and checked the staged file list for data files before committing.

## Session 2 — 2026-10-16

### 10. Literature collection for the stage-1 review
- **User prompt:** "yeah gather them" (reply to an offer to collect sources for the literature review)
- **What the agent did:**
  - Read the task overview paper (arXiv 2505.10740).
  - Scanned the SemEval-2025 proceedings index for every Task 7 paper.
  - Opened each key paper's ACL Anthology page to check its title, authors, pages and ID. The proceedings index has links that are off by one, so each ID was checked individually.
  - Used web search to locate the foundational papers (MultiClaim, Shaar 2020/2022, Kazemi 2021, Vo & Lee 2020, GTR, mE5, BGE-M3, PyThaiNLP).
- **Output:**
  - `docs/literature.md`: annotated tables (task/dataset, prior work, system papers with scores and takeaways, methods), plus takeaways for the report.
  - `docs/references.bib`: BibTeX entries.
- **Caveats:** a few BibTeX entries were assembled from the verified fields rather than copied from the official export (e.g. author lists shortened with "others", one page range missing). Re-export them from the Anthology before final submission. Team members still need to read the papers; the one-line summaries come from abstracts and the overview paper.

### 11. Dataset statistics and report tables (stage-1)
- **Tool / model:** Claude Code subagent (Claude Haiku 5.5, claude-haiku-5-5), delegated general-purpose task from the main session.
- **Prompt (summary):** "Write `scripts/data_stats.py` (aggregate-only dataset statistics for both official splits, written to `results/data_stats.{json,md}`), `scripts/make_report_tables.py` (main test table, per-language table, dev ablation table, built from `results/*/metrics.json` and the organizers' baseline predictions, written to `results/report_tables.md`), and a pytest for the bold-best logic. Do not commit; output must contain no post or fact-check text; reuse `src/data.py` without changing it."
- **What the agent did:** read `src/data.py`, `src/evaluate.py` and the existing tests; wrote the three files; ran both scripts; ran pytest (43 passed: 39 existing + 4 new).
- **Output used:** `results/data_stats.md`, `results/report_tables.md` (generated; no model-written prose in them beyond fixed headings and footnotes).
- **Human review:** the generated numbers were checked only by the scoring code itself. The organizer rows were checked against the published S@10 values (max difference 0.00004). Read the statistics before quoting them in the report.

### 12. Draft of the stage-1 report (Slovak, LaTeX)
- **User prompts:** "if everuthing clear for now can we finish things in stage 1"; report language and format chosen in a dialog: "Slovak, LaTeX".
- **What the agent did (main model, Claude Opus 5.5, no sub-agent):** wrote `report/stage1/main.tex` and `report/stage1/tables/*.tex`:
  - sections: introduction, related work, data, methodology, baselines, results with interpretation, stage-2 plan, reproducibility;
  - citations from `docs/references.bib`;
  - all numbers in the tables are copied from the generated, judge-verified files `results/report_tables.md` and `results/data_stats.md`.
- **Caveats:** explanations the experiments have not confirmed yet are marked as hypotheses in the text. Places needing team input are marked `\todo{}`: author names, repository URL, the Slovak translation of this appendix. The team must review and edit the text.
- **Verified by:** judge sub-agent (PASS 5/5) on the statistics and tables (entry 11). It independently confirmed:
  - 0% OCR-only posts on test is a real property of the data;
  - the Hindi share of the crosslingual test set (40.9% of posts);
  - all table values against the metrics files.

### 13. README update
- **User prompt:** "readme seems little bit update add like link to main.pdf or something also commit and push"
- **What the agent did:** rewrote `README.md`:
  - a documents table linking the stage-1 PDF, the LLM-usage appendix, the literature notes, the statistics and the results;
  - the current status table;
  - a "Reproducing the stage-1 results" section with the exact commands and the expected S@10/MRR@10 and tolerances for the 4 reported test runs;
  - report build instructions (Tectonic / Overleaf);
  - an updated repository layout.
- **Output:** the expected numbers in the README come from the judge-verified `metrics.json` files.

### 14. Team rules (CONTRIBUTING.md)
- **User prompt:** "create contributing.md where all the rules will be then also add short version of team rules in readme with link to that md file then commit and push"
- **What the agent did:** wrote `CONTRIBUTING.md` with sections on:
  - data/licence handling;
  - experiment and evaluation protocol;
  - code conventions;
  - git workflow;
  - issues;
  - mandatory documentation of LLM/AI use;
  - report rules;
  - deadlines.

  Added a 5-point summary with a link to `README.md`. The rules are drawn from the project's existing conventions (`CLAUDE.md`) and the assignment requirements.

### 15. CI workflow and rules for AI agents
- **User prompts:** "also do you think its worth to create CI workflof? if so could you create one"; "can you edit claude.md so when some teamate will type like 'clone this repo and help with issue #' agent will go by the rules, dont do anything that shouldnt do or rogue …"
- **What the agent did:**
  - Wrote `.github/workflows/ci.yml` with three jobs:
    - (1) a data guard that fails if dataset-like files or files over 5 MB are tracked;
    - (2) `pytest` on Python 3.13 with CPU PyTorch and the public sample data;
    - (3) a Tectonic build of the report, which fails on undefined citations; it runs only when `report/` or the BibTeX file changes.
  - Added a "Rules for AI agents" section and a "Current state" section to `CLAUDE.md`, covering:
    - issue workflow and scope;
    - forbidden actions (data, git, test split, evaluation code);
    - when to ask the human;
    - honesty;
    - mandatory logging.
  - `AGENTS.md` (written by the user) points Codex to `CLAUDE.md`.
- **Verified:** the workflow YAML parses. The data guard was run on the repo (no hits) and on synthetic paths (correct hits). A fresh clone with the CI install set (no transformers stack) and the GPU hidden gave 42 passed, 1 skipped (GPU test). The first simulation without PyTorch caught a failing test, so CPU PyTorch was added. The report-job citation check was run on the local build log.

## Session 3 — 2026-10-16

### 16. Runtime pool check and test suite for configs, pinned sample results, scorer parity and local data
- **Started by:** Roman (GitHub user Mekr0t), through a Claude Code session (main agent: Claude Opus 5.5, `claude-opus-5-5`), which delegated this subtask to a sub-agent.
- **Tool and model:** Claude Code sub-agent on Claude Haiku 5.5 (`claude-haiku-5-5`).
- **User prompt (faithful summary of the delegated task):** read `CLAUDE.md` (rules for AI agents) and `CONTRIBUTING.md`; add (1) a pinned BM25 sample test (S@10 0.9574 / 0.7794 for eng, 0.7021 / 0.5497 for orig) that does not write to `results/`; (2) a test over every `configs/*.yaml` (required keys, run_name equals filename stem, track/split/run_name consistency, dense vs BM25 keys, unknown keys derived from the runner code); (3) a toy parity test of `src/evaluate.py` against the copied official scorer in `scripts/score_official.py`; (4) a runtime helper that checks predictions are inside each post's pool, have at least 10 unique ids, and cover exactly the evaluated posts, called by both official runners before saving; (5) `needs_data` tests on saved official predictions that skip without the dataset. Do not commit; CI must pass without the dataset, CUDA or transformers.
- **What the agent did:**
  - added `src/checks.py` with `assert_predictions_in_pool(preds, units)`; called it in `scripts/run_bm25.py` and `scripts/run_dense.py` (official path only, right before `save_predictions`); default behaviour otherwise unchanged;
  - added `tests/test_checks.py` (toy data), `tests/test_pinned_sample.py` (calls the runner's `run_sample` in memory, nothing written), `tests/test_configs.py` (allowed keys read from the runners' source via AST scan), `tests/test_scorer_parity.py` (imports the official functions from `scripts/score_official.py`, round-trips through `save_predictions`), `tests/test_local_data.py` (marker `needs_data`, registered in `pytest.ini`; environment variable `SEMEVAL_OFFICIAL_DIR` only to simulate a missing dataset);
  - one known config issue was not changed: `configs/bm25_sample.yaml` has `run_name: bm25_sample_eng`, which differs from its filename stem. It is recorded as a strict xfail in `tests/test_configs.py`;
  - re-ran `configs/bm25_mono_dev_eng.yaml`: S@10 0.6847 and MRR@10 0.4942 as before; `results/results.md` byte-identical; the regenerated `metrics.json` differed only in timing fields and line endings, so it was restored with `git checkout` to keep the committed file unchanged.
- **Verified:** full suite with data present: 248 passed, 57 skipped, 1 xfailed (the known config mismatch). With `CUDA_VISIBLE_DEVICES=-1`: 247 passed, 58 skipped (GPU test), 1 xfailed. With `SEMEVAL_OFFICIAL_DIR` pointing at a missing path: all 22 `needs_data` tests skip. `git status` after the suite shows no changes under `results/` or `configs/`. No judge agent was run on this session. No run used the test split.

### 17. Follow-up fixes to entry 16 (main session, Claude Opus 5.5)
- **Context:** the judge sub-agent passed entry 16's work (PASS 5/5). It ran a CI simulation with the transformers stack blocked, no CUDA and no dataset: 225 passed, 80 skipped, 0 failed. It also checked the dense and BM25 runtime check end to end on cached dev runs.
- **Changes:**
  - renamed `configs/bm25_sample.yaml` → `configs/bm25_sample_eng.yaml`, so the filename matches its `run_name`, and removed the strict xfail from `tests/test_configs.py`;
  - moved the pool check in `run_bm25.py`/`run_dense.py` before `metrics.json` is written, so a failing run leaves no stale metrics.
- **Verified:** `pytest` gives 249 passed, 57 skipped (skips are config checks that don't apply to that config type). The sample run reproduces S@10 0.9574.

## Session 5 — 2026-10-22–24 (issue #1)

### 19. Clean-clone reproduction of the four frozen stage-1 configurations
- **Started by:** Jakub Spišák (GitHub `jakub-spisak`).
- **Tool / model:** OpenAI Codex desktop, GPT-6 family (the exact runtime model identifier was not exposed in this session).
- **User prompts (faithful summary):** inspect issue #1; use the supplied local path to the licensed SemEval-2025 Task 7 release and complete the issue. After being asked about the GPU dependencies and >1 GB model download, the user explicitly approved: "Áno, over všetky štyri konfigurácie".
- **What the agent did:**
  - cloned `main` at `7c55503833ee5dab4ee1e601f2694fafffbce56d` into a separate directory and created `s1-1-reproduce`; kept the earlier issue-2 checkout untouched;
  - copied only the human-supplied raw release, verified all 28 source/copy file hashes, and downloaded the public sample afresh; created new environments and new model/embedding caches;
  - installed the pinned CUDA requirements and downloaded `intfloat/multilingual-e5-large` at revision `3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3` with the human's approval; verified CUDA on the RTX 4060 Laptop;
  - ran the CPU baseline suite before changes (226 passed, 59 skipped), then the real E5 GPU sample test (1 passed); completed the four frozen test configurations using new YAMLs whose only changed setting is `run_name`; after the human stopped work on October 22, resumed the unfinished monolingual dense run on October 24 from its own 196,608 saved embeddings, with no previous predictions or metrics and no repeated completed test run;
  - ran BM25 in a separate freshly created CPU environment while the GPU installation completed; ran dense and final tests in the fresh CUDA `.venv`; recorded uv/interpreter/cache/temp deviations from the README;
  - stored aggregate metrics and result rows, generated full-precision comparison/provenance notes, and prepared a PR description and the issue's requested result-table comment;
  - clarified the Windows sample download, Python prerequisite, cold-cache timing, variable test counts/skip reasons and preservation of reference results in the README.
- **Output used:** four reproduction YAMLs, four aggregate `metrics.json` files, new rows in `results/results.md`, `results/reproduction_20261022.{md,json}`, README corrections and this appended log entry. No earlier log entries, reference results, loaders, retrieval code or evaluators were edited.
- **Verified:** both BM25 headline metrics match the committed references exactly; both dense metrics meet ±0.005. All four prediction files passed the independent official-logic S@10 check (`AGREE`). Final CUDA suite: **259 passed, 65 skipped**; remaining skips are inapplicable config checks, while the real GPU/model and all four saved-prediction checks ran. Original configuration values and metrics were compared with the source commit. Data/artifact and file-size guards passed before publication.
- **Limits / human review:** AI-assisted teammate reproduction, not an independent person outside the team. Human PR review and merging remain the team's responsibility. Dataset text, predictions, caches and model weights stay local and ignored.
- **Publication:** the human requested on October 24 that Codex prepare commands and leave pushing to them. No remote branch, PR or issue comment was created by this session. The local commit's author and committer were checked against the connected GitHub profile (`Jakub Spišák`, `jakub.spisak@student.tuke.sk`, login `jakub-spisak`); push and PR/comment drafts are supplied for the human.

## Session 6 — 2026-10-24 (follow-up to #1)

### 20. README hint for a missing Python 3.13 launcher runtime
- **Started by:** Roman Šafranko (GitHub `Mekr0t`).
- **Tool / model:** Claude Code, Claude Opus 5.5 (main session) with a Claude Haiku worker sub-agent for the edit.
- **User prompts (faithful summary):** "there should be some pull request from jakub, can you check it"; after PR #17 was merged: "merged, now do the readme fix".
- **What the agent did:** reviewed PR #17 (diff, CI status; verified each `_repro_20261022` config differs from its frozen config only in `run_name`; checked that the diff contains no dataset text). Did not merge it, since the agent rules leave merging to the human. On a new branch, added a README hint for the `py -3.13` error `No suitable Python runtime found` reported in `results/reproduction_20261022.md`.
- **Output used:** README Setup hint and this log entry.
- **Verified:** `pytest -q` gives 277 passed, 65 skipped. Diff limited to README.md and docs/llm_usage.md.

## Session 7 — 2026-10-25 (issue #3)

### 21. Primary-source audit of the stage-1 literature and bibliography
- **Started by:** Jakub Spišák (GitHub `jakub-spisak`).
- **Tool / model:** OpenAI Codex desktop, GPT-6 family (exact runtime model identifier not exposed); PDF skill, web/ACL Anthology tools, Python/pypdf, Poppler and Tectonic 0.17.0 for verification.
- **User prompt (faithful summary):** pull the newest repository changes; work through stage-1 issues #3 → #4 → #2 with a separate PR after each; keep subsequent local work based on the preceding changes; ask for required permissions and use the human's account for commits. The human will perform pushes and create PRs.
- **What the agent did:**
  - obtained network permission, pulled `main` with fast-forward only to `2c4323ddf1420693447436d38a62daaf3b73f1a3` (merged issue-1 PR #17), verified the baseline suite, and created `s1-3-literature-check`; preserved the separate earlier issue-2 checkout;
  - checked relevant methods/result sections of Peng (overview), Pikuliak (MultiClaim), TIFIN India, RACAI, UniBuc-AE and QUST_NLP, with supporting checks of UWBa, Duluth, fact check AI and Shaar 2022; fetched their public PDFs and official ACL BibTeX exports into local working files;
  - corrected the literature notes and related-work statements: final vs experimental RACAI adaptations, UWBa's per-language final model choice, the scope/location of QUST_NLP's E5 text-variant ablations, TIFIN's translated-post pipeline, UniBuc-AE score fusion, and Shaar's political-debate context;
  - used the overview's published precision for team results, filled missing crosslingual scores, added the optional fact check AI paragraph, and softened unverified hardware/gain generalizations;
  - re-exported ten core bibliography entries while retaining citation keys; regenerated the report PDF; added source locations and human-reading questions/checklist in `docs/literature.md` and a separate local review guide;
  - appended this record and prepared local PR/comment/push texts, without publishing them.
- **Output used:** `docs/literature.md`, `docs/references.bib`, the relevant literature paragraphs in `report/stage1/main.tex`, regenerated `main.pdf`, and this log entry. Retrieval/evaluation code, experiment configs, stored metrics and earlier log entries were unchanged.
- **Verified:** baseline 259 passed / 65 inapplicable config skips; final suite 259 passed / 65 skipped (15.33 s), including the real GPU/model and local prediction checks. Tectonic compiled from cached packages; all 24 citation keys have bibliography entries, with no undefined references, missing-character warnings, replacement glyphs or `??`. All 11 rendered pages and enlarged bibliography pages were inspected. The existing small dense-paragraph overfull-box warning and the AI-appendix TODO belong to the remaining report/appendix work; no new experiment was run and no package or model was installed/downloaded.
- **Human confirmation / limits:** when asked about the issue's required human reading and source check, the human replied: "Zatiaľ nepotvrdzujem, prejdem podklady." Human reading remains unconfirmed; the prepared PR uses `Refs #3`, not automatic closure. This AI source audit is not represented as a human reading. Issue #4 and final issue #2 work remain separate.

### 22. Follow-up: three report discrepancies identified by the human
- **Date / human:** 2026-10-25, Jakub Spišák (`jakub-spisak`). **Tool / model:** OpenAI Codex desktop, GPT-6 family (exact runtime model identifier not exposed).
- **Prompt (faithful summary):** correct three remaining PDF statements: specify that our E5 beats the organizers' E5 in both tracks but not their crosslingual GTR; identify Portuguese, then English, as the lowest-scoring languages without an unsupported data-quality claim; state the unchanged German score and the English/Portuguese decreases explicitly.
- **Changes used:** updated those three passages in `report/stage1/main.tex`; removed the unsupported causal attribution from the same per-language comparison; rebuilt the PDF. Kept the per-language comparison bullet together to avoid splitting it across two pages. These targeted corrections were explicitly requested during review of the issue-3 branch; remaining issue-2 and issue-4 work stays separate.
- **Verification:** checked the language ordering against the saved dense metrics and the organizer comparisons against `results/report_tables.md`; Tectonic compiled successfully, citation/glyph checks passed, and the affected rendered pages were inspected. No metrics or runtime code changed.
- **Human reading:** the earlier unconfirmed reading status for issue #3 is unchanged. Push and PR actions remain with the human.

### 23. Resolve the issue-3 PR conflict with the updated main branch
- **Date / human:** 2026-10-25, Jakub Spišák (`jakub-spisak`). **Tool / model:** OpenAI Codex desktop, GPT-6 family (exact runtime model identifier not exposed).
- **Prompt (faithful summary):** inspect and resolve the conflict in the PR. The human continues to handle pushes and GitHub PR actions.
- **What changed:** fetched the latest remote refs after obtaining network permission, merged `origin/main` into `s1-3-literature-check` locally, and resolved the append conflict in this file. Preserved Roman's complete README-hint record from main and all of our issue-3 records. Renumbered only our own Session 6 / entries 20–21 to Session 7 / entries 21–22 to avoid duplicate labels; no factual content of those records changed. Kept the incoming README Python-launcher hint.
- **Verification:** compared the incoming historical log prefix and README with `origin/main`; verified our preserved log addition after reversing only its heading renumbering; checked for conflict markers and confirmed that runtime code, configs, results and the report/PDF are byte-identical to the pre-merge issue-3 branch. Final local suite: **259 passed, 65 skipped**, 14.90 s; all skips are inapplicable config checks.
- **Limits:** human paper-reading confirmation for #3 is still pending. No GitHub merge, push or comment was performed by the agent.


<!-- Retrospective addition: the existing issue-2 record from local commit 7cecacd6cd7c7150e61150bea0288d3dde0482d7; copied unchanged. -->

## Session 4 — 2026-10-21: kontrola a lokálne opravy reportu prvej etapy (issue #2)

### 18. Kontrola reportu, AI prílohy a zapracovanie pripomienok
- **Iniciátor:** Jakub Spišák (pripojený GitHub účet `jakub-spisak`).
- **Nástroj a model:** OpenAI Codex desktop, agent založený na GPT-6. Presný identifikátor nasadeného modelu nebol v konverzácii sprístupnený.
- **Prompty (verné zhrnutie):** používateľ požiadal o prezretie repozitára Mekr0t/FCCR a issues prvej etapy, následne o kontrolu issues #2 a #4 bez commitovania. Po posudku požiadal o lokálne zapracovanie navrhnutých zmien k issue #2 s jeho účtom ako committerom, s neskorším pushom na novú vetvu a vytvorením PR. Výslovne schválil prípravu lokálneho buildu a testov vrátane Tectonicu a CPU závislostí. Následne si vyžiadal vysvetlenie preskočených testov.
- **Kontrola a relevantný výstup:**
  - kontrola zdroja aj pôvodného desaťstranového PDF, bibliografických kľúčov a odkazov na tabuľky;
  - 308 porovnaní vybraných výsledkových polí s uloženými metrikami a 99 porovnaní štatistických polí bez rozdielov na zobrazovanej presnosti;
  - overenie hlavných tvrdení o TIFIN India, RACAI, QUST_NLP, UniBuc-AE, UWBa a Duluth v primárnych článkoch; efekt orig/eng pri QUST_NLP je podložený;
  - identifikácia nesprávnych slovných záverov o E5 v angličtine a portugalčine, nepresného opisu finálneho UWBa a spojeného LoRA/prompt tuningu pri RACAI, chýbajúcich odkazov na tabuľky a menších nepresností o časoch a zhode scorerov.
- **Čo bolo zapracované:** opravy do `report/stage1/main.tex` a regenerované `report/stage1/main.pdf`: presné porovnanie E5 po jazykoch, zúženie tvrdenia v abstrakte na E5 baseline, opravy prehľadu UWBa/RACAI a kontextu Shaar 2022, odkazy na všetkých šesť tabuliek, spresnenie časov BM25 a odchýlky S@10 pod 10^-4, počty orezaných monolingválnych príspevkov s uvedením splitu, zachovanie hypotéz ako hypotéz, drobné jazykové a typografické opravy. Meno Jakuba Spišáka bolo opravené podľa pripojeného profilu. Historické AI záznamy, tabuľky, metriky a implementácia pipeline neboli menené.
- **Overenie:** Python 3.13.16, CPU PyTorch 2.11.0 a pripnuté testovacie balíky podľa CI; verejná vzorka v ignorovanom data/raw/sample. Pôvodný stav po nastavení lokálnych dočasných a PyThaiNLP cache adresárov: **226 passed, 59 skipped**. Preskočenia: 57 kontrol nepoužiteľných pre daný typ konfigurácie, jeden test modelu bez sentence-transformers a jeden test bez oficiálneho datasetu/predikcií. Pri prvom pokuse zlyhali zápisy do predvolených adresárov mimo workspace; po úprave premenných prostredia testy prešli bez zmeny kódu. Tectonic 0.17.0 vytvoril aktualizované PDF bez upozornení TeXu vrátane nedefinovaných citácií či referencií.
- **Záverečná kontrola:** opakovaný pytest po úpravách: **226 passed, 59 skipped**. Všetkých desať strán aktualizovaného PDF bolo vizuálne skontrolovaných; šesť tabuliek má odkazy v texte a všetkých 23 použitých bibliografických kľúčov je definovaných. Tectonic nehlási pretečené riadky ani nedefinované citácie či referencie. Kontrola dátového guardu a git diff --check prešla. Túto kontrolu vykonal agent; ľudské review pred zlúčením ostáva na tíme.
- **Limity:** nové experimenty na dev/test ani sťahovanie modelov sa nerobili. Originál Projektove_zadanie.pdf a súkromné historické prepisy neboli dostupné. Slovenská AI príloha a potvrdenia ostatných členov tímu ostávajú predmetom issue #4; jej pôvodný TODO v reporte zostáva. Zapracovanie pripomienok samo osebe nepotvrdzuje úplné splnenie všetkých podmienok uzavretia issue #2.
- **Prepis:** táto konverzácia v Codex desktop. Export prepisu nebol vytvorený; tím pri archivácii doplní jeho skutočné umiestnenie.

## Session 8 — 2026-10-25 (issue #4)

### 24. Complete the available AI-usage record and prepare the Slovak report appendix
- **Started by:** Jakub Spišák (`jakub-spisak`).
- **Tool / model:** OpenAI Codex desktop; the local current-session JSONL's `turn_context.model` metadata records `gpt-6.1-sol`. Earlier Codex entries used the less specific GPT-6-family label because the exact identifier had not then been checked. Historical Claude model names remain as originally reported, not independently verified here.
- **User prompt:** "dobre, vieme sa venovat dalšej časti? issue #4". Existing instructions: work in order #3 → #4 → #2, base later local branches on earlier changes, ask for required permissions, commit as Jakub, and leave push/PR actions to the human.
- **What the agent did:** created `s1-4-ai-appendix` from `bd3858109af6c3e2a4fae2d4f6dcc1714449819c`; recovered the already-written issue-2 log entry 18 from the separate local checkout without rewriting existing entries; prepared a faithful Slovak appendix covering records 1–24, including recorded prompts, purposes, outputs, validation and historical qualifications; replaced the report's AI-appendix TODO with an included LaTeX source; documented coverage, transcript locations and pending team confirmations.
- **Transcript evidence:** verified the current session ID and the existence of the local Codex rollout JSONL for this chat. Inspected only session/turn metadata, not transcript bodies. The file is live application storage, not a verified immutable export. The historical Claude path in the original log was not available on this machine and remains unverified for its owner.
- **Verification:** baseline suite: 259 passed, 65 inapplicable config skips (21.02 s). Final suite: 259 passed, 65 inapplicable config skips (33.06 s), including the cached GPU/model and four prediction checks. Verified all 24 numbered records and 21 records with preserved prompt fields; historical gaps for records 7, 9 and 17 are explicit. All 24 citations resolve; no missing glyphs or undefined references. Cached Tectonic build and rendered-page review passed; the former appendix TODO was replaced. Two pre-existing minor typography warnings in the report body remain for issue #2. No retrieval experiments, model downloads or package installations are part of this issue.
- **Human information:** asked for each member's AI usage/completeness confirmation and the real transcript archive location/status. No confirmation or missing tool/prompt history is fabricated. Until confirmed, the PDF and tracking document explicitly show those gaps.
- **Publication:** local commit uses the human's author and committer identity; pushing, opening the PR and merging remain with the human. The earlier issue-3 reading confirmation is still pending.
- **Relayed team declaration (2026-10-25):** Jakub stated: “dobre, môžeme doplnit, že zvyšní členovia nepoužívali AI”. Since Jakub and Roman already have documented usage, the no-AI-use declaration is recorded for Viktor Hančovský and Benjamín Konkoľ, relayed by Jakub; it is not represented as separate direct confirmations from those members. Completeness of Jakub’s and Roman’s usage and the final private archive remain unconfirmed.

## Session 9 — 2026-10-25 (final issue #2 review)

### 25. Final report review on top of the literature and AI-appendix branches
- **Started by:** Jakub Spišák (`jakub-spisak`).
- **Tool / model:** OpenAI Codex desktop; `gpt-6.1-sol` was the observed model label in this chat's local session metadata during the preceding appendix audit. Python/pypdf, Poppler, cached Tectonic 0.17.0 and primary-paper web/ACL sources supported the review.
- **User prompt (faithful summary):** "ja ten PR spravím potom... môžeme pokračovať na issue #2...". Continue locally from the preceding issue-4 changes, use Jakub's author/committer identity and leave all pushes/PR actions to him. The human supplied the actual local path to `Projektove_zadanie.pdf` for the criteria check.
- **What changed:** created `s1-2-final-report-review` from `d7a3f94dccdfc1d5a845a348879f15219d6f12c3` (the actual parent SHA is verified in Git); reviewed the original three-page assignment and mapped its stage-1 criteria; ported only the remaining relevant fixes from the earlier isolated issue-2 work while retaining the current issue-3 literature and issue-4 appendix. Corrected the author's name, all table references, BM25 runtime scope, published-score tolerance, OCR/length/truncation descriptions, MultiClaim model-selection scope and Shaar's rankSVM wording. Kept causal explanations as hypotheses, separated the original reference runs from reproduction and tightened the training-only hard-negative plan. Improved captions/model naming and removed the unused placeholder macro; the translated older appendix entry is explicitly historical. Added `docs/stage1_report_review.md`, this record and its Slovak appendix counterpart.
- **Verification:** baseline 259 passed / 65 inapplicable config skips (17.87 s); final suite 259 passed / 65 skipped (17.13 s), including the cached GPU/model and four saved prediction checks. The aggregate/table/index audit checked 668 fields (595 numeric values, 73 intentionally missing fields) with no mismatch. The six tables, 24 citations, source claims and assignment criteria were checked. Cached Tectonic compilation passed without TeX warnings; all 25 rendered PDF pages were checked, with six table references, 24 resolved citations and no TODO, missing glyph or undefined reference. Runtime code, configs, stored metrics, bibliography and all prior primary log entries remain unchanged.
- **Limits / publication:** human reading confirmation for #3 and completeness/private-archive confirmations for #4 remain explicitly pending. This technical review is not a teammate sign-off. No dataset text or assignment PDF is added to Git. No new retrieval experiment, model download, installation or GitHub publication was performed; push/PR/comment/merge actions stay with the human.

### 26. Editorial cleanup of the submission appendix
- **Date / human:** 2026-10-25, Jakub Spišák (`jakub-spisak`). **Tool / model:** OpenAI Codex desktop; the preceding local-session metadata audit recorded `gpt-6.1-sol`.
- **Prompt:** "nechcem aby finálny report obsahoval zmienky o a tieto potvrdenia...". This followed a clarification of the pending human reading, AI-use completeness, transcript-location and teammate-review statuses shown in the appendix.
- **Output used:** removed those internal confirmation/status notes and the team-status table from `report/stage1/appendix_ai.tex`, including their repetitions in historical rendered summaries. Kept the tools/models, purposes, prompts, relevant outputs, reported verification results, scientific limitations, the no-AI-use information for Viktor/Benjamín supplied by Jakub, and truthful source-qualified transcript locations. Added this usage record and its Slovak counterpart. The full primary log and internal checklists retain the real workflow state; removing report prose is not recorded as supplying any missing confirmation.
- **Verification:** baseline suite 259 passed / 65 inapplicable config skips (38.71 s). Final suite: 259 passed / 65 inapplicable config skips (21.87 s). All 26 numbered records are present; all 20 pre-existing quoted prompt blocks and the historical primary-log prefix were preserved. Cached Tectonic built a 24-page PDF without warnings; the unchanged first 11 pages were pixel-identical to the prior version and all revised appendix pages were visually inspected. The targeted confirmation/status prose is absent. No experiment, installation, model download or GitHub publication was performed.

## Session 10 — 2026-11-27 (issue #12, S2-6 preparation)

### 27. Predefine the error taxonomy and the dev analysis/held-out split
- **Started by:** Roman Šafranko (`Mekr0t`).
- **Tool / model:** Claude Code; the main session ran Claude Opus 5.5 (`claude-opus-5-5`) for planning, implementation was delegated to a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`), and a separate judge subagent (Claude) then checked the commits against written acceptance criteria.
- **User prompt (faithful summary, Slovak original):** the user asked what needs to be done for stage 2 and which bonuses are realistic; it was agreed to prepare the error taxonomy and the dev split before any errors are inspected (issue #12, bonus 1).
- **What was done:** created branch `s2-6-error-taxonomy` from up-to-date `main`; wrote `docs/error_taxonomy.md` (v1.0, nine categories with decision rules and invented examples, precedence order, annotation/agreement/adjudication, sampling and fix-validation plans) and committed it first; then added `src/analysis_split.py` (`split_dev_posts`, reusing `eval_units`), `scripts/make_dev_split.py`, `tests/test_analysis_split.py` (synthetic fixture) and the ids-only `configs/splits/dev_error_analysis_split.json`. Split: stratified by monolingual language or `cross_only`, per-stratum shuffle seeded with the string `"<seed>:<stratum>"` (seed 20261127), first ceil(n/2) to analysis. Counts analysis/heldout: ara 39/39, cross_only 276/276, deu 42/41, eng 239/239, fra 94/94, msa 53/52, por 151/151, spa 308/307, tha 21/21; total 1223/1220.
- **Verification:** baseline suite 277 passed / 65 skipped; after the changes 282 passed / 65 skipped (five new split tests covering: disjoint halves, union equals all posts, a post in both tracks gets one half, determinism, per-stratum balance within 1, different seed changes the assignment). `git status` shows no data files.
- **Data handling:** no dev predictions, failures, post texts or fact-check texts were opened, read or printed before the taxonomy commit, and none in this step at all; only post ids from `tasks.json` were used. No retrieval or evaluation was run. No package installation or model download.
- **Publication:** local commits only; push, PR and merge remain with the human.
- **Judge result and follow-up:** the judge subagent reported PASS (5/5): full suite 282 passed / 65 skipped, the split JSON regenerated byte-identically, halves disjoint and complete (2443 dev post ids), per-stratum balance within 1, and only the six expected files changed. On its suggestion the main session added the exact failure-sampling rule (180 cases, ≥10 per stratum, largest-remainder allocation, seed `20261127:sample:<stratum>`) to section 6 of the taxonomy as changelog entry 1.1, still before any failure was inspected, and corrected the wording of this entry.

## Session 10 (continued) — 2026-11-27 (issue #7, S2-1 RRF fusion)

### 28. Weighted RRF fusion, fusion runner and dev ablation (issue #7)
- **Date / human:** 2026-11-27, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`) planned and briefed the task; implementation by a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`). A judge subagent will check the result afterwards (pending, not yet done at the time of this entry).
- **Prompt (translated from Slovak):** "okay, push it and start with the next step" (the next step being issue #7, RRF fusion). The main session turned it into a written brief: implement `src/retrieval/fusion.py` and `scripts/run_fusion.py`, unit and smoke tests, a 48-run dev-only ablation, a summary table, and this log entry.
- **What was done:** added `src/retrieval/fusion.py` (weighted RRF, 1-based ranks, deterministic tie-break) and `scripts/run_fusion.py` (reads existing `results/<run>/predictions.json`, evaluates with `src/evaluate.py`, writes `metrics.json` with candidate recall S@20/50/100, `predictions.json` and a `results/results.md` row; refuses the test split without an explicit flag); sweep definitions in `configs/sweeps/` expanded into 48 committed dev configs `configs/rrf_{mono,cross}_dev_*.yaml` plus `configs/rrf_sample_eng.yaml`; `tests/test_fusion.py`; `tests/test_configs.py` extended consistently with a fusion branch (not weakened); `results/fusion_dev_ablation.md`.
- **Results (dev only; test untouched):** best monolingual `rrf_mono_dev_B_k10_wb0.3` S@10 0.8833 / MRR 0.6687 / S@100 0.9507 vs `dense_mono_dev_both` 0.8617 / 0.6564 / 0.9412; best crosslingual `rrf_cross_dev_B_k30_wb0.5` S@10 0.6504 / MRR 0.4050 / S@100 0.7899 vs `dense_cross_dev_eng` 0.5906 / 0.3441 / 0.7554.
- **Verification:** unit tests with hand-computed scores; sample-data smoke test; input predictions checked to cover exactly the reference post set and every fused id checked against the post's pool; the two best prediction files were scored with `scripts/score_official.py` and agree with `src/evaluate.py` (0.883302 and 0.650362). Full test suite run before finishing. No data text was printed or committed.
- **Judge result:** the judge subagent reported PASS (5/5): full suite 585 passed / 339 skipped; both best configs re-run in a scratch copy reproduced the committed metrics and byte-identical predictions; all 48 configs match the grid and use dev only; every table row in `results/fusion_dev_ablation.md` matches its `metrics.json`; existing config checks were extended, not weakened. Numbering note: this record is 28 because record 27 (Session 10, S2-6 preparation) is on branch `s2-6-error-taxonomy`; when both branches merge, keep record 27 before this one.

## Session 10 (continued) — 2026-11-27 (issue #10, S2-4 truncation)

### 29. Score combination and chunking against truncation of long posts
- **Started by:** Roman Šafranko (`Mekr0t`). Records 27 and 28 live on other open branches (`s2-6-error-taxonomy`, `s2-1-fusion`) and are not part of this branch; the numbering follows the planned order.
- **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`) planning and briefing; implementation by a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`). A judge subagent will check the result afterwards (pending at the time of writing).
- **Prompt (translated from Slovak):** "okay, start S2-4". The briefing asked for variant A (separate orig + eng scores combined by max, mean, RRF and a 3-way mean with `both`, over the full pool) and variant B (windowed chunks of posts above 512 tokens, max over chunks or mean chunk embedding), evaluated on dev for both tracks, with separate metrics for the truncated (affected) and unaffected posts.
- **What was done:** added `src/retrieval/combine.py` (combination, windowing, segment max, subset metrics), `scripts/run_dense_combo.py` (runner, refuses test without `--allow-test`), `scripts/truncation_ablation.py`, `tests/test_combine.py`, 12 dev configs plus one sample config, an extension of `tests/test_configs.py` for the `combo` config type, 13 rows in `results/results.md`, and `results/truncation_ablation.md`. Existing embedding caches were only read; chunk embeddings (633 mono and 172 cross windows) went to the new `both_chunks_posts` directories.
- **Results (dev S@10 overall):** mono best `dense_mono_dev_both_chunkmax` 0.8629 vs reference `dense_mono_dev_both` 0.8617 (affected 219 posts: 0.8311 vs 0.8037); cross best `dense_cross_dev_origeng_mean` 0.6467 vs reference `dense_cross_dev_eng` 0.5906 (gain also on unaffected posts, so not a truncation effect). Selection and reporting are on the same dev set.
- **Verification:** pytest before 277 passed / 65 skipped, after the new tests and configs all green; one mono and one cross prediction file scored with `scripts/score_official.py` and agreed with `src/evaluate.py`; reference overall numbers reproduced from saved predictions; affected counts match `ntok.npy`; no data, cache, npy or predictions files tracked. Independent judge check pending.
- **Judge result:** the judge subagent reported PASS (5/5). The full suite gave 395 passed / 133 skipped. Re-running `dense_cross_dev_origeng_mean` and `dense_mono_dev_both_chunkmax` reproduced the committed metrics and predictions. The existing embedding caches were not overwritten; only the new `both_chunks_posts` directories were added. RRF and windowing were hand-checked on toy examples. About 50 numbers in `results/truncation_ablation.md` matched `metrics.json`. The unaffected-subset numbers support the claim that the crosslingual gain is an orig+eng ensemble effect rather than a truncation fix.

## Session 11 — 2026-11-29 (issue #11, S2-5 temporal signal)

### 30. Temporal signal: train analysis, LLR prior, re-scoring and dev ablation (issue #11)
- **Date / human:** 2026-11-29, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`) planned and briefed the task; implementation by a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`). A judge check is pending (not yet done at the time of this entry). Records 27–29 live on the open branches of PRs #22–#24 (this branch is stacked on `s2-1-fusion`, record 28).
- **Prompt (translated from Slovak):** "okay, start" (after the assistant recommended starting S2-5). The main session turned it into a written brief: train-only analysis of the time difference between post and fact-check, a log-likelihood-ratio prior and a decay baseline, a re-scoring module usable on any predictions file, dev ablation for both tracks, tests, a results write-up and this log entry.
- **What was done:** `src/temporal.py` (timestamp extraction with min over instances and an out-of-range filter, dt in days with dt = post time minus fact-check time, histogram LLR prior, decay, RRF-score recomputation and re-scoring); `scripts/temporal_analysis.py` (mined top-50 non-gold mE5-large hard negatives for the 21,988 train posts into the new cache directory `cache/intfloat--multilingual-e5-large/train_dev_sets/both_posts_train/` and `train_hardneg/`, about 2.5 minutes; train statistics; prior fit); `scripts/run_temporal.py` (config and sweep runner, test split refused without a flag); `scripts/make_temporal_tables.py`; 76 dev configs and run directories; `tests/test_temporal.py` (27 tests) and an extension of `tests/test_configs.py`; `results/temporal/` (`temporal_analysis.md`, `llr_prior.json`, `delta_hist.json`, `train_stats.json`, tables).
- **Results (dev only; test untouched):** gold fact-checks are published a median of about 6–7 days after the post (83–85% after the post, 69–73% within 30 days) versus 4% within 30 days for random pairs. Best LLR prior: monolingual lam 0.1 S@10 0.9169 / MRR 0.7205 (base `rrf_mono_dev_B_k10_wb0.3` 0.8833 / 0.6687); crosslingual lam 0.3 S@10 0.7283 / MRR 0.4637 (base `rrf_cross_dev_B_k30_wb0.5` 0.6504 / 0.4050). The best exponential decay reaches 0.9026 and 0.6902. Applied to single dense runs: 0.8955 (from 0.8617) and 0.6449 (from 0.5906). lam and the feature were chosen on the same dev set they are reported on.
- **Verification:** unit tests (sign convention, min over instances, missing timestamps, histogram fit/apply including smoothing, clipping and out-of-range values, re-scoring math, lam = 0 reproduction); lam = 0 runs reproduce the base S@10 and MRR exactly for both bases and both tracks; the best mono and cross prediction files were scored with `scripts/score_official.py` and agree with `src/evaluate.py`; full suite 1068 passed / 873 skipped (baseline 585 passed / 339 skipped). No dataset text or URLs were printed, committed or exported; matplotlib was not installed, so the plot is a text histogram plus the JSON histogram data.
- **Judge result:** the judge subagent reported PASS (5/5) and found no leakage.
  - The prior's fit set (17,016 mono / 4,972 cross train posts) is disjoint from dev and test posts.
  - The re-scoring path never reads gold or pairs.
  - No gold pair has identical post and fact-check timestamps. Mono |dt| < 1 day: 6.75% for gold vs 2.64% for top-10 non-gold.
  - λ = 0 reproduces all four base runs exactly, and the best configs reproduce 0.9169 / 0.7283. `scripts/score_official.py` agrees.

  It flagged three non-blocking issues: the metadata justification does not cite the official task rules; the "fact-check after post" dataset property limits the signal to a retrospective-matching scenario; and the runner had no unit test for refusing the test split. The main session (Opus 5.5) then added a test for refusing the test split, a prominent caveats section in `results/temporal/temporal_analysis.md`, and the exact missing-timestamp figures. The task-rule check remains open for the team.

### 31. Draft and create the remaining stage-2 GitHub issues
- **Date / human:** 2026-11-29, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code, main session Claude Opus 5.5 (`claude-opus-5-5`); no subagent.
- **Prompt (translated from Slovak):** "okay, can you create GitHub issues for what still needs to be done and for the bonuses".
- **Output used:** nine issues in milestone "Stage 2", issue texts written by the model in English:
  - #26 S2-11, combine improvements and freeze the final configuration;
  - #27 S2-12, temporal signal task-rule check and deployment-style evaluation;
  - #28 S2-13, report figures;
  - #29 S2-14, English stage-2 AI appendix;
  - #30 S2-15, review/merge order for #22–#25;
  - #31–#33 S2-6a/b/c, error-analysis bonus split into sampling, independent annotation with κ, and a held-out fix;
  - #34 S2-7b, local non-public demo for the presentation, explicitly not counted for the deployment bonus.
  
  Existing issues were not edited or closed.
- **Verification:** the content was derived from the open issues #8–#16, the judge findings on #25, `CONTRIBUTING.md` and the assignment's bonus criteria. The human reviews the issues on GitHub; no code or results were changed.

## Session 12 — 2026-12-01 (review fixes for PRs #22–#25)

### 32. Review fixes for PR #22 (S2-6 sampling quotas, case definition, IMG/WEAK boundary, --out path)
- **Date / human:** 2026-12-01, Roman Šafranko (`Mekr0t`).
- **Tool / model:** Claude Code; the main session ran Claude Opus 5.5 (`claude-opus-5-5`) and briefed the task, implementation was done by a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`); judge pending. Records 33, 34 and 35 are the review fixes on the branches of PRs #23, #24 and #25.
- **User prompt (faithful summary, English):** the human asked the main session to summarize the review comments on their open PRs, then "can you start working on those fixes please". When asked how to resolve the IMG/WEAK boundary, the human chose "WEAK primary with IMG secondary when media relevance is unclear" and noted that the dataset has only text and precomputed OCR (no images).
- **What was done:** reviewer (`jakub-spisak`) findings on PR #22. (1) `docs/error_taxonomy.md` section 6: the quota rule now sums to exactly 180 (minimum min(10, F_s) per stratum, remaining slots by largest remainder proportional to failures, capped by spare capacity, redistributed, ties by ascending stratum name); no sampling code exists on this branch, so only the document changed. (2) One case definition, a `(track, post_id)` pair with `case_id = <track>:<post_id>`, in sections 1, 4 and 6. (3) IMG/WEAK boundary: annotators see only text, translation, OCR (with an `OCR present` indicator), gold FC and top 10, never media; "evidence of media" defined; IMG primary only when media evidence, claim unrecoverable and gold FC visually about; otherwise WEAK primary with IMG secondary; the IMG example now has non-empty OCR; precedence order unchanged. The document is now version 1.2 (1.1 already existed), with a dated changelog entry. (4) `scripts/make_dev_split.py` uses `Path(args.out).parent.mkdir(parents=True, exist_ok=True)` through a small `write_json` helper, with a test using a bare filename in a temporary directory.
- **Verification:** baseline suite 260 passed / 66 skipped; after the changes 261 passed / 66 skipped (one new test). `configs/splits/dev_error_analysis_split.json` is unchanged. No dataset text was read, printed or written; no failures were inspected; no installation, model download or GitHub action.
- **Judge:** PASS 4/5; follow-ups applied: WEAK example made consistent with the evidence-of-media definition, redistribution step made explicit.

### 33. Review fixes for PR #23 (S2-1 fusion input validation)
- **Date / human:** 2026-12-01, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`) briefed the task; implementation by a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`). A judge subagent will check the result afterwards (pending, not yet done at the time of this entry). Records 32, 34 and 35 are the review fixes on the branches of PRs #22, #24 and #25.
- **Prompt (faithful summary):** the human asked (in English) the main session to summarize the review comments on their open PRs, then: "can you start working on those fixes please". The main session turned the PR #23 findings (reviewer `jakub-spisak`) into a written brief.
- **What was done:** (1) `scripts/run_fusion.py` now validates every source ranking before fusion (`validate_inputs`: exact reference post set plus `assert_predictions_in_pool`, so an out-of-pool id at any depth, e.g. rank 100, is rejected) and the error names the source run; the post-fusion pool check is kept. (2) `check_top_n` enforces `top_n >= max(RECALL_KS)` (100) before any input is read, so reported S@20/50/100 stay comparable. New unit tests in `tests/test_fusion.py` reproduce both reviewer scenarios with synthetic inputs (out-of-pool id at rank 100 of one input must raise and name the run; wrong post set names the run; `top_n: 50` must raise); no existing test was changed.
- **Verification:** the full suite measured 514 passed / 341 skipped before the change in a fresh worktree without the gitignored prediction files. After the change and the review follow-ups (6 new tests in `tests/test_fusion.py`, including a rank-100-only out-of-pool case and a `run_one`-level test), with the data junction and the copied gitignored prediction files in place, it measured 591 passed / 339 skipped. All 48 committed dev configs `configs/rrf_{mono,cross}_dev_*.yaml` plus `configs/rrf_sample_eng.yaml` (49 runs) were re-run with the fixed runner: every one passed the new validation, and metrics (excluding the timing field) and `predictions.json` SHA-256 hashes were identical to the previous outputs (0 of 49 changed). The re-run outputs were then reverted so `results/` is unchanged. No dataset text was printed or committed; test split untouched.
- Judge: PASS 4/5; follow-ups applied: isolated rank-100 test, run_one-level test, corrected test counts.

### 34. Review fixes for PR #24 (S2-4 chunk length and ablation input checks)
- **Date / human:** 2026-12-01, Roman Šafranko (`Mekr0t`). Records 32, 33 and 35 are the review fixes on the branches of PRs #22, #23 and #25 and are not part of this branch.
- **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`) briefed the task; implementation by a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`). Judge result pending at the time of writing.
- **Prompt (faithful summary):** the human asked (in English) the main session to summarize the review comments on their open PRs, then "can you start working on those fixes please". The brief for this record covered reviewer jakub-spisak's two findings on PR #24: (1) the chunk length is only counted after chunks reach the embedding store, so a longer query prefix gave a 522-token chunk under a 512-token limit; (2) `scripts/truncation_ablation.py` silently treated dev posts missing from the token-count cache as unaffected and missing prediction rows as misses.
- **What was done:** added `fit_chunks` to `src/retrieval/combine.py`: nominal window = min(chunk_size, max_seq_length minus the prefix and special-token overhead), every decoded window is re-tokenized with its prefix and, if over the limit, its end is moved back by the excess (deterministic, never silently truncated; equals the old `chunk_windows` when nothing shrinks). `chunk_posts` in `scripts/run_dense_combo.py` uses it and raises a `ValueError` if any final chunk input still exceeds the limit before it reaches the embedding store. `scripts/truncation_ablation.py` now raises when the token-count cache lacks any expected dev post id or a predictions file lacks any post of its track (`require_covered`). Added 4 tests in `tests/test_combine.py` (long prefix, re-encode inflation, errors) and `tests/test_truncation_scripts.py` (long-prefix `chunk_posts` with a fake tokenizer, two-post fixture with a missing cache id and a missing prediction row).
- **Verification:** pytest before 361 passed / 134 skipped, after 369 passed / 134 skipped. With the real tokenizer (multilingual-e5-large, default prefix, overhead 5 tokens) the new windows are identical to the committed ones for all 219 mono posts (633 chunks) and 56 cross posts (172 chunks); the committed chunk runs recorded `n_chunks_over_max_seq_length` 0 and max 456 tokens, so no committed dev result changes and nothing was re-run. Regenerating `results/truncation_ablation.md` with the fixed script from the saved local predictions left the file byte-identical. No data, cache or prediction files were added; no `results/results.md` rows were added.
- Judge: PASS 4.5/5; follow-up applied: end-to-end test of the ablation input checks. Two tests run `truncation_ablation.main` on a two-post tmp fixture and assert it raises for a missing cache id and a missing prediction row; the suite is now 371 passed / 134 skipped.

### 35. Review fixes for PR #25 (S2-5 baseline consistency, candidate cut-off, report caveat)
- **Date / human:** 2026-12-01, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code, main session Claude Opus 5.5 (`claude-opus-5-5`) briefed the task; implementation by a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`); judge pending. Records 32, 33 and 34 are the review fixes on the branches of PRs #22, #23 and #24.
- **Prompt:** the human asked (in English) the main session to summarize the review comments on their open PRs, then "can you start working on those fixes please". The main session turned reviewer jakub-spisak's three findings on PR #25 into a written brief.
- **What was done:**
  - Saved baseline: `check_baseline_consistency` in `src/temporal.py`, called from `scripts/run_temporal.py` when a fusion base is loaded. It raises a `ValueError` naming the base run unless the RRF scores recomputed from the current input artifacts reproduce the saved ranking (same post set, saved candidates all present, score non-increasing along the saved order, no unlisted candidate scoring above the last saved one). Ties are not re-resolved, since that rule lives in `run_fusion`/`fusion.py`, which this branch does not touch. Saving fused scores next to the ranking would be a later change in `run_fusion.py`.
  - Candidate depth: `rescore` now slices each post's baseline to the top `top_n` (100) before scoring, so rank 101 can no longer displace rank 100.
  - Report: `results/temporal/temporal_analysis.md` justification now states the timestamp assumption and cites the task page and task paper without claiming the organizers allow or forbid it.
  - Tests: `check_baseline_consistency` accept/reject cases and a 101-entry baseline regression in `tests/test_temporal.py`.
- **Verification:** full suite 1069 passed / 873 skipped before, 1072 passed / 873 skipped after. All 76 committed dev configs were re-run with the fixed code: every fusion base passed the consistency check, all baselines hold at most 100 entries per post (so finding 2 changes no result), and the metrics are identical (mono best lam 0.1 S@10 0.9169 / MRR 0.7205, cross best lam 0.3 0.7283 / 0.4637; lam = 0 runs equal their bases). Only the `timing.rescore_s` field differed, and those files were restored. No dataset text was printed or committed; the test split was not touched.
- **Judge follow-up (judge: PASS 4/5, follow-ups applied):** the baseline check was made exact by comparing `rrf_fuse` output with the saved ranking over the saved depth (first mismatching post named in the error), with tie-order and `load_base` tests, and the stale "task rules not yet verified" caveat in the report was reworded; the full suite (1074 passed / 873 skipped) and all 76 dev configs pass with unchanged metrics.

## Session 13 — 2026-12-02 (issue #9, S2-3 cross-encoder reranking)

### 36. Cross-encoder reranking code, configs and tests (issue #9)
- **Date / human:** 2026-12-02, Viktor Hančovský. **Tool / model:** Claude (claude.ai, agent workspace), Claude Opus 5.5 (`claude-opus-5-5`). Numbering note: number 36 was taken on 2026-12-02; records 34, 35 and 37+ live on other branches, so the log is in chronological (session) order, not strictly numeric, until S2-14 reconciles it.
- **Prompt (faithful summary, translated from Slovak):** the human shared the repository (zip, then a `git bundle` of all branches) and screenshots of the open issues, asked which issue to work on, chose issue #9 (S2-3) and asked the agent to prepare it.
- **What was done:** branch `s2-3-rerank` created from `s2-1-fusion` (S2-3 depends on S2-1's candidates; rebase onto `main` after PR #23 merges). Added `src/rerank/cross_encoder.py` (BAAI/bge-reranker-v2-m3 via sentence-transformers `CrossEncoder`, fp16 on GPU, small batches, length-sorted pairs; append-only JSONL pair-score cache in the gitignored `cache/` keyed by the pair-text hash; pure reranking of the top-N with ranks N+1..100 unchanged, methods `ce`, `rrf` (RRF of the cross-encoder and fused ranks) and `interp` (alpha * minmax(ce) + (1 - alpha) * linear fused-rank score)); `scripts/run_rerank.py` (config / sweep / `--latency` per-post wall clock for N = 20/50/100 on 50 fixed dev posts / `--summary` writing `results/rerank_dev_ablation.md` with the best variant per track chosen on dev S@10, tie-break MRR; refuses the test split without `--allow-test`; validates candidate lists against the pool and depth); sweeps `configs/sweeps/rerank_{mono,cross}_dev.yaml` expanded into 30 dev configs (N in {20, 50, 100} x {ce, rrf k=60, interp alpha 0.3/0.5/0.7}, text variant eng) over the best S2-1 runs `rrf_mono_dev_B_k10_wb0.3` and `rrf_cross_dev_B_k30_wb0.5`; `tests/test_rerank.py`; `tests/test_configs.py` extended with a rerank branch (existing checks unchanged, rerank configs are skipped only in the dense/BM25 key check and checked by the new `test_rerank_config`).
- **Verification (agent workspace, CPU, no dataset, no model):** `tests/test_rerank.py` 18 passed / 1 skipped (the real-model test needs a CUDA GPU); `tests/test_configs.py` 616 passed / 573 skipped. Unit tests use hand-computed rankings and a fake scorer on a synthetic split with no dataset text. The full suite in the workspace additionally shows failures/errors caused only by the missing torch, pythainlp and sample data in that environment; the human runs the full suite locally before the PR.
- **Dev runs (human, 2026-12-04, local RTX 3080 12 GB):** after the review fixes the human ran both sweeps, `--latency` for both tracks and `--summary`; outputs are `results/rerank_{mono,cross}_dev_eng_*/metrics.json`, 30 rows in `results/results.md`, `results/rerank_dev_ablation.md` and `results/rerank_latency_{mono,cross}_dev.json`. Scoring speed 140-360 pairs/s; no test-split run. Candidates (S2-1 fusion): mono S@10 0.8833 / MRR 0.6687, cross 0.6504 / 0.4050. Best on dev by S@10 (tie-break MRR): mono `rerank_mono_dev_eng_n20_interp_a0.3` 0.8859 / 0.6663, cross `rerank_cross_dev_eng_n50_interp_a0.3` 0.6630 / 0.3910 (best cross MRR: n20 interp a0.3, 0.6576 / 0.4043). Cross-encoder scores alone are clearly worse than fusion (n100 ce: mono 0.7972, cross 0.5743), and every variant improves as the reranker weight and N shrink. The S@10 gains of the best variants (+0.26 points mono, a macro mean over languages, 7 posts net: eng +4, fra +2, spa +1, as Mekr0t computed from `per_language` in the PR #35 review; the earlier "about 5 of 1891 posts" was a wrong conversion of the macro mean; +1.26 points cross, about 7 of 552 posts) come with lower MRR and are within dev noise; all variants were selected on the same dev set. Latency per post (50 dev posts, one at a time, no cache), N = 20 / 50 / 100: mono mean 0.062 / 0.136 / 0.257 s, cross 0.066 / 0.152 / 0.287 s. Conclusion for S2-11: zero-shot bge-reranker-v2-m3 on English text does not clearly improve on the fusion; the decision whether to include it is left to S2-11. Optional steps (fine-tuning, Qwen3-Reranker-0.6B) were not attempted.
- **Review follow-ups (PR #35, review by Mekr0t, 2026-12-03):** (P1) `CrossEncoderScorer.score` now calls `predict(..., activation_fn=torch.nn.Identity())` and returns raw logits: the default sigmoid of a single-label CrossEncoder, computed in fp16 after `.half()`, rounded logits above ~8 to exactly 1.0 and tied the strongest candidates; the ranking of logits equals that of sigmoids and `interp` min-max normalises. The activation is part of the cache directory (`..._L512_identity`) and of `meta.json`, so a cache filled before the fix is rejected rather than reused. (P2) `--latency` refuses sampled candidate lists shorter than max N and records `pairs_per_post` per N. (P2) a sweep is validated before any config is written: a test-split sweep without `--allow-test` and a sweep mixing `candidates` (added to the single-value keys) or other shared keys now exit with nothing written to `configs/`. (P3) blank line before the Session 13 header. New tests: raw-logit request with fp16 logits above 8 (needs torch), old-cache rejection, activation in the cache path, short latency lists, test-split and mixed-candidates sweeps writing nothing, config-only sweep. Verification in the agent workspace: `tests/test_rerank.py` + `tests/test_configs.py` 640 passed / 575 skipped (the torch-dependent tests skip there); regenerated sweep configs identical to the committed ones.
- **Rebase onto main (2026-12-04):** after PR #23 was merged, the branch was rebased from `s2-1-fusion` onto `main` (0d5f6db). The only conflict was this log: record 36 (Session 13, 2026-12-02) is placed before record 45 (2026-12-03) in date order, both records are kept unchanged otherwise. Rebased again onto `main` after PRs #24 and #25 were merged (0f78a9a, 2026-12-04): conflicts in this log (Session 13 placed between Sessions 12 and 15 by date) and in `tests/test_configs.py` (temporal and rerank config checks both kept). Same agent session.

## Session 14 — 2026-12-02 (issue #27, S2-12 temporal signal: task-rule check and deployment-style evaluation)

### 37. Task-rule check and deployment-style dev evaluation of the temporal signal
- **Date / human:** 2026-12-02, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`) planned the work, wrote the briefs and applied the judge follow-ups; the rules check was done by a Claude Haiku 5.5 worker subagent (`claude-haiku-5-5`, WebFetch/WebSearch only), the evaluation by a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`); a judge subagent checked both. Branch `s2-12-temporal-rules`, based on `s2-5-temporal` because issue #27 depends on PR #25. Record 36 is the S2-3 record on the `s2-3-rerank` branch.
- **Prompt (faithful summary, translated from Slovak):** the human asked what else they could do before the stage-2 deadline; the main session suggested issue #27 among others, and the human answered that they had already asked the reviewer for a re-review, which the main session took as the go-ahead for #27.
- **What was done:**
  - Rules check (`results/temporal/rules_check.md`): task page, official repo README and the task overview paper (arXiv HTML 2505.10740v1) checked for rules on using the `instances` timestamps. No explicit ruling found; the only explicit rule bans external datasets beyond the shared-task dataset (our reading: it does not cover the supplied timestamps, stated as an inference). The Codabench pages and the ACL PDF text could not be read automatically, so the Codabench terms are still unchecked. Participating teams: NCL-AR (2025.semeval-1.44) used post upload times as a filter (from the abstract); Duluth parses timestamps but ranks by similarity only; the other papers checked were only partly readable, and not all 23 system papers were swept.
  - Deployment-style evaluation (`scripts/temporal_deployment.py`, `tests/test_temporal_deployment.py`, `results/temporal/deployment_eval.{json,md}`): on dev, for mono and cross and for RRF B, RRF B + LLR, dense, dense + LLR, candidates whose fact-check is dated after the post are removed from the existing top-100 lists (missing timestamps kept, no backfill). Unfiltered numbers reproduce each run's `metrics.json` exactly (asserted). Filtered S@10: mono RRF B 0.883 → 0.210, RRF B + LLR 0.917 → 0.211; cross RRF B 0.650 → 0.156, RRF B + LLR 0.728 → 0.152. Only 23.5% (mono) / 21.4% (cross) of posts keep a reachable gold fact-check (83.1% / 84.3% of dated gold pairs have the fact-check after the post). On those answerable posts the temporal system shows no clear advantage (RRF B: 0.892 vs 0.890 mono, 0.712 vs 0.729 cross). The report paragraph in `deployment_eval.md` places the signal in retrospective matching; the "has not been run" sentence and the task-rules caveat in `results/temporal/temporal_analysis.md` were updated to point to the new files. No rows were added to `results/results.md`, because filtered numbers are not comparable with the other rows.
- **Verification:** full suite 1080 passed / 873 skipped before, 1088 passed / 873 skipped after (8 new tests). The judge re-ran the script (byte-identical JSON), checked the filter code and the diff scope, and confirmed two quotes in the arXiv HTML and the NCL-AR abstract (one Section 3.1 quote could not be confirmed verbatim and is marked so). No dataset text was printed or committed; the test split was not touched.
- **Judge follow-up (judge: PASS 4/5 for both parts, follow-ups applied by the main session):** "lower bound" wording corrected (it holds only for the single dense run; for the RRF and temporal rows the direction is not guaranteed because their scores depend on the unfiltered ranks), "equal or worse" changed to "within 0.002 or worse", unreadable Codabench API pages marked "not readable" instead of "no statement found", and the task-rules caveat in `temporal_analysis.md` reconciled with `rules_check.md`.
## Session 14 (continued) — 2026-12-02 (issue #31, S2-6a failure sample and annotation sheets)

### 38. Failure sample and local annotation sheets for the error analysis
- **Date / human:** 2026-12-02, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`) wrote the brief; implementation by a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`); checked by a judge subagent. Branch `s2-6a-sample`, based on `s2-6-error-taxonomy` (PR #22, unmerged). Record 37 (S2-12) is on branch `s2-12-temporal-rules`.
- **Prompt (faithful summary, translated from Slovak):** the human asked what to do next before the stage-2 deadline; the main session recommended starting issue #31 so that the annotators can begin early, and the human answered "ok, start it".
- **What was done:** `scripts/sample_failures.py` draws the failure sample as `docs/error_taxonomy.md` v1.2 §6 specifies (failure = (track, post_id) with no gold in the top 10; strata = 8 mono dev languages + `cross`; minimum, largest-remainder allocation with capping and redistribution; per-stratum seeded sampling) from the analysis half of `configs/splits/dev_error_analysis_split.json`, using the best dev runs at sampling time, `temporal_mono_dev_rrfB_llr_l0.1` and `temporal_cross_dev_rrfB_llr_l0.3`. The analysis half has only 171 failures (ara 3, cross 73, deu 2, eng 42, fra 7, msa 5, por 14, spa 24, tha 1), below the target of 180, so all 171 were taken as the protocol prescribes; the "at least 10 per stratum" minimum cannot be met for ara, deu, fra, msa and tha. 21 cases are truncated (S2-4 definition: `"query: " + both` text over 512 tokens, from the existing token-count cache, read-only). Committed: the script, `tests/test_sample_failures.py` (11 tests, including the §6 worked example), the ids-only `results/error_analysis/sample_ids.json` and `results/error_analysis/README.md`. Local only (gitignored `data/error_analysis/`): the annotator export (`export.jsonl`, `export.md`) and the blank sheets `annotator_A.csv` / `annotator_B.csv` (171 rows each, seeded shuffled order). The held-out half was not inspected; its ids are read only to assert that none enters the outputs.
- **Verification:** full suite 283 passed / 65 skipped before, 294 passed / 65 skipped after. The judge (PASS 5/5) recounted the failures per stratum with its own script (identical), re-ran the sampler (no diff in `sample_ids.json`), checked the allocation code against §6, the absence of held-out ids, the export fields and sheet headers by key names and counts only, `truncated` against the cache (0 mismatches), and that no dataset text is committed and `cache/` was not modified. No dataset text was printed; test split untouched.

## Session 15 — 2026-12-03 (review follow-ups for PRs #24, #37, #36 and #25)

### 39. Token-count cache consistency check in the S2-4 ablation (PR #24 review)
- **Date / human:** 2026-12-03, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code. The main session ran Claude Opus 5.5 (`claude-opus-5-5`) and wrote the brief. A Claude Haiku 5.5 worker subagent (`claude-haiku-5-5`) implemented it, and a judge subagent (Claude) checked it against written acceptance criteria. Record 40 (the PR #37 README from the same session) is on branch `s2-6a-sample`.
- **Prompt (faithful summary, translated from Slovak):** the human asked what had changed since yesterday and what they could work on. The main session summarized the new reviews and proposed starting with PR #24. The human answered "yes, start with #24".
- **What was done:** addressed the remaining review finding (`jakub-spisak`) on PR #24. Before, `scripts/truncation_ablation.py` built the affected set with `zip(ids, ntok)`, so a token-count array shorter than the id array silently dropped posts. Those posts then counted as unaffected. A new helper, `require_consistent_cache`, now raises `ValueError` when `ids.npy` and `ntok.npy` differ in length or the ids contain duplicates. It runs right after loading, before posts are split into affected and unaffected. Nothing else in `main()` changed. Tests: `_fixture` in `tests/test_truncation_scripts.py` takes an optional `ntok`. There are two new end-to-end cases: ids `[101, 102]` with ntok `[510]`, and duplicate ids. Three unit tests cover the helper.
- **Verification:** full suite 410 passed / 133 skipped, 0 failed. The worker ran it, and the judge ran it again together with `tests/test_truncation_scripts.py` (11 passed). Judge PASS 5/5: only the two files changed, the check runs before the affected set is built, and removing the length check would make the new unequal-length test fail. The ablation table was not regenerated, because the check only adds a failure path and the local cache is consistent. No dataset text was read or written. Test split untouched.

### 40. README note on the token-count cache for the S2-6a sampler (PR #37 review)
- **Date / human:** 2026-12-03, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code, main session Claude Opus 5.5 (`claude-opus-5-5`), with no subagent for this record. Record 39 (the PR #24 fix from the same session) is on branch `s2-4-truncation`.
- **Prompt (faithful summary, translated from Slovak):** the human asked what had changed since yesterday and what they could work on. The main session summarized the new reviews. While the PR #24 fix was running, the human asked "meanwhile, do the README in #37".
- **What was done:** addressed the reviewer's (`jakub-spisak`) approval condition on PR #37. The regeneration steps in `results/error_analysis/README.md` now list every local input of `scripts/sample_failures.py`: `data/raw/`, the predictions of both runs, and the S2-4 token-count cache `cache/intfloat--multilingual-e5-large/train_dev_sets/both_posts/ids.npy` + `ntok.npy`. They also name the two `scripts/run_dense.py` configs (`dense_mono_dev_both`, `dense_cross_dev_both`) that fill the cache, and note that those runs write results. Documentation only: the sampler and `sample_ids.json` are unchanged. The sample was not regenerated because PR #22 is not merged yet and its sampling rule has not changed since.
- **Verification:** checked the README text against the sampler code (`NTOK_DIR`, the `ids.npy`/`ntok.npy` loads and the stop on a missing post), the configs and the store path in `scripts/run_dense.py`. The listed cache files exist locally. No code changed, so no tests were run for this record. No dataset text was read or written.
### 41. Prediction-id check and report wording in the S2-12 deployment-style evaluation (PR #36 review)
- **Date / human:** 2026-12-03, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code. The main session ran Claude Opus 5.5 (`claude-opus-5-5`) and wrote the brief. A Claude Haiku 5.5 worker subagent (`claude-haiku-5-5`) implemented the change, and a judge subagent (Claude) checked it against written acceptance criteria. The main session then reworded one report sentence. Records 39 (PR #24) and 40 (PR #37) from the same session are on branches `s2-4-truncation` and `s2-6a-sample`.
- **Prompt (faithful summary, translated from Slovak):** after the PR #24 and #37 follow-ups, the main session proposed PR #36 next and the human answered "yes, continue with 36".
- **What was done:** addressed the review (`jakub-spisak`) on PR #36. Before, `scripts/temporal_deployment.py` built the answerable subset from the prediction ids. A run missing a post that was already a miss left the headline S@10/MRR (and so the `metrics.json` assert) unchanged, but inflated S@10 on answerable posts. The new `require_same_posts` raises `ValueError` (ids and counts only) when the prediction post ids differ from the dev reference. `evaluate_system` calls it before any scoring. Tests: helper tests for the equal, missing and extra cases, plus the reviewer's two-post regression case run end to end through `evaluate_system`, with I/O monkeypatched. In `results/temporal/deployment_eval.md`, the report paragraph now states that the filter operates on the saved top-100 lists without backfilling and keeps candidates and posts with a missing timestamp (9-12% of candidates). No number changed.
- **Verification:** full suite 1088 passed / 873 skipped before, 1092 passed / 873 skipped after. The worker re-ran the script on the 8 dev runs: the check does not fire, the printed numbers match the table, and `deployment_eval.json` is content-identical (it was restored after the run only rewrote its line endings). Judge PASS (4.5/5): it removed the check in a copy outside the repo and confirmed that the regression test then fails. Without the check, answerable S@10 went from 0.5 to 1.0 on the fixture while the headline stayed at 0.5. Its one wording nit (stacked parentheticals) was fixed afterwards. No dataset text was printed. Test split untouched.

### 42. Persist and reuse the fused scores as the temporal baseline (PR #25 review)
- **Date / human:** 2026-12-03, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code. The main session ran Claude Opus 5.5 (`claude-opus-5-5`), chose the design and wrote the brief. A Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`) implemented it, and a judge subagent (Claude) checked it against written acceptance criteria. The main session then fixed one stale docstring. Records 39-41 from the same session are on branches `s2-4-truncation`, `s2-6a-sample` and `s2-12-temporal-rules`.
- **Prompt (faithful summary, translated from Slovak):** after the PR #36 fix, the main session offered to continue with PR #25. The human answered "nao", which the main session read as a typo for "áno" (yes) and said so.
- **What was done:** addressed the remaining review finding (`jakub-spisak`). Before, `load_base` in `scripts/run_temporal.py` recomputed a fusion base's RRF scores from the *current* input predictions. If an input changed after the fusion run, the scores could change while the saved order, and so both order checks, stayed the same. Of the reviewer's two options, this fix persists and reuses the fused scores; it does not fingerprint the inputs. `scripts/run_fusion.py` now also writes `results/<run>/scores.json`, the fused scores of the saved top-n candidates. The file is already matched by `.gitignore` and stays local. `load_base` takes a fusion base's scores only from that file, raises a clear error naming the fusion config to re-run when it is missing, and validates post set, candidate coverage and order consistency before use. `check_baseline_exact` is no longer called; it stays in `src/temporal.py` with its own test. Tests: the reviewer's case as a regression test (A=[10,20,30], B=[10,30,20], B later overwritten with [10,20,30]: saved scores and rescored output unchanged; recomputing would change the output). Further tests cover a missing or inconsistent `scores.json` and `run_fusion` writing aligned scores. The test asserting the old recompute behaviour (`test_load_base_rejects_changed_inputs`) was replaced.
- **Verification:** full suite 1080 passed / 873 skipped before, 1083 passed / 873 skipped after. The worker re-ran the two dev fusion bases (`rrf_mono_dev_B_k10_wb0.3`, `rrf_cross_dev_B_k30_wb0.5`) to create `scores.json`: `predictions.json` byte-identical, `metrics.json` differing only in timing (restored). The headline temporal runs were unchanged: mono S@10 0.9169 / MRR 0.7205, cross 0.7283 / 0.4637. Judge PASS 4/5. In a copy with the old recompute behaviour, the regression test fails. `scores.json` matched predictions for 1891 mono and 552 cross posts. The cross temporal run reproduced. The judge's only note, a stale docstring, was fixed. Known limit: a self-consistent but wrong `scores.json` would not be detected (no input fingerprints). Anyone with older fusion runs must re-run the fusion config once. No dataset text printed. Test split untouched.

## Session 15 — 2026-12-03 (issue #28, S2-13 figures for the stage-2 report)

### 43. Figure script for the stage-2 report
- **Date / human:** 2026-12-03, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code. The main session ran Claude Opus 5.5 (`claude-opus-5-5`), asked the human the two open questions and wrote the brief. A Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`) implemented it, following the `dataviz` skill. A judge subagent (Claude) checked it against written acceptance criteria. Records 39-42 from the same session (review follow-ups) are on the branches of PRs #24, #37, #36 and #25.
- **Prompt (faithful summary, translated from Slovak):** after the review follow-ups, the human said "ok, let's do 28". Asked by the main session, the human approved installing and pinning matplotlib and chose to branch from `main` with a config-driven script, because the inputs sit on unmerged branches.
- **What was done:** installed `matplotlib==3.11.2` into `.venv` and pinned it in `requirements.txt`. Added `scripts/make_figures.py` and `configs/figures/figures.yaml`. The config sits in a subfolder because `tests/test_configs.py` treats every `configs/*.yaml` as a run config. The script reads only committed aggregate JSONs (`results/<run>/metrics.json`, `results/temporal/delta_hist.json`) and never predictions, data or caches. It refuses non-dev runs, lists all missing inputs before building, and writes deterministic PDF and PNG files. There are four figures:
  - dt histogram for gold, random and hard-negative pairs per track;
  - dev S@10 ablation per track: BM25 → mE5 → RRF → + temporal, with the truncation variant drawn as a separated, hatched side branch. Its runs are not inputs of RRF or temporal;
  - mono per-language S@10, zero-shot mE5 vs the current best, with the macro average;
  - S@K at K = 10/20/50/100 for RRF and + temporal. `metrics.json` holds no finer K.

  "Final" (#26) does not exist yet, so the current best temporal runs stand in, labelled "(current best)" with `TODO(#26)` in the config. Tests in `tests/test_make_figures.py` use synthetic fixtures. They cover the build, `--only`, byte-identical PDFs, missing inputs, non-dev refusal, the language-set mismatch and dev-only config runs, plus a real-JSON test that skips until the stage-2 branches are merged.
- **Verification:** full suite 277 passed / 65 skipped before, 284 passed / 66 skipped after. The extra skip is the real-JSON test. Judge PASS 4.5/5: it checked all ten S@10 values against the `metrics.json` on `origin/s2-5-temporal` / `origin/s2-4-truncation` / `main`, the RRF inputs (which justify the side branch), the best-BM25 choice in `results/results.md`, and a rebuild from `git show`-extracted inputs in a temp dir. The rebuild was byte-identical across two runs. The judge's three cosmetic findings were fixed afterwards: the dt-axis cropped tails holding up to 2.8% of a group's mass, the side branch was not separated, and the macro-average bar was unlabelled. The main session viewed the re-rendered previews. Previews were built in the scratchpad only; nothing was written to `report/stage2/figures/`. No dataset text appears in any figure. Test split untouched.

## 2026-12-03 — Resolve the PR #23 integration conflict

### 45. Merge main into the RRF branch and reconcile the AI-usage log

- **Date / human:** 2026-12-03, requested by the user of this Codex session.
- **Tool / model:** OpenAI Codex desktop, GPT-6.
- **Prompt (faithful summary, Slovak original):** After checking the PR #23 conflict, the user asked to incorporate the fix and make a commit.
- **What was done:** Merged the current main (04d41ef) into the local RRF branch (7105e46), resolved the sole conflict in the AI-usage log, kept entries 27, 28, 32 and 33 intact, and used a common Session 12 heading for the two review entries. No push.
- **Verification:** Checked both parent trees, record order and uniqueness, the unchanged record bodies, Git whitespace checks, and Python syntax. Local pytest and full report regeneration require the project environment and data.

## 2026-12-04 - Integrate PR #24 with RRF

### 46. Reconcile truncation and fusion after PR #23

- **Date / human:** 2026-12-04, requested by Jakub Spisak after merging PR #23.
- **Tool / model:** OpenAI Codex desktop, GPT-6.
- **Prompt (faithful summary):** Continue with the next integration step after PR #23.
- **What was done:** Integrated the content of GitHub main (verified identical to 3490611) into the local truncation branch, preserving both sets of config checks, result rows and AI-log entries.
- **Verification:** Python 3.13 with the public sample: 646 passed, 472 skipped. Checked result rows and AI-log records for loss and duplication. Full report-table regeneration requires the official benchmark files, which were absent. No official benchmark runs.

## 2026-12-04 - Resolve the PR #25 integration conflicts

### 47. Integrate main into the temporal branch

- **Date / human:** 2026-12-04, Jakub Spišák.
- **Tool / model:** OpenAI Codex desktop, GPT-6.
- **Prompt (faithful summary, Slovak original):** Resolve the conflicts on PR #25, create a local commit under my Git identity, and provide a Windows CMD command for me to push the branch.
- **What was done:** Merged main (0147518) into the local temporal branch (14305c3), preserving both sets of config checks, result rows and AI-log entries.
- **Verification:** Python 3.13 with the public sample gave 1062 passed and 1095 skipped. Compared result rows and AI-log entries with both parents for loss, duplication and changes to existing content.

## Session 16 — 2026-12-04 (issue #26, S2-11 final configuration)

### 48. Fusion with the improved dense runs, temporal re-scoring and the frozen final configuration (issue #26)
- **Date / human:** 2026-12-04, Viktor Hančovský. **Tool / model:** Claude (claude.ai, agent workspace), Claude Opus 5.5 (`claude-opus-5-5`). Numbering note: 48 follows the highest record on `main` (47) on 2026-12-04; renumber if another branch took it.
- **Prompt (faithful summary, translated from Slovak):** after S2-3, the human asked which issue to take next; the agent suggested S2-11 as the critical path, the team assigned it to the human, and the human asked the agent to prepare it step by step.
- **What was done:** branch `s2-11-final-config` from `main` (0f78a9a). Stage 1: sweeps `configs/sweeps/s2_11_rrf_{mono,cross}_dev.yaml` (36 dev configs) keep the S2-1 set-B BM25 members and replace the dense member with the S2-4 runs (mono `dense_mono_dev_both_chunkmax` (C), `dense_mono_dev_origeng_both_mean` (D), both (E); cross `dense_cross_dev_origeng_mean` (C)) on a grid k in {10, 30, 60} x BM25 weight in {0.3, 0.5, 1.0}. Stage 2: `configs/sweeps/s2_11_temporal_dev.yaml` (16 dev configs), LLR re-scoring (S2-5, train-fitted prior) with the S2-5 lambda grid on the best stage-1 fusion per track. `docs/final_config.md` records the final configs, dev numbers, limitations and the list of test runs decided in advance. The agent wrote the sweeps and the document; the human ran every job locally.
- **Verification:** before stage 1 the human re-ran the S2-1 best fusions from the prediction files received from Mekr0t and got exactly the logged numbers (mono 0.8833 / 0.6687, cross 0.6504 / 0.4050, also S@20/50/100), so the inputs match. `tests/test_configs.py` passes with the new configs (agent workspace). Dev results: best new fusion mono `rrf_mono_dev_D_k10_wb0.3` 0.8875 / 0.6620, cross `rrf_cross_dev_C_k60_wb0.3` 0.6884 / 0.4424; final mono `temporal_mono_dev_rrfD_llr_l0.1` 0.9177 / 0.7190 (S2-5 best 0.9169 / 0.7205), cross `temporal_cross_dev_rrfC_llr_l0.1` 0.7373 / 0.5115 (S2-5 best 0.7283 / 0.4637). Test split untouched. Prediction files and dataset text were not committed or shared outside the team.
- **Follow-ups (2026-12-05):** rebased onto `main` after PR #35 (S2-3) was merged; the only conflict was `results/results.md` (S2-3 and S2-11 rows both kept). Jakub's commit on the branch (S2-12 deployment-style filter stays dev-only) is kept unchanged. Mekr0t's non-blocking PR #35 notes were added to the S2-3 limitation in `docs/final_config.md` (reranker evaluated only on the S2-1 candidates and only with `text_variant: eng`; latency measured on an RTX 3080 12 GB, not on the demo laptop), and the mono post count in record 36 was corrected.

## Session 16 — 2026-12-04 (PR #36 integration with main)

### 49. Merge main into the S2-12 branch and reconcile the AI-usage log (PR #36)
- **Date / human:** 2026-12-04, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code, main session Claude Opus 5.5 (`claude-opus-5-5`), no subagent. Same session as record 48 (PR #37, on its own branch).
- **Prompt (faithful summary, translated from Slovak):** after a status overview the human agreed to the proposed next steps: review PR #39 and finish PR #36 (merge `main`, resolve the conflict, ask for re-review).
- **What was done:** merged `main` (0f78a9a, with PRs #22–#25) into `s2-12-temporal-rules` and retargeted PR #36 from `s2-5-temporal` to `main`. The only conflict was this log: Session 14 (record 37) was placed before Session 15 in date order, and record 41 was moved into the Session 15 section of `main` (between records 39 and 42); the branch's own Session 15 header was dropped because the header on `main` already covers PR #36. Besides this log, the branch differs from `main` only in the S2-12 files (`results/temporal/`, `scripts/temporal_deployment.py`, its tests).
- **Verification:** compared the non-empty lines of the merged log with both parents: none from `main` lost, the only branch line not kept is the duplicate Session 15 header, no new lines besides this record. The headline S@10 / MRR@10 in `metrics.json` of all eight runs the deployment-style evaluation reads are unchanged between the branch and `main`, so the committed `deployment_eval.{json,md}` still holds. `tests/test_temporal.py`, `tests/test_temporal_deployment.py` and `tests/test_configs.py` on the merged tree: 960 passed / 1092 skipped. No dataset text was read, printed or committed; the test split was not touched.

## 2026-12-05 — S2-10, final test and stage-2 report

### 53. Plan and complete the final evaluation and report (issue #16)

- **Human:** Jakub Spišák. **Tool / model:** Codex Desktop, GPT-6 family.
- **Prompt (faithful summary):** inspect FCCR issue #16 (S2-10) and the repository rules, propose an implementation plan first, then begin upon “začnime”. Use a separate branch, attribute the commits to Jakub, and keep the work local with no automatic push or changes to main.
- **What was used:** Codex inspected the approved freeze and previous local preparation, validated the eight test YAMLs against their frozen dev counterparts, reused the two existing BM25 inputs and the local mE5 caches, ran the eight scheduled configurations, prepared aggregate diagnostics and LaTeX tables, and drafted the Slovak report, README updates and this appendix.
- **Verification:** each new prediction file agreed with `scripts/score_official.py`. The saved RRF and LLR rankings matched on every test post. A separate aggregate check of the raw test post instances confirmed that none of the 8,276 test posts have a numeric timestamp. The report tables were generated from stored results or organizer baselines, with historical leaderboard references checked against Peng et al., Tables 8–9. The offline CPU test run follows the CI setup. The optional GPU cross-encoder test could not load its unrelated model from local cache. Dataset text, cache, model weights, and prediction files stayed local.
- **Follow-up (2026-12-05, same human and tool):** Jakub asked Codex to download `BAAI/bge-reranker-v2-m3` and run the specific GPU test. The model was saved in the gitignored local cache and its SHA-256 matched the published model file. With Hugging Face in offline mode, `tests/test_rerank.py::test_real_cross_encoder_prefers_matching_pair` passed on the RTX 4060 Laptop GPU (`1 passed in 23.85s`).

## 2026-12-05 — S2-13, address the PR #38 review

### 54. Update the figure config to the frozen final runs and merge main (PR #38 review)
- **Date / human:** 2026-12-05, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code. The main session ran Claude Opus 5.5 (`claude-opus-5-5`) and wrote the brief. A Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`) implemented it, and a judge subagent (Claude) checked it against written acceptance criteria: PASS, score 5/5. Record 43 (the figure script) is on this branch; numbering 54 follows the brief and leaves gaps for records on other branches.
- **Prompt (faithful summary, translated from Slovak; marked as translation):** "yes, go ahead with #38", after the main session had summarised the three changes the reviewer (Viktor) requested on PR #38.
- **What was done:** (1) `configs/figures/figures.yaml`: replaced the "current best" stand-ins (`TODO(#26)`) with the frozen final runs from `docs/final_config.md` (mono `temporal_mono_dev_rrfD_llr_l0.1`, cross `temporal_cross_dev_rrfC_llr_l0.1`) in `ablation`, `per_language` and `recall`. The ablation chains now include the S2-4 dense runs, because the final fusion uses them: mono BM25 → mE5 → (chunk-max, still a hatched side branch) → mE5 orig+eng+both score mean → RRF D (k=10) → temporal; cross BM25 → mE5 → mE5 orig+eng score mean (no longer a branch) → RRF C (k=60) → temporal. `recall` uses the final RRF runs (`rrf_mono_dev_D_k10_wb0.3`, `rrf_cross_dev_C_k60_wb0.3`) and the final temporal runs. The outdated header NOTE and the comment above `ablation:` were rewritten and step labels made accurate. (2) The branch was based on the stage-1 main and conflicted in `docs/llm_usage.md`. Following the repo rules (no rebase, no force-push of pushed history), `origin/main` was merged. Both sides' records were kept unchanged, with record 43 placed between records 42 and 45. No test needed changing.
- **Verification:** `pytest tests/test_make_figures.py tests/test_configs.py` passed (1361 passed, 1885 skipped; the 8 figure tests all ran, including `test_real_config_builds_on_committed_jsons`). The full `pytest` suite did not finish on this laptop: it stalled at about 98 % (once inside `tests/test_dense.py::test_embeddings_normalised_deterministic_and_retrieve_gold_on_sample`, which loads the real model) with no failures reported before that point, and was stopped; the full suite is therefore not verified for this change. `scripts/make_figures.py` built all four figures (PDF and PNG) from the real config, and the plotted S@10 values for every chain step were compared with `headline_s_at_10` in `results/<run>/metrics.json` (mono 0.7930 / 0.8617 / (0.8629 branch) / 0.8625 / 0.8875 / 0.9177; cross 0.5199 / 0.5906 / 0.6467 / 0.6884 / 0.7373). Generated figures were not committed. Test split untouched; no dataset text used.

## Session 16 — 2026-12-04 (PR #37 integration with main)

### 55. Merge main into the S2-6a branch and reconcile the AI-usage log (PR #37)
- **Renumbered (2026-12-05):** originally numbered 48 on this branch; renumbered to 55 because main already has a record 48.
- **Date / human:** 2026-12-04, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code, main session Claude Opus 5.5 (`claude-opus-5-5`), no subagent.
- **Prompt (faithful summary, translated from Slovak):** the human asked for a status update since the previous day, then asked the agent to review PR #35, post the review, and "merge 37 and resolve the conflict".
- **What was done:** merged `main` (0f78a9a, with PRs #22–#25) into `s2-6a-sample`. The only conflict was this log: records 33–35 from `main` were kept, Session 14 (record 38) was placed before Session 15 in date order, and record 40 was moved into the Session 15 section of `main` (between records 39 and 42); the branch's own Session 15 header was dropped because the header on `main` already covers PR #37. No other file conflicted; the sampler, its tests and `results/error_analysis/` are unchanged by the merge. The S2-6 taxonomy branch tip is contained in both `main` and this branch, so the merged protocol is the one the sample was drawn with and `sample_ids.json` was not regenerated. The PR itself is merged by a human (agents don't merge).
- **Verification:** compared the non-empty lines of the merged log with both parents: none from `main` lost, the only line from the branch not kept is the duplicate Session 15 header, no new lines besides this record. `tests/test_sample_failures.py` + `tests/test_configs.py` on the merged tree: 924 passed / 1092 skipped. No dataset text was read, printed or committed; the test split was not touched.

## 2026-12-05 — resolve the PR #40 merge conflict

### 56. Merge origin/main into the S2-6a branch and log the resolution (PR #40)
- **Date / human:** 2026-12-05, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`) wrote the brief; implementation by a Claude Haiku 5.5 worker subagent (`claude-haiku-5-5`); a judge subagent then checked it against written acceptance criteria: PASS, score 4/5 (only wording points in this record, corrected here).
- **Prompt (faithful summary, translated from Slovak):** "yes please", after the main session offered to resolve the merge conflicts of PRs #36 and #40.
- **What was done:** merged `origin/main` into `s2-6a-sample` with a merge commit, not a rebase, because the repository forbids rewriting pushed history. The only conflict was `docs/llm_usage.md`. Every record from both sides was kept with its text unchanged, ordered by record number. Record 48 collided: this branch's merge note (PR #37) was renumbered from 48 to 55 because main already has a record 48 (S2-11); a renumbering note was added under its heading, and main's record 48 is untouched.
- **Verification:** `git diff origin/main HEAD -- docs/llm_usage.md` removes or changes no line from main (0 lines starting with `-`); no `### N.` number appears twice; no conflict markers remain. Test run on the test files this branch changes relative to main plus the config check: `timeout 900 .venv/Scripts/python.exe -m pytest tests/test_sample_failures.py tests/test_configs.py -q` gave 1364 passed / 1885 skipped (the full suite was not run). No data, cache or prediction files were added.
## 2026-12-05 — resolve the PR #36 merge conflict

### 57. Merge main into the S2-12 branch and reconcile the AI-usage log (PR #36, second merge)
- **Date / human:** 2026-12-05, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`) wrote the brief; the merge and this record were done by a Claude Haiku 5.5 worker subagent (`claude-haiku-5-5`). A judge subagent then checked it against written acceptance criteria: PASS, score 5/5.
- **Prompt (faithful summary, translated from Slovak; the human's reply was "yes please"):** after the main session offered to resolve the merge conflicts of PRs #36 and #40, the human agreed; PRs #36 and #40 were handled in parallel by two worker subagents, each in its own worktree.
- **What was done:** merged `origin/main` (7e8b13c, PR #39 included) into `s2-12-temporal-rules` (commit 16f6b67) instead of rebasing, because the repository forbids rewriting pushed history. The only conflict was `docs/llm_usage.md`, in two blocks: records 36 (main) and 37 (this branch) for the session numbering, and records 48 (main) and 49 (this branch). Both sides were kept with their text unchanged and ordered by record number (36 before 37, 48 before 49). Nothing was renumbered. This record (57) was appended in a second commit, and the branch was pushed with a plain `git push`.
- **Verification:** `git diff origin/main HEAD -- docs/llm_usage.md | grep -c '^-[^-]'` prints 0 (no line from main was removed). `grep -oE '^### [0-9]+' docs/llm_usage.md | sort | uniq -d` prints nothing (no duplicate record numbers), and no conflict markers remain. `python -m pytest -q tests/test_temporal_deployment.py tests/test_configs.py` (the only test files this branch changes relative to main, plus `tests/test_configs.py`): 1365 passed / 1885 skipped, exit 0. The full suite was not run. No data, cache or prediction files were added; `git status` is clean.

## 2026-12-05 — re-resolve the PR #40 conflict after PR #36

### 58. Merge main (PR #36) into the S2-6a branch again and reconcile the AI-usage log (PR #40)
- **Date / human:** 2026-12-05, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`) wrote the brief; implementation by a Claude Haiku 5.5 worker subagent (`claude-haiku-5-5`). A judge subagent then checked it against written acceptance criteria: PASS, score 5/5.
- **Prompt (translation from Slovak, marked as translation):** "#36 is merged but #40 now has a conflict, can you resolve it?"
- **What was done:** after PR #36 was merged into `main` (origin/main 90cacf1), `origin/main` was merged into `s2-6a-sample` with a merge commit (ce3fe35), not a rebase, because the repository forbids rewriting pushed history. The only conflict was `docs/llm_usage.md`, in three blocks. Block 1: record 37 (from main, Session 14) placed before record 38 (this branch). Block 2: record 40 (this branch) before record 41 (from main). Block 3: main's Session 16 section with record 49, then this branch's Session 16 section with record 55, then the 2026-12-05 PR #40 section with record 56, then main's 2026-12-05 PR #36 section with record 57. Every record was kept with its text unchanged; no renumbering. The second commit of this log, with this record, follows the merge commit.
- **Verification:** `git diff origin/main HEAD -- docs/llm_usage.md | grep -c '^-[^-]'` prints 0; `grep -oE '^### [0-9]+' docs/llm_usage.md | sort | uniq -d` prints nothing; `grep -cE '^(<<<<<<<|=======|>>>>>>>)' docs/llm_usage.md` prints 0; `git merge-tree --write-tree origin/main HEAD` exits 0 with no conflict; `git diff --stat origin/main HEAD` lists only `scripts/sample_failures.py`, `tests/test_sample_failures.py`, `results/error_analysis/README.md`, `results/error_analysis/sample_ids.json` and `docs/llm_usage.md`; `pytest -q tests/test_sample_failures.py tests/test_configs.py` gives 1364 passed, 1885 skipped, 0 failed. The full suite was not run.

## 2026-12-05 — resolve the PR #38 merge conflict after PRs #36 and #40

### 59. Merge origin/main into the S2-13 branch and log the resolution (PR #38)
- **Date / human:** 2026-12-05, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code. The main session ran Claude Opus 5.5 (`claude-opus-5-5`) and wrote the brief. The merge, the log edit and this record were carried out by a Claude Haiku 5.5 worker subagent (`claude-haiku-5-5`) spawned by the main session. A judge subagent then checked it against written acceptance criteria: PASS, score 4/5 (only wording points in this record, corrected here).
- **Prompt (translated from Slovak):** "resolve the conflict in 38".
- **What was done:** merged `origin/main` (ef3c0dd, PRs #36 and #40 included) into `s2-13-figures` with a merge commit (e994ddd), not a rebase, because the repository forbids rewriting pushed history. The only conflict was `docs/llm_usage.md`, in one block. The branch's record 54 section (Session "2026-12-05 — S2-13, address the PR #38 review") was moved to sit directly before the record 55 section. Every record from both sides was kept with its text unchanged; no renumbering. The other files from the merge were not conflicting. The branch's diff against `origin/main` is limited to the figure config, the figure script, its tests, `requirements.txt` and this log.
- **Verification:** `git merge-tree --write-tree origin/main HEAD` exits 0 (no conflict). `git diff origin/main HEAD -- docs/llm_usage.md | grep -c '^-[^-]'` prints 0 (no line from main removed). `grep -oE '^### [0-9]+' docs/llm_usage.md | sort | uniq -d` prints nothing, and `grep -cE '^(<<<<<<<|=======|>>>>>>>)' docs/llm_usage.md` prints 0. `git diff --stat origin/main HEAD` lists only `configs/figures/figures.yaml`, `docs/llm_usage.md`, `requirements.txt`, `scripts/make_figures.py` and `tests/test_make_figures.py`. `timeout 900 .venv/Scripts/python.exe -m pytest -q -rs tests/test_make_figures.py tests/test_configs.py` gave 1361 passed / 1885 skipped, exit 0; `test_real_config_builds_on_committed_jsons` ran and passed (checked separately, not skipped). The full suite was not run. No figure files were generated; `git status` is clean. No dataset text or predictions were read or committed; the test split was not touched.

## 2026-12-05 — S2-14, English Stage 2 AI-use appendix

### 60. Complete the English Stage 2 AI-use appendix

- **Human:** Jakub Spišák. **Tool / model:** Codex Desktop, GPT-6 family.
- **Prompt (faithful summary, Slovak original):** check for assigned work in FCCR, then finish the English appendix now and leave the LLR changes for later.
- **What was used:** Codex reconciled the Stage 2 entries available on GitHub main and the report branch, wrote the English appendix with one entry per documented use and marked translations of Slovak prompts, and rebuilt the report PDF.
- **Verification:** checked the appendix against the source entries by number and reviewed the rebuilt appendix pages.

## 2026-12-05 — S2-10, fix timestamp parsing and repeat the frozen LLR runs

### 61. Correct test timestamp parsing and update the Stage 2 results

- **Human:** Jakub Spišák. **Tool / model:** Codex Desktop, GPT-6 family.
- **Prompt (faithful summary, Slovak original):** rerun the tests needed for LLR, update the results and commit after verification.
- **What was used:** Codex added offset-aware ISO timestamp parsing while preserving the original date window, added tests and aggregate timestamp diagnostics, and repeated only the two pre-registered LLR test runs over the saved RRF inputs and train-fitted prior. It regenerated the tables and revised the README and report.
- **Dated correction to record 53:** the initial run ignored test-post timestamps because they were strings. The corrected parser found usable timestamps within the existing date window for 2,698 mono and 2,672 cross test posts. The corrected frozen results are mono S@10 0.9325 / MRR@10 0.7924 and cross S@10 0.7608 / MRR@10 0.4660.
- **Verification:** all train/dev post and fact-check timestamps extracted identically before and after the change. The official scorer agreed on S@10 for both reruns, including all mono languages. The aggregate diagnostics verified identical RRF and LLR candidate sets. The CPU test suite recorded 1,590 passed and 1,942 skipped. The rebuilt report was checked for layout and updated results.

## 2026-12-05 — PR #41, re-review follow-up

### 62. Resolve the report branch merge conflict and incorporate review feedback

- **Human:** Jakub Spišák. **Tool / model:** Codex Desktop, GPT-6 family.
- **Prompt (faithful summary, Slovak original):** check the follow-up review, apply the requested changes, and prepare a command to update the PR branch.
- **What was used:** Codex merged the current main branch into the Stage 2 report branch, preserved both AI-usage histories and explained the numbering gaps in the appendix. It documented the frozen timestamp bounds and test coverage, and included the dev ablation figure generated by the committed figure script.
- **Verification:** compared the log against both merge parents, and checked that appendix record numbers match the unique, numerically ordered Stage 2 entries in the log. Checked the date bounds against the implementation and the coverage against the saved diagnostics. The figure reads committed dev aggregates. The regenerated PDF was checked visually, and the full CPU test suite finished with 1,621 passed and 1,942 skipped. No new test benchmark runs were needed.

## 2026-12-05 — S2-6b agreement script

### 63. Write the annotation validation and PRIMARY-label agreement script (issue #32, S2-6b)
- **Renumbered (2026-12-05):** originally numbered 60 on the S2-6b branch; renumbered to 63 because main already has records 60–62.
- **Date / human:** 2026-12-05, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`) wrote the brief; implementation by a Claude Haiku 5.5 subagent (`claude-haiku-5-5`), which ran as the delegated session that wrote `scripts/error_agreement.py` and `tests/test_error_agreement.py` directly (no further worker was spawned). A judge subagent then checked it against written acceptance criteria (synthetic data only, never the export): PASS, score 5/5.
- **Prompt (translated from Slovak, marked as translation):** "ok, let's do the annotation". The human annotates the sample themselves; the agent only writes the agreement script.
- **No AI involvement in the labels:** the agent did not see, suggest or check any annotation label or any case text. The agreement script takes the two annotators' files as input; the labels in those files are entirely the human annotators' work. The only dataset-derived input the agent used is the committed id list `results/error_analysis/sample_ids.json`. Tests use synthetic CSVs in temporary directories. The agent did not open anything under `data/`.
- **What was done:** `scripts/error_agreement.py` validates both annotation files (exact sample ids, each once; PRIMARY is a taxonomy label, case-insensitive; SECONDARY valid and not repeating the primary; note at most 200 characters, a constant) and lists every problem before exiting non-zero. `--validate-only --a FILE` checks one file. Otherwise it computes observed agreement and Cohen's kappa on PRIMARY labels (implemented with plain Python, no new package), one-vs-rest kappa per category (undefined shown as n/a), per-category frequencies, the 9x9 confusion matrix, per-track (mono, cross) agreement, and disagreements grouped by label pair. It writes `agreement.md` with ids and labels only; notes are never written to the report. `tests/test_error_agreement.py` has 14 tests, including a hand-computed 2x2 kappa (0.6), a hand-computed 3-label kappa (91/131) and a one-vs-rest kappa (11/15).
- **Verification:** `.venv\Scripts\python.exe -m pytest -q tests/test_error_agreement.py` gave 14 passed; `tests/test_configs.py` gave 1353 passed / 1885 skipped, unchanged. Smoke run on the committed 171-id sample with synthetic labels written outside the repository: `--validate-only` exit 0; the comparison gave n=171, observed 0.749, kappa 0.717, exit 0. The full suite was not run. No data, cache or prediction files were added.

## 2026-12-05 — S2-6b agreement on the human annotations

### 64. Validate the two annotation files, compute the agreement and prepare adjudication (issue #32, S2-6b)
- **Renumbered (2026-12-05):** originally numbered 61 on the S2-6b branch; renumbered to 64 because main already has records 60–62.
- **Date / human:** 2026-12-05, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code, Claude Opus 5.5 (`claude-opus-5-5`), main session only (no subagent).
- **Prompt (faithful summary, translated from Slovak):** "annotations done, what now?". Asked by the agent, the human stated that annotator A is Roman Šafranko and annotator B is Viktor Hančovský, that they annotated independently, and that no AI tool was used for the annotation. The human then decided to allow the annotation files in git and added the `.gitignore` exceptions; the agent moved them to this branch.
- **No AI involvement in the labels:** every PRIMARY/SECONDARY label and note was written by the two human annotators. The agent did not read the case export, did not suggest, change or check any label, and only ran scripts over the finished files.
- **What was done:** validated both files with `scripts/error_agreement.py --validate-only` (171 cases each, valid). Ran a local copy check of every note against the case's export text (longest common word sequence; only case ids and overlap lengths printed, no text): the longest overlap was 2 words (A) and 3 words (B), so no note quotes dataset text. Copied the files to `results/error_analysis/annotations_roman.csv` and `annotations_viktor.csv` unchanged, ran `scripts/error_agreement.py` (`agreement.md`) and wrote `adjudicated.csv` with the 148 agreed cases copied mechanically (`rationale: agreed`) and the 23 disagreements left empty for the adjudication meeting. Added two narrow `.gitignore` exceptions for `results/error_analysis/annotations_*.csv` and `adjudicated.csv` at the human's explicit request (repo `*.csv` rule). Rebased this unpushed branch onto `main` after PR #38 and kept both sides of the AI-log conflict.
- **Result:** PRIMARY-label agreement 148/171 (86.5 %), Cohen's kappa 0.821 (mono 0.849, cross 0.782). Lowest per-category kappa: NUMDATE 0.278 and TRANS 0.417; most disagreements are TOPIC vs NUMDATE (5) and TOPIC vs TRANS (4).
- **Verification:** `pytest -q tests/test_error_agreement.py tests/test_configs.py`: 1367 passed, 1885 skipped; `git diff origin/main HEAD -- docs/llm_usage.md` removes no line from `main`. No dataset text was printed, committed or shared.

## 2026-12-05 — S2-6b adjudication and branch update after PR #41

### 65. Status review, PR #41 re-review, hosting advice, and S2-6b adjudication commit and merge (issue #32, S2-6b)
- **Date / human:** 2026-12-05, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code, main session Claude Opus 5.5 (`claude-opus-5-5`). A Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`) was briefed for the merge but stopped at the first step because the branch was checked out in another worktree with uncommitted work; the main session then did the steps below itself. A Claude judge subagent checked the result.
- **Prompt (faithful summary, translated from Slovak):** the human asked for the project status and what remains before the Stage 2 deadline; asked the agent to re-review PR #41 (the agent posted a comment review from the human's account, after checking test-post timestamp formats with aggregate counts only); asked where a temporary public demo could be hosted (advice only: Hugging Face Spaces recommended, GitHub Pages and Vercel unsuitable, a demo online only at the defence does not meet the deployment bonus criteria; nothing was created on any external service); then chose to finish S2-6b before the `stage2` tag and asked the agent to continue with the adjudication files.
- **Adjudication (human work):** the final labels in `results/error_analysis/adjudicated.csv` were agreed by the two annotators, Roman Šafranko and Viktor Hančovský, on an online call. According to the human, an AI tool (ChatGPT, Astra 6.2 model, high effort setting) was used only to correct typos, diacritics and formatting of the written text; it did not choose labels.
- **What was done:** found the uncommitted adjudication work in the S2-6b worktree and backed it up locally. Discarded an uncommitted rewrite of `docs/llm_usage.md` that had condensed records 49 and 55–59 into a table, because earlier entries stay unedited. In the hand-written section of `results/error_analysis/agreement.md`, corrected "two AI annotators" to "two human annotators (Roman and Viktor)" after the human confirmed the annotators were human, and added the adjudicated label frequencies. Committed `adjudicated.csv` and `agreement.md`, merged `origin/main` (with PR #41) into `s2-6b-annotation` with a merge commit, kept main's log unchanged, and renumbered the S2-6b records 60→63 and 61→64.
- **Checks on `adjudicated.csv` (counts only, no case text printed):** 171 rows, exactly the sample ids, each once; all labels in the taxonomy; rationales non-empty and at most 153 characters; all 148 agreed cases kept their label; of 23 disagreements, 10 were resolved to Roman's label and 13 to Viktor's; the longest word run shared between any rationale and its case export text is 3 words (local check, export never printed).
- **Verification:** `git diff origin/main HEAD -- docs/llm_usage.md` removes or changes no line from main (0 lines starting with `-`); no `### N.` number appears twice; no conflict markers remain. `pytest -q --deselect tests/test_rerank.py::test_real_cross_encoder_prefers_matching_pair`: 1626 passed, 1941 skipped. The deselected test loads the real GPU reranker; on this laptop it hung for over 30 minutes without CPU activity, and S2-6b does not touch the reranker. The judge result is recorded in a follow-up line.
- **Judge (2026-12-05):** a Claude judge subagent checked the pushed branch (e6f6895) against seven criteria (log lines from main unchanged, record numbering and renumbering notes, record 65 content, adjudicated.csv ids/labels/rationale length and agreed-case consistency, agreement.md wording and frequency table, changed-file list, tests and clean worktree): PASS, score 5/5, no defects.
- **CI follow-up (2026-12-05):** the `data-guard` CI check failed on PR #42 because it rejects every tracked `.csv`, including the annotation sheets that issue #32 asks to commit. The agent proposed a narrow allowlist (`^results/error_analysis/(annotations_[a-z]+|adjudicated)\.csv$`); the auto-mode permission check blocked the agent from editing the CI workflow, so the human made and pushed that change (commit 4a89f5d, no AI edit). All three checks (data-guard, report, tests) then passed.

## 2026-12-05 — S2-6b report section

### 66. Write the systematic error-analysis section of the Stage 2 report (issue #12, sub-issues #31/#32)
- **Date / human:** 2026-12-05, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`) wrote the brief; a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`) wrote the section, the appendix entries and this record; a Claude judge subagent checks the result.
- **Prompt (translated from Slovak, marked as translation):** "yes, start writing the section for the report", in reply to the agent's proposal to add the error-analysis section to the report.
- **What was done:** added `report/stage2/error_analysis.tex` and included it as a new section after "Analýza chýb a limity". It is marked as the bonus part, separate from the standard evaluation. It states the taxonomy (nine categories, PRIMARY precedence, frozen 2026-11-27 before any failure was inspected), the sampling (analysis half of dev, the sampled runs `temporal_mono_dev_rrfB_llr_l0.1` and `temporal_cross_dev_rrfB_llr_l0.3`, which are earlier than the frozen final configuration; 171 cases, mono 98 and cross 73, all failures taken because the total is below the target of 180), the protocol, the agreement tables (kappa 0.821 overall, 0.849 mono, 0.782 cross, per-category kappa), the adjudicated frequency table, an interpretation, limitations, and the status that the fix validation on the held-out half (S2-6c, issue #33) is not done. One sentence in the existing error-analysis section now points to it. Added appendix entries for records 63-66 and rebuilt `report/stage2/main.pdf`.
- **What was used:** all numbers were taken from `results/error_analysis/agreement.md`, `sample_ids.json`, `adjudicated.csv` (label counts only) and `docs/error_taxonomy.md`. No labels, rationales or dataset text were read, quoted or printed, and nothing under `data/` was opened. The annotation labels are the two human annotators' work.
- **Verification:** compared every table number with the source files; Tectonic build of `report/stage2/main.tex` with no undefined references and no overfull boxes (one overfull box in the precedence line was fixed); PDF grew from 10 to 12 pages; `pytest -q --deselect tests/test_rerank.py::test_real_cross_encoder_prefers_matching_pair` gave 1785 passed, 1939 skipped, 1 deselected. `git status` shows no data files.
- **Judge result:** recorded in a follow-up line.
- **Judge (2026-12-05):** a Claude judge subagent checked the pushed branch (e058e87) against eight criteria (changed files, placement in main.tex, every number against agreement.md / adjudicated.csv / sample_ids.json / the dev split, required statements, no shared word run of 4+ words with any annotation note or rationale, appendix entries 63–66, clean Tectonic build, tests): PASS, score 5/5. Following its style note, the main session changed one phrase ("jemnejšie poradenie" → "presnejšie zoradenie kandidátov") and rebuilt the PDF.

## 2026-12-05 — S2-6c fix for the TOPIC category

### 67. Cross-encoder reranking as the fix for TOPIC errors, tuned on the analysis half and evaluated once on the held-out half (issue #33, S2-6c)
- **Date / human:** 2026-12-05, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`) wrote the brief; a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`) did the implementation and the runs; a Claude judge subagent checks the result.
- **Prompt (faithful summary, translated from Slovak):** the human chose the TOPIC category with cross-encoder reranking as the fix for #33, and approved downloading the reranker model (about 2.3 GB, done by the main session) and a GPU job of up to about an hour.
- **What was done:** pre-registered the plan (`results/error_analysis/fix_plan.md`, committed before any scoring); wrote `scripts/run_error_fix.py` (`estimate`, `tune`, `heldout`, `diagnose`), `configs/error_fix/s2-6c_topic_rerank.yaml` and `tests/test_run_error_fix.py`. Tuned 24 configurations per track (text variant eng/orig/both, N 20/50, interp alpha 0.1/0.2/0.3/0.5) of `BAAI/bge-reranker-v2-m3` on analysis-half dev posts only, on the candidates of the frozen final runs `temporal_mono_dev_rrfD_llr_l0.1` and `temporal_cross_dev_rrfC_llr_l0.1`. Selected by the pre-registered rule: mono eng, N=20, alpha=0.2; cross orig, N=20, alpha=0.3. Evaluated these once on the held-out half (`heldout.json`).
- **Results (exact):** analysis half, base vs selected: mono S@10 0.9100 vs 0.9126, MRR@10 0.7206 vs 0.7080; cross S@10 0.7391 vs 0.7464, MRR@10 0.5196 vs 0.4907. Held-out half, base vs fix: mono (944 posts) S@10 0.9255 vs 0.9287, MRR@10 0.7174 vs 0.7055; cross (276 posts) S@10 0.7355 vs 0.7428, MRR@10 0.5033 vs 0.4811. Net +1 post (mono) and +2 posts (cross) in the top 10, none dropped; MRR falls in both tracks. Diagnosis on the 171 adjudicated cases (analysis half; cases come from the older rrfB runs): TOPIC cases with gold in the top 10 base 2 of 29, fix 3 of 29. Gains are within noise and MRR gets worse.
- **Verification:** `pytest -q --deselect tests/test_rerank.py::test_real_cross_encoder_prefers_matching_pair`: 1801 passed, 1939 skipped. The test split was not used; no dataset text was printed or committed (ids and aggregates only). Tuning took about 13 minutes (183,450 pairs), the held-out run about 2 minutes, with the cross-encoder at about 200-250 pairs/s on the RTX 5070 laptop.
- **Judge result:** recorded in a follow-up line.
- **Judge (2026-12-05):** a Claude judge subagent checked the pushed branch against eight criteria (plan committed before any scoring, analysis/held-out isolation and once-only guards in the code, selection recomputed from tune.json, held-out base recomputed independently from the saved predictions, no test split or data files, tests, this record, honest reporting): PASS, score 5/5, no blocking defects. Noted robustness point, not changed: `heldout` writes the metrics files and results.md rows before heldout.json.

## 2026-12-06 — S2-8, independent reproduction (issue #14)

### 69. Document the outside Stage 2 reproduction and fix the README from its feedback

- **Human:** Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`); delegated worker Claude Haiku 5.5 (`claude-haiku-5-5`) wrote the reproduction document, the README edits and this record; a Claude judge subagent is planned to check the work.
- **Prompt (translated from Slovak):** the human pasted the written report of the outside reproducer (results, environment, timings, snags, AI use) and his `pip freeze`, and explained that the reproducer received Zenodo approval before being given access to the team's private Google Drive copy of the same release. The human asked for the reproduction to be documented, the README fixed from the reproducer's recommendations, and the work logged, committed and pushed.
- **What was used:** the main session compared the reproducer's freeze with `requirements.txt` (all 17 pinned packages match) and wrote the brief. The delegated agent checked the reference values against `results/results.md` and the `metrics.json` files, computed the deltas, and wrote `docs/reproducibility/stage2_2026-12-05.md`. It edited the README Setup section (fallback for creating the venv without `py`, the one-time PowerShell prompt, expected warnings) and the Stage-2 section (tolerances, indicative timings, link to the reproduction).
- **Verification:** every reproduced value was compared with the stored metrics; the exact official-scorer values were compared with the stored headline values. All main configurations are within tolerance; the largest exact |ΔS@10| on the four final configurations is 0.0005 (`rrf_cross`). Judge result: pending, to be added in a follow-up line.
- **Judge (2026-12-06):** a Claude judge subagent checked the pushed branch (ff4d976) against seven criteria (changed files, all 10 reference values and deltas against `metrics.json`, tolerance and maximum deviation, truthful statements on data provenance and the reproducer's AI use, freeze file versus the 17 pins, README edits confined to Setup and the Stage-2 section, this record, tests): PASS, score 4/5. Following its notes, the main session added a missing blank line before a README paragraph that rendered inside a list item, and reworded the commit description ("`main` on 5 December 2026, before the `stage2` tag was created"). The main session also reworded one sentence earlier (ff4d976) to make clear that the 0.0005 difference is between the two runs, not between scorers.

## 2026-12-06 — PR #43, review follow-up

### 72. Fix the PowerShell full-path venv example in the README

- **Human:** Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`); delegated worker Claude Haiku 5.5 (`claude-haiku-5-5`) made the edit and wrote this record; a Claude judge subagent is planned to check the work.
- **Prompt (translated from Slovak):** "make the fix" — apply the PR #43 review request to add the PowerShell call operator `&` to the README example that runs python.exe by its full path.
- **What was used:** the two README Setup lines (50 and 51) were changed: line 50 now says "for example in PowerShell (the call operator `&` is required there; ...)", and line 51 prefixes the full-path `python.exe` command with `& `.
- **Verification:** parsed both command strings with the PowerShell parser (`System.Management.Automation.Language.Parser.ParseInput`), with `<you>` replaced by `user`. The version without `&` gave 2 errors (`UnexpectedToken`, on `-m` and on `venv`); the version with `&` gave 0 errors. Judge result: pending, to be added in a follow-up line.
- **Judge (2026-12-06):** a Claude judge subagent checked the pushed commit (7fa78b2) against five criteria (only README.md and this log changed and the branch is pushed; the README diff is limited to the two lines of the full-path fallback with the list formatting intact; the PowerShell parser check repeated independently: 2 UnexpectedToken errors without `&`, 0 with it; this record appended without editing earlier lines and its number unique; no data files): PASS, score 5/5, no defects.
- **Merge with `main` (2026-12-06):** after PR #42 was merged, this branch conflicted with `main` in this log only. The main session merged `origin/main` into `s2-8-repro` with a merge commit (no rebase) and kept every record from both sides unchanged, ordered by number (63–65 from `main`, then 69 and 72).


## 2026-12-06 — PR #44, review follow-up

### 73. Apply the review of PR #44 (error-analysis report section)
- **Date / human:** 2026-12-06, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`) wrote the brief; a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`) made the changes, rebuilt the PDF and wrote this record; a Claude judge subagent checks the result.
- **Prompt (faithful summary, translated from Slovak):** apply the review of PR #44 by `jakub-spisak`: in the introduction replace the wording "anotovali sme ju" so that it says the failure cases were annotated according to the protocol in `docs/error_taxonomy.md`; in the committed PDF the tables of the agreement and final-distribution paragraphs float away from their paragraphs, so fix the table placement and check the new PDF.
- **What was done:** in `report/stage2/error_analysis.tex` the introduction now ends the taxonomy sentence after the rule-addition note and adds the sentence "Prípady zlyhania sme anotovali podľa protokolu v `docs/error_taxonomy.md`." The three tables of the agreement and final-distribution paragraphs (kappa, per-category kappa, adjudicated distribution) use the `[H]` placement (`float` package added to `report/stage2/main.tex`), so each follows its paragraph. Because a run-in `\paragraph` heading followed directly by a fixed float is typeset after the float, one lead sentence was added under "Výsledné rozdelenie". Other sections' floats were not changed. The PDF `report/stage2/main.pdf` was rebuilt with Tectonic.
- **What was used:** the review text and the existing LaTeX source only; no numbers were changed and no dataset text was read.
- **Verification:** Tectonic build with no undefined references, overfull boxes or warnings except the usual Fontconfig message. The text order of page 7 of the PDF was checked with `pdftotext -raw`: "Zhoda anotátorov", then its two tables, then the discussion paragraph, then "Výsledné rozdelenie" with its lead sentence, then the final table, then "Interpretácia". The page images could not be rendered in this environment (no PDF rasteriser), so the layout was checked from the extracted text order only.
- **Judge result:** pending, to be added in a follow-up line.
- **Judge (2026-12-06):** a Claude judge subagent checked commit c654d15 against four criteria (only the report sources, the PDF and the two logs changed; the new sentence present and "anotovali sme ju" gone; table order on page 7 of the rebuilt PDF; record and appendix entry appended without editing earlier lines): PASS, score 5/5. Neither the worker nor the judge could render page images (no PDF rasteriser on this machine), so the table placement was checked from the extracted text order only; a visual check in a PDF viewer is left to the human.
- **Merge with `main` (2026-12-06):** after PR #43 was merged, this branch conflicted with `main` in this log only. The main session merged `origin/main` into `s2-6b-report` with a merge commit (no rebase) and kept every record from both sides unchanged, ordered by number (66, then 69 and 72 from `main`, then 73).

## 2026-12-06 — S2-6c, report section and PR

### 74. Report section for the S2-6c TOPIC fix, review follow-up of PR #44 and the S2-6c pull request (issue #33)
- **Date / human:** 2026-12-06, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code; main session Claude Opus 5.5 (`claude-opus-5-5`) wrote the brief; a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`) wrote the section and this record, merged the branches and opened the pull request; a Claude judge subagent checks the result.
- **Prompt (faithful summary, translated from Slovak):** "yes": S2-6c (its held-out evaluation and report section) goes into the submission; apply the PR #44 review (record 73) and open a pull request for S2-6c, with the report section drafted from the committed held-out result.
- **What was done:** merged `s2-6b-report` into `s2-6c-topic-rerank` (merge commit; the only conflict was this log, resolved by keeping every record from both sides). Added the subsection "Oprava kategórie TOPIC a overenie na zadržanej polovici" at the end of `report/stage2/error_analysis.tex`: why TOPIC was chosen (adjudicated frequencies; NEARDUP, WEAK and IMG cannot be addressed by ranking), the pre-registration, the fix (zero-shot `BAAI/bge-reranker-v2-m3` interpolated with the top-N of the frozen final system), the tuning grid and selection rule (analysis half only), the one-time held-out evaluation with a base / fix / delta table for both tracks and the diagnostic counts. The section's introduction sentence and the "Limity a stav" paragraph were updated, because they said the fix had not been run. The interpretation reports the result exactly as measured: S@10 +0.0032 (mono, net +1 post) and +0.0072 (cross, net +2 posts), but MRR@10 -0.0119 and -0.0222, so the held-out half does not confirm the fix as a clear improvement and it is not adopted into the frozen final configuration; test numbers are unchanged. The report PDF was rebuilt. Appendix entries for records 67 and 74 were added.
- **What was used:** all numbers were copied from the committed `results/error_analysis/fix_plan.md`, `fix/heldout.md`, `fix/tune.md`, `fix/selected.json`, `fix/diagnose.md` and `configs/error_fix/s2-6c_topic_rerank.yaml`. No dataset text was read or quoted; no reranker or other model was run in this session.
- **Verification:** every number in the new tables was compared with those files; Tectonic build of `report/stage2/main.tex` without undefined references, overfull or underfull boxes; the page order of the new section was checked with `pdftotext` (page images could not be rendered in this environment); full `pytest` result is given in the pull request.
- **Judge result:** pending, to be added in a follow-up line.
- **Judge (2026-12-06):** a Claude judge subagent checked the pushed branch (dfce977) and PR #45 against six criteria (stacking on c654d15 without rewritten history; PR base, "Closes #33" and aggregates-only body; every number of the new subsection and tables 10–11 against `fix/heldout.md`, `fix/diagnose.md`, `fix/selected.json` and `fix_plan.md`; honest interpretation; log and appendix entries appended only; no data files): PASS, score 4/5. Following its two nits, the main session changed "opravu overenú" to "opravu vyhodnotenú" in the section introduction and "overenie" to "vyhodnotenie" in the subsection title (the held-out result does not confirm the fix), and reworded this record's and the appendix entry's prompt summary to say that S2-6c, not the fix itself, goes into the submission; the PDF was rebuilt. Page images could not be rendered on this machine (no PDF rasteriser), so the layout was checked from the extracted text order only.
- **Merge with `s2-6b-report` (2026-12-06):** after `main` (PR #43) was merged into `s2-6b-report`, this branch conflicted with it in this log only. The main session merged `origin/s2-6b-report` into `s2-6c-topic-rerank` with a merge commit (no rebase) and kept every record from both sides unchanged, ordered by number (66, 67, 69, 72, 73, 74).


## 2026-12-06 — Stage-2 submission check: S2-6c to main, AI appendix and report bonus sections

### 76. Complete the AI appendix (68–76) and add the demo and independent-reproduction sections to the report
- **Date / human:** 2026-12-06, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code. The main session ran Claude Opus 5.5 (`claude-opus-5-5`), checked the repository state before submission and opened PR #47; a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`) wrote the appendix entries, the report additions and this record; a Claude judge subagent checks it (judge result in a follow-up line, added later by the main session).
- **Prompt (translated from Slovak):** the human asked whether, apart from the feedback form and the demo iteration, everything is ready for submission. The main session found that S2-6c (PR #45) had been merged into `s2-6b-report` after that branch was merged to `main`, that the AI appendix lacked records 68–72 and 75, and that the report did not describe the demo or the independent reproduction. The human answered "do all the points and tell me when it is done".
- **What was done:** in `report/stage2/appendix_ai.tex`, added entries 68–72 (between 67 and 73) and 75 and 76 (after 74), summarised from `docs/llm_usage.md` (69, 72) and from `origin/s2-7-demo` (68, 70, 71, 75). In `report/stage2/main.tex`, added a Slovak paragraph with a small table on the independent reproduction (section "Reprodukovateľnosť"; sources: `docs/reproducibility/stage2_2026-12-05.md`, record 69 and the README; the reproducer is named as the reproduction document does, with his agreement) and a new section "Verejné demo" (sources: `demo/README.md` on `s2-7-demo`, records 68, 70, 71, 75 and PR #46). The demo section says that the demo runs only the zero-shot mE5 dense component, and that the user testing and the feedback-driven change are planned and not part of this version. The report date was changed to 6 December 2026 and the PDF was rebuilt. No dataset text was used; only aggregates and ids appear.
- **Verification:** every number in the new report text was compared with the reproduction document and the demo README / PR #46 (S@10 of the four final configurations, largest difference 0.0005, 272,447 fact-checks, 7 of 25 requests answered 429). Tectonic build of `report/stage2/main.tex` without errors, undefined references or citations, "Rerun" warnings, or overfull or underfull boxes. `pytest -q`: 1,628 passed, 1,944 skipped, 8 errors (the worktree has no `data/`, so the data-dependent tests in `tests/test_data.py` and `tests/test_bm25.py` fail with FileNotFoundError). No data files in `git status`. Page images were not rendered.
- **Judge result:** pending, to be added in a follow-up line.
- **Judge (2026-12-06):** a Claude judge subagent checked cf5cd8e against twelve criteria (scope, append-only log, appendix coverage equal to the union of log records ≥27 on this branch and on `s2-7-demo`, fidelity of entries 68–76, every number in the reproduction paragraph and table against the reproduction document and stored metrics, the demo section against the demo README and PR #46, Slovak wording, no dataset text, PDF build, pytest, PR body, date): PASS, score 4/5. Following its minor notes, the main session corrected "v demu" to "v deme", removed an unsourced rationale (latency and memory) for using only the dense component in the demo, changed the testing status from "planned or in progress" to "so far only planned", and rebuilt the PDF.

## 2026-12-05 — S2-7, public demo (issue #13), first local phase

### 68. FastAPI + React/TypeScript demo app, asset export and Docker image
- **Date / human:** 2026-12-05, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code. The main session ran Claude Opus 5.5 (`claude-opus-5-5`) and wrote the brief; a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`) implemented it; a Claude judge subagent checks it.
- **Prompt (translated from Slovak):** the human asked to start the public demo now. After discussing Gradio vs React (the assignment says a simple Streamlit/Gradio interface alone is not a bonus), the human chose a FastAPI + React/TypeScript app in this repo, deployed later as one Docker Space, approved installing `fastapi`/`uvicorn` and the npm packages (vite, react, react-dom, typescript, @vitejs/plugin-react, @types/react, @types/react-dom), and stated that the team agrees to upload derived data (fp16 embeddings plus id, date, URL, language; no dataset text) to a private Hugging Face dataset repo.
- **What was done:** `scripts/export_demo_assets.py` (text-free assets in `cache/demo/` from the cached crosslingual-test-pool embeddings, with an assertion that the metadata has only id/date/url/lang); `demo/backend/` (search engine module, FastAPI app with `/api/health` and `/api/search`, SPA serving, no query logging, access log disabled, Hugging Face dataset download code path not run); `demo/frontend/` (Vite, React, TypeScript, Slovak UI); `demo/Dockerfile`, `demo/README.md`, a short "Demo" section in the root README; `fastapi==0.165.2` and `uvicorn==0.55.0` pinned in `requirements.txt`; tests `tests/test_export_demo_assets.py` and `tests/test_demo_backend.py`.
- **Verification:** unit tests with fake frames, fake encoder and tiny fake assets; the export was run on the local data and only counts were printed; the backend was run with the real model on CPU and GPU against 10 synthetic queries written by the agent (none taken from the dataset), checking timings and that responses carry only rank, id, score, date, URL, language; `npx tsc --noEmit` and `npm run build` pass; the Docker image was built and run locally. No test-split posts or gold were read, and nothing was created on external services. Judge result in a follow-up line.
- **Judge (2026-12-05):** a Claude judge subagent checked the pushed branch (9729ad4) against nine criteria (changed files and pins, no dataset text in the export / API / frontend / Docker build context, no query logging, input validation, query and passage handling identical to src/retrieval/dense.py, no hard-coded token or repo id, tests and frontend build, this record, READMEs): PASS, score 5/5. Non-blocking note for a public deployment: no rate limiting or concurrency cap yet.

## 2026-12-06 — S2-7, public demo (issue #13), deployment preparation

### 70. Abuse protection, runtime config and Hugging Face Space packaging for the demo
- **Date / human:** 2026-12-06, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code. The main session ran Claude Opus 5.5 (`claude-opus-5-5`) and wrote the brief; a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`) implemented it; a Claude judge subagent checks it.
- **Prompt (translated from Slovak):** after the judge of record 68 noted that the demo has no rate limiting, the human decided to focus on deployment and reproduction and agreed to proceed with the deployment preparation.
- **What was done:** `demo/backend/guard.py` (per-client sliding-window rate limit, global concurrency cap with a bounded queue, security headers and CSP; defaults 20 requests/min, 2 concurrent, 8 queued; `DEMO_TRUST_PROXY=1` uses the right-most `X-Forwarded-For` entry); `GET /api/config` with a runtime `FEEDBACK_URL` (validated as http(s)) read by the frontend instead of a build-time variable; 429/503 messages in the Slovak UI; `demo/prepare_space.py` (stages a clean Space repo folder with the Dockerfile, README header, `demo/` without build artefacts) and its test; the deployment section of `demo/README.md` rewritten as an exact `hf` procedure, with the commands checked against `hf --help` (huggingface_hub 1.33); new tests in `tests/test_demo_backend.py` and `tests/test_prepare_space.py`.
- **Verification:** unit tests with a fake encoder (429, 503 with a blocked encoder, header presence, `X-Forwarded-For` with and without trust, no query text or IP in server logs, config validation); `npx tsc --noEmit` and `npm run build` pass; the backend was run locally on the real assets with synthetic queries to see 422, 429 and the headers; the staged Space folder was built with `docker build` (nothing uploaded, nothing created on Hugging Face). Judge result in a follow-up line.
- **Judge (2026-12-06):** a Claude judge subagent checked commits 9fc7f0b..0d43e25 against nine criteria (scope and no new dependencies, rate limit and concurrency cap with defaults, no query text or IP in logs, security headers and CSP against the built frontend, runtime feedback link, Space staging script incl. refusal cases and the staged tree, image size, tests and frontend build, deployment docs and `hf` commands): PASS, score 5/5. The reported 1.95 GB vs 418 MB image size was two different `docker image ls` columns (disk usage vs content size), not a CUDA wheel; the main session confirmed `torch 2.11.0+cpu` without CUDA inside the image. Following the judge's minor notes, the main session changed the hint printed by `prepare_space.py` to `hf repos create` and removed a literal line break from the README's curl check.

### 71. Frontend redesign and bilingual (English/Slovak) UI for the demo

- **Date:** 2026-12-06
- **Started by:** Roman Šafranko (`Mekr0t`)
- **Tool and model:** Claude Code. The main session (Claude Opus 5.5, `claude-opus-5-5`) wrote the brief; a Claude Sonnet 5.5 worker subagent (`claude-sonnet-5-5`) redesigned the frontend; a Claude judge subagent checks it.
- **Prompt (translated from Slovak):** "the frontend currently looks terribly boring, could you improve it so it looks much better". A follow-up requirement from the human: the UI must be available in English (English default, with a language switch).
- **What was done:** `demo/frontend` only. The single-file UI was split into small components (`SearchForm`, `ResultCard`, `ScoreMeter`, `EmptyState`, inline SVG `icons`), new plain-CSS design (gradient hero, search card with character counter and example chips, result cards with rank badge, source domain, language pill, similarity bar with a qualitative label and a note that the score is not truthfulness, skeleton loading, empty/no-result/error states, light and dark mode, reduced-motion support, footer with GitHub link, optional feedback link and latency). All UI strings live in one dictionary (`src/i18n.tsx`, `en` and `sk`) with an accessible EN/SK switch in the header, the choice stored in `localStorage`, `<html lang>` updated, dates and numbers formatted per locale, language names and example queries per language (examples written by the assistant, not taken from the dataset). A help note in both languages says that queries can be in any language, including Slovak, and that results are fact-checks in their original language. No new dependencies, no external resources, only data returned by the API is shown.
- **Verification:** `npx tsc --noEmit` and `npm run build` pass; built `dist/index.html` has no inline script and the only external URL in `dist` is the GitHub link; the dev server returns the page and `/api/search`; `tests/test_demo_backend.py` 23 passed. Visual check in a browser was not performed by the worker. Judge result in a follow-up line.
- **Judge (2026-12-06):** a Claude judge subagent checked 82dcb4e..90594a0 against nine criteria (scope and no new npm dependencies, CSP compatibility of src and dist, only API fields rendered and generic example queries, every visible string and error in the en/sk dictionaries, accessibility incl. computed colour contrast in light and dark mode, runtime feedback link, type check / build / backend tests, Slovak copy, this record): PASS, score 5/5. Following its top note (label-in-name), the main session changed the EN/SK switch aria-labels to include the visible text ("EN – English", "SK – Slovak"), then re-ran the type check and build.

## 2026-12-06 — S2-7, public demo (issue #13), deployment on Azure

### 75. Azure Container Apps deployment script and the first deployment of the demo
- **Date / human:** 2026-12-06, Roman Šafranko (`Mekr0t`). **Tool / model:** Claude Code, main session Claude Opus 5.5 (`claude-opus-5-5`). No subagents: the work was an interactive deployment against the human's Azure account, and it needed several sign-in steps by the human. No judge subagent was run; the deployed app was checked with the script's `check` action instead (see below).
- **Prompt (translated from Slovak):** the human reported that `hf repos create ... --space-sdk docker` fails with `402 Payment Required` (Docker Spaces on free hardware now need HF PRO) and asked what it means and what the options are. The assistant proposed HF PRO for a month, the laptop with a Cloudflare tunnel, or Oracle Cloud. The human asked about their Azure for Students credit, then asked the assistant to prepare the deployment and run it for them ("áno, sprav to ... vieš to nasadiť za mňa").
- **What was done:** new `demo/deploy_azure.ps1` with five actions:
  - `deploy`: resource group, Basic container registry, local Docker build of the same staged context as the Space, push, user-assigned pull identity with `AcrPull`, Container Apps environment, and an app with 3 vCPU / 6 GiB, one replica, a startup probe of up to 11 min and a placeholder `hf-token` secret;
  - `token`: hidden prompt for the HF read token, run by the human;
  - `status`;
  - `check`;
  - `down`.

  An Azure section and a note on the HF 402 were added to `demo/README.md`, and the root README demo line was updated.

  Problems found while running the script, and the fixes:
  - write operations needed an MFA sign-in; the human signed in again without the Windows broker;
  - `az.cmd` breaks on parentheses in `--query`;
  - ACR Tasks are refused on Azure for Students (`TasksOperationsNotAllowed`), so the image is built locally and the model is not baked in;
  - `role assignment list --assignee` needs a Graph lookup, so the script filters by `principalId`;
  - Express environments refuse a revision restart, so the script rolls out a new revision with a dummy env var;
  - text-format logs crash `az` on Windows, so the script reads them with `--format json`.

  Deployed to `germanywestcentral`, resource group `fccr-demo-rg`. The HF read token was entered by the human in their own terminal and never passed through the assistant.
- **Verification:** `-Action check` against the live app:
  - the page returned 200;
  - a 2-character query returned 422;
  - a search returned 10 results with CSP, `X-Content-Type-Options` and `Referrer-Policy`;
  - 25 quick searches returned 18 × 200 and 7 × 429, so the rate limit sees the client behind the Azure proxy;
  - 14 log entries (start-up only) contained no query text and no client IP;
  - `/api/health` reported 272,447 fact-checks.

  Not done: no visual check in a browser by the assistant, no outside testers yet, and the feedback link (`FEEDBACK_URL`) is not set yet. Costs were not measured; check them in Azure Cost Management.
- **Follow-up (2026-12-06):** the human asked for a draft PR (#46) and then for the conflict with `main` to be resolved, so that the PR can be merged without the feedback round if needed.
  - The assistant merged `origin/main` into `s2-7-demo`. The only conflict was in this log; it was resolved by keeping both sides: the `main` records 63–73 first, then the demo records 68, 70, 71 and 75. No record text was changed.
  - Check: every non-empty line of both parents is present, there are no duplicate record numbers and no conflict markers are left.
  - Tests: `pytest` gave 1,647 passed, 1,944 skipped and 8 errors, because the worktree has no `data/`. The 8 data tests were then run with a temporary junction to the local `data/` and all 15 tests in `test_data.py` and `test_bm25.py` passed.
- **Follow-up 2 (2026-12-06):** the human reported that CI fails on PR #46. Cause: `tests/test_demo_backend.py` uses Starlette's `TestClient`, which needs `httpx`. Locally `httpx` comes with `huggingface_hub`, but the CI install filters `huggingface_hub` out of `requirements.txt`. Fix: pinned `httpx==0.28.1`, the version already in the local `.venv` (nothing new was installed locally). Starlette now prefers `httpx2` and warns that `httpx` is deprecated, but it still works with `httpx`, so no new package was added.

## Session 18 — 2026-12-04 to 2026-12-06 (Viktor: reviews, conclusion, language edits)

### 77. Review support for PRs #24, #38, #41 and #42, the report conclusion and language edits
- **Date / human:** 2026-12-04 to 2026-12-06, Viktor Hančovský. **Tool / model:** Claude (claude.ai, agent workspace), Claude Opus 5.5 (`claude-opus-5-5`).
- **Prompt (faithful summary, translated from Slovak):** the human was asked to review PRs and did not know how; he asked the agent to check each PR and prepare the review text. Later he asked for the report conclusion, and after other chatbots said the report reads as AI-written, asked to make it read more naturally and to produce the LaTeX.
- **What was done:** for each PR the human shared a `git bundle`; the agent checked the changes and drafted the review, which the human read and submitted. PR #24: the two commits after the dismissed approval, test suite, no conflict. PR #38: trial merge, figure tests and script, plotted values vs `metrics.json`; requested the frozen S2-11 runs; after the fixes the human ran the full suite locally (1801 passed) and approved. PR #41: branch summary and a paragraph proposal on the S2-3 reranking. PR #42: recomputed Cohen's kappa (0.821 / 0.849 / 0.782) and adjudication counts from the committed CSVs, probed the CI allowlist regex, checked the CSV columns and tests; the review states that the human is annotator B and did not review the labels. Report (branch `s2-10-conclusion`): new section *Záver*, rewritten abstract, calques replaced (`zadržaná polovica` -> `odložená polovica`, `krížový enkodér`/`cross-enkodér` -> `cross-encoder`, `fond` -> `množina fact-checkov`), two reworded sentences, and the matching label in `scripts/make_report_tables.py`. After asking the course teacher, the team did not add this record to the report appendix (the teacher said it is not needed there); it is kept here in the repository log.
- **Not AI:** the human's S2-6b annotation labels and notes.
- **Verification:** numbers in the new text come from the committed tables; `tests/test_report_tables.py` passed; a test build with XeLaTeX in the agent workspace (English babel, because the Slovak babel files were missing there; Tectonic could not download its bundle) had no errors, undefined references or overfull boxes; the human rebuilt `main.pdf` with Tectonic; no table values changed; no dataset text was shared with the tool.
